//! Lightweight, zero-dependency Branch-Aware Hybrid SQL Engine.
//!
//! Supports standard filtering, sorting, projection, time-travel, branching, BM25 full-text,
//! CoW HNSW vector similarity, and GraphRAG expansion in one concise SQL dialect:
//!
//! ```sql
//! SELECT id, title, score
//! FROM notes@agent-exp
//! WHERE status = 'active'
//!   AND body MATCH '零拷贝分支'
//!   AND emb NEAR [1.0, 0.0, 0.0, 0.0]
//! WITH GRAPH(hops=1, label='cites', dir='out')
//! LIMIT 5
//! ```
//!
//! Time travel syntax is also supported via `FROM notes@#3` (query historical commit `#3`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::engine::BranchDb;
use crate::error::{CoreError, Result};
use crate::filter::Filter;
use crate::graph::Direction;
use crate::hybrid::FusionStrategy;
use crate::value::Value;
use branchdb_storage::DEFAULT_BRANCH;

/// One row returned by `BranchDb::query_sql`.
#[derive(Debug, Clone, PartialEq)]
pub struct SqlRow {
    pub doc_id: String,
    pub score: Option<f64>,
    pub fts_score: Option<f64>,
    pub vector_score: Option<f64>,
    pub graph_score: Option<f64>,
    pub fields: BTreeMap<String, Value>,
}

impl SqlRow {
    pub fn to_json(&self) -> String {
        let mut map = BTreeMap::new();
        map.insert("id".to_string(), Value::from(self.doc_id.clone()));
        if let Some(s) = self.score {
            map.insert("_score".to_string(), Value::Float(s));
        }
        if let Some(s) = self.fts_score {
            map.insert("_fts_score".to_string(), Value::Float(s));
        }
        if let Some(s) = self.vector_score {
            map.insert("_vector_score".to_string(), Value::Float(s));
        }
        if let Some(s) = self.graph_score {
            map.insert("_graph_score".to_string(), Value::Float(s));
        }
        for (k, v) in &self.fields {
            map.insert(k.clone(), v.clone());
        }
        Value::Object(map).to_json()
    }
}

/// Result of executing a Branch-Aware SQL query.
#[derive(Debug, Clone)]
pub struct SqlResult {
    pub commit_id: u64,
    pub rows: Vec<SqlRow>,
}

#[derive(Debug, Clone)]
enum TargetRef {
    Branch(String),
    Commit(u64),
}

#[derive(Debug, Clone)]
enum Projection {
    All,
    Fields(Vec<String>),
}

#[derive(Debug, Clone)]
struct GraphClause {
    hops: usize,
    label: Option<String>,
    direction: Direction,
}

#[derive(Debug, Clone)]
struct OrderBy {
    field: String,
    descending: bool,
}

#[derive(Debug, Clone)]
enum WhereNode {
    Filter(Filter),
    Match { field: String, query: String },
    Near { field: String, vector: Vec<f32> },
    And(Vec<WhereNode>),
    Or(Vec<WhereNode>),
    Not(Box<WhereNode>),
}

#[derive(Debug, Clone)]
struct SelectStmt {
    projection: Projection,
    collection: String,
    target: TargetRef,
    where_clause: Option<WhereNode>,
    graph: Option<GraphClause>,
    order_by: Option<OrderBy>,
    limit: Option<usize>,
}

/// Execute a Branch-Aware SQL `SELECT` statement against `db`.
pub fn execute_sql(db: &BranchDb, sql: &str) -> Result<SqlResult> {
    let tokens = tokenize_sql(sql)?;
    let mut parser = SqlParser::new(tokens);
    let stmt = parser.parse_select()?;

    let view = match &stmt.target {
        TargetRef::Branch(b) => db.view(b)?,
        TargetRef::Commit(cid) => db.view_at_commit(*cid)?,
    };
    let commit_id = view.commit().id;

    let mut fts_signal: Option<(String, String)> = None;
    let mut vec_signal: Option<(String, Vec<f32>)> = None;
    let mut filter_parts: Vec<Filter> = Vec::new();

    if let Some(w) = stmt.where_clause {
        extract_signals(w, &mut fts_signal, &mut vec_signal, &mut filter_parts)?;
    }

    let combined_filter = match filter_parts.len() {
        0 => None,
        1 => Some(filter_parts.remove(0)),
        _ => Some(Filter::And(filter_parts)),
    };

    let mut rows: Vec<SqlRow> = if fts_signal.is_some() || vec_signal.is_some() || stmt.graph.is_some() {
        let query_limit = if stmt.order_by.is_some() {
            stmt.limit.map_or(100, |l| (l * 4).max(64))
        } else {
            stmt.limit.unwrap_or(50)
        };
        let mut hq = view
            .hybrid_query(&stmt.collection)
            .fusion(FusionStrategy::Rrf { k: 60.0 })
            .limit(query_limit);
        if let Some(f) = combined_filter {
            hq = hq.filter(f);
        }
        if let Some((field, text)) = fts_signal {
            hq = hq.full_text(field, text);
        }
        if let Some((field, vec)) = vec_signal {
            hq = hq.vector(field, vec);
        }
        if let Some(g) = stmt.graph {
            hq = hq.graph_expand(g.hops, g.label, g.direction);
        }
        hq.execute()?
            .into_iter()
            .map(|h| SqlRow {
                doc_id: h.doc.id,
                score: Some(h.score),
                fts_score: h.fts_score,
                vector_score: h.vector_score,
                graph_score: h.graph_score,
                fields: h.doc.fields,
            })
            .collect()
    } else {
        let fetch_limit = if stmt.order_by.is_some() {
            None
        } else {
            stmt.limit
        };
        let docs = match combined_filter {
            Some(ref f) => view.find_docs(&stmt.collection, f, fetch_limit)?,
            None => view.list_docs(&stmt.collection, fetch_limit)?,
        };
        docs.into_iter()
            .map(|d| SqlRow {
                doc_id: d.id,
                score: None,
                fts_score: None,
                vector_score: None,
                graph_score: None,
                fields: d.fields,
            })
            .collect()
    };

    // Apply ORDER BY if requested.
    if let Some(order) = stmt.order_by {
        rows.sort_by(|a, b| {
            let ord = compare_row_field(a, b, &order.field);
            if order.descending {
                ord.reverse()
            } else {
                ord
            }
        });
    }

    if let Some(limit) = stmt.limit {
        rows.truncate(limit);
    }

    // Apply SELECT projection.
    if let Projection::Fields(wanted) = stmt.projection {
        for row in &mut rows {
            let mut projected = BTreeMap::new();
            for field in &wanted {
                if field == "id" {
                    continue;
                }
                if let Some(v) = row.fields.get(field) {
                    projected.insert(field.clone(), v.clone());
                }
            }
            row.fields = projected;
        }
    }

    Ok(SqlResult { commit_id, rows })
}

fn compare_row_field(a: &SqlRow, b: &SqlRow, field: &str) -> Ordering {
    if field == "id" {
        return a.doc_id.cmp(&b.doc_id);
    }
    if field == "_score" || field == "score" && !a.fields.contains_key("score") {
        let sa = a.score.unwrap_or(0.0);
        let sb = b.score.unwrap_or(0.0);
        return sa.total_cmp(&sb);
    }
    match (a.fields.get(field), b.fields.get(field)) {
        (Some(va), Some(vb)) => va.compare_scalar(vb).unwrap_or(Ordering::Equal),
        (Some(_), None) => Ordering::Greater,
        (None, Some(_)) => Ordering::Less,
        (None, None) => Ordering::Equal,
    }
}

fn extract_signals(
    node: WhereNode,
    fts: &mut Option<(String, String)>,
    vec: &mut Option<(String, Vec<f32>)>,
    filters: &mut Vec<Filter>,
) -> Result<()> {
    match node {
        WhereNode::Match { field, query } => {
            if fts.is_some() {
                return Err(CoreError::InvalidSql(
                    "at most one MATCH clause is supported per query".into(),
                ));
            }
            *fts = Some((field, query));
        }
        WhereNode::Near { field, vector } => {
            if vec.is_some() {
                return Err(CoreError::InvalidSql(
                    "at most one NEAR vector clause is supported per query".into(),
                ));
            }
            *vec = Some((field, vector));
        }
        WhereNode::Filter(f) => filters.push(f),
        WhereNode::And(items) => {
            for item in items {
                extract_signals(item, fts, vec, filters)?;
            }
        }
        WhereNode::Or(items) => {
            let mut or_filters = Vec::with_capacity(items.len());
            for item in items {
                or_filters.push(where_to_pure_filter(item)?);
            }
            filters.push(Filter::Or(or_filters));
        }
        WhereNode::Not(inner) => {
            filters.push(Filter::Not(Box::new(where_to_pure_filter(*inner)?)));
        }
    }
    Ok(())
}

fn where_to_pure_filter(node: WhereNode) -> Result<Filter> {
    match node {
        WhereNode::Filter(f) => Ok(f),
        WhereNode::And(items) => Ok(Filter::And(
            items
                .into_iter()
                .map(where_to_pure_filter)
                .collect::<Result<Vec<_>>>()?,
        )),
        WhereNode::Or(items) => Ok(Filter::Or(
            items
                .into_iter()
                .map(where_to_pure_filter)
                .collect::<Result<Vec<_>>>()?,
        )),
        WhereNode::Not(inner) => Ok(Filter::Not(Box::new(where_to_pure_filter(*inner)?))),
        WhereNode::Match { .. } | WhereNode::Near { .. } => Err(CoreError::InvalidSql(
            "MATCH / NEAR cannot be nested inside OR / NOT".into(),
        )),
    }
}

// --- Lexer ---

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Ident(String),
    StringLit(String),
    IntLit(i64),
    FloatLit(f64),
    Star,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
    At,
    Hash,
    Eq,
    Ne,
    Gt,
    Gte,
    Lt,
    Lte,
    Semicolon,
}

fn tokenize_sql(input: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = input.chars().collect();
    let mut pos = 0;
    let mut tokens = Vec::new();

    while pos < chars.len() {
        let c = chars[pos];
        if c.is_whitespace() {
            pos += 1;
            continue;
        }
        match c {
            '*' => {
                tokens.push(Token::Star);
                pos += 1;
            }
            ',' => {
                tokens.push(Token::Comma);
                pos += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                pos += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                pos += 1;
            }
            '[' => {
                tokens.push(Token::LBracket);
                pos += 1;
            }
            ']' => {
                tokens.push(Token::RBracket);
                pos += 1;
            }
            '@' => {
                tokens.push(Token::At);
                pos += 1;
            }
            '#' => {
                tokens.push(Token::Hash);
                pos += 1;
            }
            ';' => {
                tokens.push(Token::Semicolon);
                pos += 1;
            }
            '=' => {
                tokens.push(Token::Eq);
                pos += 1;
            }
            '!' => {
                if chars.get(pos + 1) == Some(&'=') {
                    tokens.push(Token::Ne);
                    pos += 2;
                } else {
                    return Err(CoreError::InvalidSql("unexpected '!' (use != or NOT)".into()));
                }
            }
            '>' => {
                if chars.get(pos + 1) == Some(&'=') {
                    tokens.push(Token::Gte);
                    pos += 2;
                } else {
                    tokens.push(Token::Gt);
                    pos += 1;
                }
            }
            '<' => {
                if chars.get(pos + 1) == Some(&'=') {
                    tokens.push(Token::Lte);
                    pos += 2;
                } else if chars.get(pos + 1) == Some(&'>') {
                    tokens.push(Token::Ne);
                    pos += 2;
                } else {
                    tokens.push(Token::Lt);
                    pos += 1;
                }
            }
            '\'' | '"' => {
                let quote = c;
                pos += 1;
                let mut s = String::new();
                let mut closed = false;
                while pos < chars.len() {
                    let ch = chars[pos];
                    if ch == '\\' && pos + 1 < chars.len() {
                        pos += 1;
                        s.push(chars[pos]);
                        pos += 1;
                    } else if ch == quote {
                        pos += 1;
                        closed = true;
                        break;
                    } else {
                        s.push(ch);
                        pos += 1;
                    }
                }
                if !closed {
                    return Err(CoreError::InvalidSql("unterminated string literal".into()));
                }
                tokens.push(Token::StringLit(s));
            }
            '-' | '0'..= '9' => {
                let start = pos;
                if c == '-' {
                    pos += 1;
                }
                let mut is_float = false;
                while pos < chars.len() {
                    match chars[pos] {
                        '0'..='9' => pos += 1,
                        '.' => {
                            is_float = true;
                            pos += 1;
                        }
                        _ => break,
                    }
                }
                let num_str: String = chars[start..pos].iter().collect();
                if is_float {
                    let f: f64 = num_str
                        .parse()
                        .map_err(|_| CoreError::InvalidSql(format!("invalid float '{num_str}'")))?;
                    tokens.push(Token::FloatLit(f));
                } else {
                    let i: i64 = num_str
                        .parse()
                        .map_err(|_| CoreError::InvalidSql(format!("invalid integer '{num_str}'")))?;
                    tokens.push(Token::IntLit(i));
                }
            }
            ch if ch.is_alphabetic() || ch == '_' => {
                let start = pos;
                while pos < chars.len()
                    && (chars[pos].is_alphanumeric()
                        || matches!(chars[pos], '_' | '.' | '-' | '/'))
                {
                    pos += 1;
                }
                let ident: String = chars[start..pos].iter().collect();
                tokens.push(Token::Ident(ident));
            }
            other => {
                return Err(CoreError::InvalidSql(format!(
                    "unexpected character '{other}'"
                )));
            }
        }
    }

    Ok(tokens)
}

// --- Recursive Descent Parser ---

struct SqlParser {
    tokens: Vec<Token>,
    pos: usize,
}

impl SqlParser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn eat_keyword(&mut self, kw: &str) -> bool {
        if let Some(Token::Ident(s)) = self.peek() {
            if s.eq_ignore_ascii_case(kw) {
                self.pos += 1;
                return true;
            }
        }
        false
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<()> {
        if self.eat_keyword(kw) {
            Ok(())
        } else {
            Err(CoreError::InvalidSql(format!(
                "expected keyword '{kw}', found {:?}",
                self.peek()
            )))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<String> {
        match self.next() {
            Some(Token::Ident(s)) => Ok(s),
            other => Err(CoreError::InvalidSql(format!(
                "expected {what}, found {other:?}"
            ))),
        }
    }

    fn parse_select(&mut self) -> Result<SelectStmt> {
        self.expect_keyword("SELECT")?;
        let projection = if matches!(self.peek(), Some(Token::Star)) {
            self.pos += 1;
            Projection::All
        } else {
            let mut fields = vec![self.expect_ident("column name")?];
            while matches!(self.peek(), Some(Token::Comma)) {
                self.pos += 1;
                fields.push(self.expect_ident("column name")?);
            }
            Projection::Fields(fields)
        };

        self.expect_keyword("FROM")?;
        let collection = self.expect_ident("collection name")?;

        let target = if matches!(self.peek(), Some(Token::At)) {
            self.pos += 1;
            if matches!(self.peek(), Some(Token::Hash)) {
                self.pos += 1;
                match self.next() {
                    Some(Token::IntLit(cid)) if cid >= 0 => TargetRef::Commit(cid as u64),
                    other => {
                        return Err(CoreError::InvalidSql(format!(
                            "expected commit id after '@#', found {other:?}"
                        )));
                    }
                }
            } else {
                let branch = self.expect_ident("branch name")?;
                TargetRef::Branch(branch)
            }
        } else {
            TargetRef::Branch(DEFAULT_BRANCH.to_string())
        };

        let where_clause = if self.eat_keyword("WHERE") {
            Some(self.parse_or()?)
        } else {
            None
        };

        let graph = if self.eat_keyword("WITH") {
            self.expect_keyword("GRAPH")?;
            Some(self.parse_graph_clause()?)
        } else {
            None
        };

        let order_by = if self.eat_keyword("ORDER") {
            self.expect_keyword("BY")?;
            let field = self.expect_ident("ORDER BY field")?;
            let descending = if self.eat_keyword("DESC") {
                true
            } else {
                let _ = self.eat_keyword("ASC");
                false
            };
            Some(OrderBy { field, descending })
        } else {
            None
        };

        let limit = if self.eat_keyword("LIMIT") {
            match self.next() {
                Some(Token::IntLit(n)) if n >= 0 => Some(n as usize),
                other => {
                    return Err(CoreError::InvalidSql(format!(
                        "expected non-negative LIMIT integer, found {other:?}"
                    )));
                }
            }
        } else {
            None
        };

        if matches!(self.peek(), Some(Token::Semicolon)) {
            self.pos += 1;
        }
        if let Some(extra) = self.peek() {
            return Err(CoreError::InvalidSql(format!(
                "unexpected trailing token {extra:?}"
            )));
        }

        Ok(SelectStmt {
            projection,
            collection,
            target,
            where_clause,
            graph,
            order_by,
            limit,
        })
    }

    fn parse_graph_clause(&mut self) -> Result<GraphClause> {
        if !matches!(self.next(), Some(Token::LParen)) {
            return Err(CoreError::InvalidSql("expected '(' after WITH GRAPH".into()));
        }
        let mut hops = 1usize;
        let mut label = None;
        let mut direction = Direction::Both;

        loop {
            if matches!(self.peek(), Some(Token::RParen)) {
                self.pos += 1;
                break;
            }
            let key = self.expect_ident("GRAPH parameter")?;
            if !matches!(self.next(), Some(Token::Eq)) {
                return Err(CoreError::InvalidSql(format!(
                    "expected '=' after GRAPH parameter '{key}'"
                )));
            }
            match key.to_ascii_lowercase().as_str() {
                "hops" => match self.next() {
                    Some(Token::IntLit(n)) if n >= 0 => hops = n as usize,
                    other => {
                        return Err(CoreError::InvalidSql(format!(
                            "expected integer for hops, found {other:?}"
                        )));
                    }
                },
                "label" => match self.next() {
                    Some(Token::StringLit(s)) => label = Some(s),
                    other => {
                        return Err(CoreError::InvalidSql(format!(
                            "expected string for label, found {other:?}"
                        )));
                    }
                },
                "dir" | "direction" => match self.next() {
                    Some(Token::StringLit(s)) => {
                        direction = match s.to_ascii_lowercase().as_str() {
                            "out" => Direction::Out,
                            "in" => Direction::In,
                            "both" => Direction::Both,
                            _ => {
                                return Err(CoreError::InvalidSql(format!(
                                    "invalid graph dir '{s}'"
                                )));
                            }
                        };
                    }
                    other => {
                        return Err(CoreError::InvalidSql(format!(
                            "expected string for dir, found {other:?}"
                        )));
                    }
                },
                other => {
                    return Err(CoreError::InvalidSql(format!(
                        "unknown WITH GRAPH option '{other}'"
                    )));
                }
            }
            if matches!(self.peek(), Some(Token::Comma)) {
                self.pos += 1;
            } else if matches!(self.peek(), Some(Token::RParen)) {
                self.pos += 1;
                break;
            } else {
                return Err(CoreError::InvalidSql(
                    "expected ',' or ')' in WITH GRAPH(...)".into(),
                ));
            }
        }

        Ok(GraphClause {
            hops,
            label,
            direction,
        })
    }

    fn parse_or(&mut self) -> Result<WhereNode> {
        let mut items = vec![self.parse_and()?];
        while self.eat_keyword("OR") {
            items.push(self.parse_and()?);
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            Ok(WhereNode::Or(items))
        }
    }

    fn parse_and(&mut self) -> Result<WhereNode> {
        let mut items = vec![self.parse_not()?];
        while self.eat_keyword("AND") {
            items.push(self.parse_not()?);
        }
        if items.len() == 1 {
            Ok(items.remove(0))
        } else {
            Ok(WhereNode::And(items))
        }
    }

    fn parse_not(&mut self) -> Result<WhereNode> {
        if self.eat_keyword("NOT") {
            Ok(WhereNode::Not(Box::new(self.parse_primary()?)))
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> Result<WhereNode> {
        if matches!(self.peek(), Some(Token::LParen)) {
            self.pos += 1;
            let inner = self.parse_or()?;
            if !matches!(self.next(), Some(Token::RParen)) {
                return Err(CoreError::InvalidSql("missing closing ')'".into()));
            }
            return Ok(inner);
        }

        let field = self.expect_ident("field name")?;
        if self.eat_keyword("MATCH") {
            match self.next() {
                Some(Token::StringLit(q)) => Ok(WhereNode::Match { field, query: q }),
                other => Err(CoreError::InvalidSql(format!(
                    "expected string after MATCH, found {other:?}"
                ))),
            }
        } else if self.eat_keyword("NEAR") {
            let vector = self.parse_float_array()?;
            Ok(WhereNode::Near { field, vector })
        } else if self.eat_keyword("CONTAINS") {
            let val = self.parse_literal()?;
            Ok(WhereNode::Filter(Filter::Contains(field, val)))
        } else {
            let op = self
                .next()
                .ok_or_else(|| CoreError::InvalidSql("expected comparison operator".into()))?;
            let val = self.parse_literal()?;
            let filter = match op {
                Token::Eq => Filter::Eq(field, val),
                Token::Ne => Filter::Ne(field, val),
                Token::Gt => Filter::Gt(field, val),
                Token::Gte => Filter::Gte(field, val),
                Token::Lt => Filter::Lt(field, val),
                Token::Lte => Filter::Lte(field, val),
                other => {
                    return Err(CoreError::InvalidSql(format!(
                        "unexpected operator {other:?}"
                    )));
                }
            };
            Ok(WhereNode::Filter(filter))
        }
    }

    fn parse_literal(&mut self) -> Result<Value> {
        match self.next() {
            Some(Token::StringLit(s)) => Ok(Value::String(s)),
            Some(Token::IntLit(i)) => Ok(Value::Int(i)),
            Some(Token::FloatLit(f)) => Ok(Value::Float(f)),
            Some(Token::Ident(id)) if id.eq_ignore_ascii_case("true") => Ok(Value::Bool(true)),
            Some(Token::Ident(id)) if id.eq_ignore_ascii_case("false") => Ok(Value::Bool(false)),
            Some(Token::Ident(id)) if id.eq_ignore_ascii_case("null") => Ok(Value::Null),
            other => Err(CoreError::InvalidSql(format!(
                "expected literal value, found {other:?}"
            ))),
        }
    }

    fn parse_float_array(&mut self) -> Result<Vec<f32>> {
        if !matches!(self.next(), Some(Token::LBracket)) {
            return Err(CoreError::InvalidSql(
                "expected '[' for vector literal after NEAR".into(),
            ));
        }
        let mut out = Vec::new();
        if matches!(self.peek(), Some(Token::RBracket)) {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            match self.next() {
                Some(Token::FloatLit(f)) => out.push(f as f32),
                Some(Token::IntLit(i)) => out.push(i as f32),
                other => {
                    return Err(CoreError::InvalidSql(format!(
                        "expected number in vector literal, found {other:?}"
                    )));
                }
            }
            match self.next() {
                Some(Token::Comma) => continue,
                Some(Token::RBracket) => break,
                other => {
                    return Err(CoreError::InvalidSql(format!(
                        "expected ',' or ']' in vector literal, found {other:?}"
                    )));
                }
            }
        }
        Ok(out)
    }
}
