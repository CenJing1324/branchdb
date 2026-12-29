//! Native Model Context Protocol (MCP) JSON-RPC 2.0 server for BranchDB.
//!
//! Exposes BranchDB's single-file multi-model database (Documents, Secondary Indexes,
//! Property Graph, BM25 FTS, Persistent HNSW Vectors, GraphRAG Hybrid Search, and
//! Git-like Zero-Copy Branching / Diff / Merge / Rollback) directly to AI Agents
//! such as Claude Code, Gemini CLI, Cursor, and custom agent frameworks.

use std::collections::BTreeMap;
use std::path::Path;

use branchdb_core::{
    BranchDb, CollectionSchema, DEFAULT_BRANCH, DiffEntry, Direction, DistanceMetric, Document,
    Edge, Filter, FusionStrategy, MergeResult, MergeStrategy, Result as CoreResult, Value,
    VectorIndexConfig, VectorQuantization,
};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_NAME: &str = "branchdb-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Stateful MCP Server wrapping a single `BranchDb` file.
pub struct McpServer {
    db: BranchDb,
}

impl McpServer {
    pub fn open<P: AsRef<Path>>(path: P) -> CoreResult<Self> {
        let db = BranchDb::open(path)?;
        db.set_wal_mode(true)?;
        Ok(Self { db })
    }

    pub fn db(&self) -> &BranchDb {
        &self.db
    }

    /// Handle one JSON-RPC 2.0 request line.
    /// Returns `None` for notifications (no response required per JSON-RPC 2.0 / MCP spec).
    pub fn handle_line(&self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req = match Value::from_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                return Some(jsonrpc_error(Value::Null, -32700, &format!("Parse error: {e}")).to_json());
            }
        };
        self.handle_value(&req).map(|v| v.to_json())
    }

    /// Handle a parsed JSON-RPC 2.0 `Value`.
    pub fn handle_value(&self, req: &Value) -> Option<Value> {
        let obj = req.as_object()?;
        let id = obj.get("id").cloned();
        let method = match obj.get("method").and_then(Value::as_str) {
            Some(m) => m,
            None => {
                return id.map(|req_id| jsonrpc_error(req_id, -32600, "Invalid Request: missing method"));
            }
        };
        let params = obj.get("params");

        // Notifications have no `id` and expect no reply.
        let req_id = id?;

        let response = match method {
            "initialize" => jsonrpc_ok(req_id, build_initialize_result()),
            "ping" => jsonrpc_ok(req_id, Value::Object(BTreeMap::new())),
            "tools/list" => jsonrpc_ok(req_id, build_tools_list()),
            "tools/call" => match self.dispatch_tool_call(params) {
                Ok(text) => jsonrpc_ok(req_id, tool_result_ok(text)),
                Err(err_msg) => jsonrpc_ok(req_id, tool_result_err(err_msg)),
            },
            other => jsonrpc_error(req_id, -32601, &format!("Method not found: {other}")),
        };
        Some(response)
    }

    fn dispatch_tool_call(&self, params: Option<&Value>) -> Result<String, String> {
        let p = params
            .and_then(Value::as_object)
            .ok_or_else(|| "missing params object".to_string())?;
        let name = p
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing tool name".to_string())?;
        let empty = BTreeMap::new();
        let args = p
            .get("arguments")
            .and_then(Value::as_object)
            .unwrap_or(&empty);

        match name {
            "memory_put" => self.tool_memory_put(args),
            "memory_get" => self.tool_memory_get(args),
            "memory_delete" => self.tool_memory_delete(args),
            "memory_hybrid_search" => self.tool_memory_hybrid_search(args),
            "memory_sql" => self.tool_memory_sql(args),
            "graph_link" => self.tool_graph_link(args),
            "graph_unlink" => self.tool_graph_unlink(args),
            "graph_traverse" => self.tool_graph_traverse(args),
            "branch_create" => self.tool_branch_create(args),
            "branch_list" => self.tool_branch_list(),
            "branch_log" => self.tool_branch_log(args),
            "branch_diff" => self.tool_branch_diff(args),
            "branch_merge" => self.tool_branch_merge(args),
            "branch_rollback" => self.tool_branch_rollback(args),
            other => Err(format!("unknown tool '{other}'")),
        }
    }

    fn tool_memory_put(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let collection = req_str(args, "collection")?;
        let doc_id = req_str(args, "doc_id")?;
        let doc_val = args
            .get("document")
            .ok_or_else(|| "missing 'document' object".to_string())?;
        let fields = doc_val
            .as_object()
            .ok_or_else(|| "'document' must be a JSON object".to_string())?
            .clone();
        let doc = Document {
            id: doc_id.to_string(),
            fields,
        };

        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let msg = opt_str(args, "message")
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("mcp put {collection}/{doc_id}"));

        let mut schema = CollectionSchema::new();
        let mut configure = false;

        if let Some(Value::Array(fts)) = args.get("fts_fields") {
            configure = true;
            for item in fts {
                if let Some(f) = item.as_str() {
                    schema = schema.with_fts(f);
                }
            }
        }
        if let Some(Value::Array(idxs)) = args.get("indexed_fields") {
            configure = true;
            for item in idxs {
                if let Some(f) = item.as_str() {
                    schema = schema.with_index(f);
                }
            }
        }
        if let Some(vfield) = opt_str(args, "vector_field") {
            configure = true;
            let dim = opt_usize(args, "vector_dim")
                .or_else(|| {
                    doc.get(vfield).and_then(|v| match v {
                        Value::Array(a) => Some(a.len()),
                        _ => None,
                    })
                })
                .ok_or_else(|| "cannot infer vector_dim; provide vector_dim or embedding array".to_string())?;
            let metric = match opt_str(args, "vector_metric") {
                Some(m) => DistanceMetric::from_str_name(m).map_err(|e| e.to_string())?,
                None => DistanceMetric::Cosine,
            };
            let quant = match opt_str(args, "vector_quantization") {
                Some(q) => VectorQuantization::from_str_name(q).map_err(|e| e.to_string())?,
                None => VectorQuantization::Sq8,
            };
            schema = schema.with_vector(
                vfield,
                VectorIndexConfig::new(dim as u32, metric).with_quantization(quant),
            );
        }

        let mut tx = self.db.begin_write(branch).map_err(|e| e.to_string())?;
        if configure {
            tx.configure_collection(collection, schema)
                .map_err(|e| e.to_string())?;
        }
        tx.put_doc(collection, &doc).map_err(|e| e.to_string())?;
        let cid = tx.commit(&msg).map_err(|e| e.to_string())?;

        Ok(obj_value(&[
            ("status", Value::from("ok")),
            ("branch", Value::from(branch)),
            ("commit_id", Value::Int(cid as i64)),
            ("collection", Value::from(collection)),
            ("doc_id", Value::from(doc_id)),
        ])
        .to_json())
    }

    fn tool_memory_get(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let collection = req_str(args, "collection")?;
        let doc_id = req_str(args, "doc_id")?;
        let view = self.open_view(args)?;
        let doc = view.get_doc(collection, doc_id).map_err(|e| e.to_string())?;
        let out = match doc {
            Some(d) => obj_value(&[
                ("found", Value::Bool(true)),
                ("commit_id", Value::Int(view.commit().id as i64)),
                ("doc_id", Value::from(d.id)),
                ("document", Value::Object(d.fields)),
            ]),
            None => obj_value(&[
                ("found", Value::Bool(false)),
                ("commit_id", Value::Int(view.commit().id as i64)),
            ]),
        };
        Ok(out.to_json())
    }

    fn tool_memory_delete(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let collection = req_str(args, "collection")?;
        let doc_id = req_str(args, "doc_id")?;
        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let msg = opt_str(args, "message")
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("mcp delete {collection}/{doc_id}"));
        let mut tx = self.db.begin_write(branch).map_err(|e| e.to_string())?;
        let existed = tx
            .delete_doc(collection, doc_id)
            .map_err(|e| e.to_string())?;
        let cid = tx.commit(&msg).map_err(|e| e.to_string())?;
        Ok(obj_value(&[
            ("deleted", Value::Bool(existed)),
            ("branch", Value::from(branch)),
            ("commit_id", Value::Int(cid as i64)),
        ])
        .to_json())
    }

    fn tool_memory_hybrid_search(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let collection = req_str(args, "collection")?;
        let limit = opt_usize(args, "limit").unwrap_or(10);
        let view = self.open_view(args)?;

        let mut q = view
            .hybrid_query(collection)
            .fusion(FusionStrategy::Rrf { k: 60.0 })
            .limit(limit);

        if let (Some(ff), Some(text)) = (opt_str(args, "fts_field"), opt_str(args, "query")) {
            q = q.full_text(ff, text);
        }
        if let (Some(vf), Some(vec_val)) = (opt_str(args, "vector_field"), args.get("query_vector"))
        {
            let vec = branchdb_core::vector::extract_vector_from_value(vec_val)
                .ok_or_else(|| "'query_vector' must be an array of numbers".to_string())?;
            q = q.vector(vf, vec);
        }
        if let Some(hops) = opt_usize(args, "graph_hops") {
            let label = opt_str(args, "graph_label").map(str::to_string);
            let dir = parse_direction(opt_str(args, "graph_direction"))?;
            q = q.graph_expand(hops, label, dir);
        }
        if let (Some(ff), Some(fv)) = (opt_str(args, "filter_field"), args.get("filter_eq")) {
            q = q.filter(Filter::Eq(ff.to_string(), fv.clone()));
        }

        let hits = q.execute().map_err(|e| e.to_string())?;
        let items: Vec<Value> = hits
            .into_iter()
            .map(|h| {
                obj_value(&[
                    ("doc_id", Value::from(h.doc.id)),
                    ("score", Value::Float(h.score)),
                    (
                        "fts_score",
                        h.fts_score.map_or(Value::Null, Value::Float),
                    ),
                    (
                        "vector_score",
                        h.vector_score.map_or(Value::Null, Value::Float),
                    ),
                    (
                        "graph_score",
                        h.graph_score.map_or(Value::Null, Value::Float),
                    ),
                    ("document", Value::Object(h.doc.fields)),
                ])
            })
            .collect();

        Ok(obj_value(&[
            ("commit_id", Value::Int(view.commit().id as i64)),
            ("count", Value::Int(items.len() as i64)),
            ("hits", Value::Array(items)),
        ])
        .to_json())
    }

    fn tool_memory_sql(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let sql = req_str(args, "sql")?;
        let res = self.db.query_sql(sql).map_err(|e| e.to_string())?;
        let rows: Vec<Value> = res
            .rows
            .into_iter()
            .map(|r| {
                let mut m = BTreeMap::new();
                m.insert("id".to_string(), Value::from(r.doc_id));
                if let Some(s) = r.score {
                    m.insert("_score".to_string(), Value::Float(s));
                }
                for (k, v) in r.fields {
                    m.insert(k, v);
                }
                Value::Object(m)
            })
            .collect();
        Ok(obj_value(&[
            ("commit_id", Value::Int(res.commit_id as i64)),
            ("count", Value::Int(rows.len() as i64)),
            ("rows", Value::Array(rows)),
        ])
        .to_json())
    }

    fn tool_graph_link(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let src = req_str(args, "src")?;
        let label = req_str(args, "label")?;
        let dst = req_str(args, "dst")?;
        let weight = args
            .get("weight")
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        let props = args.get("properties").cloned().unwrap_or(Value::Null);
        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let msg = opt_str(args, "message")
            .map(str::to_string)
            .unwrap_or_else(|| format!("mcp link {src} -[{label}]-> {dst}"));

        let mut tx = self.db.begin_write(branch).map_err(|e| e.to_string())?;
        tx.put_edge(
            &Edge::new(src, label, dst)
                .with_weight(weight)
                .with_properties(props),
        )
        .map_err(|e| e.to_string())?;
        let cid = tx.commit(&msg).map_err(|e| e.to_string())?;

        Ok(obj_value(&[
            ("status", Value::from("ok")),
            ("branch", Value::from(branch)),
            ("commit_id", Value::Int(cid as i64)),
        ])
        .to_json())
    }

    fn tool_graph_unlink(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let src = req_str(args, "src")?;
        let label = req_str(args, "label")?;
        let dst = req_str(args, "dst")?;
        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let mut tx = self.db.begin_write(branch).map_err(|e| e.to_string())?;
        let existed = tx
            .delete_edge(src, label, dst)
            .map_err(|e| e.to_string())?;
        let cid = tx
            .commit(&format!("mcp unlink {src} -[{label}]-> {dst}"))
            .map_err(|e| e.to_string())?;
        Ok(obj_value(&[
            ("deleted", Value::Bool(existed)),
            ("branch", Value::from(branch)),
            ("commit_id", Value::Int(cid as i64)),
        ])
        .to_json())
    }

    fn tool_graph_traverse(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let start_id = req_str(args, "start_id")?;
        let max_hops = opt_usize(args, "max_hops").unwrap_or(2);
        let label = opt_str(args, "label");
        let dir = parse_direction(opt_str(args, "direction"))?;
        let view = self.open_view(args)?;
        let nodes = view
            .traverse_bfs(start_id, max_hops, label, dir)
            .map_err(|e| e.to_string())?;

        let items: Vec<Value> = nodes
            .into_iter()
            .map(|n| {
                obj_value(&[
                    ("node_id", Value::from(n.node_id)),
                    ("depth", Value::Int(n.depth as i64)),
                    ("via_src", Value::from(n.via_edge.src)),
                    ("via_label", Value::from(n.via_edge.label)),
                    ("via_dst", Value::from(n.via_edge.dst)),
                    ("weight", Value::Float(n.via_edge.weight)),
                ])
            })
            .collect();

        Ok(obj_value(&[
            ("commit_id", Value::Int(view.commit().id as i64)),
            ("count", Value::Int(items.len() as i64)),
            ("nodes", Value::Array(items)),
        ])
        .to_json())
    }

    fn tool_branch_create(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let name = req_str(args, "name")?;
        let from = opt_str(args, "from").unwrap_or(DEFAULT_BRANCH);
        let cid = self
            .db
            .create_branch(name, from)
            .map_err(|e| e.to_string())?;
        Ok(obj_value(&[
            ("branch", Value::from(name)),
            ("from", Value::from(from)),
            ("commit_id", Value::Int(cid as i64)),
            ("bytes_copied", Value::Int(0)),
        ])
        .to_json())
    }

    fn tool_branch_list(&self) -> Result<String, String> {
        let branches = self.db.list_branches().map_err(|e| e.to_string())?;
        let items: Vec<Value> = branches
            .into_iter()
            .map(|(name, cid)| {
                obj_value(&[
                    ("name", Value::from(name)),
                    ("commit_id", Value::Int(cid as i64)),
                ])
            })
            .collect();
        Ok(obj_value(&[("branches", Value::Array(items))]).to_json())
    }

    fn tool_branch_log(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let limit = opt_usize(args, "limit").unwrap_or(20);
        let commits = self.db.log(branch, limit).map_err(|e| e.to_string())?;
        let items: Vec<Value> = commits
            .into_iter()
            .map(|c| {
                obj_value(&[
                    ("id", Value::Int(c.id as i64)),
                    (
                        "parents",
                        Value::Array(c.parents.into_iter().map(|p| Value::Int(p as i64)).collect()),
                    ),
                    ("timestamp_ms", Value::Int(c.timestamp_ms as i64)),
                    ("message", Value::from(c.message)),
                ])
            })
            .collect();
        Ok(obj_value(&[
            ("branch", Value::from(branch)),
            ("commits", Value::Array(items)),
        ])
        .to_json())
    }

    fn tool_branch_diff(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let from = req_str(args, "from_branch")?;
        let to = req_str(args, "to_branch")?;
        let (entries, stats) = self
            .db
            .diff_branches(from, to)
            .map_err(|e| e.to_string())?;

        let mut added = 0i64;
        let mut removed = 0i64;
        let mut modified = 0i64;
        let mut sample_changes = Vec::new();
        for e in &entries {
            match e {
                DiffEntry::Added { key, .. } => {
                    added += 1;
                    if sample_changes.len() < 30 {
                        sample_changes.push(format!("+ {}", describe_key(key)));
                    }
                }
                DiffEntry::Removed { key, .. } => {
                    removed += 1;
                    if sample_changes.len() < 30 {
                        sample_changes.push(format!("- {}", describe_key(key)));
                    }
                }
                DiffEntry::Modified { key, .. } => {
                    modified += 1;
                    if sample_changes.len() < 30 {
                        sample_changes.push(format!("~ {}", describe_key(key)));
                    }
                }
            }
        }

        Ok(obj_value(&[
            ("from_branch", Value::from(from)),
            ("to_branch", Value::from(to)),
            ("total_changes", Value::Int(entries.len() as i64)),
            ("added", Value::Int(added)),
            ("removed", Value::Int(removed)),
            ("modified", Value::Int(modified)),
            ("pages_visited", Value::Int(stats.pages_visited as i64)),
            ("skipped_subtrees", Value::Int(stats.skipped_subtrees as i64)),
            (
                "changes",
                Value::Array(sample_changes.into_iter().map(Value::from).collect()),
            ),
        ])
        .to_json())
    }

    fn tool_branch_merge(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let source = req_str(args, "source_branch")?;
        let target = opt_str(args, "target_branch").unwrap_or(DEFAULT_BRANCH);
        let strategy = match opt_str(args, "strategy") {
            None | Some("fail") => MergeStrategy::FailOnConflict,
            Some("source") => MergeStrategy::PreferSource,
            Some("target") => MergeStrategy::PreferTarget,
            Some(other) => return Err(format!("unknown merge strategy '{other}'")),
        };
        let message = opt_str(args, "message");
        let res = self
            .db
            .merge(source, target, strategy, message)
            .map_err(|e| e.to_string())?;

        let out = match res {
            MergeResult::AlreadyUpToDate { commit_id } => obj_value(&[
                ("status", Value::from("already_up_to_date")),
                ("commit_id", Value::Int(commit_id as i64)),
            ]),
            MergeResult::FastForward { commit_id } => obj_value(&[
                ("status", Value::from("fast_forward")),
                ("commit_id", Value::Int(commit_id as i64)),
            ]),
            MergeResult::Merged {
                commit_id,
                lca_commit,
                applied_changes,
                resolved_conflicts,
            } => obj_value(&[
                ("status", Value::from("merged")),
                ("commit_id", Value::Int(commit_id as i64)),
                ("lca_commit", Value::Int(lca_commit as i64)),
                ("applied_changes", Value::Int(applied_changes as i64)),
                ("resolved_conflicts", Value::Int(resolved_conflicts as i64)),
            ]),
        };
        Ok(out.to_json())
    }

    fn tool_branch_rollback(&self, args: &BTreeMap<String, Value>) -> Result<String, String> {
        let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
        let commit_id = opt_usize(args, "commit_id")
            .ok_or_else(|| "missing integer 'commit_id'".to_string())? as u64;
        self.db
            .reset_branch(branch, commit_id)
            .map_err(|e| e.to_string())?;
        Ok(obj_value(&[
            ("status", Value::from("rolled_back")),
            ("branch", Value::from(branch)),
            ("commit_id", Value::Int(commit_id as i64)),
        ])
        .to_json())
    }

    fn open_view(&self, args: &BTreeMap<String, Value>) -> Result<branchdb_core::BranchView, String> {
        if let Some(cid) = opt_usize(args, "commit_id") {
            self.db
                .view_at_commit(cid as u64)
                .map_err(|e| e.to_string())
        } else {
            let branch = opt_str(args, "branch").unwrap_or(DEFAULT_BRANCH);
            self.db.view(branch).map_err(|e| e.to_string())
        }
    }
}

fn describe_key(key: &[u8]) -> String {
    match key.first().copied() {
        Some(0x01) => format!("doc:{}", String::from_utf8_lossy(&key[1..]).replace('\0', "/")),
        Some(0x02) => "idx:<entry>".to_string(),
        Some(0x03) => format!("edge_out:{}", String::from_utf8_lossy(&key[1..]).replace('\0', "->")),
        Some(0x04) => format!("edge_in:{}", String::from_utf8_lossy(&key[1..]).replace('\0', "<-")),
        Some(0x05) => "fts_posting:<entry>".to_string(),
        Some(0x06) => "fts_stats:<entry>".to_string(),
        Some(0x07) => "fts_df:<entry>".to_string(),
        Some(0x08) => format!("schema:{}", String::from_utf8_lossy(&key[1..]).replace('\0', "")),
        Some(0x09) => "hnsw_vector:<entry>".to_string(),
        _ => String::from_utf8_lossy(key).to_string(),
    }
}

fn parse_direction(s: Option<&str>) -> Result<Direction, String> {
    match s {
        None | Some("both") => Ok(Direction::Both),
        Some("out") => Ok(Direction::Out),
        Some("in") => Ok(Direction::In),
        Some(other) => Err(format!("invalid direction '{other}' (expected out|in|both)")),
    }
}

fn req_str<'a>(args: &'a BTreeMap<String, Value>, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string argument '{key}'"))
}

fn opt_str<'a>(args: &'a BTreeMap<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn opt_usize(args: &BTreeMap<String, Value>, key: &str) -> Option<usize> {
    args.get(key)
        .and_then(Value::as_i64)
        .and_then(|v| usize::try_from(v).ok())
}

fn obj_value(pairs: &[(&str, Value)]) -> Value {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert((*k).to_string(), v.clone());
    }
    Value::Object(map)
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    obj_value(&[
        ("jsonrpc", Value::from("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    obj_value(&[
        ("jsonrpc", Value::from("2.0")),
        ("id", id),
        (
            "error",
            obj_value(&[
                ("code", Value::Int(code)),
                ("message", Value::from(message)),
            ]),
        ),
    ])
}

fn tool_result_ok(text: String) -> Value {
    obj_value(&[
        (
            "content",
            Value::Array(vec![obj_value(&[
                ("type", Value::from("text")),
                ("text", Value::from(text)),
            ])]),
        ),
        ("isError", Value::Bool(false)),
    ])
}

fn tool_result_err(message: String) -> Value {
    obj_value(&[
        (
            "content",
            Value::Array(vec![obj_value(&[
                ("type", Value::from("text")),
                ("text", Value::from(message)),
            ])]),
        ),
        ("isError", Value::Bool(true)),
    ])
}

fn build_initialize_result() -> Value {
    obj_value(&[
        ("protocolVersion", Value::from(MCP_PROTOCOL_VERSION)),
        (
            "capabilities",
            obj_value(&[("tools", Value::Object(BTreeMap::new()))]),
        ),
        (
            "serverInfo",
            obj_value(&[
                ("name", Value::from(SERVER_NAME)),
                ("version", Value::from(SERVER_VERSION)),
            ]),
        ),
    ])
}

fn tool_def(name: &str, desc: &str, props: &[(&str, &str, &str)], required: &[&str]) -> Value {
    let mut prop_map = BTreeMap::new();
    for (pname, ptype, pdesc) in props {
        prop_map.insert(
            (*pname).to_string(),
            obj_value(&[
                ("type", Value::from(*ptype)),
                ("description", Value::from(*pdesc)),
            ]),
        );
    }
    obj_value(&[
        ("name", Value::from(name)),
        ("description", Value::from(desc)),
        (
            "inputSchema",
            obj_value(&[
                ("type", Value::from("object")),
                ("properties", Value::Object(prop_map)),
                (
                    "required",
                    Value::Array(required.iter().map(|r| Value::from(*r)).collect()),
                ),
            ]),
        ),
    ])
}

fn build_tools_list() -> Value {
    let tools = vec![
        tool_def(
            "memory_put",
            "Store or update a document atomically (with optional BM25 full-text, secondary, and HNSW vector indexes) on a branch.",
            &[
                ("collection", "string", "Collection name"),
                ("doc_id", "string", "Unique document ID"),
                ("document", "object", "JSON document payload"),
                ("branch", "string", "Target branch (defaults to 'main')"),
                ("fts_fields", "array", "Optional field names for BM25 full-text indexing"),
                ("indexed_fields", "array", "Optional field names for scalar secondary indexing"),
                ("vector_field", "string", "Optional embedding field name for CoW HNSW indexing"),
                ("vector_dim", "integer", "Optional vector dimensionality (auto-inferred if omitted)"),
                ("vector_metric", "string", "cosine | dot | l2 (default cosine)"),
                ("vector_quantization", "string", "sq8 | f32 (default sq8)"),
                ("message", "string", "Commit message"),
            ],
            &["collection", "doc_id", "document"],
        ),
        tool_def(
            "memory_get",
            "Retrieve a document by ID from a branch or historical commit_id.",
            &[
                ("collection", "string", "Collection name"),
                ("doc_id", "string", "Document ID"),
                ("branch", "string", "Branch name (default 'main')"),
                ("commit_id", "integer", "Optional historical commit ID for time travel"),
            ],
            &["collection", "doc_id"],
        ),
        tool_def(
            "memory_delete",
            "Delete a document and atomically clean up its secondary, BM25, and HNSW indexes.",
            &[
                ("collection", "string", "Collection name"),
                ("doc_id", "string", "Document ID"),
                ("branch", "string", "Branch name (default 'main')"),
            ],
            &["collection", "doc_id"],
        ),
        tool_def(
            "memory_hybrid_search",
            "Run 4-model Hybrid / GraphRAG search combining Metadata Filter, BM25 Full-Text, CoW HNSW Vector Search, and Property Graph expansion via RRF.",
            &[
                ("collection", "string", "Collection name"),
                ("fts_field", "string", "Full-text indexed field name"),
                ("query", "string", "Full-text search query (supports English & CJK)"),
                ("vector_field", "string", "HNSW vector field name"),
                ("query_vector", "array", "Query embedding array of floats"),
                ("graph_hops", "integer", "Optional k-hop GraphRAG expansion depth"),
                ("graph_label", "string", "Optional edge label filter for GraphRAG"),
                ("graph_direction", "string", "out | in | both (default both)"),
                ("filter_field", "string", "Optional metadata equality filter field"),
                ("filter_eq", "string", "Optional metadata equality filter value"),
                ("branch", "string", "Branch name (default 'main')"),
                ("limit", "integer", "Max results (default 10)"),
            ],
            &["collection"],
        ),
        tool_def(
            "memory_sql",
            "Execute a Branch-Aware Hybrid SQL SELECT query (supports FROM coll@branch, @#commit, WHERE ... MATCH '...' AND ... NEAR [...], WITH GRAPH(...), ORDER BY, LIMIT).",
            &[("sql", "string", "Branch-Aware SQL SELECT query")],
            &["sql"],
        ),
        tool_def(
            "graph_link",
            "Create a directed, labeled, weighted edge between two nodes in the Property Graph.",
            &[
                ("src", "string", "Source node ID"),
                ("label", "string", "Edge label"),
                ("dst", "string", "Destination node ID"),
                ("weight", "number", "Edge weight (default 1.0)"),
                ("branch", "string", "Target branch (default 'main')"),
            ],
            &["src", "label", "dst"],
        ),
        tool_def(
            "graph_unlink",
            "Delete a directed edge from the Property Graph.",
            &[
                ("src", "string", "Source node ID"),
                ("label", "string", "Edge label"),
                ("dst", "string", "Destination node ID"),
                ("branch", "string", "Target branch (default 'main')"),
            ],
            &["src", "label", "dst"],
        ),
        tool_def(
            "graph_traverse",
            "Run cycle-safe k-hop BFS neighborhood traversal from a node.",
            &[
                ("start_id", "string", "Starting node ID"),
                ("max_hops", "integer", "Maximum traversal depth (default 2)"),
                ("label", "string", "Optional edge label filter"),
                ("direction", "string", "out | in | both (default both)"),
                ("branch", "string", "Branch name (default 'main')"),
            ],
            &["start_id"],
        ),
        tool_def(
            "branch_create",
            "Create an isolated zero-copy branch in O(1) time (0 bytes copied) for safe agent experimentation.",
            &[
                ("name", "string", "New branch name"),
                ("from", "string", "Source branch (default 'main')"),
            ],
            &["name"],
        ),
        tool_def(
            "branch_list",
            "List all branches and their head commit IDs.",
            &[],
            &[],
        ),
        tool_def(
            "branch_log",
            "Show commit history of a branch.",
            &[
                ("branch", "string", "Branch name (default 'main')"),
                ("limit", "integer", "Max commits to return (default 20)"),
            ],
            &[],
        ),
        tool_def(
            "branch_diff",
            "Compute O(delta) structural-sharing diff between two branches.",
            &[
                ("from_branch", "string", "Base branch name"),
                ("to_branch", "string", "Target branch name"),
            ],
            &["from_branch", "to_branch"],
        ),
        tool_def(
            "branch_merge",
            "3-way merge source_branch into target_branch (with fast-forward & conflict strategies).",
            &[
                ("source_branch", "string", "Source branch to merge from"),
                ("target_branch", "string", "Target branch (default 'main')"),
                ("strategy", "string", "fail | source | target (default 'fail')"),
                ("message", "string", "Optional merge commit message"),
            ],
            &["source_branch"],
        ),
        tool_def(
            "branch_rollback",
            "Instantly reset a branch pointer back to an earlier commit_id in O(1) time.",
            &[
                ("branch", "string", "Branch name (default 'main')"),
                ("commit_id", "integer", "Target historical commit ID"),
            ],
            &["commit_id"],
        ),
    ];

    obj_value(&[("tools", Value::Array(tools))])
}
