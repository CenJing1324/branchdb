//! Semantic Multi-Model Diff & Conflict-Free 3-Way Merge.
//!
//! Because BranchDB stores all models and their derived indexes inside a single CoW B+Tree:
//! - **Semantic Diff** projects raw O(Δ) B+Tree `DiffEntry` records onto human- and LLM-readable
//!   Document changes (including per-field diffs), Property Graph edge changes, and Schema changes,
//!   while filtering out noisy derived index entries (secondary indexes, BM25 postings/stats,
//!   reverse graph edges, and HNSW internal nodes).
//! - **Semantic 3-Way Merge** detects conflicts strictly on canonical entities (Documents, Edges,
//!   Schemas, and raw KV keys) and replays non-conflicting changes through `MultiModelTxn` on top
//!   of the target branch so BM25 statistics, secondary indexes, reverse adjacency lists, and
//!   CoW HNSW graphs stay 100% consistent—even when parallel AI agents concurrently index new
//!   documents into the same collection.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use branchdb_storage::{DiffEntry, DiffStats, MergeResult, MergeStrategy, StorageError};

use crate::engine::BranchDb;
use crate::error::{CoreError, Result};
use crate::graph::Edge;
use crate::keyspace::{
    NS_DOC, NS_EDGE_OUT, NS_SCHEMA, is_derived_index_key, parse_doc_key_full,
    parse_edge_out_key_full, parse_schema_key_full,
};
use crate::schema::CollectionSchema;
use crate::value::{Document, Value};

/// Per-field difference inside a modified document.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDiff {
    pub field: String,
    pub old: Option<Value>,
    pub new: Option<Value>,
}

/// Semantic document-level change.
#[derive(Debug, Clone, PartialEq)]
pub enum DocChange {
    Added {
        collection: String,
        doc_id: String,
        doc: Document,
    },
    Removed {
        collection: String,
        doc_id: String,
        old_doc: Document,
    },
    Modified {
        collection: String,
        doc_id: String,
        old_doc: Document,
        new_doc: Document,
        field_diffs: Vec<FieldDiff>,
    },
}

/// Semantic property-graph edge change (canonicalized on Out-Edges).
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeChange {
    Added(Edge),
    Removed(Edge),
    Modified { old: Edge, new: Edge },
}

/// Semantic collection schema change.
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaChange {
    Added {
        collection: String,
        schema: CollectionSchema,
    },
    Removed {
        collection: String,
        old_schema: CollectionSchema,
    },
    Modified {
        collection: String,
        old_schema: CollectionSchema,
        new_schema: CollectionSchema,
    },
}

/// Raw KV change for keys outside multi-model namespaces (`0x01..=0x09`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawKvChange {
    Added {
        key: Vec<u8>,
        value: Vec<u8>,
    },
    Removed {
        key: Vec<u8>,
        old_value: Vec<u8>,
    },
    Modified {
        key: Vec<u8>,
        old_value: Vec<u8>,
        new_value: Vec<u8>,
    },
}

/// Structured, human- and AI-readable semantic diff produced from an O(Δ) CoW B+Tree diff.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticDiff {
    pub docs: Vec<DocChange>,
    pub edges: Vec<EdgeChange>,
    pub schemas: Vec<SchemaChange>,
    pub raw_kv: Vec<RawKvChange>,
    /// Total underlying B+Tree key changes (including derived indexes).
    pub raw_key_changes: usize,
    /// Number of derived index key changes omitted from the semantic view.
    pub index_key_changes: usize,
    pub stats: DiffStats,
}

impl SemanticDiff {
    /// Total number of semantic entity changes (docs + edges + schemas + raw KV).
    pub fn total_changes(&self) -> usize {
        self.docs.len() + self.edges.len() + self.schemas.len() + self.raw_kv.len()
    }

    pub fn is_empty(&self) -> bool {
        self.total_changes() == 0
    }

    /// Count `(added, removed, modified)` across all semantic changes.
    pub fn counts(&self) -> (usize, usize, usize) {
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut modified = 0usize;

        for d in &self.docs {
            match d {
                DocChange::Added { .. } => added += 1,
                DocChange::Removed { .. } => removed += 1,
                DocChange::Modified { .. } => modified += 1,
            }
        }
        for e in &self.edges {
            match e {
                EdgeChange::Added(_) => added += 1,
                EdgeChange::Removed(_) => removed += 1,
                EdgeChange::Modified { .. } => modified += 1,
            }
        }
        for s in &self.schemas {
            match s {
                SchemaChange::Added { .. } => added += 1,
                SchemaChange::Removed { .. } => removed += 1,
                SchemaChange::Modified { .. } => modified += 1,
            }
        }
        for r in &self.raw_kv {
            match r {
                RawKvChange::Added { .. } => added += 1,
                RawKvChange::Removed { .. } => removed += 1,
                RawKvChange::Modified { .. } => modified += 1,
            }
        }
        (added, removed, modified)
    }

    /// Render concise, human- and LLM-readable diff summary lines.
    pub fn summary_lines(&self, limit: usize) -> Vec<String> {
        let mut lines = Vec::new();

        for s in &self.schemas {
            if limit > 0 && lines.len() >= limit {
                return lines;
            }
            match s {
                SchemaChange::Added { collection, schema } => {
                    lines.push(format!("+ schema {collection} {}", format_schema(schema)));
                }
                SchemaChange::Removed { collection, .. } => {
                    lines.push(format!("- schema {collection}"));
                }
                SchemaChange::Modified {
                    collection,
                    new_schema,
                    ..
                } => {
                    lines.push(format!("~ schema {collection} -> {}", format_schema(new_schema)));
                }
            }
        }

        for d in &self.docs {
            if limit > 0 && lines.len() >= limit {
                return lines;
            }
            match d {
                DocChange::Added {
                    collection,
                    doc_id,
                    doc,
                } => {
                    lines.push(format!("+ doc {collection}/{doc_id} {}", doc.to_json()));
                }
                DocChange::Removed {
                    collection,
                    doc_id,
                    old_doc,
                } => {
                    lines.push(format!("- doc {collection}/{doc_id} {}", old_doc.to_json()));
                }
                DocChange::Modified {
                    collection,
                    doc_id,
                    field_diffs,
                    ..
                } => {
                    let parts: Vec<String> = field_diffs
                        .iter()
                        .map(|fd| match (&fd.old, &fd.new) {
                            (None, Some(n)) => format!("+{}={}", fd.field, n.to_json()),
                            (Some(o), None) => format!("-{}={}", fd.field, o.to_json()),
                            (Some(o), Some(n)) => {
                                format!("{}: {} -> {}", fd.field, o.to_json(), n.to_json())
                            }
                            (None, None) => fd.field.clone(),
                        })
                        .collect();
                    lines.push(format!(
                        "~ doc {collection}/{doc_id} ({})",
                        parts.join(", ")
                    ));
                }
            }
        }

        for e in &self.edges {
            if limit > 0 && lines.len() >= limit {
                return lines;
            }
            match e {
                EdgeChange::Added(edge) => {
                    lines.push(format!(
                        "+ edge {} -[{} w={}]-> {}",
                        edge.src, edge.label, edge.weight, edge.dst
                    ));
                }
                EdgeChange::Removed(edge) => {
                    lines.push(format!(
                        "- edge {} -[{} w={}]-> {}",
                        edge.src, edge.label, edge.weight, edge.dst
                    ));
                }
                EdgeChange::Modified { old, new } => {
                    lines.push(format!(
                        "~ edge {} -[{}]-> {} (w: {} -> {})",
                        new.src, new.label, new.dst, old.weight, new.weight
                    ));
                }
            }
        }

        for r in &self.raw_kv {
            if limit > 0 && lines.len() >= limit {
                return lines;
            }
            match r {
                RawKvChange::Added { key, value } => {
                    lines.push(format!("+ kv {} = {}", fmt_bytes(key), fmt_bytes(value)));
                }
                RawKvChange::Removed { key, old_value } => {
                    lines.push(format!("- kv {} = {}", fmt_bytes(key), fmt_bytes(old_value)));
                }
                RawKvChange::Modified {
                    key,
                    old_value,
                    new_value,
                } => {
                    lines.push(format!(
                        "~ kv {} : {} -> {}",
                        fmt_bytes(key),
                        fmt_bytes(old_value),
                        fmt_bytes(new_value)
                    ));
                }
            }
        }

        lines
    }

    /// Convert to a structured `Value` (for JSON serialization, MCP responses, and Python bindings).
    pub fn to_value(&self) -> Value {
        let (added, removed, modified) = self.counts();

        let doc_vals: Vec<Value> = self
            .docs
            .iter()
            .map(|d| match d {
                DocChange::Added {
                    collection,
                    doc_id,
                    doc,
                } => obj(&[
                    ("kind", Value::from("added")),
                    ("collection", Value::from(collection.as_str())),
                    ("doc_id", Value::from(doc_id.as_str())),
                    ("new", Value::Object(doc.fields.clone())),
                ]),
                DocChange::Removed {
                    collection,
                    doc_id,
                    old_doc,
                } => obj(&[
                    ("kind", Value::from("removed")),
                    ("collection", Value::from(collection.as_str())),
                    ("doc_id", Value::from(doc_id.as_str())),
                    ("old", Value::Object(old_doc.fields.clone())),
                ]),
                DocChange::Modified {
                    collection,
                    doc_id,
                    old_doc,
                    new_doc,
                    field_diffs,
                } => {
                    let fdiffs: Vec<Value> = field_diffs
                        .iter()
                        .map(|fd| {
                            obj(&[
                                ("field", Value::from(fd.field.as_str())),
                                ("old", fd.old.clone().unwrap_or(Value::Null)),
                                ("new", fd.new.clone().unwrap_or(Value::Null)),
                            ])
                        })
                        .collect();
                    obj(&[
                        ("kind", Value::from("modified")),
                        ("collection", Value::from(collection.as_str())),
                        ("doc_id", Value::from(doc_id.as_str())),
                        ("old", Value::Object(old_doc.fields.clone())),
                        ("new", Value::Object(new_doc.fields.clone())),
                        ("field_diffs", Value::Array(fdiffs)),
                    ])
                }
            })
            .collect();

        let edge_vals: Vec<Value> = self
            .edges
            .iter()
            .map(|e| match e {
                EdgeChange::Added(edge) => obj(&[
                    ("kind", Value::from("added")),
                    ("src", Value::from(edge.src.as_str())),
                    ("label", Value::from(edge.label.as_str())),
                    ("dst", Value::from(edge.dst.as_str())),
                    ("weight", Value::Float(edge.weight)),
                    ("properties", edge.properties.clone()),
                ]),
                EdgeChange::Removed(edge) => obj(&[
                    ("kind", Value::from("removed")),
                    ("src", Value::from(edge.src.as_str())),
                    ("label", Value::from(edge.label.as_str())),
                    ("dst", Value::from(edge.dst.as_str())),
                    ("weight", Value::Float(edge.weight)),
                    ("properties", edge.properties.clone()),
                ]),
                EdgeChange::Modified { old, new } => obj(&[
                    ("kind", Value::from("modified")),
                    ("src", Value::from(new.src.as_str())),
                    ("label", Value::from(new.label.as_str())),
                    ("dst", Value::from(new.dst.as_str())),
                    ("old_weight", Value::Float(old.weight)),
                    ("new_weight", Value::Float(new.weight)),
                    ("old_properties", old.properties.clone()),
                    ("new_properties", new.properties.clone()),
                ]),
            })
            .collect();

        let schema_vals: Vec<Value> = self
            .schemas
            .iter()
            .map(|s| match s {
                SchemaChange::Added { collection, schema } => obj(&[
                    ("kind", Value::from("added")),
                    ("collection", Value::from(collection.as_str())),
                    ("schema", schema_to_value(schema)),
                ]),
                SchemaChange::Removed {
                    collection,
                    old_schema,
                } => obj(&[
                    ("kind", Value::from("removed")),
                    ("collection", Value::from(collection.as_str())),
                    ("old_schema", schema_to_value(old_schema)),
                ]),
                SchemaChange::Modified {
                    collection,
                    old_schema,
                    new_schema,
                } => obj(&[
                    ("kind", Value::from("modified")),
                    ("collection", Value::from(collection.as_str())),
                    ("old_schema", schema_to_value(old_schema)),
                    ("new_schema", schema_to_value(new_schema)),
                ]),
            })
            .collect();

        let summary: Vec<Value> = self
            .summary_lines(50)
            .into_iter()
            .map(Value::from)
            .collect();

        obj(&[
            ("total_changes", Value::Int(self.total_changes() as i64)),
            ("added", Value::Int(added as i64)),
            ("removed", Value::Int(removed as i64)),
            ("modified", Value::Int(modified as i64)),
            ("raw_key_changes", Value::Int(self.raw_key_changes as i64)),
            (
                "index_key_changes",
                Value::Int(self.index_key_changes as i64),
            ),
            ("pages_visited", Value::Int(self.stats.pages_visited as i64)),
            (
                "skipped_subtrees",
                Value::Int(self.stats.skipped_subtrees as i64),
            ),
            ("docs", Value::Array(doc_vals)),
            ("edges", Value::Array(edge_vals)),
            ("schemas", Value::Array(schema_vals)),
            ("changes", Value::Array(summary)),
        ])
    }

    pub fn to_json(&self) -> String {
        self.to_value().to_json()
    }
}

/// Convert raw O(Δ) B+Tree `DiffEntry` records into a structured `SemanticDiff`.
pub fn build_semantic_diff(entries: Vec<DiffEntry>, stats: DiffStats) -> Result<SemanticDiff> {
    let raw_key_changes = entries.len();
    let mut index_key_changes = 0usize;
    let mut docs = Vec::new();
    let mut edges = Vec::new();
    let mut schemas = Vec::new();
    let mut raw_kv = Vec::new();

    for entry in entries {
        let key = match &entry {
            DiffEntry::Added { key, .. }
            | DiffEntry::Removed { key, .. }
            | DiffEntry::Modified { key, .. } => key.as_slice(),
        };

        if is_derived_index_key(key) {
            index_key_changes += 1;
            continue;
        }

        match key.first().copied() {
            Some(NS_DOC) => {
                if let Some((collection, doc_id)) = parse_doc_key_full(key) {
                    match entry {
                        DiffEntry::Added { value, .. } => {
                            let doc = Document::decode(doc_id.clone(), &value)?;
                            docs.push(DocChange::Added {
                                collection,
                                doc_id,
                                doc,
                            });
                        }
                        DiffEntry::Removed { old_value, .. } => {
                            let old_doc = Document::decode(doc_id.clone(), &old_value)?;
                            docs.push(DocChange::Removed {
                                collection,
                                doc_id,
                                old_doc,
                            });
                        }
                        DiffEntry::Modified {
                            old_value,
                            new_value,
                            ..
                        } => {
                            let old_doc = Document::decode(doc_id.clone(), &old_value)?;
                            let new_doc = Document::decode(doc_id.clone(), &new_value)?;
                            let field_diffs = compute_field_diffs(&old_doc, &new_doc);
                            docs.push(DocChange::Modified {
                                collection,
                                doc_id,
                                old_doc,
                                new_doc,
                                field_diffs,
                            });
                        }
                    }
                    continue;
                }
            }
            Some(NS_EDGE_OUT) => {
                if let Some((src, label, dst)) = parse_edge_out_key_full(key) {
                    match entry {
                        DiffEntry::Added { value, .. } => {
                            let (weight, properties) = Edge::decode_payload(&value)?;
                            edges.push(EdgeChange::Added(
                                Edge::new(src, label, dst)
                                    .with_weight(weight)
                                    .with_properties(properties),
                            ));
                        }
                        DiffEntry::Removed { old_value, .. } => {
                            let (weight, properties) = Edge::decode_payload(&old_value)?;
                            edges.push(EdgeChange::Removed(
                                Edge::new(src, label, dst)
                                    .with_weight(weight)
                                    .with_properties(properties),
                            ));
                        }
                        DiffEntry::Modified {
                            old_value,
                            new_value,
                            ..
                        } => {
                            let (ow, op) = Edge::decode_payload(&old_value)?;
                            let (nw, np) = Edge::decode_payload(&new_value)?;
                            edges.push(EdgeChange::Modified {
                                old: Edge::new(src.clone(), label.clone(), dst.clone())
                                    .with_weight(ow)
                                    .with_properties(op),
                                new: Edge::new(src, label, dst)
                                    .with_weight(nw)
                                    .with_properties(np),
                            });
                        }
                    }
                    continue;
                }
            }
            Some(NS_SCHEMA) => {
                if let Some(collection) = parse_schema_key_full(key) {
                    match entry {
                        DiffEntry::Added { value, .. } => {
                            let schema = CollectionSchema::decode(&value)?;
                            schemas.push(SchemaChange::Added { collection, schema });
                        }
                        DiffEntry::Removed { old_value, .. } => {
                            let old_schema = CollectionSchema::decode(&old_value)?;
                            schemas.push(SchemaChange::Removed {
                                collection,
                                old_schema,
                            });
                        }
                        DiffEntry::Modified {
                            old_value,
                            new_value,
                            ..
                        } => {
                            let old_schema = CollectionSchema::decode(&old_value)?;
                            let new_schema = CollectionSchema::decode(&new_value)?;
                            schemas.push(SchemaChange::Modified {
                                collection,
                                old_schema,
                                new_schema,
                            });
                        }
                    }
                    continue;
                }
            }
            _ => {}
        }

        match entry {
            DiffEntry::Added { key, value } => raw_kv.push(RawKvChange::Added { key, value }),
            DiffEntry::Removed { key, old_value } => {
                raw_kv.push(RawKvChange::Removed { key, old_value });
            }
            DiffEntry::Modified {
                key,
                old_value,
                new_value,
            } => raw_kv.push(RawKvChange::Modified {
                key,
                old_value,
                new_value,
            }),
        }
    }

    Ok(SemanticDiff {
        docs,
        edges,
        schemas,
        raw_kv,
        raw_key_changes,
        index_key_changes,
        stats,
    })
}

fn compute_field_diffs(old_doc: &Document, new_doc: &Document) -> Vec<FieldDiff> {
    let mut all_fields: BTreeSet<&str> = BTreeSet::new();
    for k in old_doc.fields.keys() {
        all_fields.insert(k.as_str());
    }
    for k in new_doc.fields.keys() {
        all_fields.insert(k.as_str());
    }

    let mut diffs = Vec::new();
    for field in all_fields {
        let old_v = old_doc.fields.get(field);
        let new_v = new_doc.fields.get(field);
        if old_v != new_v {
            diffs.push(FieldDiff {
                field: field.to_string(),
                old: old_v.cloned(),
                new: new_v.cloned(),
            });
        }
    }
    diffs
}

/// Format a conflicting key into a readable description for error reporting.
pub fn format_conflict_key(key: &[u8]) -> String {
    if let Some((coll, doc_id)) = parse_doc_key_full(key) {
        return format!("doc:{coll}/{doc_id}");
    }
    if let Some((src, label, dst)) = parse_edge_out_key_full(key) {
        return format!("edge:{src}-[{label}]->{dst}");
    }
    if let Some(coll) = parse_schema_key_full(key) {
        return format!("schema:{coll}");
    }
    fmt_bytes(key)
}

/// Semantic multi-model 3-way merge of `source_branch` into `target_branch`.
///
/// - O(1) fast-forward when `target` is an ancestor of `source`.
/// - True 3-way merge detects conflicts ONLY on canonical records (Documents, Edges, Schemas,
///   and raw KV keys). Derived indexes (secondary indexes, BM25 postings/df/stats, reverse graph
///   edges, and CoW HNSW graphs) are atomically maintained by replaying merged operations through
///   `MultiModelTxn` on top of `target_branch`.
pub fn semantic_merge(
    db: &BranchDb,
    source_branch: &str,
    target_branch: &str,
    strategy: MergeStrategy,
    message: Option<&str>,
) -> Result<MergeResult> {
    let storage = db.storage();
    let src_cid = storage.branch_head(source_branch)?;
    let dst_cid = storage.branch_head(target_branch)?;

    if src_cid == dst_cid {
        return Ok(MergeResult::AlreadyUpToDate { commit_id: dst_cid });
    }

    let lca_cid = storage
        .find_lca(src_cid, dst_cid)?
        .ok_or_else(|| StorageError::InvalidData("branches share no common ancestor".into()))?;

    if lca_cid == src_cid {
        return Ok(MergeResult::AlreadyUpToDate { commit_id: dst_cid });
    }

    // Fast-forward in O(1) with 0 bytes copied!
    if lca_cid == dst_cid {
        return Ok(storage.merge(source_branch, target_branch, strategy, message)?);
    }

    // True 3-way semantic merge from LCA.
    let (src_diffs, _) = storage.diff_commits(lca_cid, src_cid)?;
    let (dst_diffs, _) = storage.diff_commits(lca_cid, dst_cid)?;

    let dst_changes: HashMap<Vec<u8>, Option<Vec<u8>>> = dst_diffs
        .into_iter()
        .filter_map(|d| {
            let (k, v) = diff_to_kv(d);
            if is_derived_index_key(&k) {
                None
            } else {
                Some((k, v))
            }
        })
        .collect();

    let mut conflicts: Vec<Vec<u8>> = Vec::new();
    let mut resolved_conflicts = 0usize;
    let mut applied_changes = 0usize;

    let mut schema_ops: Vec<(String, CollectionSchema)> = Vec::new();
    let mut schema_deletes: Vec<Vec<u8>> = Vec::new();
    let mut doc_ops: Vec<(String, String, Option<Document>)> = Vec::new();
    let mut edge_ops: Vec<(String, String, String, Option<Edge>)> = Vec::new();
    let mut raw_ops: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();

    for entry in src_diffs {
        let (key, src_val) = diff_to_kv(entry);
        if is_derived_index_key(&key) {
            continue;
        }

        match key.first().copied() {
            Some(NS_SCHEMA) => {
                if let Some(collection) = parse_schema_key_full(&key) {
                    match dst_changes.get(&key) {
                        None => match src_val {
                            Some(bytes) => {
                                schema_ops.push((collection, CollectionSchema::decode(&bytes)?));
                                applied_changes += 1;
                            }
                            None => {
                                schema_deletes.push(key);
                                applied_changes += 1;
                            }
                        },
                        Some(dst_val) if *dst_val == src_val => {
                            // Convergent schema definition on both branches.
                        }
                        Some(Some(dst_bytes)) => {
                            if let Some(src_bytes) = src_val {
                                let src_schema = CollectionSchema::decode(&src_bytes)?;
                                let dst_schema = CollectionSchema::decode(dst_bytes)?;
                                let has_vec_conflict = src_schema.vector_fields.iter().any(|(f, sc)| {
                                    dst_schema
                                        .vector_fields
                                        .get(f)
                                        .is_some_and(|dc| dc != sc)
                                });
                                if has_vec_conflict {
                                    match strategy {
                                        MergeStrategy::FailOnConflict => conflicts.push(key),
                                        MergeStrategy::PreferSource => {
                                            resolved_conflicts += 1;
                                            let mut merged = dst_schema.clone();
                                            merged.merge_from(&src_schema);
                                            for (f, &sc) in &src_schema.vector_fields {
                                                merged.vector_fields.insert(f.clone(), sc);
                                            }
                                            if merged != dst_schema {
                                                schema_ops.push((collection, merged));
                                                applied_changes += 1;
                                            }
                                        }
                                        MergeStrategy::PreferTarget => {
                                            resolved_conflicts += 1;
                                            let mut merged = dst_schema.clone();
                                            merged.merge_from(&src_schema);
                                            if merged != dst_schema {
                                                schema_ops.push((collection, merged));
                                                applied_changes += 1;
                                            }
                                        }
                                    }
                                } else {
                                    // Compatible schema extensions (e.g. one branch added FTS, the other added scalar index): union cleanly!
                                    let mut merged = dst_schema.clone();
                                    merged.merge_from(&src_schema);
                                    if merged != dst_schema {
                                        schema_ops.push((collection, merged));
                                        applied_changes += 1;
                                    }
                                }
                            } else {
                                // Source deleted schema while target modified it.
                                match strategy {
                                    MergeStrategy::FailOnConflict => conflicts.push(key),
                                    MergeStrategy::PreferSource => {
                                        resolved_conflicts += 1;
                                        schema_deletes.push(key);
                                        applied_changes += 1;
                                    }
                                    MergeStrategy::PreferTarget => {
                                        resolved_conflicts += 1;
                                    }
                                }
                            }
                        }
                        Some(None) => {
                            // Target deleted schema while source modified/added it.
                            match strategy {
                                MergeStrategy::FailOnConflict => conflicts.push(key),
                                MergeStrategy::PreferSource => {
                                    resolved_conflicts += 1;
                                    if let Some(bytes) = src_val {
                                        schema_ops.push((collection, CollectionSchema::decode(&bytes)?));
                                        applied_changes += 1;
                                    }
                                }
                                MergeStrategy::PreferTarget => {
                                    resolved_conflicts += 1;
                                }
                            }
                        }
                    }
                    continue;
                }
            }
            Some(NS_DOC) => {
                if let Some((collection, doc_id)) = parse_doc_key_full(&key) {
                    let apply_src = match dst_changes.get(&key) {
                        None => true,
                        Some(dst_val) if *dst_val == src_val => false,
                        Some(_) => match strategy {
                            MergeStrategy::FailOnConflict => {
                                conflicts.push(key);
                                false
                            }
                            MergeStrategy::PreferSource => {
                                resolved_conflicts += 1;
                                true
                            }
                            MergeStrategy::PreferTarget => {
                                resolved_conflicts += 1;
                                false
                            }
                        },
                    };
                    if apply_src {
                        let maybe_doc = match src_val {
                            Some(bytes) => Some(Document::decode(doc_id.clone(), &bytes)?),
                            None => None,
                        };
                        doc_ops.push((collection, doc_id, maybe_doc));
                        applied_changes += 1;
                    }
                    continue;
                }
            }
            Some(NS_EDGE_OUT) => {
                if let Some((src, label, dst)) = parse_edge_out_key_full(&key) {
                    let apply_src = match dst_changes.get(&key) {
                        None => true,
                        Some(dst_val) if *dst_val == src_val => false,
                        Some(_) => match strategy {
                            MergeStrategy::FailOnConflict => {
                                conflicts.push(key);
                                false
                            }
                            MergeStrategy::PreferSource => {
                                resolved_conflicts += 1;
                                true
                            }
                            MergeStrategy::PreferTarget => {
                                resolved_conflicts += 1;
                                false
                            }
                        },
                    };
                    if apply_src {
                        let maybe_edge = match src_val {
                            Some(bytes) => {
                                let (weight, properties) = Edge::decode_payload(&bytes)?;
                                Some(
                                    Edge::new(src.clone(), label.clone(), dst.clone())
                                        .with_weight(weight)
                                        .with_properties(properties),
                                )
                            }
                            None => None,
                        };
                        edge_ops.push((src, label, dst, maybe_edge));
                        applied_changes += 1;
                    }
                    continue;
                }
            }
            _ => {}
        }

        // Raw KV key outside multi-model namespaces.
        let apply_src = match dst_changes.get(&key) {
            None => true,
            Some(dst_val) if *dst_val == src_val => false,
            Some(_) => match strategy {
                MergeStrategy::FailOnConflict => {
                    conflicts.push(key.clone());
                    false
                }
                MergeStrategy::PreferSource => {
                    resolved_conflicts += 1;
                    true
                }
                MergeStrategy::PreferTarget => {
                    resolved_conflicts += 1;
                    false
                }
            },
        };
        if apply_src {
            raw_ops.push((key, src_val));
            applied_changes += 1;
        }
    }

    if !conflicts.is_empty() {
        return Err(CoreError::Storage(StorageError::MergeConflict {
            keys: conflicts,
        }));
    }

    let mut tx = db.begin_write(target_branch)?;

    // 1. Apply schema updates first so backfills run over target's existing documents
    //    and newly merged documents are indexed under the unified schema.
    for (collection, schema) in schema_ops {
        tx.configure_collection(&collection, schema)?;
    }
    for key in schema_deletes {
        tx.delete_raw(key);
    }

    // 2. Apply document mutations atomically (updates secondary, BM25, and CoW HNSW indexes).
    for (collection, doc_id, maybe_doc) in doc_ops {
        match maybe_doc {
            Some(doc) => tx.put_doc(&collection, &doc)?,
            None => {
                tx.delete_doc(&collection, &doc_id)?;
            }
        }
    }

    // 3. Apply property graph edge mutations (maintains both Out & In adjacency lists).
    for (src, label, dst, maybe_edge) in edge_ops {
        match maybe_edge {
            Some(edge) => tx.put_edge(&edge)?,
            None => {
                tx.delete_edge(&src, &label, &dst)?;
            }
        }
    }

    // 4. Apply any raw KV mutations.
    for (key, maybe_val) in raw_ops {
        match maybe_val {
            Some(val) => tx.put_raw(key, val),
            None => tx.delete_raw(key),
        }
    }

    let merge_msg = message
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("Merge branch '{source_branch}' into '{target_branch}'"));
    let commit_id = tx.commit_merge(src_cid, &merge_msg)?;

    Ok(MergeResult::Merged {
        commit_id,
        lca_commit: lca_cid,
        applied_changes,
        resolved_conflicts,
    })
}

fn diff_to_kv(entry: DiffEntry) -> (Vec<u8>, Option<Vec<u8>>) {
    match entry {
        DiffEntry::Added { key, value }
        | DiffEntry::Modified {
            key,
            new_value: value,
            ..
        } => (key, Some(value)),
        DiffEntry::Removed { key, .. } => (key, None),
    }
}

fn format_schema(schema: &CollectionSchema) -> String {
    let mut parts = Vec::new();
    if !schema.indexed_fields.is_empty() {
        let fields: Vec<&str> = schema.indexed_fields.iter().map(String::as_str).collect();
        parts.push(format!("index=[{}]", fields.join(",")));
    }
    if !schema.fts_fields.is_empty() {
        let fields: Vec<&str> = schema.fts_fields.iter().map(String::as_str).collect();
        parts.push(format!("fts=[{}]", fields.join(",")));
    }
    if !schema.vector_fields.is_empty() {
        let fields: Vec<String> = schema
            .vector_fields
            .iter()
            .map(|(f, cfg)| format!("{f}:{}d", cfg.dim))
            .collect();
        parts.push(format!("vec=[{}]", fields.join(",")));
    }
    format!("{{{}}}", parts.join(" "))
}

fn schema_to_value(schema: &CollectionSchema) -> Value {
    let idx: Vec<Value> = schema
        .indexed_fields
        .iter()
        .map(|s| Value::from(s.as_str()))
        .collect();
    let fts: Vec<Value> = schema
        .fts_fields
        .iter()
        .map(|s| Value::from(s.as_str()))
        .collect();
    let mut vec_map = BTreeMap::new();
    for (f, cfg) in &schema.vector_fields {
        vec_map.insert(
            f.clone(),
            obj(&[
                ("dim", Value::Int(cfg.dim as i64)),
                ("metric", Value::from(format!("{:?}", cfg.metric))),
                (
                    "quantization",
                    Value::from(format!("{:?}", cfg.quantization)),
                ),
            ]),
        );
    }
    obj(&[
        ("indexed_fields", Value::Array(idx)),
        ("fts_fields", Value::Array(fts)),
        ("vector_fields", Value::Object(vec_map)),
    ])
}

fn obj(pairs: &[(&str, Value)]) -> Value {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert((*k).to_string(), v.clone());
    }
    Value::Object(map)
}

fn fmt_bytes(b: &[u8]) -> String {
    match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => format!("{b:?}"),
    }
}
