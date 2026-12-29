use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_core::{
    BranchDb, CollectionSchema, DEFAULT_BRANCH, DistanceMetric, Document, Edge, Value,
    VectorIndexConfig,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(name: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_sql_{pid}_{id}_{name}.bdb"));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn vec_val(v: &[f32]) -> Value {
    Value::Array(v.iter().map(|&x| Value::Float(x as f64)).collect())
}

#[test]
fn branch_aware_hybrid_sql_time_travel_and_graphrag() {
    let tmp = TempDb::new("hybrid_sql");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "notes",
        CollectionSchema::new()
            .with_index("score")
            .with_index("status")
            .with_fts("body")
            .with_vector("emb", VectorIndexConfig::new(4, DistanceMetric::Cosine)),
        "schema",
    )
    .unwrap();

    let c_v1;
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n1")
                .with_field("title", "CoW Kernel")
                .with_field("status", "active")
                .with_field("score", 95i64)
                .with_field("body", "BranchDB 零拷贝分支与写时复制 B+Tree")
                .with_field("emb", vec_val(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n2")
                .with_field("title", "Graph Appendix")
                .with_field("status", "active")
                .with_field("score", 70i64)
                .with_field("body", "diagram reference")
                .with_field("emb", vec_val(&[0.0, 0.0, 0.0, 1.0])),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n3")
                .with_field("title", "Archived Draft")
                .with_field("status", "archived")
                .with_field("score", 99i64)
                .with_field("body", "BranchDB 零拷贝分支")
                .with_field("emb", vec_val(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();
        tx.put_edge(&Edge::new("n1", "cites", "n2").with_weight(1.0))
            .unwrap();
        c_v1 = tx.commit("seed v1").unwrap();
    }

    // Create a branch and add n4 on `agent-exp`
    db.create_branch("agent-exp", DEFAULT_BRANCH).unwrap();
    {
        let mut tx = db.begin_write("agent-exp").unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n4")
                .with_field("title", "Agent Experiment")
                .with_field("status", "active")
                .with_field("score", 98i64)
                .with_field("body", "experimental agent memory")
                .with_field("emb", vec_val(&[0.95, 0.2, 0.0, 0.0])),
        )
        .unwrap();
        tx.commit("agent adds n4").unwrap();
    }

    // 1. Standard SQL filter + ORDER BY DESC + projection on `agent-exp`
    let r1 = db
        .query_sql(
            "SELECT id, title, score FROM notes@agent-exp WHERE status = 'active' AND score >= 80 ORDER BY score DESC LIMIT 2",
        )
        .unwrap();
    assert_eq!(r1.rows.len(), 2);
    assert_eq!(r1.rows[0].doc_id, "n4");
    assert_eq!(r1.rows[1].doc_id, "n1");
    assert!(r1.rows[0].fields.contains_key("title"));
    assert!(!r1.rows[0].fields.contains_key("body"));

    // 2. Historical time-travel SQL (`@#<commit_id>`): commit `c_v1` does not have n4!
    let r_tt = db
        .query_sql(&format!(
            "SELECT id FROM notes@#{c_v1} WHERE status = 'active' ORDER BY score DESC"
        ))
        .unwrap();
    let tt_ids: Vec<&str> = r_tt.rows.iter().map(|r| r.doc_id.as_str()).collect();
    assert_eq!(tt_ids, vec!["n1", "n2"]);

    // 3. 4-Model GraphRAG Hybrid SQL in ONE query!
    let r_hyb = db
        .query_sql(
            "SELECT id, title FROM notes@main \
             WHERE status = 'active' \
               AND body MATCH '零拷贝分支' \
               AND emb NEAR [1.0, 0.0, 0.0, 0.0] \
             WITH GRAPH(hops=1, label='cites', dir='out') \
             LIMIT 5",
        )
        .unwrap();
    // Archived n3 must be excluded; n1 ranks #1 (BM25 + Vector), n2 included via GraphRAG!
    assert!(!r_hyb.rows.iter().any(|r| r.doc_id == "n3"));
    assert_eq!(r_hyb.rows[0].doc_id, "n1");
    assert!(r_hyb.rows[0].fts_score.is_some());
    assert!(r_hyb.rows[0].vector_score.is_some());
    let n2_row = r_hyb.rows.iter().find(|r| r.doc_id == "n2").unwrap();
    assert!(n2_row.graph_score.is_some());
}
