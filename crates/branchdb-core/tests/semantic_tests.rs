use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_core::{
    BranchDb, CollectionSchema, CoreError, DEFAULT_BRANCH, Direction, DistanceMetric, DocChange,
    Document, Edge, EdgeChange, Filter, MergeResult, MergeStrategy, Value, VectorIndexConfig,
    VectorQuantization, format_conflict_key,
};
use branchdb_storage::StorageError;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(name: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_semantic_{pid}_{id}_{name}.bdb"));
        let _ = fs::remove_file(&path);
        let mut wal = path.as_os_str().to_os_string();
        wal.push("-wal");
        let _ = fs::remove_file(PathBuf::from(wal));
        Self { path }
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let mut wal = self.path.as_os_str().to_os_string();
        wal.push("-wal");
        let _ = fs::remove_file(PathBuf::from(wal));
    }
}

#[test]
fn parallel_agents_multimodel_three_way_merge_without_index_conflicts() {
    let tmp = TempDb::new("parallel_merge");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    // Seed shared base state on `main` with ALL 4 models enabled.
    let schema = CollectionSchema::new()
        .with_index("team")
        .with_index("score")
        .with_fts("body")
        .with_vector(
            "emb",
            VectorIndexConfig::new(4, DistanceMetric::Cosine)
                .with_quantization(VectorQuantization::Sq8),
        );
    db.configure_collection(DEFAULT_BRANCH, "memories", schema, "init schema")
        .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m0",
                r#"{"team":"core","score":90,"body":"BranchDB 共享底座核心知识","emb":[1.0,0.0,0.0,0.0]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit("seed base memory").unwrap();
    }

    // Fork TWO parallel AI agent branches from `main` in O(1).
    db.create_branch("agent-a", DEFAULT_BRANCH).unwrap();
    db.create_branch("agent-b", DEFAULT_BRANCH).unwrap();

    // Agent A writes doc `m_a` + edge (touching shared BM25 stats, df, scalar index, and HNSW graph).
    {
        let mut tx = db.begin_write("agent-a").unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m_a",
                r#"{"team":"alpha","score":95,"body":"Agent Alpha 发现分布式锁优化方案","emb":[0.0,1.0,0.0,0.0]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.put_edge(&Edge::new("m_a", "builds_on", "m0").with_weight(0.95))
            .unwrap();
        tx.commit("agent-a discovery").unwrap();
    }

    // Agent B concurrently writes doc `m_b` + edge into the SAME collection & indexes!
    {
        let mut tx = db.begin_write("agent-b").unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m_b",
                r#"{"team":"beta","score":88,"body":"Agent Beta 发现零拷贝分支回滚策略","emb":[0.0,0.0,1.0,0.0]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.put_edge(&Edge::new("m_b", "builds_on", "m0").with_weight(0.9))
            .unwrap();
        tx.commit("agent-b discovery").unwrap();
    }

    // 1. Merge Agent A into `main` (Fast-Forward).
    let res_a = db
        .merge("agent-a", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap();
    assert!(matches!(res_a, MergeResult::FastForward { .. }));

    // 2. Merge Agent B into `main` (TRUE 3-Way Semantic Merge — previously failed on derived index keys!).
    let res_b = db
        .merge("agent-b", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap();
    match res_b {
        MergeResult::Merged {
            applied_changes,
            resolved_conflicts,
            ..
        } => {
            assert_eq!(resolved_conflicts, 0);
            assert_eq!(applied_changes, 2); // m_b + edge
        }
        other => panic!("expected Merged, got {other:?}"),
    }

    // Verify 2-parent merge commit in DAG.
    let history = db.log(DEFAULT_BRANCH, 5).unwrap();
    assert_eq!(history[0].parents.len(), 2);

    // Verify ALL 4 models on merged `main`!
    let view = db.view(DEFAULT_BRANCH).unwrap();
    assert_eq!(view.list_docs("memories", None).unwrap().len(), 3);

    // Scalar index pushdown finds both Agent A and Agent B docs.
    let high_score = view
        .find_docs("memories", &Filter::gte("score", 85), None)
        .unwrap();
    assert_eq!(high_score.len(), 3);

    // BM25 finds both Agent A's and Agent B's Chinese terms accurately.
    let hits_a = view
        .search_text("memories", "body", "分布式锁", None, 5)
        .unwrap();
    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].doc.id, "m_a");

    let hits_b = view
        .search_text("memories", "body", "零拷贝分支", None, 5)
        .unwrap();
    assert_eq!(hits_b.len(), 1);
    assert_eq!(hits_b[0].doc.id, "m_b");

    // CoW HNSW vector search finds BOTH Agent A's vector AND Agent B's vector!
    let vec_a = view
        .search_vector("memories", "emb", &[0.0, 1.0, 0.0, 0.0], None, 1, 32)
        .unwrap();
    assert_eq!(vec_a[0].doc.id, "m_a");

    let vec_b = view
        .search_vector("memories", "emb", &[0.0, 0.0, 1.0, 0.0], None, 1, 32)
        .unwrap();
    assert_eq!(vec_b[0].doc.id, "m_b");

    // Property graph In-Edges on m0 include BOTH m_a and m_b!
    let in_edges = view
        .neighbors("m0", Some("builds_on"), Direction::In)
        .unwrap();
    assert_eq!(in_edges.len(), 2);
}

#[test]
fn semantic_merge_detects_real_doc_conflict_and_maintains_indexes_on_resolution() {
    let tmp = TempDb::new("conflict_resolution");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "notes",
        CollectionSchema::new().with_fts("body").with_index("status"),
        "schema",
    )
    .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "notes",
            &Document::new("shared")
                .with_field("status", "draft")
                .with_field("body", "initial baseline text"),
        )
        .unwrap();
        tx.commit("base").unwrap();
    }

    db.create_branch("agent-src", DEFAULT_BRANCH).unwrap();

    // `main` updates `shared` to "targetonly".
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "notes",
            &Document::new("shared")
                .with_field("status", "target")
                .with_field("body", "targetonly conclusion"),
        )
        .unwrap();
        tx.commit("main edit").unwrap();
    }

    // `agent-src` updates `shared` to "sourceonly" AND adds non-conflicting `extra`.
    {
        let mut tx = db.begin_write("agent-src").unwrap();
        tx.put_doc(
            "notes",
            &Document::new("shared")
                .with_field("status", "source")
                .with_field("body", "sourceonly conclusion"),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("extra")
                .with_field("status", "new")
                .with_field("body", "extraunique keyword"),
        )
        .unwrap();
        tx.commit("src edit").unwrap();
    }

    // 1. FailOnConflict reports ONLY `doc:notes/shared` (no noisy index keys!).
    let err = db
        .merge("agent-src", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap_err();
    match err {
        CoreError::Storage(StorageError::MergeConflict { keys }) => {
            assert_eq!(keys.len(), 1);
            assert_eq!(format_conflict_key(&keys[0]), "doc:notes/shared");
        }
        other => panic!("expected MergeConflict, got {other:?}"),
    }

    // 2. PreferSource resolves cleanly AND keeps BM25 & secondary indexes accurate!
    let res = db
        .merge("agent-src", DEFAULT_BRANCH, MergeStrategy::PreferSource, None)
        .unwrap();
    match res {
        MergeResult::Merged {
            resolved_conflicts, ..
        } => assert_eq!(resolved_conflicts, 1),
        other => panic!("expected Merged, got {other:?}"),
    }

    let view = db.view(DEFAULT_BRANCH).unwrap();
    // Old target term must be de-indexed; source term and extra doc must be searchable!
    assert!(
        view.search_text("notes", "body", "targetonly", None, 5)
            .unwrap()
            .is_empty()
    );
    let src_hits = view
        .search_text("notes", "body", "sourceonly", None, 5)
        .unwrap();
    assert_eq!(src_hits.len(), 1);
    assert_eq!(src_hits[0].doc.id, "shared");

    let extra_hits = view
        .search_text("notes", "body", "extraunique", None, 5)
        .unwrap();
    assert_eq!(extra_hits.len(), 1);
    assert_eq!(extra_hits[0].doc.id, "extra");

    // Secondary index must no longer match `status = 'target'`, and must match `status = 'source'`.
    assert!(
        view.find_docs("notes", &Filter::eq("status", "target"), None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        view.find_docs("notes", &Filter::eq("status", "source"), None)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn semantic_diff_reports_field_level_changes_and_filters_index_noise() {
    let tmp = TempDb::new("semantic_diff");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "notes",
        CollectionSchema::new().with_fts("body").with_index("score"),
        "schema",
    )
    .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n1")
                .with_field("title", "Old Title")
                .with_field("score", 80i64)
                .with_field("body", "baseline knowledge"),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n_del").with_field("body", "to be removed"),
        )
        .unwrap();
        tx.put_edge(&Edge::new("n1", "links", "n_del").with_weight(0.5))
            .unwrap();
        tx.commit("seed").unwrap();
    }

    db.create_branch("exp", DEFAULT_BRANCH).unwrap();
    {
        let mut tx = db.begin_write("exp").unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n1")
                .with_field("title", "New Title")
                .with_field("score", 95i64)
                .with_field("body", "baseline knowledge updated")
                .with_field("verified", true),
        )
        .unwrap();
        tx.delete_doc("notes", "n_del").unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n2").with_field("body", "brand new finding"),
        )
        .unwrap();
        tx.delete_edge("n1", "links", "n_del").unwrap();
        tx.put_edge(&Edge::new("n1", "cites", "n2").with_weight(1.0))
            .unwrap();
        tx.commit("exp changes").unwrap();
    }

    let diff = db.semantic_diff_branches(DEFAULT_BRANCH, "exp").unwrap();
    // Raw KV changes include lots of BM25 postings/stats/secondary indexes,
    // while semantic diff cleanly reports 3 doc changes + 2 edge changes = 5!
    assert!(diff.index_key_changes > 5);
    assert_eq!(diff.docs.len(), 3);
    assert_eq!(diff.edges.len(), 2);
    assert_eq!(diff.total_changes(), 5);

    // Check field-level diff on modified `n1`.
    let mod_n1 = diff
        .docs
        .iter()
        .find_map(|d| match d {
            DocChange::Modified {
                doc_id,
                field_diffs,
                ..
            } if doc_id == "n1" => Some(field_diffs),
            _ => None,
        })
        .expect("expected modified n1");
    let field_names: Vec<&str> = mod_n1.iter().map(|f| f.field.as_str()).collect();
    assert!(field_names.contains(&"title"));
    assert!(field_names.contains(&"score"));
    assert!(field_names.contains(&"verified"));
    let score_diff = mod_n1.iter().find(|f| f.field == "score").unwrap();
    assert_eq!(score_diff.old, Some(Value::Int(80)));
    assert_eq!(score_diff.new, Some(Value::Int(95)));

    assert!(diff.edges.iter().any(|e| matches!(e, EdgeChange::Added(ed) if ed.dst == "n2")));
    assert!(diff.edges.iter().any(|e| matches!(e, EdgeChange::Removed(ed) if ed.dst == "n_del")));

    // JSON & summary lines are clean and contain no raw binary noise.
    let lines = diff.summary_lines(20);
    assert_eq!(lines.len(), 5);
    assert!(lines.iter().any(|l| l.contains("~ doc notes/n1")));
    assert!(lines.iter().any(|l| l.contains("+ edge n1 -[cites w=1]-> n2")));
}
