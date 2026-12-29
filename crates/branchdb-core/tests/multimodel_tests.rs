use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_core::{
    BranchDb, CollectionSchema, DEFAULT_BRANCH, Direction, Document, Edge, Filter, MergeStrategy,
    Value,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(name: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_core_{pid}_{id}_{name}.bdb"));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[test]
fn documents_secondary_indexes_and_backfill() {
    let tmp = TempDb::new("doc_idx");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    // Insert docs BEFORE configuring secondary index to test automatic backfill!
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m1",
                r#"{"project":"alpha","importance":0.9,"tags":["rust","storage"]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m2",
                r#"{"project":"alpha","importance":0.4,"tags":["ui"]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m3",
                r#"{"project":"beta","importance":1,"tags":["rust","ai"]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit("seed 3 memories").unwrap();
    }

    // Configure indexes (triggers transactional backfill over existing docs).
    db.configure_collection(
        DEFAULT_BRANCH,
        "memories",
        CollectionSchema::new()
            .with_index("project")
            .with_index("importance"),
        "add secondary indexes",
    )
    .unwrap();

    let view = db.view(DEFAULT_BRANCH).unwrap();

    // Exact indexed match + residual filter
    let f1 = Filter::eq("project", "alpha").and(Filter::gt("importance", 0.5));
    let r1 = view.find_docs("memories", &f1, None).unwrap();
    assert_eq!(r1.len(), 1);
    assert_eq!(r1[0].id, "m1");

    // Range index scan across Int(1) and Float(0.9)
    let f2 = Filter::gte("importance", 0.9);
    let r2 = view.find_docs("memories", &f2, None).unwrap();
    let ids: Vec<&str> = r2.iter().map(|d| d.id.as_str()).collect();
    assert_eq!(ids, vec!["m1", "m3"]);

    // Update m1 importance down to 0.2 and verify old index entry is cleaned up!
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "memories",
            &Document::from_json(
                "m1",
                r#"{"project":"alpha","importance":0.2,"tags":["rust"]}"#,
            )
            .unwrap(),
        )
        .unwrap();
        tx.commit("downgrade m1 importance").unwrap();
    }

    let view2 = db.view(DEFAULT_BRANCH).unwrap();
    let r3 = view2.find_docs("memories", &f2, None).unwrap();
    assert_eq!(r3.len(), 1);
    assert_eq!(r3[0].id, "m3");
}

#[test]
fn cjk_and_english_bm25_full_text_search_and_updates() {
    let tmp = TempDb::new("bm25");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "notes",
        CollectionSchema::new()
            .with_fts("body")
            .with_index("category"),
        "configure fts",
    )
    .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n1")
                .with_field("category", "db")
                .with_field("body", "BranchDB 基于写时复制 B+Tree 实现零拷贝分支和崩溃恢复"),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n2")
                .with_field("category", "db")
                .with_field(
                    "body",
                    "零拷贝分支让多智能体并行试错，零拷贝分支可以瞬间回滚",
                ),
        )
        .unwrap();
        tx.put_doc(
            "notes",
            &Document::new("n3")
                .with_field("category", "ai")
                .with_field(
                    "body",
                    "GraphRAG combines BM25 full-text search with vector embeddings and knowledge graphs",
                ),
        )
        .unwrap();
        tx.commit("insert notes").unwrap();
    }

    let view = db.view(DEFAULT_BRANCH).unwrap();

    // Chinese BM25 query: n2 mentions "零拷贝分支" twice -> must rank above n1!
    let zh_hits = view.search_text("notes", "body", "零拷贝分支", None, 10).unwrap();
    assert_eq!(zh_hits.len(), 2);
    assert_eq!(zh_hits[0].doc.id, "n2");
    assert_eq!(zh_hits[1].doc.id, "n1");
    assert!(zh_hits[0].score > zh_hits[1].score);

    // English BM25 query + metadata filter
    let en_hits = view
        .search_text(
            "notes",
            "body",
            "GraphRAG BM25 knowledge",
            Some(&Filter::eq("category", "ai")),
            10,
        )
        .unwrap();
    assert_eq!(en_hits.len(), 1);
    assert_eq!(en_hits[0].doc.id, "n3");

    // Delete n2 and ensure postings & stats are cleanly removed
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        assert!(tx.delete_doc("notes", "n2").unwrap());
        tx.commit("delete n2").unwrap();
    }
    let view_after = db.view(DEFAULT_BRANCH).unwrap();
    let zh_after = view_after
        .search_text("notes", "body", "零拷贝分支", None, 10)
        .unwrap();
    assert_eq!(zh_after.len(), 1);
    assert_eq!(zh_after[0].doc.id, "n1");
}

#[test]
fn property_graph_neighbors_and_khop_bfs_with_cycles() {
    let tmp = TempDb::new("graph");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_edge(
            &Edge::new("agent", "knows", "topic_db")
                .with_weight(0.9)
                .with_properties(Value::from("core")),
        )
        .unwrap();
        tx.put_edge(&Edge::new("topic_db", "uses", "cow_btree").with_weight(1.0))
            .unwrap();
        tx.put_edge(&Edge::new("cow_btree", "enables", "branching").with_weight(1.0))
            .unwrap();
        // Cycle back to agent to verify cycle safety!
        tx.put_edge(&Edge::new("branching", "helps", "agent").with_weight(0.8))
            .unwrap();
        tx.commit("build knowledge graph").unwrap();
    }

    let view = db.view(DEFAULT_BRANCH).unwrap();

    // 1-hop Out neighbors
    let out = view.neighbors("agent", Some("knows"), Direction::Out).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].dst, "topic_db");
    assert_eq!(out[0].properties, Value::from("core"));

    // 1-hop In neighbors
    let incoming = view.neighbors("agent", None, Direction::In).unwrap();
    assert_eq!(incoming.len(), 1);
    assert_eq!(incoming[0].src, "branching");

    // 2-hop Out BFS from agent: discovers topic_db (depth 1) and cow_btree (depth 2)
    let bfs2 = view.traverse_bfs("agent", 2, None, Direction::Out).unwrap();
    assert_eq!(bfs2.len(), 2);
    assert_eq!(bfs2[0].node_id, "topic_db");
    assert_eq!(bfs2[0].depth, 1);
    assert_eq!(bfs2[1].node_id, "cow_btree");
    assert_eq!(bfs2[1].depth, 2);

    // 5-hop Out BFS terminates cleanly despite cycle
    let bfs5 = view.traverse_bfs("agent", 5, None, Direction::Out).unwrap();
    assert_eq!(bfs5.len(), 3);
}

#[test]
fn atomic_multimodel_branching_isolation_and_merge() {
    let tmp = TempDb::new("branch_multimodel");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "docs",
        CollectionSchema::new().with_fts("content").with_index("tag"),
        "schema",
    )
    .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "docs",
            &Document::new("d1")
                .with_field("tag", "prod")
                .with_field("content", "stable production architecture"),
        )
        .unwrap();
        tx.put_edge(&Edge::new("d1", "relates", "root")).unwrap();
        tx.commit("initial prod doc").unwrap();
    }

    // Spawn an isolated AI agent branch in O(1)
    db.create_branch("agent-exp", DEFAULT_BRANCH).unwrap();

    {
        let mut tx = db.begin_write("agent-exp").unwrap();
        tx.put_doc(
            "docs",
            &Document::new("d2")
                .with_field("tag", "experiment")
                .with_field("content", "experimental agent memory with quantum indexing"),
        )
        .unwrap();
        tx.put_edge(&Edge::new("d2", "extends", "d1")).unwrap();
        tx.commit("agent adds experimental memory + graph edge").unwrap();
    }

    // Main branch MUST NOT see agent-exp's doc, FTS postings, or graph edge!
    let main_view = db.view(DEFAULT_BRANCH).unwrap();
    assert!(main_view.get_doc("docs", "d2").unwrap().is_none());
    assert!(
        main_view
            .search_text("docs", "content", "quantum", None, 5)
            .unwrap()
            .is_empty()
    );
    assert!(
        main_view
            .neighbors("d1", Some("extends"), Direction::In)
            .unwrap()
            .is_empty()
    );

    // Agent branch sees all of its docs, FTS search hits, and graph links!
    let exp_view = db.view("agent-exp").unwrap();
    let hits = exp_view
        .search_text("docs", "content", "quantum", None, 5)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].doc.id, "d2");
    assert_eq!(
        exp_view
            .neighbors("d1", Some("extends"), Direction::In)
            .unwrap()
            .len(),
        1
    );

    // Merge agent-exp back into main -> documents, BM25 index, and graph edges appear atomically!
    db.merge("agent-exp", DEFAULT_BRANCH, MergeStrategy::FailOnConflict, None)
        .unwrap();

    let merged_main = db.view(DEFAULT_BRANCH).unwrap();
    assert_eq!(
        merged_main
            .search_text("docs", "content", "quantum", None, 5)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        merged_main
            .neighbors("d1", Some("extends"), Direction::In)
            .unwrap()
            .len(),
        1
    );
}
