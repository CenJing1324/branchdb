use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use branchdb_core::vector::distance_f32;
use branchdb_core::{
    BranchDb, CollectionSchema, CoreError, DEFAULT_BRANCH, Direction, DistanceMetric, Document,
    Edge, Filter, FusionStrategy, MergeStrategy, Value, VectorIndexConfig, VectorQuantization,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDb {
    path: PathBuf,
}

impl TempDb {
    fn new(name: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("branchdb_m3_{pid}_{id}_{name}.bdb"));
        let _ = fs::remove_file(&path);
        Self { path }
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Deterministic LCG/SplitMix pseudo-random vector generator (no external `rand` crate).
fn gen_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(dim);
    let mut norm = 0.0f32;
    for _ in 0..dim {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (((state >> 33) as i32) as f32) / (i32::MAX as f32);
        norm += v * v;
        out.push(v);
    }
    let inv = 1.0 / norm.sqrt().max(1e-6);
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn vec_to_value(v: &[f32]) -> Value {
    Value::Array(v.iter().map(|&x| Value::Float(x as f64)).collect())
}

fn measure_recall_at_k(quant: VectorQuantization, min_recall: f64) {
    let dim = 32usize;
    let count = 300usize;
    let k = 10usize;
    let num_queries = 15usize;

    let tmp = TempDb::new(match quant {
        VectorQuantization::F32 => "recall_f32",
        VectorQuantization::Sq8 => "recall_sq8",
    });
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "vecs",
        CollectionSchema::new().with_vector(
            "emb",
            VectorIndexConfig::new(dim as u32, DistanceMetric::Cosine)
                .with_quantization(quant)
                .with_hnsw_params(16, 64),
        ),
        "setup hnsw",
    )
    .unwrap();

    let mut dataset: Vec<(String, Vec<f32>)> = Vec::with_capacity(count);
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        for i in 0..count {
            let id = format!("v{i:04}");
            let v = gen_vec(i as u64 + 1, dim);
            tx.put_doc("vecs", &Document::new(&id).with_field("emb", vec_to_value(&v)))
                .unwrap();
            dataset.push((id, v));
        }
        tx.commit("insert 300 vectors").unwrap();
    }

    // Reopen from disk to prove full persistence of the CoW HNSW graph!
    drop(db);
    let db = BranchDb::open(&tmp.path).unwrap();
    let view = db.view(DEFAULT_BRANCH).unwrap();

    let mut total_hits = 0usize;
    for q_idx in 0..num_queries {
        let q = gen_vec(10_000 + q_idx as u64, dim);

        // Ground-truth exact brute force Top-K.
        let mut exact: Vec<(f32, &str)> = dataset
            .iter()
            .map(|(id, v)| (distance_f32(v, &q, DistanceMetric::Cosine), id.as_str()))
            .collect();
        exact.sort_by(|a, b| a.0.total_cmp(&b.0));
        let gt: HashSet<&str> = exact.iter().take(k).map(|(_, id)| *id).collect();

        // HNSW ANN Top-K.
        let ann = view
            .search_vector("vecs", "emb", &q, None, k, 64)
            .unwrap();
        assert_eq!(ann.len(), k);
        let hits = ann
            .iter()
            .filter(|h| gt.contains(h.doc.id.as_str()))
            .count();
        total_hits += hits;
    }

    let recall = (total_hits as f64) / ((num_queries * k) as f64);
    assert!(
        recall >= min_recall,
        "Recall@{k} for {quant:?} was {recall:.4}, expected >= {min_recall:.2}"
    );
}

#[test]
fn hnsw_recall_at_10_f32_and_sq8() {
    measure_recall_at_k(VectorQuantization::F32, 0.95);
    measure_recall_at_k(VectorQuantization::Sq8, 0.92);
}

#[test]
fn vector_update_delete_dimension_check_and_backfill() {
    let tmp = TempDb::new("vec_crud");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    // Insert before schema configuration to verify automatic HNSW backfill!
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "items",
            &Document::new("a").with_field("v", vec_to_value(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();
        tx.put_doc(
            "items",
            &Document::new("b").with_field("v", vec_to_value(&[0.0, 1.0, 0.0, 0.0])),
        )
        .unwrap();
        tx.commit("seed docs").unwrap();
    }

    db.configure_collection(
        DEFAULT_BRANCH,
        "items",
        CollectionSchema::new()
            .with_vector("v", VectorIndexConfig::new(4, DistanceMetric::Cosine)),
        "add vector index",
    )
    .unwrap();

    // Dimension mismatch error check
    let mut bad_tx = db.begin_write(DEFAULT_BRANCH).unwrap();
    let err = bad_tx
        .put_doc(
            "items",
            &Document::new("bad").with_field("v", vec_to_value(&[1.0, 2.0])),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        CoreError::VectorDimensionMismatch {
            expected: 4,
            got: 2
        }
    ));
    drop(bad_tx);

    // Search finds backfilled "a"
    let view = db.view(DEFAULT_BRANCH).unwrap();
    let hits = view
        .search_vector("items", "v", &[0.99, 0.01, 0.0, 0.0], None, 2, 16)
        .unwrap();
    assert_eq!(hits[0].doc.id, "a");

    // Delete "a" (tombstone) and verify it is no longer returned!
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        assert!(tx.delete_doc("items", "a").unwrap());
        tx.commit("delete a").unwrap();
    }
    let view2 = db.view(DEFAULT_BRANCH).unwrap();
    let hits2 = view2
        .search_vector("items", "v", &[1.0, 0.0, 0.0, 0.0], None, 5, 16)
        .unwrap();
    assert_eq!(hits2.len(), 1);
    assert_eq!(hits2[0].doc.id, "b");
}

#[test]
fn four_model_hybrid_search_with_graphrag_and_rrf() {
    let tmp = TempDb::new("hybrid_graphrag");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "kb",
        CollectionSchema::new()
            .with_index("status")
            .with_fts("text")
            .with_vector("emb", VectorIndexConfig::new(4, DistanceMetric::Cosine)),
        "configure 4-model schema",
    )
    .unwrap();

    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        // d1: Strong BM25 lexical match, weaker vector match
        tx.put_doc(
            "kb",
            &Document::new("d1")
                .with_field("status", "active")
                .with_field("text", "zero-copy branching and zero-copy CoW snapshots")
                .with_field("emb", vec_to_value(&[0.2, 0.9, 0.1, 0.0])),
        )
        .unwrap();
        // d2: Strong vector match, zero BM25 lexical overlap
        tx.put_doc(
            "kb",
            &Document::new("d2")
                .with_field("status", "active")
                .with_field("text", "semantic neural embedding space")
                .with_field("emb", vec_to_value(&[0.98, 0.15, 0.0, 0.0])),
        )
        .unwrap();
        // d3: Matches BOTH BM25 and Vector strongly -> should rank #1 under RRF!
        tx.put_doc(
            "kb",
            &Document::new("d3")
                .with_field("status", "active")
                .with_field("text", "BranchDB zero-copy branching with CoW HNSW")
                .with_field("emb", vec_to_value(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();
        // d4: Matches NEITHER BM25 nor Vector, BUT linked directly from d3 via Graph edge!
        tx.put_doc(
            "kb",
            &Document::new("d4")
                .with_field("status", "active")
                .with_field("text", "appendix diagram notes")
                .with_field("emb", vec_to_value(&[0.0, 0.0, 0.0, 1.0])),
        )
        .unwrap();
        // d5: Identical vector & text, BUT status = "archived" -> must be filtered out!
        tx.put_doc(
            "kb",
            &Document::new("d5")
                .with_field("status", "archived")
                .with_field("text", "BranchDB zero-copy branching")
                .with_field("emb", vec_to_value(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();

        // Property Graph links for GraphRAG expansion
        tx.put_edge(&Edge::new("d3", "cites", "d4").with_weight(1.0))
            .unwrap();
        tx.put_edge(&Edge::new("d3", "cites", "d5").with_weight(1.0))
            .unwrap();
        tx.commit("seed 4-model kb").unwrap();
    }

    let view = db.view(DEFAULT_BRANCH).unwrap();
    let hits = view
        .hybrid_query("kb")
        .filter(Filter::eq("status", "active"))
        .full_text("text", "zero-copy branching")
        .vector("emb", vec![1.0, 0.0, 0.0, 0.0])
        .graph_expand(1, Some("cites".to_string()), Direction::Out)
        .fusion(FusionStrategy::Rrf { k: 60.0 })
        .limit(10)
        .execute()
        .unwrap();

    // Archived d5 must never appear!
    assert!(!hits.iter().any(|h| h.doc.id == "d5"));
    // d3 wins #1 because it ranks high on BOTH BM25 and Vector!
    assert_eq!(hits[0].doc.id, "d3");
    assert!(hits[0].fts_score.is_some());
    assert!(hits[0].vector_score.is_some());
    // d4 is boosted via GraphRAG expansion with a non-empty graph_score!
    let d4_hit = hits.iter().find(|h| h.doc.id == "d4").unwrap();
    assert!(d4_hit.graph_score.is_some());
}

#[test]
fn hnsw_zero_copy_branch_merge_and_rollback() {
    let tmp = TempDb::new("vec_branching");
    let db = BranchDb::open(&tmp.path).unwrap();
    db.set_sync_on_commit(false);

    db.configure_collection(
        DEFAULT_BRANCH,
        "mem",
        CollectionSchema::new()
            .with_vector("emb", VectorIndexConfig::new(4, DistanceMetric::Cosine)),
        "schema",
    )
    .unwrap();

    let c_base;
    {
        let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
        tx.put_doc(
            "mem",
            &Document::new("base_doc").with_field("emb", vec_to_value(&[0.0, 1.0, 0.0, 0.0])),
        )
        .unwrap();
        c_base = tx.commit("insert base_doc").unwrap();
    }

    // Create isolated agent branch and insert a vector matching `[1, 0, 0, 0]`
    db.create_branch("agent-vec", DEFAULT_BRANCH).unwrap();
    {
        let mut tx = db.begin_write("agent-vec").unwrap();
        tx.put_doc(
            "mem",
            &Document::new("agent_doc").with_field("emb", vec_to_value(&[1.0, 0.0, 0.0, 0.0])),
        )
        .unwrap();
        tx.commit("agent inserts vector").unwrap();
    }

    // `main` HNSW must NOT see `agent_doc`
    let main_before = db
        .view(DEFAULT_BRANCH)
        .unwrap()
        .search_vector("mem", "emb", &[1.0, 0.0, 0.0, 0.0], None, 5, 16)
        .unwrap();
    assert_eq!(main_before.len(), 1);
    assert_eq!(main_before[0].doc.id, "base_doc");

    // `agent-vec` HNSW sees `agent_doc` at #1
    let exp_hits = db
        .view("agent-vec")
        .unwrap()
        .search_vector("mem", "emb", &[1.0, 0.0, 0.0, 0.0], None, 5, 16)
        .unwrap();
    assert_eq!(exp_hits[0].doc.id, "agent_doc");

    // Merge into `main` -> `main` HNSW now sees `agent_doc` at #1!
    db.merge(
        "agent-vec",
        DEFAULT_BRANCH,
        MergeStrategy::FailOnConflict,
        None,
    )
    .unwrap();
    let main_after = db
        .view(DEFAULT_BRANCH)
        .unwrap()
        .search_vector("mem", "emb", &[1.0, 0.0, 0.0, 0.0], None, 5, 16)
        .unwrap();
    assert_eq!(main_after.len(), 2);
    assert_eq!(main_after[0].doc.id, "agent_doc");

    // Instant O(1) rollback of `main` to `c_base` -> HNSW cleanly reverts!
    db.reset_branch(DEFAULT_BRANCH, c_base).unwrap();
    let main_rolled_back = db
        .view(DEFAULT_BRANCH)
        .unwrap()
        .search_vector("mem", "emb", &[1.0, 0.0, 0.0, 0.0], None, 5, 16)
        .unwrap();
    assert_eq!(main_rolled_back.len(), 1);
    assert_eq!(main_rolled_back[0].doc.id, "base_doc");
}
