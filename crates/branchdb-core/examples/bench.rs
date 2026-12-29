//! Reproducible BranchDB Milestone 4 Benchmark Suite.
//!
//! Run with:
//! `cargo run --release --example bench -p branchdb-core`

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use branchdb_core::vector::distance_f32;
use branchdb_core::{
    BranchDb, CollectionSchema, DEFAULT_BRANCH, Direction, DistanceMetric, Document, Edge,
    FusionStrategy, Value, VectorIndexConfig, VectorQuantization,
};

fn temp_file(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("branchdb_bench_{}_{name}.bdb", std::process::id()));
    let _ = fs::remove_file(&p);
    let mut wal = p.as_os_str().to_os_string();
    wal.push("-wal");
    let _ = fs::remove_file(PathBuf::from(wal));
    p
}

fn cleanup(path: &PathBuf) {
    let _ = fs::remove_file(path);
    let mut wal = path.as_os_str().to_os_string();
    wal.push("-wal");
    let _ = fs::remove_file(PathBuf::from(wal));
}

fn gen_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(dim);
    let mut norm = 0.0f32;
    for _ in 0..dim {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = (((s >> 33) as i32) as f32) / (i32::MAX as f32);
        norm += v * v;
        out.push(v);
    }
    let inv = 1.0 / norm.sqrt().max(1e-6);
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn vec_val(v: &[f32]) -> Value {
    Value::Array(v.iter().map(|&x| Value::Float(x as f64)).collect())
}

fn main() {
    println!("=== BranchDB Benchmark Suite (Release Mode) ===\n");

    // 1. CoW B+Tree Bulk Insert, Point Get, O(1) Branch, O(Δ) Structural Diff
    {
        let path = temp_file("cow_diff");
        let db = BranchDb::open(&path).unwrap();
        db.set_sync_on_commit(false);

        let n = 10_000u32;
        let t0 = Instant::now();
        {
            let mut tx = db.storage().begin_write(DEFAULT_BRANCH).unwrap();
            for i in 0..n {
                let k = format!("key:{i:06}");
                let v = format!("value-payload-{i:06}-branchdb-cow-btree-benchmark");
                tx.put(k.as_bytes(), v.as_bytes());
            }
            tx.commit("bulk 10k").unwrap();
        }
        let bulk_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Point reads
        let snap = db.storage().snapshot(DEFAULT_BRANCH).unwrap();
        let t_get = Instant::now();
        for i in 0..n {
            let k = format!("key:{i:06}");
            assert!(snap.get(k.as_bytes()).unwrap().is_some());
        }
        let get_ms = t_get.elapsed().as_secs_f64() * 1000.0;

        // O(1) Branch Creation
        let t_br = Instant::now();
        db.create_branch("agent-exp", DEFAULT_BRANCH).unwrap();
        let branch_us = t_br.elapsed().as_secs_f64() * 1_000_000.0;

        // Modify 5 keys out of 10,000 on `agent-exp`
        {
            let mut tx = db.storage().begin_write("agent-exp").unwrap();
            for i in [42u32, 1337, 5000, 8888, 9999] {
                let k = format!("key:{i:06}");
                tx.put(k.as_bytes(), b"agent-modified-value");
            }
            tx.commit("5 small edits").unwrap();
        }

        // O(Δ) Structural-Sharing Diff
        let t_diff = Instant::now();
        let (diffs, stats) = db.diff_branches(DEFAULT_BRANCH, "agent-exp").unwrap();
        let diff_us = t_diff.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(diffs.len(), 5);

        println!(
            "[1] CoW B+Tree Bulk Write (10,000 keys):   {:.2} ms ({:.0} keys/s)",
            bulk_ms,
            (n as f64) / (bulk_ms / 1000.0)
        );
        println!(
            "[2] CoW B+Tree Point Get  (10,000 gets):   {:.2} ms ({:.0} gets/s)",
            get_ms,
            (n as f64) / (get_ms / 1000.0)
        );
        println!("[3] O(1) Zero-Copy Branch Creation:        {:.1} us (0 bytes copied)", branch_us);
        println!(
            "[4] O(Δ) Structural Diff (5 / 10,000):     {:.1} us (visited={} pages, skipped={} subtrees)",
            diff_us, stats.pages_visited, stats.skipped_subtrees
        );
        cleanup(&path);
    }

    // 2. Durable Small Commits: Direct Dual-Meta Sync vs WAL Mode
    {
        let commits = 50usize;

        let p_direct = temp_file("sync_direct");
        let db1 = BranchDb::open(&p_direct).unwrap();
        let t1 = Instant::now();
        for i in 0..commits {
            db1.storage()
                .put(DEFAULT_BRANCH, format!("k{i}").as_bytes(), b"val", "direct")
                .unwrap();
        }
        let direct_ms = t1.elapsed().as_secs_f64() * 1000.0;
        cleanup(&p_direct);

        let p_wal = temp_file("sync_wal");
        let db2 = BranchDb::open(&p_wal).unwrap();
        db2.set_wal_checkpoint_threshold(64);
        db2.set_wal_mode(true).unwrap();
        let t2 = Instant::now();
        for i in 0..commits {
            db2.storage()
                .put(DEFAULT_BRANCH, format!("k{i}").as_bytes(), b"val", "wal")
                .unwrap();
        }
        db2.checkpoint().unwrap();
        let wal_ms = t2.elapsed().as_secs_f64() * 1000.0;
        cleanup(&p_wal);

        println!(
            "[5] Durable Sync Commits ({commits} txns):        direct={:.1} ms vs WAL={:.1} ms ({:.2}x speedup)",
            direct_ms,
            wal_ms,
            direct_ms / wal_ms.max(0.01)
        );
    }

    // 3. Persistent CoW HNSW (1,000 x 64-dim SQ8) + BM25 + 4-Model GraphRAG Hybrid Search
    {
        let path = temp_file("hnsw_hybrid");
        let db = BranchDb::open(&path).unwrap();
        db.set_sync_on_commit(false);

        let dim = 64usize;
        let count = 1_000usize;
        db.configure_collection(
            DEFAULT_BRANCH,
            "kb",
            CollectionSchema::new()
                .with_fts("body")
                .with_vector(
                    "emb",
                    VectorIndexConfig::new(dim as u32, DistanceMetric::Cosine)
                        .with_quantization(VectorQuantization::Sq8)
                        .with_hnsw_params(16, 64),
                ),
            "setup schema",
        )
        .unwrap();

        let mut vecs = Vec::with_capacity(count);
        let t_idx = Instant::now();
        {
            let mut tx = db.begin_write(DEFAULT_BRANCH).unwrap();
            for i in 0..count {
                let id = format!("doc_{i:04}");
                let v = gen_vec(i as u64 + 1, dim);
                let text = if i % 25 == 0 {
                    format!("BranchDB 零拷贝分支与存算分离 CoW HNSW 索引文档 #{i}")
                } else {
                    format!("General agent knowledge graph memory record number {i}")
                };
                tx.put_doc(
                    "kb",
                    &Document::new(&id)
                        .with_field("body", text)
                        .with_field("emb", vec_val(&v)),
                )
                .unwrap();
                if i > 0 {
                    tx.put_edge(&Edge::new(&id, "next", format!("doc_{:04}", i - 1)))
                        .unwrap();
                }
                vecs.push((id, v));
            }
            tx.commit("index 1k multimodal docs").unwrap();
        }
        let idx_ms = t_idx.elapsed().as_secs_f64() * 1000.0;

        let view = db.view(DEFAULT_BRANCH).unwrap();

        // HNSW Recall@10 & Query Latency
        let queries = 30usize;
        let k = 10usize;
        let mut total_hits = 0usize;
        let t_hnsw = Instant::now();
        for qi in 0..queries {
            let q = gen_vec(90_000 + qi as u64, dim);
            let ann = view.search_vector("kb", "emb", &q, None, k, 64).unwrap();

            let mut exact: Vec<(f32, &str)> = vecs
                .iter()
                .map(|(id, v)| (distance_f32(v, &q, DistanceMetric::Cosine), id.as_str()))
                .collect();
            exact.sort_by(|a, b| a.0.total_cmp(&b.0));
            let gt: HashSet<&str> = exact.iter().take(k).map(|(_, id)| *id).collect();
            total_hits += ann.iter().filter(|h| gt.contains(h.doc.id.as_str())).count();
        }
        let hnsw_avg_ms = (t_hnsw.elapsed().as_secs_f64() * 1000.0) / (queries as f64);
        let recall = (total_hits as f64) / ((queries * k) as f64);

        // BM25 Latency
        let t_bm25 = Instant::now();
        for _ in 0..20 {
            let _ = view
                .search_text("kb", "body", "零拷贝分支 CoW HNSW", None, 10)
                .unwrap();
        }
        let bm25_avg_ms = (t_bm25.elapsed().as_secs_f64() * 1000.0) / 20.0;

        // 4-Model GraphRAG Hybrid Search Latency
        let qv = gen_vec(42, dim);
        let t_hyb = Instant::now();
        for _ in 0..20 {
            let _ = view
                .hybrid_query("kb")
                .full_text("body", "零拷贝分支 CoW HNSW")
                .vector("emb", qv.clone())
                .graph_expand(1, Some("next".to_string()), Direction::Both)
                .fusion(FusionStrategy::Rrf { k: 60.0 })
                .limit(10)
                .execute()
                .unwrap();
        }
        let hyb_avg_ms = (t_hyb.elapsed().as_secs_f64() * 1000.0) / 20.0;

        println!(
            "[6] Index 1,000 Docs (Doc+Graph+BM25+SQ8 HNSW 64d): {:.1} ms",
            idx_ms
        );
        println!(
            "[7] CoW HNSW Search (1k x 64d SQ8):        {:.2} ms/query | Recall@10 = {:.1}%",
            hnsw_avg_ms,
            recall * 100.0
        );
        println!("[8] CJK+EN BM25 Full-Text Search:          {:.2} ms/query", bm25_avg_ms);
        println!("[9] 4-Model GraphRAG Hybrid Search (RRF):  {:.2} ms/query", hyb_avg_ms);
        cleanup(&path);
    }
}
