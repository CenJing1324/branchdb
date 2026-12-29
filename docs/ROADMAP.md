# BranchDB Development Plan & Roadmap

This document is the living execution plan for BranchDB. All upcoming milestones are tracked here with concrete deliverables and acceptance criteria so development stays focused on our target users (AI Agent developers, Local-First AI apps, and RAG/ML engineers).

---

## Milestone 1: Single-File CoW Storage Kernel & Git-like Branching — ✅ Completed

**Crate(s)**: `branchdb-storage`, `branchdb-cli`

- [x] Fixed-size 4 KiB page file + Castagnoli CRC32C checksums on every page
- [x] Crash-safe Dual Meta Page ping-pong commits (automatic torn-write fallback)
- [x] Persistent CoW B+Tree (inline values + chained Overflow pages up to 16 MiB, byte-balanced splits, sibling leaf merge on delete, ordered range scans)
- [x] Uncommitted transaction page reuse (`alloc_or_reuse`) to avoid batch write amplification
- [x] Lock-free MVCC `Snapshot` and historical `CommitId` time travel
- [x] O(1) zero-copy `create_branch`, `reset_branch`, `delete_branch`
- [x] O(Δ) structural-sharing `btree_diff` (skips identical `PageId` subtrees in O(1))
- [x] Commit DAG LCA + Fast-Forward & 3-Way Merge (`FailOnConflict`, `PreferSource`, `PreferTarget`)
- [x] Reachability `gc()` + compact packed FreeList (510 `PageId`s/page) with verified page reuse
- [x] CLI (`init / put / get / del / scan / branch / log / diff / merge / gc / stats`)

---

## Milestone 2: Multi-Model Engine (Documents + Graph + BM25 FTS) — ✅ Completed

**Crate(s)**: `branchdb-core`, `branchdb-cli`

- [x] Schema-less `Value` / `Document` model + RFC 8259 JSON parser/formatter + compact binary codec
- [x] Order-preserving scalar secondary index encoding (IEEE-754 sortable floats + escaped strings)
- [x] Unified single-branch keyspace encoding (`0x01..0x08`)
- [x] Composable `Filter` AST + automatic secondary index scan pushdown (`Eq / Gt / Gte / Lt / Lte`)
- [x] Automatic transactional index backfill when adding indexes to existing collections
- [x] Property Graph (Out + In dual adjacency lists, 1-hop neighbors, cycle-safe k-hop BFS)
- [x] Zero-dictionary CJK (overlapping bigrams) + English tokenizer
- [x] Transactional Okapi BM25 inverted index (`tf`, `df`, `doc_count`, `avgdl` maintained atomically per commit/branch)
- [x] Read-your-own-writes `MultiModelTxn` batch transactions
- [x] CLI multi-model commands (`doc-put`, `doc-get`, `doc-del`, `doc-list`, `doc-search`, `edge-put`, `edge-del`, `graph-bfs`)

---

## Milestone 3: Vector Engine (SQ8 + Persistent HNSW) & Hybrid Fusion (GraphRAG) — ✅ Completed

**Crate(s)**: `branchdb-core` (`vector.rs`, `hnsw.rs`, `hybrid.rs`), `branchdb-cli`

### Tasks
- [x] **M3.1 Distance Metrics & Quantization (`vector.rs`)**
  - Distance metrics: `Cosine`, `DotProduct`, `Euclidean (L2)`
  - Vector storage formats: `F32` exact + `SQ8` (8-bit scalar quantization, 4× storage reduction)
  - Fast 4-way loop-unrolled / auto-vectorized distance kernels (zero `unsafe`)
- [x] **M3.2 Persistent Transactional HNSW in CoW Keyspace (`hnsw.rs`)**
  - Store HNSW metadata (entry point, max level, `M`, `ef_construction`), quantized/raw vectors, and per-layer adjacency lists under namespace `0x09` inside the branch's CoW B+Tree
  - Support transactional `insert`, `delete` (tombstone preserving graph connectivity), and `search(query, k, ef_search)`
  - Verify O(1) branching, merge & rollback leaves `main`'s HNSW graph completely isolated
- [x] **M3.3 Hybrid Query & GraphRAG Fusion (`hybrid.rs`)**
  - Unified query builder combining:
    1. Metadata `Filter` (pre-filter / post-filter enforcement)
    2. BM25 Full-Text Top-K
    3. Vector HNSW Top-K
    4. Optional k-Hop Property Graph expansion (`GraphRAG` neighborhood boost)
    5. **Reciprocal Rank Fusion (RRF)** and configurable weighted score fusion with per-signal score explainability
- [x] **M3.4 CLI & Verification**
  - Add CLI commands (`vec-search`, `hybrid-search`, `--vec` on `doc-put`)
  - Recall benchmark test: verified `Recall@10 >= 0.95` (F32) and `>= 0.92` (SQ8) vs brute-force ground truth
  - End-to-end 4-Model GraphRAG + Branching + Merge + Rollback integration tests

---

## Milestone 4: AI-Agent Native Layer (MCP Server + WAL + Benchmarks) — ✅ Completed

**Crate(s)**: `branchdb-mcp`, `branchdb-storage` (`wal.rs`), `branchdb-core/examples/bench.rs`, `docs/MCP_GUIDE.md`

### Tasks
- [x] **M4.1 Native MCP Server (`branchdb-mcp`)**
  - Zero-dependency JSON-RPC 2.0 over `stdio` implementing Model Context Protocol (MCP)
  - Expose 13 ready-to-use Agent tools: `memory_put`, `memory_get`, `memory_delete`, `memory_hybrid_search`, `graph_link`, `graph_unlink`, `graph_traverse`, `branch_create`, `branch_list`, `branch_log`, `branch_diff`, `branch_merge`, `branch_rollback`
  - Ready-to-copy config guide in `docs/MCP_GUIDE.md` for Claude Code, Gemini CLI, and Cursor
- [x] **M4.2 High-Concurrency Write Path (CRC32C WAL & Checkpointing)**
  - Append-only CRC32C Write-Ahead Log (`<db>.bdb-wal`) with automatic crash replay, torn-tail resilience, and periodic/explicit `checkpoint()`
- [x] **M4.3 Reproducible Benchmark Suite**
  - `cargo run --release --example bench -p branchdb-core`: CoW bulk/point throughput, O(1) branch latency, O(Δ) structural diff pruning, WAL vs direct sync speedup, BM25 latency, SQ8 HNSW Recall@10 & QPS, and 4-model GraphRAG latency

---

## Milestone 5: Ecosystem Distribution (Branch-Aware SQL + Python Bindings + CI) — ✅ Completed

**Crate(s)**: `branchdb-core` (`sql.rs`), `branchdb-cli`, `branchdb-mcp`, `bindings/python`, `.github/workflows/ci.yml`

### Tasks
- [x] **M5.1 Python Package (`bindings/python` via PyO3 + `maturin`)**
  - Idiomatic Python API (`BranchDb.open`, `put_doc`, `get_doc`, `put_edge`, `create_branch`, `merge`, `reset_branch`, `hybrid_search`, `query_sql`)
  - Complete AI Agent branching + GraphRAG example (`bindings/python/examples/agent_memory.py`)
- [x] **M5.2 Branch-Aware Hybrid SQL Engine (`sql.rs`)**
  - Zero-dependency recursive-descent SQL lexer/parser/executor supporting `FROM coll@branch`, historical time-travel `FROM coll@#commit_id`, `WHERE ... MATCH '...' AND ... NEAR [...]`, `WITH GRAPH(hops=..., label=..., dir=...)`, `ORDER BY`, and `LIMIT`
  - Exposed in Rust API (`BranchDb::query_sql`), CLI (`branchdb sql`), and MCP (`memory_sql`)
- [x] **M5.3 Open-Source Launch Polish**
  - Cross-platform GitHub Actions CI (`ubuntu-latest`, `windows-latest`, `macos-latest`) running `cargo clippy -- -D warnings`, `cargo test --workspace`, and `cargo build --release --workspace`
  - Complete documentation (`README.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `docs/MCP_GUIDE.md`) and real measured benchmarks
