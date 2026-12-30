# BranchDB

[![CI](https://github.com/CenJing1324/branchdb/actions/workflows/ci.yml/badge.svg)](https://github.com/CenJing1324/branchdb/actions/workflows/ci.yml)

> **SQLite + Git Branching + Hybrid Search for AI Agents** — written in pure Rust (`#![forbid(unsafe_code)]`, MIT / Apache-2.0).

BranchDB is an **AI-Native, single-file, zero-copy branchable multi-model embedded database**.
Documents, scalar indexes, property graphs, BM25 full-text indexes, and (in M3) vector indexes all live inside a **single Copy-on-Write ACID storage kernel**, so every `branch`, `commit`, `diff`, `merge`, and `rollback` is atomic across every data model.

<p align="center">
  <img src="docs/assets/branchdb-demo.svg" alt="BranchDB Multi-Agent Zero-Copy Branching, Semantic Diff, 3-Way Merge, and 4-Model GraphRAG SQL Demo" width="100%" />
</p>

> **Try the Live Interactive Web Studio** (backed by the real Rust kernel): `python demos/web/server.py --port 8765` → open `http://127.0.0.1:8765` (see [demos/web/README.md](demos/web/README.md)).

---

## 🎯 Target Users & Mission

Modern AI applications and local-first software face two painful database gaps:
1. **The "Four-Database Stitching" Problem**: Building Agent long-term memory or GraphRAG typically forces teams to maintain and sync `SQLite/Postgres + Qdrant/Chroma + Meilisearch/ES + Neo4j` all at once.
2. **No "Git Worktree" for Database State**: Multi-agent workflows can isolate code with `git worktree`, yet concurrent agents share a mutable database—one bad agent run corrupts shared memory with no instant rollback or diff review.

**BranchDB is built specifically for three target groups:**

1. **AI Agent & Multi-Agent Developers** *(Claude Code, Gemini CLI, LangGraph, CrewAI, OpenClaw, custom agent frameworks)*
   - Spin up an isolated database branch per agent run in **O(1) time (0 bytes copied)**; inspect changes with **O(Δ) structural diff**; `merge` good results back to `main` or delete failed branches with zero pollution.
   - One embedded file (or native MCP Server in M4) replaces separate document, graph, full-text, and vector stores.
2. **Local-First, Desktop & Edge AI App Builders** *(Tauri/Electron apps, local knowledge bases, code search tools, edge devices)*
   - Embed directly in-process with zero Docker/JVM/server ops—the entire database (all branches, history, docs, graph, search indexes) is a **single portable `.bdb` file**.
3. **RAG / ML & Backend Engineers** *(reproducible dataset versioning, A/B chunking experiments, instant test isolation)*
   - Version knowledge bases like Git repositories: branch `rag-exp-v2` from `main`, compare exact document diffs, evaluate, and merge or discard in milliseconds.

### Explicit Non-Goals (Focused Scope)
BranchDB aims to be for **embedded AI multi-model & branchable state** what **SQLite** is for embedded OLTP and **DuckDB** is for embedded OLAP:
- **Not** a PB-scale distributed cluster warehouse / ELK log platform (use ClickHouse, Apache Doris, GreptimeDB, or Elasticsearch).
- **Not** a multi-region distributed banking OLTP cluster (use PostgreSQL, TiDB, or OceanBase).

---

## Why BranchDB?

| Capability | SQLite / Turso | SurrealDB | Qdrant / Meilisearch | **BranchDB** |
| :--- | :---: | :---: | :---: | :---: |
| Single-file embedded (Zero-Ops) | ✅ | ⚠️ Heavy | ❌ Server | ✅ |
| ACID transactions across all models | ✅ (SQL only) | ✅ | ❌ | ✅ |
| O(1) CoW Branching + O(Δ) Diff + 3-Way Merge | ❌ | ❌ | ❌ | ✅ |
| Documents + Property Graph + BM25 (EN & CJK) | ❌ | ⚠️ Custom QL | Partial | ✅ |
| Transactional Vector + GraphRAG Fusion | ❌ | ⚠️ | Partial | ✅ |
| Permissive OSI License (MIT / Apache-2.0) | ✅ | ❌ BSL-1.1 | Mixed | ✅ |

---

## Architecture & Workspace Layout

```text
branchdb/
├── .github/workflows/ci.yml # Cross-platform CI (Linux / Windows / macOS)
├── crates/
│   ├── branchdb-storage/    # M1 & M4: Single-file CoW B+Tree, Dual Meta Pages, CRC32C WAL, MVCC, Branch/Diff/Merge/GC
│   ├── branchdb-core/       # M2, M3 & M5: Documents, Secondary Indexes, Property Graph, BM25, CoW HNSW, GraphRAG, Semantic Diff/Merge & Hybrid SQL
│   ├── branchdb-mcp/        # M4 & M5: Native MCP Server (stdio JSON-RPC 2.0) exposing 15 AI Agent tools
│   └── branchdb-cli/        # Git-like CLI for KV, Branching, Documents, Full-Text, Vector, Hybrid & SQL queries
├── demos/
│   └── web/                 # Live Interactive Web Studio (Commit DAG, GraphRAG, Semantic Diff, Hybrid SQL, Auto-Play)
└── bindings/
    └── python/              # M5: PyO3 + maturin Python extension (`import branchdb`)
```

---

## Documentation

- **[Architecture Design](docs/ARCHITECTURE.md)** — Single-file CoW storage layout, dual Meta Page crash recovery, unified multi-model keyspace, and O(Δ) structural-sharing diff.
- **[Development Roadmap & Plan](docs/ROADMAP.md)** — Detailed Milestone 1–5 engineering plan, task checklist, and acceptance criteria.
- **[AI Agent MCP Server Guide](docs/MCP_GUIDE.md)** — Connect `branchdb-mcp` directly to Claude Code, Gemini CLI, and Cursor.
- **[Hands-on Demos](demos/README.md)** — Python multi-agent parallel-memory script & Claude Code / Cursor MCP starter kit (one-command setup, prompts, end-to-end smoke test).

## Roadmap

- [x] **M1 (`branchdb-storage`)**: Single-file 4 KiB page manager, CRC32C checksums, crash-safe Dual Meta Page commits, CoW B+Tree + overflow pages, MVCC snapshots & time travel, O(1) branching, O(Δ) structural-sharing diff, 3-way merge, reachability GC.
- [x] **M2 (`branchdb-core`)**: Schema-less JSON/CBOR-like Document Store, order-preserving scalar secondary indexes, Property Graph (Out/In adjacency + BFS k-hop traversal), zero-dictionary CJK + English tokenizer, and transactional BM25 full-text search.
- [x] **M3 (`branchdb-core` + `branchdb-cli`)**: Vector storage (F32 / SQ8), 4-way unrolled distance kernels (Cosine/Dot/L2), persistent transactional HNSW inside CoW B+Tree pages (`Recall@10 >= 0.95`), and 4-Model Hybrid Search (`Filter + BM25 + HNSW + GraphRAG + RRF`).
- [x] **M4 (`branchdb-mcp` + WAL + Benchmarks)**: Native MCP Server (13 AI Agent tools over stdio JSON-RPC 2.0), append-only CRC32C WAL with torn-tail recovery & checkpointing, and reproducible release benchmark suite (`cargo run --release --example bench -p branchdb-core`).
- [x] **M5 (`sql.rs` + `bindings/python` + CI)**: Branch-Aware Hybrid SQL (`FROM coll@branch`, `@#commit`, `MATCH`, `NEAR`, `WITH GRAPH`), PyO3 Python bindings (`bindings/python`), and cross-platform GitHub Actions CI.

---

## Quick Start

```powershell
cargo test --workspace
cargo run --release --example bench -p branchdb-core
```

### Measured Local Benchmarks (`--release`, single-file `.bdb`)

| Operation | Result |
| :--- | :--- |
| O(1) Zero-Copy Branch Creation | **64.4 µs** (0 bytes copied) |
| O(Δ) Structural-Sharing Diff (5 / 10,000 keys) | **358.6 µs** (18 pages visited, 317 subtrees skipped) |
| CoW B+Tree Bulk Write / Point Get (10k keys) | **18.9k keys/s** write · **27.1k gets/s** read |
| CJK + English BM25 Full-Text Search (1k docs) | **1.08 ms / query** |
| Persistent CoW HNSW Search (1k × 64d SQ8) | **25.0 ms / query** · **Recall@10 = 99.7%** |
| 4-Model GraphRAG Hybrid Search (RRF) | **31.7 ms / query** |

### Multi-Model + Branching CLI Demo

```powershell
# 1. Initialize a single-file database
cargo run -p branchdb-cli -- init demo.bdb

# 2. Store documents with automatic BM25 full-text & secondary indexing
cargo run -p branchdb-cli -- doc-put demo.bdb notes n1 '{"title":"BranchDB 内核","body":"基于写时复制 B+Tree 实现零拷贝分支与多模检索","score":95}' --fts title,body --index score
cargo run -p branchdb-cli -- doc-put demo.bdb notes n2 '{"title":"Agent Memory","body":"GraphRAG combines vector, BM25 full-text, and knowledge graph traversal","score":88}' --fts title,body --index score

# 3. Link graph edges & run k-hop traversal
cargo run -p branchdb-cli -- edge-put demo.bdb n2 references n1 --weight 0.9
cargo run -p branchdb-cli -- graph-bfs demo.bdb n2 --hops 2 --dir out

# 4. Run CJK / English BM25 full-text search
cargo run -p branchdb-cli -- doc-search demo.bdb notes body "零拷贝分支"

# 5. Query with Branch-Aware Hybrid SQL (Documents + BM25 + HNSW + GraphRAG in one query!)
cargo run -p branchdb-cli -- sql demo.bdb "SELECT id, title FROM notes@main WHERE body MATCH '零拷贝分支' WITH GRAPH(hops=1) LIMIT 5"

# 6. Zero-copy branch for an AI agent experiment, diff, and merge (or rollback!)
cargo run -p branchdb-cli -- branch demo.bdb create agent-exp --from main
cargo run -p branchdb-cli -- doc-put demo.bdb notes n3 '{"title":"Agent Draft","body":"Experimental memory written on isolated branch","score":70}' --branch agent-exp --fts title,body --index score
cargo run -p branchdb-cli -- diff demo.bdb main agent-exp
cargo run -p branchdb-cli -- merge demo.bdb agent-exp main
```

---

## License

Dual-licensed under either of:

- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))
- **MIT License** ([LICENSE-MIT](LICENSE-MIT))

at your option. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in BranchDB shall be dual-licensed as above, without any additional terms or conditions.
