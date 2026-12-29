# BranchDB

> **SQLite + Git Branching + Hybrid Search for AI Agents** — written in pure Rust (`#![forbid(unsafe_code)]`, MIT / Apache-2.0).

BranchDB is an **AI-Native, single-file, zero-copy branchable multi-model embedded database**.
Documents, scalar indexes, property graphs, BM25 full-text indexes, and (in M3) vector indexes all live inside a **single Copy-on-Write ACID storage kernel**, so every `branch`, `commit`, `diff`, `merge`, and `rollback` is atomic across every data model.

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
├── crates/
│   ├── branchdb-storage/   # M1: Single-file CoW B+Tree, Dual Meta Pages, CRC32C, MVCC, Branch/Diff/Merge/GC
│   ├── branchdb-core/      # M2: Document Store, Secondary Indexes, Property Graph, CJK/EN BM25 FTS, Filter Pushdown
│   └── branchdb-cli/       # Git-like CLI for KV, Branching, Documents, Full-Text Search, and Graph Traversal
```

---

## Documentation

- **[Architecture Design](docs/ARCHITECTURE.md)** — Single-file CoW storage layout, dual Meta Page crash recovery, unified multi-model keyspace, and O(Δ) structural-sharing diff.
- **[Development Roadmap & Plan](docs/ROADMAP.md)** — Detailed Milestone 1–5 engineering plan, task checklist, and acceptance criteria.

## Roadmap

- [x] **M1 (`branchdb-storage`)**: Single-file 4 KiB page manager, CRC32C checksums, crash-safe Dual Meta Page commits, CoW B+Tree + overflow pages, MVCC snapshots & time travel, O(1) branching, O(Δ) structural-sharing diff, 3-way merge, reachability GC.
- [x] **M2 (`branchdb-core`)**: Schema-less JSON/CBOR-like Document Store, order-preserving scalar secondary indexes, Property Graph (Out/In adjacency + BFS k-hop traversal), zero-dictionary CJK + English tokenizer, and transactional BM25 full-text search.
- [x] **M3 (`branchdb-core` + `branchdb-cli`)**: Vector storage (F32 / SQ8), 4-way unrolled distance kernels (Cosine/Dot/L2), persistent transactional HNSW inside CoW B+Tree pages (`Recall@10 >= 0.95`), and 4-Model Hybrid Search (`Filter + BM25 + HNSW + GraphRAG + RRF`).
- [ ] **M4**: Native MCP Server (`branchdb-mcp`) for AI Agents + Group-Commit WAL + Benchmarks.
- [ ] **M5**: Python bindings via PyO3 (`pip install branchdb`) + lightweight SQL query layer.

---

## Quick Start

```powershell
cargo test --workspace
```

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

# 5. Zero-copy branch for an AI agent experiment, diff, and merge (or rollback!)
cargo run -p branchdb-cli -- branch demo.bdb create agent-exp --from main
cargo run -p branchdb-cli -- doc-put demo.bdb notes n3 '{"title":"Agent Draft","body":"Experimental memory written on isolated branch","score":70}' --branch agent-exp --fts title,body --index score
cargo run -p branchdb-cli -- diff demo.bdb main agent-exp
cargo run -p branchdb-cli -- merge demo.bdb agent-exp main
```
