# BranchDB

> **SQLite + Git Branching + Hybrid Search for AI Agents** — written in pure Rust (`#![forbid(unsafe_code)]`).

BranchDB is an AI-Native, single-file, zero-copy branchable multi-model embedded database designed so that documents, property graphs, BM25 full-text indexes, and vector indexes share a **single Copy-on-Write ACID storage kernel**.

## Current Status: Milestone 1 (`branchdb-storage` + `branchdb-cli`)

- [x] **Single-File Fixed-Size Page Manager** (`4 KiB` pages, CRC32C Castagnoli checksums on every page)
- [x] **Crash-Safe Dual Meta Page Ping-Pong Commits** (shadow paging with automatic fallback on torn writes)
- [x] **Persistent Copy-on-Write (CoW) B+Tree** (inline values + chained overflow pages up to 16 MiB, byte-balanced splits, sibling leaf merge on delete, ordered range scans)
- [x] **Lock-Free MVCC Snapshots & Time Travel** (`snapshot(branch)` / `snapshot_at_commit(id)`)
- [x] **O(1) Zero-Copy Branching & Rollback** (`create_branch`, `reset_branch`, `delete_branch`)
- [x] **O(Δ) Structural-Sharing Diff** (skips identical `PageId` subtrees in O(1) without reading disk)
- [x] **3-Way Merge** (LCA commit DAG discovery, O(1) fast-forward, conflict detection & resolution strategies, 2-parent merge commits)
- [x] **Reachability Page GC** (prunes orphan commits and reclaims unreachable pages into the FreeList for reuse)

## Quick Start

```powershell
cargo test --workspace

# Try the Git-like database CLI
cargo run -p branchdb-cli -- init demo.bdb
cargo run -p branchdb-cli -- put demo.bdb user:1 "Alice" -m "add Alice"
cargo run -p branchdb-cli -- branch demo.bdb create agent-exp --from main
cargo run -p branchdb-cli -- put demo.bdb user:1 "Alice (edited by agent)" --branch agent-exp
cargo run -p branchdb-cli -- diff demo.bdb main agent-exp
cargo run -p branchdb-cli -- merge demo.bdb agent-exp main
cargo run -p branchdb-cli -- log demo.bdb --branch main
```

## Roadmap

- **M1**: Single-File CoW B+Tree & Git-like Branching Engine *(Done)*
- **M2**: Document Store + Property Graph + CJK/EN BM25 Full-Text Index
- **M3**: Vector Search (SQ8 + Persistent HNSW) & Hybrid Fusion (RRF + GraphRAG)
- **M4**: Native MCP Server for AI Agents & Group-Commit WAL
- **M5**: Python Bindings (PyO3) & Benchmark Suite
