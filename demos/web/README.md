# BranchDB Interactive Web Studio

A zero-dependency local interactive web studio backed by the **real Rust BranchDB engine** (via PyO3 `branchdb`).

## What You Can Try Live

1. **Single-File 4-Model Seed (`main`)**: Documents + Scalar Secondary Indexes + Property Graph + CJK/EN BM25 + SQ8 CoW HNSW inside one `.bdb` file.
2. **O(1) Zero-Copy Multi-Agent Fork**: Spawn 3 isolated agent branches (`agent-sre`, `agent-perf`, `agent-hallucinator`) in microseconds with **0 bytes copied**.
3. **Parallel Agent Execution**: Watch `agent-hallucinator` corrupt a production doc (`svc-auth`) on its isolated branch while `main` stays 100% untouched.
4. **O(Δ) Semantic Diff & Discard**: Review exact field-level diffs (with derived index noise automatically filtered out), discard the bad branch, and reclaim pages with `gc()`.
5. **Conflict-Free 3-Way Semantic Merge**: Merge BOTH `agent-sre` (Fast-Forward) and `agent-perf` (True 3-Way Merge) into `main` without BM25/HNSW index conflicts.
6. **Branch-Aware Hybrid SQL & Time-Travel**: Execute live `SELECT ... FROM memories@main WHERE ... MATCH ... NEAR [...] WITH GRAPH(hops=1)` queries and click any node in the Commit DAG to time-travel (`@#commit_id`).
7. **Auto-Play Guided Tour (`▶ 自动演示完整流程`)**: Automatically steps through the entire multi-agent lifecycle—ideal for live demos or recording GIFs/videos.

## Quick Run

```bash
# 1. Build the Python binding (once)
cd bindings/python && maturin develop --release && cd ../..

# 2. Launch the Interactive Web Studio
python demos/web/server.py --port 8765
# Open http://127.0.0.1:8765
```
