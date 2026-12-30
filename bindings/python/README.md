# BranchDB Python Bindings

Python bindings (PyO3 + `abi3-py39`) for **BranchDB** — a single-file, zero-copy branchable, AI-Native multi-model embedded database (Documents + Scalar Indexes + Property Graph + CJK/EN BM25 + CoW HNSW Vectors + Branch-Aware Hybrid SQL).

## Local Build

```bash
cd bindings/python
maturin develop --release
python examples/agent_memory.py
```

## Key APIs

- **Documents & Indexes**: `put_doc(coll, id, dict_or_json, branch=..., fts_fields=..., indexed_fields=..., vector_field=...)`, `get_doc(..., commit_id=...)`, `delete_doc(...)`, `list_docs(...)`
- **Search & Hybrid SQL**: `search_text(...)`, `search_vector(...)`, `hybrid_search(...)`, `query_sql(...)`
- **Property Graph**: `put_edge(...)`, `delete_edge(...)`, `neighbors(...)`, `traverse_bfs(...)`
- **Git-like Branching**: `create_branch(...)`, `create_branch_at_commit(...)`, `delete_branch(...)`, `reset_branch(...)`, `list_branches()`, `log(...)`, `diff_branches(...)`, `diff_commits(...)`, `merge(...)`
- **Storage Ops**: `set_wal_mode(...)`, `checkpoint()`, `gc()`, `stats()`
