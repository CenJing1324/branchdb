"""
BranchDB Python Quickstart:
Parallel AI Agents + Semantic Diff + Conflict-Free 3-Way Merge + 4-Model GraphRAG SQL.

Build locally with:
    cd bindings/python && maturin develop --release
    python examples/agent_memory.py
"""
import os
import tempfile
import branchdb

db_path = os.path.join(tempfile.gettempdir(), "branchdb_py_agent_demo.bdb")
for suffix in ("", "-wal"):
    if os.path.exists(db_path + suffix):
        os.remove(db_path + suffix)

db = branchdb.BranchDb.open(db_path)
db.set_wal_mode(True)

# 1. Seed production knowledge on `main` (accepts native Python dict directly!)
c_base = db.put_doc(
    "memories",
    "m1",
    {
        "title": "CoW Storage",
        "status": "active",
        "body": "BranchDB 零拷贝分支与写时复制 B+Tree",
        "emb": [1.0, 0.0, 0.0, 0.0],
    },
    fts_fields=["body"],
    indexed_fields=["status"],
    vector_field="emb",
    message="seed base knowledge",
)

# 2. Spin up TWO parallel O(1) branches for concurrent AI agents
db.create_branch("agent-researcher", "main")
db.create_branch("agent-reviewer", "main")

db.put_doc(
    "memories",
    "m2",
    {
        "title": "GraphRAG Finding",
        "status": "active",
        "body": "GraphRAG appendix discovered by researcher agent",
        "emb": [0.0, 1.0, 0.0, 0.0],
    },
    branch="agent-researcher",
    message="researcher adds m2",
)
db.put_edge("m1", "cites", "m2", weight=1.0, branch="agent-researcher")

db.put_doc(
    "memories",
    "m3",
    {
        "title": "Benchmark Note",
        "status": "active",
        "body": "并行智能体无冲突合并验证通过",
        "emb": [0.0, 0.0, 1.0, 0.0],
    },
    branch="agent-reviewer",
    message="reviewer adds m3",
)
db.put_edge("m1", "verified_by", "m3", weight=0.95, branch="agent-reviewer")

# 3. Inspect human/LLM-readable O(Δ) semantic diff before merging
diff = db.diff_branches("main", "agent-researcher")
print(
    f"Semantic diff (main -> agent-researcher): "
    f"{diff['total_changes']} semantic change(s), "
    f"{diff['index_key_changes']} derived index key(s) filtered"
)
for line in diff["changes"]:
    print(" ", line)

# 4. Merge BOTH parallel agent branches into `main` without derived-index conflicts!
print("Merge agent-researcher:", db.merge("agent-researcher", "main"))
print("Merge agent-reviewer:  ", db.merge("agent-reviewer", "main"))

# 5. Run 4-Model GraphRAG Hybrid SQL on merged `main`
rows = db.query_sql(
    "SELECT id, title FROM memories@main "
    "WHERE status = 'active' AND body MATCH '零拷贝分支' AND emb NEAR [1.0, 0.0, 0.0, 0.0] "
    "WITH GRAPH(hops=1, dir='out') LIMIT 5"
)
print("Hybrid SQL on merged main:", rows)

# 6. Time-travel back to `c_base` before either agent ran
print("Docs at base commit:", len(db.list_docs("memories", commit_id=c_base)))
print("Docs on main head:  ", len(db.list_docs("memories", branch="main")))
print("Graph BFS from m1:  ", db.traverse_bfs("m1", max_hops=1, direction="out"))

db.checkpoint()
print("Stats:", db.stats())
