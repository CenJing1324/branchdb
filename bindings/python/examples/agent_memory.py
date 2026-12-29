"""
BranchDB Python Quickstart: Zero-Copy Branching + 4-Model GraphRAG Hybrid SQL.

Build locally with:
    pip install maturin
    cd bindings/python && maturin develop --release
    python examples/agent_memory.py
"""
import json
import branchdb

db = branchdb.BranchDb.open("agent_demo.bdb")
db.set_wal_mode(True)

# 1. Seed production knowledge on `main`
db.put_doc(
    "memories",
    "m1",
    json.dumps({
        "title": "CoW Storage",
        "status": "active",
        "body": "BranchDB 零拷贝分支与写时复制 B+Tree",
        "emb": [1.0, 0.0, 0.0, 0.0],
    }),
    fts_fields=["body"],
    indexed_fields=["status"],
    vector_field="emb",
)

# 2. Spin up an isolated O(1) branch for an AI Agent experiment
db.create_branch("agent-exp", "main")
db.put_doc(
    "memories",
    "m2",
    json.dumps({
        "title": "Agent Finding",
        "status": "active",
        "body": "GraphRAG appendix discovered by agent",
        "emb": [0.0, 0.0, 0.0, 1.0],
    }),
    branch="agent-exp",
    fts_fields=["body"],
    vector_field="emb",
)
db.put_edge("m1", "cites", "m2", weight=1.0, branch="agent-exp")

# 3. Run 4-Model GraphRAG Hybrid SQL on `agent-exp`
rows = db.query_sql(
    "SELECT id, title FROM memories@agent-exp "
    "WHERE status = 'active' AND body MATCH '零拷贝分支' AND emb NEAR [1.0, 0.0, 0.0, 0.0] "
    "WITH GRAPH(hops=1, label='cites', dir='out') LIMIT 5"
)
print("Hybrid SQL on agent-exp:", rows)

# 4. Merge approved experiment back into `main`
print("Merge result:", db.merge("agent-exp", "main"))
db.checkpoint()
