"""
BranchDB Python 多 Agent 实战: 三个 Agent 并行共享一个单文件记忆库。

场景: 一个 AI 研究团队共用 team_memory.bdb
  - agent-researcher : 检索并写入新发现 (文档 + 图谱引用边)
  - agent-fact-checker: 校验旧知识, 把 draft 升级为 verified
  - agent-intern     : 产生幻觉、误删核心知识 -> 演示分支隔离, main 零污染

覆盖能力: O(1) 零拷贝分支 / 多线程并发安全写入 / O(delta) 语义 diff 评审 /
          3-way 合并 / 4 模型 GraphRAG 混合检索 / Branch-Aware SQL /
          冲突检测与解决 / O(1) 回滚 / 时间旅行

运行:
    cd bindings/python && maturin develop --release
    python demos/python_multi_agent/multi_agent_research.py [db_path]
"""

import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import branchdb

DB_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    tempfile.gettempdir(), "branchdb_multi_agent_demo.bdb"
)


def banner(title: str) -> None:
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")


def fresh_db() -> branchdb.BranchDb:
    for suffix in ("", "-wal"):
        if os.path.exists(DB_PATH + suffix):
            os.remove(DB_PATH + suffix)
    db = branchdb.BranchDb.open(DB_PATH)
    db.set_wal_mode(True)
    return db


# ---------------------------------------------------------------- 1. 种子知识
banner("1. 在 main 上写入团队基础知识 (BM25 + 标量索引 + HNSW 向量 + 图谱)")
db = fresh_db()

SEED = {
    "k1": {
        "title": "CoW 存储内核",
        "status": "verified",
        "topic": "storage",
        "body": "BranchDB 零拷贝分支基于写时复制 B+Tree, O(1) 创建分支不复制任何数据",
        "emb": [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "k2": {
        "title": "GraphRAG 混合检索",
        "status": "verified",
        "topic": "search",
        "body": "GraphRAG 融合向量检索 BM25 全文与知识图谱遍历",
        "emb": [0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    "k3": {
        "title": "CJK 分词器",
        "status": "draft",
        "topic": "search",
        "body": "零词典中英文分词器支撑 BM25 全文检索",
        "emb": [0.0, 0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
}

for doc_id, doc in SEED.items():
    base_commit = db.put_doc(
        "memories", doc_id, doc,
        fts_fields=["body"], indexed_fields=["status", "topic"],
        vector_field="emb", message=f"seed {doc_id}",
    )
db.put_edge("k1", "related_to", "k2", weight=0.9)
base_commit = db.put_edge("k2", "related_to", "k3", weight=0.8)
print(f"种子完成, base_commit = {base_commit}, main 文档数 = {len(db.list_docs('memories'))}")

# ------------------------------------------------------- 2. O(1) 零拷贝开分支
banner("2. 为三个 Agent 各开一条隔离分支 (O(1), 0 字节拷贝)")
t0 = time.perf_counter()
for name in ("agent-researcher", "agent-fact-checker", "agent-intern"):
    db.create_branch(name, "main")
elapsed_us = (time.perf_counter() - t0) * 1e6
print(f"3 条分支创建耗时 {elapsed_us:.1f} us (含 fsync 持久化, 0 bytes copied), 当前分支: {[b for b, _ in db.list_branches()]}")


# ------------------------------------------- 3. 三个 Agent 多线程并发安全写入
def researcher() -> str:
    """发现新知识: 写入文档并挂图谱引用边。"""
    time.sleep(0.02)  # 模拟 LLM 思考
    db.put_doc("memories", "r1", {
        "title": "HNSW 持久化发现", "status": "verified", "topic": "vector",
        "body": "持久化 CoW HNSW 索引直接活在 B+Tree 页内, Recall@10 达到 99.7%",
        "emb": [0.15, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }, branch="agent-researcher", message="researcher: HNSW finding")
    db.put_doc("memories", "r2", {
        "title": "WAL 恢复笔记", "status": "verified", "topic": "storage",
        "body": "CRC32C WAL 支持断尾恢复与检查点, 崩溃后自动修复",
        "emb": [0.85, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }, branch="agent-researcher", message="researcher: WAL note")
    db.put_edge("r1", "cites", "k2", branch="agent-researcher")
    db.put_edge("r2", "cites", "k1", branch="agent-researcher")
    return "researcher: +2 文档 +2 引用边"


def fact_checker() -> str:
    """校验旧知识: draft -> verified, 并产出校验报告。"""
    time.sleep(0.02)
    checked = dict(SEED["k3"], status="verified")
    db.put_doc("memories", "k3", checked,
               branch="agent-fact-checker", message="fact-checker: verify k3")
    db.put_doc("memories", "fc1", {
        "title": "事实核查报告", "status": "verified", "topic": "review",
        "body": "校验通过: CJK 分词与 BM25 打分结果一致",
        "emb": [0.0, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
    }, branch="agent-fact-checker", message="fact-checker: report")
    db.put_edge("fc1", "verifies", "k3", branch="agent-fact-checker")
    return "fact-checker: k3 升级 verified, +1 报告"


def intern() -> str:
    """危险操作: 写入幻觉结论, 还误删了核心知识 k1 (只发生在自己分支!)。"""
    time.sleep(0.02)
    db.put_doc("memories", "bad1", {
        "title": "幻觉结论", "status": "verified", "topic": "storage",
        "body": "BranchDB 必须部署分布式集群才能运行 (错误结论, 纯属幻觉)",
        "emb": [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }, branch="agent-intern", message="intern: hallucination")
    db.delete_doc("memories", "k1", branch="agent-intern", message="intern: oops")
    return "intern: +1 幻觉文档, 误删 k1"


banner("3. ThreadPoolExecutor 并发运行三个 Agent (各写各的隔离分支)")
with ThreadPoolExecutor(max_workers=3) as pool:
    for summary in pool.map(lambda f: f(), (researcher, fact_checker, intern)):
        print(" ", summary)

# --------------------------------------------------------- 4. 验证分支隔离
banner("4. 隔离性验证: intern 的破坏没有泄漏到 main")
assert db.get_doc("memories", "k1") is not None, "main 上的 k1 必须完好"
assert db.get_doc("memories", "k1", branch="agent-intern") is None
assert db.get_doc("memories", "bad1") is None, "幻觉文档不能出现在 main"
assert len(db.list_docs("memories")) == 3
print("main 仍有 3 篇文档, k1 完好; intern 分支上 k1 已被删 -> 隔离生效")

# ------------------------------------------------------- 5. 语义 diff 评审
banner("5. 合并前评审: O(delta) 语义 diff (自动过滤派生索引键)")
for name in ("agent-researcher", "agent-fact-checker", "agent-intern"):
    diff = db.diff_branches("main", name)
    print(f"\nmain -> {name}: {diff['total_changes']} 处语义变更, "
          f"{diff['index_key_changes']} 个派生索引键被过滤")
    for line in diff["changes"][:6]:
        print("  ", line)

# ------------------------------------------------- 6. 合并优秀分支, 丢弃坏分支
banner("6. 合并 researcher / fact-checker, 直接丢弃 intern 分支")
print("merge researcher:  ", db.merge("agent-researcher", "main"))
print("merge fact-checker:", db.merge("agent-fact-checker", "main"))
db.delete_branch("agent-intern")
assert len(db.list_docs("memories")) == 6
assert db.get_doc("memories", "k1") is not None
assert json.loads(db.get_doc("memories", "k3"))["status"] == "verified"
print("main 现有 6 篇文档; intern 分支连同幻觉一起被删除, main 零污染")

# --------------------------------------------------- 7. GraphRAG 混合检索
banner("7. 合并后的 main 上做 4 模型混合检索 + Branch-Aware SQL")
hits = db.hybrid_search(
    "memories", fts_field="body", query="零拷贝分支",
    vector_field="emb", query_vector=[0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    graph_hops=1, filter_field="status", filter_eq="verified", limit=5,
)
assert hits, "混合检索应至少命中 k1"
for doc_id, score, raw in hits:
    print(f"  {doc_id:<6} score={score:.4f}  {json.loads(raw)['title']}")

rows = db.query_sql(
    "SELECT id, title FROM memories@main "
    "WHERE status = 'verified' AND body MATCH '零拷贝分支' "
    "AND emb NEAR [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] "
    "WITH GRAPH(hops=1, dir='out') LIMIT 5"
)
assert rows, "SQL 应至少命中 k1"
print("SQL 结果:", rows)

# --------------------------------------------------- 8. 冲突检测与策略解决
banner("8. 两个 Agent 改同一文档: fail 策略报冲突, source 策略解决")
db.create_branch("editor-a", "main")
db.create_branch("editor-b", "main")
db.put_doc("memories", "k1", dict(SEED["k1"], title="CoW 存储内核 (A 版)"),
           branch="editor-a", message="editor-a edits k1")
db.put_doc("memories", "k1", dict(SEED["k1"], title="CoW 存储内核 (B 版)"),
           branch="editor-b", message="editor-b edits k1")
print("merge editor-a:", db.merge("editor-a", "main"))
try:
    db.merge("editor-b", "main", strategy="fail")
    raise AssertionError("应当抛出合并冲突")
except RuntimeError as e:
    print("预期冲突:", e)
print("改用 source 策略:", db.merge("editor-b", "main", strategy="source"))
assert json.loads(db.get_doc("memories", "k1"))["title"] == "CoW 存储内核 (B 版)"
db.delete_branch("editor-a")
db.delete_branch("editor-b")

# ------------------------------------------------------- 9. O(1) 回滚误操作
banner("9. main 上出现误写 -> reset_branch 一键回滚")
head = dict(db.list_branches())["main"]
db.put_doc("memories", "junk", {"title": "误写入的垃圾"}, message="accident")
assert db.get_doc("memories", "junk") is not None
db.reset_branch("main", head)
assert db.get_doc("memories", "junk") is None
print(f"main 已回滚到 commit {head}, 垃圾文档消失")

# ------------------------------------------------------------- 10. 时间旅行
banner("10. 时间旅行: 对比 base 提交与当前 head")
print("base 提交文档数:", len(db.list_docs("memories", commit_id=base_commit)))
print("当前 head 文档数:", len(db.list_docs("memories")))
print("k1 出边 2-hop 图谱:",
      [(n["node_id"], n["depth"]) for n in db.traverse_bfs("k1", max_hops=2, direction="out")])

# ------------------------------------------------------------- 11. 收尾统计
banner("11. GC / checkpoint / 统计")
db.checkpoint()
print("gc:", db.gc())
print("stats:", db.stats())
print(f"\n全部断言通过 ✔  数据库文件: {DB_PATH}")
