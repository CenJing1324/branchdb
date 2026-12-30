"""
BranchDB MCP 冒烟测试: 不依赖 Claude/Cursor, 直接以 stdio JSON-RPC 2.0
驱动 branchdb-mcp 走完一整套多 Agent 工作流, 验证 MCP 实战包可用。

运行:
    python demos/mcp_starter/smoke_test.py [--binary PATH] [--db PATH]
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_BIN_NAME = "branchdb-mcp.exe" if os.name == "nt" else "branchdb-mcp"
DEFAULT_BIN = REPO_ROOT / "target" / "release" / _BIN_NAME


class McpClient:
    """按行读写 stdio JSON-RPC 2.0 的最小 MCP 客户端。"""

    def __init__(self, binary: str, db_path: str):
        self.proc = subprocess.Popen(
            [binary, db_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.next_id = 0

    def rpc(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        req = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            req["params"] = params
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"server died: {self.proc.stderr.read()}")
        resp = json.loads(line)
        assert resp["id"] == self.next_id, resp
        if "error" in resp:
            raise RuntimeError(f"{method}: {resp['error']}")
        return resp["result"]

    def notify(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def tool(self, name: str, arguments: dict, expect_error: bool = False) -> dict:
        result = self.rpc("tools/call", {"name": name, "arguments": arguments})
        text = result["content"][0]["text"]
        if result.get("isError"):
            if expect_error:
                return {"error": text}
            raise RuntimeError(f"tool {name} failed: {text}")
        assert not expect_error, f"tool {name} 应当报错却成功了"
        return json.loads(text)

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)  # 退出时服务端会自动 checkpoint WAL


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", default=str(DEFAULT_BIN))
    parser.add_argument("--db", default=os.path.join(
        tempfile.gettempdir(), "branchdb_mcp_smoke.bdb"))
    args = parser.parse_args()

    if not os.path.isfile(args.binary):
        raise SystemExit(
            f"未找到 branchdb-mcp 可执行文件: {args.binary}\n"
            "请先执行: cargo build --release -p branchdb-mcp  (或运行 ./demos/mcp_starter/setup.sh)"
        )

    for suffix in ("", "-wal"):
        if os.path.exists(args.db + suffix):
            os.remove(args.db + suffix)

    c = McpClient(args.binary, args.db)
    try:
        info = c.rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {}, "clientInfo": {"name": "smoke-test", "version": "0"},
        })
        print("1. initialize:", info["serverInfo"])
        c.notify("notifications/initialized")

        tools = c.rpc("tools/list")["tools"]
        assert len(tools) == 15, f"期望 15 个工具, 实际 {len(tools)}"
        print(f"2. tools/list: {len(tools)} 个工具")

        seed = c.tool("memory_put", {
            "collection": "memories", "doc_id": "k1",
            "document": {"title": "CoW 内核", "status": "verified",
                         "body": "零拷贝分支基于写时复制 B+Tree",
                         "emb": [1.0, 0.0, 0.0, 0.0]},
            "fts_fields": ["body"], "indexed_fields": ["status"],
            "vector_field": "emb", "message": "seed k1",
        })
        print("3. memory_put(seed):", seed["commit_id"])

        br = c.tool("branch_create", {"name": "agent-task-42", "from": "main"})
        assert br["bytes_copied"] == 0
        print("4. branch_create: 0 字节拷贝")

        c.tool("memory_put", {
            "collection": "memories", "doc_id": "r1",
            "document": {"title": "新发现", "status": "verified",
                         "body": "Agent 在隔离分支上发现 HNSW 持久化技巧",
                         "emb": [0.0, 1.0, 0.0, 0.0]},
            "branch": "agent-task-42", "message": "agent discovery",
        })
        c.tool("graph_link", {"src": "r1", "label": "cites", "dst": "k1",
                              "branch": "agent-task-42"})
        print("5. 分支上写入文档 + 图谱边")

        hits = c.tool("memory_hybrid_search", {
            "collection": "memories",
            "fts_field": "body", "query": "HNSW 持久化",
            "vector_field": "emb", "query_vector": [0.0, 1.0, 0.0, 0.0],
            "filter_field": "status", "filter_eq": "verified",
            "graph_hops": 1, "branch": "agent-task-42",
        })
        assert hits["count"] >= 2
        assert hits["hits"][0]["vector_score"] is not None
        print(f"6. memory_hybrid_search (4-Model): {hits['count']} 条命中")

        diff = c.tool("branch_diff", {"from_branch": "main", "to_branch": "agent-task-42"})
        assert diff["total_changes"] == 2
        print(f"7. branch_diff: {diff['total_changes']} 处语义变更")

        merged = c.tool("branch_merge", {"source_branch": "agent-task-42",
                                         "target_branch": "main"})
        print("8. branch_merge:", merged["status"])

        rows = c.tool("memory_sql", {
            "sql": "SELECT id, title FROM memories@main WHERE body MATCH '零拷贝分支' LIMIT 5",
        })
        assert rows["count"] >= 1
        print(f"9. memory_sql: {rows['count']} 行")

        # 冲突路径: 两个分支改同一文档, fail 报错, source 解决
        c.tool("branch_create", {"name": "edit-a"})
        c.tool("branch_create", {"name": "edit-b"})
        for name, title in (("edit-a", "标题A"), ("edit-b", "标题B")):
            c.tool("memory_put", {
                "collection": "memories", "doc_id": "k1",
                "document": {"title": title, "status": "verified",
                             "body": "零拷贝分支基于写时复制 B+Tree",
                             "emb": [1.0, 0.0, 0.0, 0.0]},
                "branch": name,
            })
        c.tool("branch_merge", {"source_branch": "edit-a"})
        err = c.tool("branch_merge", {"source_branch": "edit-b"}, expect_error=True)
        assert "conflict" in err["error"]
        c.tool("branch_merge", {"source_branch": "edit-b", "strategy": "source"})
        print("10. 冲突检测 + source 策略解决: OK")

        # 删分支 + GC 路径
        c.tool("branch_create", {"name": "bad-exp"})
        c.tool("memory_put", {
            "collection": "memories", "doc_id": "halluc",
            "document": {"title": "幻觉"}, "branch": "bad-exp",
        })
        deleted = c.tool("branch_delete", {"name": "bad-exp", "gc": True})
        assert deleted["status"] == "deleted"
        assert c.tool("memory_get", {"collection": "memories", "doc_id": "halluc"})["found"] is False
        print(f"11. branch_delete(bad-exp): 已删除并回收 {deleted['reclaimed_pages']} 页")

        # 回滚路径: main 误写 -> branch_rollback
        head = c.tool("branch_log", {"branch": "main", "limit": 1})["commits"][0]["id"]
        c.tool("memory_put", {"collection": "memories", "doc_id": "junk",
                              "document": {"title": "误写入"}})
        c.tool("branch_rollback", {"branch": "main", "commit_id": head})
        got = c.tool("memory_get", {"collection": "memories", "doc_id": "junk"})
        assert got["found"] is False
        print(f"12. branch_rollback 到 {head}: 误写入已消失")

        branches = c.tool("branch_list", {})["branches"]
        names = [b["name"] for b in branches]
        assert "bad-exp" not in names
        print("13. branch_list:", names)
    finally:
        c.close()
    print("\nMCP 冒烟测试全部通过 ✔")


if __name__ == "__main__":
    main()
