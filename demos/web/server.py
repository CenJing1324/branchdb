#!/usr/bin/env python3
"""
BranchDB Interactive Web Demo Studio — Backend Server.

Zero external Python dependencies: uses only Python stdlib + the compiled `branchdb`
PyO3 extension backed by a real single-file `.bdb` database.

Run:
    .venv/bin/python demos/web/server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import branchdb

HERE = Path(__file__).resolve().parent
INDEX_HTML = HERE / "index.html"

# Deterministic 8-dimensional semantic vectors (unit-normalized) for reproducible local HNSW demos:
# Dimensions conceptually encode:
#   [0: storage/db, 1: pool/conn, 2: latency/timeout, 3: cache/perf,
#    4: graph/rag, 5: auth/security, 6: dns/network, 7: rollback/branch]
TOPIC_VECTORS: dict[str, list[float]] = {
    "storage": [0.92, 0.15, 0.10, 0.25, 0.15, 0.05, 0.05, 0.20],
    "conn_pool": [0.25, 0.90, 0.35, 0.10, 0.05, 0.05, 0.05, 0.05],
    "timeout": [0.15, 0.60, 0.78, 0.05, 0.05, 0.05, 0.10, 0.05],
    "cache_perf": [0.35, 0.20, 0.30, 0.85, 0.10, 0.05, 0.05, 0.15],
    "auth": [0.05, 0.05, 0.10, 0.05, 0.05, 0.96, 0.15, 0.05],
    "dns_hallucination": [0.02, 0.05, 0.15, 0.02, 0.02, 0.35, 0.92, 0.02],
    "branch_rollback": [0.40, 0.05, 0.05, 0.25, 0.35, 0.05, 0.05, 0.80],
}


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [round(x / norm, 4) for x in vec]


def text_to_embedding(text: str) -> list[float]:
    """Lightweight deterministic keyword-to-8D semantic projection for live user queries."""
    lower = text.lower()
    acc = [0.05] * 8
    rules: list[tuple[list[str], list[float]]] = [
        (["storage", "btree", "cow", "存储", "文件", "磁盘", "页"], TOPIC_VECTORS["storage"]),
        (["pool", "connection", "leak", "连接池", "泄漏", "句柄"], TOPIC_VECTORS["conn_pool"]),
        (["timeout", "latency", "p99", "spike", "超时", "延迟", "抖动", "故障"], TOPIC_VECTORS["timeout"]),
        (["cache", "perf", "wal", "sq8", "缓存", "性能", "吞吐", "优化"], TOPIC_VECTORS["cache_perf"]),
        (["auth", "token", "security", "鉴权", "权限", "登录"], TOPIC_VECTORS["auth"]),
        (["dns", "network", "packet", "域名", "网络"], TOPIC_VECTORS["dns_hallucination"]),
        (["branch", "merge", "rollback", "diff", "分支", "合并", "回滚", "快照"], TOPIC_VECTORS["branch_rollback"]),
    ]
    matched = False
    for keywords, base in rules:
        if any(k in lower for k in keywords):
            matched = True
            for i in range(8):
                acc[i] += base[i]
    if not matched:
        acc = list(TOPIC_VECTORS["timeout"])
    return normalize(acc)


class DemoEngine:
    """Thread-safe wrapper around a live single-file BranchDB `.bdb` instance."""

    COLLECTION = "memories"

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.lock = threading.RLock()
        self.telemetry: list[dict[str, Any]] = []
        self.base_commit_id: int = 1
        self.db: branchdb.BranchDb = self._open_fresh()
        self.seed_scenario()

    def _open_fresh(self) -> branchdb.BranchDb:
        for suffix in ("", "-wal"):
            p = self.db_path + suffix
            if os.path.exists(p):
                os.remove(p)
        db = branchdb.BranchDb.open(self.db_path)
        db.set_wal_mode(True)
        return db

    def _record(self, action: str, detail: str, latency_us: float, kind: str = "info") -> None:
        self.telemetry.insert(
            0,
            {
                "ts": time.strftime("%H:%M:%S"),
                "action": action,
                "detail": detail,
                "latency_us": round(latency_us, 1),
                "kind": kind,
            },
        )
        if len(self.telemetry) > 40:
            self.telemetry = self.telemetry[:40]

    def seed_scenario(self) -> dict[str, Any]:
        with self.lock:
            self.telemetry.clear()
            self.db = self._open_fresh()

            t0 = time.perf_counter()
            docs = [
                (
                    "svc-gateway",
                    {
                        "title": "API Gateway 延迟告警 (P99=2.4s)",
                        "category": "incident",
                        "status": "active",
                        "confidence": 0.95,
                        "author": "system",
                        "body": "线上 API Gateway 出现 P99 延迟超时飙升，上游 checkout 请求频繁报 504 timeout，需要排查下游依赖瓶颈。",
                        "emb": normalize(TOPIC_VECTORS["timeout"]),
                    },
                ),
                (
                    "svc-checkout",
                    {
                        "title": "Checkout Service 核心交易服务",
                        "category": "service",
                        "status": "active",
                        "confidence": 0.92,
                        "author": "system",
                        "body": "Checkout service handles order creation and acquires DB sessions from pg-pool before calling auth-service.",
                        "emb": normalize(TOPIC_VECTORS["conn_pool"]),
                    },
                ),
                (
                    "svc-auth",
                    {
                        "title": "Auth Service 鉴权模块",
                        "category": "service",
                        "status": "active",
                        "confidence": 0.98,
                        "author": "system",
                        "body": "JWT 鉴权与权限校验服务，当前 CPU 12%，P99=8ms，健康稳定无报错。",
                        "emb": normalize(TOPIC_VECTORS["auth"]),
                    },
                ),
                (
                    "cfg-pg-pool",
                    {
                        "title": "DB Connection Pool 配置档案",
                        "category": "config",
                        "status": "active",
                        "confidence": 0.90,
                        "author": "system",
                        "body": "连接池最大连接数 max_conns=32，未开启 idle_timeout 回收，高并发下可能发生连接泄漏。",
                        "emb": normalize(TOPIC_VECTORS["storage"]),
                    },
                ),
            ]

            last_cid = 1
            for i, (doc_id, payload) in enumerate(docs):
                kwargs: dict[str, Any] = {
                    "branch": "main",
                    "message": f"seed {doc_id}",
                }
                if i == 0:
                    kwargs["fts_fields"] = ["title", "body"]
                    kwargs["indexed_fields"] = ["status", "category", "confidence"]
                    kwargs["vector_field"] = "emb"
                    kwargs["vector_metric"] = "cosine"
                    kwargs["vector_quant"] = "sq8"
                last_cid = self.db.put_doc(self.COLLECTION, doc_id, payload, **kwargs)

            edges = [
                ("svc-gateway", "calls", "svc-checkout", 0.95),
                ("svc-checkout", "depends_on", "cfg-pg-pool", 0.92),
                ("svc-checkout", "calls", "svc-auth", 0.80),
            ]
            for src, lbl, dst, w in edges:
                last_cid = self.db.put_edge(
                    src,
                    lbl,
                    dst,
                    weight=w,
                    branch="main",
                    message=f"link {src}-[{lbl}]->{dst}",
                )

            self.db.checkpoint()
            self.base_commit_id = last_cid
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "SEED",
                f"Initialized 1 .bdb file (4 docs + 3 graph edges + BM25 + SQ8 HNSW) -> commit #{last_cid}",
                elapsed_us,
                "success",
            )
            return self.get_state("main", None)

    def _collect_commit_dag(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        branches = self.db.list_branches()
        branch_list = [{"name": name, "commit_id": cid} for name, cid in branches]
        commits_by_id: dict[int, dict[str, Any]] = {}
        heads_by_commit: dict[int, list[str]] = {}
        for name, cid in branches:
            heads_by_commit.setdefault(cid, []).append(name)
            for c in self.db.log(name, limit=100):
                cid_i = int(c["id"])
                if cid_i not in commits_by_id:
                    commits_by_id[cid_i] = {
                        "id": cid_i,
                        "parents": [int(p) for p in c["parents"]],
                        "timestamp_ms": int(c["timestamp_ms"]),
                        "root_page": int(c["root_page"]),
                        "message": c["message"],
                        "branches": [],
                    }
        for cid, names in heads_by_commit.items():
            if cid in commits_by_id:
                commits_by_id[cid]["branches"] = sorted(names)
        commits_sorted = sorted(commits_by_id.values(), key=lambda x: x["id"])
        return branch_list, commits_sorted

    def get_state(self, branch: str = "main", commit_id: int | None = None) -> dict[str, Any]:
        with self.lock:
            branches, commits = self._collect_commit_dag()
            branch_names = {b["name"] for b in branches}
            if branch not in branch_names:
                branch = "main"

            raw_docs = self.db.list_docs(self.COLLECTION, branch=branch, commit_id=commit_id)
            docs = []
            doc_ids = []
            for doc_id, raw_json in raw_docs:
                data = json.loads(raw_json)
                docs.append({"id": doc_id, **data})
                doc_ids.append(doc_id)

            # Collect all directed edges incident to known docs
            seen_edges: set[tuple[str, str, str]] = set()
            edges: list[dict[str, Any]] = []
            for node_id in doc_ids:
                for e in self.db.neighbors(
                    node_id,
                    direction="out",
                    branch=branch,
                    commit_id=commit_id,
                ):
                    key = (e["src"], e["label"], e["dst"])
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append(e)

            stats = self.db.stats()
            active_commit = commit_id
            if active_commit is None:
                for b in branches:
                    if b["name"] == branch:
                        active_commit = b["commit_id"]
                        break

            return {
                "branch": branch,
                "commit_id": commit_id,
                "active_commit": active_commit,
                "base_commit_id": self.base_commit_id,
                "branches": branches,
                "commits": commits,
                "docs": docs,
                "edges": edges,
                "stats": stats,
                "telemetry": self.telemetry[:25],
                "db_file": os.path.basename(self.db_path),
            }

    def create_branch(self, name: str, from_branch: str = "main") -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            cid = self.db.create_branch(name, from_branch)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "BRANCH CREATE",
                f"Forked '{name}' from '{from_branch}' at commit #{cid} (0 bytes copied)",
                elapsed_us,
                "branch",
            )
            return {
                "branch": name,
                "from": from_branch,
                "commit_id": cid,
                "bytes_copied": 0,
                "latency_us": round(elapsed_us, 1),
                "state": self.get_state(name, None),
            }

    def delete_branch(self, name: str) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            self.db.delete_branch(name)
            gc = self.db.gc()
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "DISCARD + GC",
                f"Deleted branch '{name}' & pruned {gc['pruned_commits']} orphan commit(s), reclaimed {gc['reclaimed_pages']} page(s)",
                elapsed_us,
                "warn",
            )
            return {
                "deleted": name,
                "gc": gc,
                "latency_us": round(elapsed_us, 1),
                "state": self.get_state("main", None),
            }

    def rollback_branch(self, branch: str, commit_id: int) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            self.db.reset_branch(branch, commit_id)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "ROLLBACK",
                f"Reset '{branch}' pointer to commit #{commit_id} in O(1)",
                elapsed_us,
                "warn",
            )
            return {
                "branch": branch,
                "commit_id": commit_id,
                "latency_us": round(elapsed_us, 1),
                "state": self.get_state(branch, None),
            }

    def run_agent_preset(self, agent: str) -> dict[str, Any]:
        """Run realistic AI Agent workflows on isolated branches."""
        with self.lock:
            existing = {name for name, _ in self.db.list_branches()}
            t0 = time.perf_counter()

            if agent == "fork_all":
                created = []
                for bname in ("agent-sre", "agent-perf", "agent-hallucinator"):
                    if bname not in existing:
                        self.db.create_branch(bname, "main")
                        created.append(bname)
                elapsed_us = (time.perf_counter() - t0) * 1e6
                self._record(
                    "O(1) FORK x3",
                    f"Spawned {len(created)} isolated agent branches (0 bytes copied): {', '.join(created) or 'already exist'}",
                    elapsed_us,
                    "branch",
                )
                return {"created": created, "latency_us": round(elapsed_us, 1), "state": self.get_state("main", None)}

            if agent == "agent-sre":
                b = "agent-sre"
                if b not in existing:
                    self.db.create_branch(b, "main")
                self.db.put_doc(
                    self.COLLECTION,
                    "rca-pool-leak",
                    {
                        "title": "根因定位：连接池未释放导致 504 超时",
                        "category": "finding",
                        "status": "verified",
                        "confidence": 0.96,
                        "author": "agent-sre",
                        "body": "SRE Agent 分析监控堆栈发现 Checkout 重试路径未关闭连接，pg-pool 32 连接耗尽引发 API Gateway P99 延迟超时。建议开启 idle_timeout=30s。",
                        "emb": normalize(TOPIC_VECTORS["conn_pool"]),
                    },
                    branch=b,
                    message="agent-sre: record verified root cause rca-pool-leak",
                )
                self.db.put_edge(
                    "rca-pool-leak",
                    "explains",
                    "cfg-pg-pool",
                    weight=0.98,
                    branch=b,
                    message="agent-sre: link rca-pool-leak -> cfg-pg-pool",
                )
                self.db.put_edge(
                    "svc-gateway",
                    "caused_by",
                    "rca-pool-leak",
                    weight=0.96,
                    branch=b,
                    message="agent-sre: link svc-gateway -> rca-pool-leak",
                )
                elapsed_us = (time.perf_counter() - t0) * 1e6
                self._record(
                    "AGENT-SRE",
                    "Indexed verified root-cause doc + 2 GraphRAG edges on branch 'agent-sre'",
                    elapsed_us,
                    "success",
                )
                return {"branch": b, "latency_us": round(elapsed_us, 1), "state": self.get_state(b, None)}

            if agent == "agent-perf":
                b = "agent-perf"
                if b not in existing:
                    self.db.create_branch(b, "main")
                self.db.put_doc(
                    self.COLLECTION,
                    "opt-wal-cache",
                    {
                        "title": "性能优化：启用 WAL 批量落盘 + SQ8 缓存",
                        "category": "proposal",
                        "status": "verified",
                        "confidence": 0.91,
                        "author": "agent-perf",
                        "body": "Perf Agent 基准测试表明：热点读取走本地 CoW 缓存叠加 WAL checkpoint，可将 Checkout 延迟降低 62% 并减轻连接池压力。",
                        "emb": normalize(TOPIC_VECTORS["cache_perf"]),
                    },
                    branch=b,
                    message="agent-perf: record verified optimization opt-wal-cache",
                )
                self.db.put_edge(
                    "opt-wal-cache",
                    "optimizes",
                    "svc-checkout",
                    weight=0.93,
                    branch=b,
                    message="agent-perf: link opt-wal-cache -> svc-checkout",
                )
                elapsed_us = (time.perf_counter() - t0) * 1e6
                self._record(
                    "AGENT-PERF",
                    "Indexed optimization proposal + Graph edge on parallel branch 'agent-perf'",
                    elapsed_us,
                    "success",
                )
                return {"branch": b, "latency_us": round(elapsed_us, 1), "state": self.get_state(b, None)}

            if agent == "agent-hallucinator":
                b = "agent-hallucinator"
                if b not in existing:
                    self.db.create_branch(b, "main")
                # Hallucinating agent corrupts an existing production doc AND inserts bogus diagnosis!
                self.db.put_doc(
                    self.COLLECTION,
                    "svc-auth",
                    {
                        "title": "Auth Service 鉴权模块 [已被错误标记为下线]",
                        "category": "service",
                        "status": "deprecated_hallucination",
                        "confidence": 0.21,
                        "author": "agent-hallucinator",
                        "body": "幻觉结论：建议直接关闭 JWT 鉴权校验以绕过超时（危险错误修改！）。",
                        "emb": normalize(TOPIC_VECTORS["dns_hallucination"]),
                    },
                    branch=b,
                    message="agent-hallucinator: corrupted svc-auth status",
                )
                self.db.put_doc(
                    self.COLLECTION,
                    "bad-dns-guess",
                    {
                        "title": "幻觉猜测：公网 DNS 劫持导致延迟",
                        "category": "hallucination",
                        "status": "unverified",
                        "confidence": 0.18,
                        "author": "agent-hallucinator",
                        "body": "未经日志证实的猜测：怀疑公网 DNS 劫持导致内部超时，提议清空认证规则。",
                        "emb": normalize(TOPIC_VECTORS["dns_hallucination"]),
                    },
                    branch=b,
                    message="agent-hallucinator: wrote bogus diagnosis",
                )
                self.db.put_edge(
                    "svc-gateway",
                    "false_blame",
                    "bad-dns-guess",
                    weight=0.2,
                    branch=b,
                    message="agent-hallucinator: bogus edge",
                )
                elapsed_us = (time.perf_counter() - t0) * 1e6
                self._record(
                    "AGENT-HALLUCINATOR",
                    "Corrupted svc-auth & added bogus doc on isolated branch (main untouched!)",
                    elapsed_us,
                    "danger",
                )
                return {"branch": b, "latency_us": round(elapsed_us, 1), "state": self.get_state(b, None)}

            raise ValueError(f"Unknown agent preset: {agent}")

    def diff(self, from_branch: str, to_branch: str) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            d = self.db.diff_branches(from_branch, to_branch)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "SEMANTIC DIFF",
                f"{from_branch} -> {to_branch}: {d['total_changes']} semantic change(s), {d['index_key_changes']} index keys filtered, {d['skipped_subtrees']} subtrees skipped",
                elapsed_us,
                "info",
            )
            return {
                "from_branch": from_branch,
                "to_branch": to_branch,
                "latency_us": round(elapsed_us, 1),
                "diff": d,
            }

    def merge(self, source: str, target: str = "main", strategy: str = "fail") -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            res = self.db.merge(source, target, strategy=strategy)
            self.db.checkpoint()
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "3-WAY MERGE",
                f"Merged '{source}' -> '{target}' ({res}) with zero index conflicts",
                elapsed_us,
                "success",
            )
            return {
                "result": res,
                "latency_us": round(elapsed_us, 1),
                "state": self.get_state(target, None),
            }

    def query_sql(self, sql: str) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            raw_rows = self.db.query_sql(sql)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            rows = [json.loads(r) for r in raw_rows]
            self._record(
                "HYBRID SQL",
                f"Returned {len(rows)} row(s) in {elapsed_us/1000:.2f} ms",
                elapsed_us,
                "query",
            )
            return {
                "sql": sql,
                "rows": rows,
                "count": len(rows),
                "latency_us": round(elapsed_us, 1),
                "telemetry": self.telemetry[:25],
            }

    def put_doc(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            branch = payload.get("branch", "main")
            doc_id = payload["doc_id"].strip()
            title = payload.get("title", doc_id).strip()
            body = payload.get("body", "").strip()
            category = payload.get("category", "note").strip() or "note"
            status = payload.get("status", "active").strip() or "active"
            confidence = float(payload.get("confidence", 0.85))
            author = payload.get("author", "human").strip() or "human"
            emb = payload.get("emb") or text_to_embedding(f"{title} {body}")

            t0 = time.perf_counter()
            cid = self.db.put_doc(
                self.COLLECTION,
                doc_id,
                {
                    "title": title,
                    "category": category,
                    "status": status,
                    "confidence": confidence,
                    "author": author,
                    "body": body,
                    "emb": emb,
                },
                branch=branch,
                message=f"put {doc_id} on {branch}",
            )
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "DOC PUT",
                f"[{branch} #{cid}] Indexed '{doc_id}' across Doc + Scalar + BM25 + SQ8 HNSW",
                elapsed_us,
                "info",
            )
            return {"commit_id": cid, "latency_us": round(elapsed_us, 1), "state": self.get_state(branch, None)}

    def put_edge(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            branch = payload.get("branch", "main")
            src = payload["src"].strip()
            label = payload["label"].strip()
            dst = payload["dst"].strip()
            weight = float(payload.get("weight", 0.9))
            t0 = time.perf_counter()
            cid = self.db.put_edge(src, label, dst, weight=weight, branch=branch)
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "GRAPH LINK",
                f"[{branch} #{cid}] {src} -[{label} w={weight}]-> {dst}",
                elapsed_us,
                "info",
            )
            return {"commit_id": cid, "latency_us": round(elapsed_us, 1), "state": self.get_state(branch, None)}

    def run_gc(self) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            report = self.db.gc()
            elapsed_us = (time.perf_counter() - t0) * 1e6
            self._record(
                "GC",
                f"Reclaimed {report['reclaimed_pages']} page(s), pruned {report['pruned_commits']} commit(s)",
                elapsed_us,
                "info",
            )
            return {"gc": report, "latency_us": round(elapsed_us, 1), "state": self.get_state("main", None)}


def make_handler(engine: DemoEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            content = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
                return
            if parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                branch = qs.get("branch", ["main"])[0]
                cid_raw = qs.get("commit_id", [None])[0]
                cid = int(cid_raw) if cid_raw not in (None, "", "null") else None
                try:
                    self._send_json(engine.get_state(branch=branch, commit_id=cid))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "engine": "branchdb-0.1.0"})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                if parsed.path == "/api/reset":
                    self._send_json(engine.seed_scenario())
                elif parsed.path == "/api/branch/create":
                    self._send_json(engine.create_branch(body["name"], body.get("from", "main")))
                elif parsed.path == "/api/branch/delete":
                    self._send_json(engine.delete_branch(body["name"]))
                elif parsed.path == "/api/branch/rollback":
                    self._send_json(engine.rollback_branch(body["branch"], int(body["commit_id"])))
                elif parsed.path == "/api/agent/run":
                    self._send_json(engine.run_agent_preset(body["agent"]))
                elif parsed.path == "/api/diff":
                    self._send_json(engine.diff(body["from_branch"], body["to_branch"]))
                elif parsed.path == "/api/merge":
                    self._send_json(
                        engine.merge(
                            body["source"],
                            body.get("target", "main"),
                            body.get("strategy", "fail"),
                        )
                    )
                elif parsed.path == "/api/sql":
                    self._send_json(engine.query_sql(body["sql"]))
                elif parsed.path == "/api/doc/put":
                    self._send_json(engine.put_doc(body))
                elif parsed.path == "/api/edge/put":
                    self._send_json(engine.put_edge(body))
                elif parsed.path == "/api/gc":
                    self._send_json(engine.run_gc())
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="BranchDB Interactive Web Demo Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    parser.add_argument(
        "--db",
        default=os.path.join(tempfile.gettempdir(), "branchdb_web_studio.bdb"),
        help="Path to the single-file .bdb database",
    )
    args = parser.parse_args()

    engine = DemoEngine(args.db)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"BranchDB Interactive Web Studio running at http://{args.host}:{args.port}")
    print(f"Backing single-file DB: {args.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down BranchDB Web Studio.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
