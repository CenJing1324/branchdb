# BranchDB MCP Server Guide (`branchdb-mcp`)

`branchdb-mcp` exposes BranchDB's single-file multi-model database directly to AI Agents over **Model Context Protocol (MCP)** (`stdio` JSON-RPC 2.0) with zero external servers or Docker containers.

## Build

```powershell
cargo build --release -p branchdb-mcp
# Binary: target/release/branchdb-mcp.exe (or target/release/branchdb-mcp on Linux/macOS)
```

## Connect to AI Agents

### Claude Code / Cursor (`mcp.json`)

```json
{
  "mcpServers": {
    "branchdb": {
      "command": "F:/houdu/branchdb/target/release/branchdb-mcp.exe",
      "args": ["F:/houdu/branchdb/agent_memory.bdb"]
    }
  }
}
```

### Gemini CLI (`settings.json`)

```json
{
  "mcpServers": {
    "branchdb": {
      "command": "F:/houdu/branchdb/target/release/branchdb-mcp.exe",
      "args": ["F:/houdu/branchdb/agent_memory.bdb"]
    }
  }
}
```

## Exposed Agent Tools (15)

| Category | Tool | What it enables for AI Agents |
| :--- | :--- | :--- |
| **Memory & Search** | `memory_put` | Atomically store a JSON document + update BM25, scalar, and CoW HNSW indexes |
| | `memory_get` | Fetch a document from a branch or time-travel to a historical `commit_id` |
| | `memory_delete` | Delete a document and clean up all associated indexes |
| | `memory_hybrid_search` | 4-Model GraphRAG search (`Filter + BM25 + HNSW Vector + Property Graph + RRF`) |
| | `memory_sql` | Run a Branch-Aware Hybrid SQL query (`FROM coll@branch WHERE ... MATCH ... NEAR [...] WITH GRAPH(...)`) |
| **Knowledge Graph** | `graph_link` / `graph_unlink` | Create or remove directed, labeled, weighted edges |
| | `graph_traverse` | Cycle-safe k-hop BFS neighborhood expansion |
| **Git-like Branching** | `branch_create` | O(1) zero-copy branch for isolated agent runs (0 bytes copied) |
| | `branch_delete` | Delete a failed/merged branch (`main` protected) and optionally run GC |
| | `branch_list` / `branch_log` | Inspect active branches and commit DAG history |
| | `branch_diff` | O(Δ) structural-sharing diff between two branches |
| | `branch_merge` | 3-way merge (`fail` / `source` / `target` conflict strategies) |
| | `branch_rollback` | Instant O(1) reset of a branch to any earlier `commit_id` |

## Recommended Multi-Agent Workflow

1. Before a risky refactor or research task, call `branch_create(name="agent-task-42", from="main")`.
2. Write discoveries with `memory_put(..., branch="agent-task-42")` and connect entities with `graph_link(..., branch="agent-task-42")`.
3. Recall relevant context via `memory_hybrid_search(..., branch="agent-task-42", graph_hops=1)`.
4. Review changes with `branch_diff(from_branch="main", to_branch="agent-task-42")`.
5. If verified, call `branch_merge(source_branch="agent-task-42", target_branch="main")`; if wrong, leave `main` untouched or `branch_rollback`.
