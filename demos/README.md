# BranchDB 实战 Demo

| Demo | 内容 | 入口 |
| :--- | :--- | :--- |
| [web](web/) | 交互式 Web 可视化演示站: Commit DAG / GraphRAG 图谱 / 语义 Diff / Branch-Aware SQL / 一键自动演播 | `python demos/web/server.py --port 8765` |
| [python_multi_agent](python_multi_agent/) | 三 Agent 并发共享记忆库: 隔离 / 语义 diff 评审 / 3-way 合并 / GraphRAG / 冲突 / 回滚 / 时间旅行 | `python demos/python_multi_agent/multi_agent_research.py` |
| [mcp_starter](mcp_starter/) | Claude Code & Cursor MCP 实战包: 一键配置 + 提示词 + 15 工具端到端冒烟测试 | `./demos/mcp_starter/setup.sh` |

所有 Demo 均可独立重复运行（每次使用全新 `.bdb` 单文件数据库），自带完整断言验证。
