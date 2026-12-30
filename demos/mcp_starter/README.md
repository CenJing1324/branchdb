# BranchDB MCP 实战包 (Claude Code & Cursor)

把 BranchDB 作为共享记忆库接入 Claude Code / Cursor: **15 个 MCP 工具**,
覆盖记忆读写、4 模型 GraphRAG 混合检索、知识图谱、Git 式分支 / 语义 diff / 3-Way 合并 / 删分支+GC / 一键回滚。
零外部服务, 整个数据库就是一个 `.bdb` 文件。

## 一键接入 (在仓库根目录执行)

```bash
# 需要 Rust stable 工具链; 在你的项目目录生成 .mcp.json 与 .cursor/mcp.json
./demos/mcp_starter/setup.sh /path/to/your-project
```

脚本会编译 `branchdb-mcp` 并写入绝对路径配置。之后:

- Claude Code: 项目根目录的 `.mcp.json` 自动生效, 输入 `/mcp` 确认;
  也可命令行注册: `claude mcp add branchdb -- /abs/path/branchdb-mcp /abs/path/agent_memory.bdb`
- Cursor: 项目根目录 `.cursor/mcp.json` (全局则放 `~/.cursor/mcp.json`),
  在 Settings -> MCP 里确认 branchdb 为绿色。

手动配置模板 (`command` 必须是绝对路径; Windows 用 `branchdb-mcp.exe`):

```json
{
  "mcpServers": {
    "branchdb": {
      "command": "/abs/path/branchdb/target/release/branchdb-mcp",
      "args": ["/abs/path/agent_memory.bdb"]
    }
  }
}
```

## 验证安装 (不需要打开 Claude/Cursor)

```bash
python demos/mcp_starter/smoke_test.py
```

冒烟测试直接以 stdio JSON-RPC 驱动服务器, 走完
initialize -> 15 工具清单 -> 分支写入 -> 4 模型 GraphRAG -> 语义 diff -> 合并 -> 冲突解决 -> 删分支+GC -> 回滚 全链路。

## 开始实战

打开 [prompts.md](prompts.md), 5 组提示词按顺序粘贴即可体验
"4 模建库 -> 隔离实验 -> diff 评审 -> 合并/删分支 -> 事故回滚 -> GraphRAG 检索" 完整工作流。

## 常见问题

- 连不上: 检查 `command` 是否绝对路径、二进制是否有执行权限; 先跑 `python demos/mcp_starter/smoke_test.py` 定位。
- 数据库文件不存在: 首次连接会自动创建, 无需手工 init。
- 数据安全: WAL 模式默认开启, 服务器正常退出时自动 checkpoint。
- 更多工具参数: 见 [docs/MCP_GUIDE.md](../../docs/MCP_GUIDE.md)。
