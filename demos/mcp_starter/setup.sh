#!/usr/bin/env bash
# BranchDB MCP 一键接入: 编译 branchdb-mcp 并生成 Claude Code / Cursor 配置。
#
# 用法 (可在任意目录执行):
#   ./demos/mcp_starter/setup.sh [目标项目目录] [数据库文件路径]
#   默认目标目录 = demos/mcp_starter/generated, 默认数据库 = <目标目录>/agent_memory.bdb
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TARGET_DIR="${1:-$SCRIPT_DIR/generated}"
DB_PATH="${2:-$TARGET_DIR/agent_memory.bdb}"

echo "==> 编译 branchdb-mcp (release)"
cargo build --release -p branchdb-mcp --manifest-path "$REPO_ROOT/Cargo.toml"

BIN="$REPO_ROOT/target/release/branchdb-mcp"
[[ -x "$BIN" ]] || BIN="$BIN.exe"
if [[ ! -x "$BIN" ]]; then
  echo "Error: 未找到可执行文件 $BIN" >&2
  exit 1
fi

mkdir -p "$TARGET_DIR/.cursor"
DB_DIR="$(dirname "$DB_PATH")"
mkdir -p "$DB_DIR"
DB_PATH="$(cd "$DB_DIR" && pwd)/$(basename "$DB_PATH")"

# 使用 Python 严格序列化 JSON, 避免路径含空格或反斜杠时产生非法 JSON
PY_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
fi

if [[ -n "$PY_BIN" ]]; then
  CONFIG="$("$PY_BIN" - "$BIN" "$DB_PATH" <<'PY'
import json, sys
print(json.dumps({
    "mcpServers": {
        "branchdb": {
            "command": sys.argv[1],
            "args": [sys.argv[2]],
        }
    }
}, indent=2, ensure_ascii=False))
PY
)"
else
  esc() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }
  CONFIG=$(cat <<JSON
{
  "mcpServers": {
    "branchdb": {
      "command": "$(esc "$BIN")",
      "args": ["$(esc "$DB_PATH")"]
    }
  }
}
JSON
)
fi

# Claude Code: 项目根目录 .mcp.json (项目级共享, 可提交进 git)
printf '%s\n' "$CONFIG" > "$TARGET_DIR/.mcp.json"
# Cursor: 项目根目录 .cursor/mcp.json (全局配置放 ~/.cursor/mcp.json)
printf '%s\n' "$CONFIG" > "$TARGET_DIR/.cursor/mcp.json"

echo "==> 已生成配置:"
echo "    Claude Code : $TARGET_DIR/.mcp.json"
echo "    Cursor      : $TARGET_DIR/.cursor/mcp.json"
echo "    数据库文件  : $DB_PATH (首次连接自动创建)"
echo
echo "下一步:"
echo "  1. 把两个配置文件复制到你的项目根目录 (或直接用生成的目录作为项目)"
echo "  2. Claude Code 用户也可用命令行注册:"
echo "     claude mcp add branchdb -- \"$BIN\" \"$DB_PATH\""
echo "  3. 打开 Claude Code 输入 /mcp, 或在 Cursor Settings -> MCP 中确认 branchdb 已连接"
echo "  4. 复制 demos/mcp_starter/prompts.md 里的提示词开始实战"
