# BranchDB MCP 实战提示词 (Claude Code / Cursor 直接粘贴)

连接成功后 (`/mcp` 或 Cursor Settings -> MCP 显示 branchdb), 按顺序试用:

## 1. 建立团队知识库 (一次建齐文档 / 标量 / BM25 / 向量 / 图谱)

```text
用 branchdb 的 memory_put 在 main 分支建立知识库 collection=kb:
写入 3 篇你最近读过的技术笔记 (含 title/body/status/emb 字段,
其中 status 设为 "verified", emb 给 4 维归一化向量如 [1,0,0,0] / [0,1,0,0] / [0,0,1,0]),
配置 fts_fields=["body"], indexed_fields=["status"], vector_field="emb",
再用 graph_link 把相关笔记连起来。最后用 memory_sql 查给我看。
```

## 2. 隔离实验 (核心卖点)

```text
我要做一个危险实验。先用 branch_create 开一条 exp-1 分支,
之后所有写入都放在 exp-1 上: 往 kb 里加 2 篇实验性笔记并连边。
完成后用 branch_diff 对比 main 和 exp-1, 把语义变更列给我,
先不要合并, 等我确认。
```

## 3. 评审后合并 / 丢弃

```text
看过 diff 了, 把 exp-1 用 branch_merge 合并进 main (strategy=fail,
有冲突就停下来报告)。然后再开一条 exp-2 分支随便写点东西,
这次直接用 branch_delete 删掉 exp-2 (开启 gc=true), 并用 branch_list
和 memory_get 向我证明 main 完全没被污染。
```

## 4. 事故回滚 + 时间旅行

```text
先用 branch_log 记下 main 当前 head 的 commit_id,
然后故意往 kb 写一篇错误笔记, 再用 branch_rollback 一键回滚,
最后用 memory_get 带 commit_id 时间旅行, 展示回滚前后两个版本的差异。
```

## 5. 4 模型 GraphRAG 混合检索

```text
用 memory_hybrid_search 在 kb 上做一次 4 模型检索:
fts_field="body" + 中文查询词 + vector_field="emb" + query_vector=[1.0, 0.0, 0.0, 0.0]
+ graph_hops=1 + filter_field="status" + filter_eq="verified",
解释每条命中的 fts_score / vector_score / graph_score 来源。
```

## 附: 写进项目 CLAUDE.md / .cursorrules 的工作守则

```markdown
## 数据库操作守则 (branchdb MCP)
- 任何批量写入 / 删除 / 重构实验前, 必须先 branch_create 开隔离分支。
- 实验完成后先 branch_diff 给人看, 经确认才 branch_merge 进 main。
- 失败的实验直接调用 branch_delete 删分支 (gc=true), 严禁把污染合入 main。
- main 上出现误操作, 立即 branch_rollback 到最近正确 commit_id。
- 检索优先 memory_hybrid_search / memory_sql, 不要全量扫描后自己过滤。
```
