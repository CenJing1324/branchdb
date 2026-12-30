# Python 多 Agent 实战

三个 Agent 通过 `ThreadPoolExecutor` 并发安全地共享一个单文件记忆库:
researcher 写新发现, fact-checker 校验旧知识, intern 产生幻觉并误删核心文档。
脚本用断言逐步验证: 分支隔离、语义 diff 评审、3-way 合并、冲突检测与
`source` 策略解决、O(1) 回滚、时间旅行、4 模型 GraphRAG 检索与 Branch-Aware SQL。

## 运行

```bash
cd bindings/python && maturin develop --release && cd ../..
python demos/python_multi_agent/multi_agent_research.py            # 默认写 /tmp
python demos/python_multi_agent/multi_agent_research.py my.bdb     # 自定义路径
```

末行输出 `全部断言通过` 即成功。可把 `researcher()` 等函数体换成真实
LLM 调用 (OpenAI / Anthropic / 本地模型), 数据库侧代码无需改动。
