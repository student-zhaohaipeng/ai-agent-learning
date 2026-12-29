# mini-agent

一个手写的最小 Agent harness：拆解 DeerFlow 后，用 LangGraph 仿写的调研 Agent。
能拆任务、派子 Agent、真实搜索、汇总写报告、断点续聊、SSE 流式推送。

## 架构

```
用户问题
   │
   ▼
lead Agent（工具：web_search / task / write_report）
   │  task 委派（独立上下文，只回摘要）
   ├──▶ 子 Agent A（工具：web_search）
   ├──▶ 子 Agent B（工具：web_search）
   └──▶ 子 Agent C（工具：web_search）
   │  汇总摘要
   ▼
write_report → outputs/*.md
```

每个 Agent 都是同一张图：`agent 节点 → 条件路由 → tools 节点 → 回到 agent`，
循环直到模型直接回复。lead 和子 Agent 的区别只在工具列表：
子 Agent 没有 task 工具，不能再派下级（防套娃）。

## 与 DeerFlow 的对照

| DeerFlow | mini-agent | 说明 |
|---|---|---|
| make_lead_agent 现拼 | build_agent_graph(tools, label) | 组装函数共用，工具列表不同 |
| 工具三来源（内置/配置/MCP） | web_search / task / write_report | 工具签名统一，可插拔 |
| SubagentExecutor | task 工具内跑子图 | 派子 Agent 本质是一次工具调用 |
| checkpoint 存数据库 | SqliteSaver 存本地文件 | 上线换 PostgresSaver，代码改几行 |
| Gateway + StreamBridge + SSE | FastAPI + 队列线程 + SSE | 生产者/消费者解耦，事件带 id、心跳 |
| 中间件链 | 无 | 企业级阶段补 |
| 沙箱执行 | 无（write_report 路径防护） | 企业级阶段补 |
| 长期记忆 | 无 | 企业级阶段补 |

## 运行

```bash
pip install langgraph langchain-openai langgraph-checkpoint-sqlite requests fastapi uvicorn
```

在同目录建 `.env`（不要提交到 Git）：

```
DEEPSEEK_API_KEY=你的key
TAVILY_API_KEY=你的key
```

命令行跑一次调研（第二个参数是 thread_id，同一 thread 可断点续聊）：

```bash
python mini_agent.py "调研一下 2026 年 AI Agent 框架的最新进展" task-4
```

起 SSE 服务：

```bash
uvicorn server:app --port 8001
curl.exe -N -G "http://localhost:8001/run" --data-urlencode "question=调研一下LangGraph" --data-urlencode "thread_id=task-3"
```

## RAG 知识库（企业级第 2 步）

标准链路：`knowledge/` 文档（md/txt/pdf，PDF 按页标出处）-> 切块（500 字/重叠 80）
-> 硅基流动 BAAI/bge-m3 向量化（1024 维）-> ChromaDB 向量库（`vector_db/`，余弦相似度）
-> 混合检索（向量 + BM25 关键词，RRF 融合）-> bge-reranker-v2-m3 精排
-> 相似度阈值门控（最高分 < 0.55 判定知识库没有，`RAG_SCORE_THRESHOLD` 可调）
-> `search_knowledge` 工具检索，回答带来源文件。

```bash
pip install chromadb
# .env 里加一行：SILICONFLOW_API_KEY=你的key
python rag.py ingest             # 建/更新知识库（upsert，不重复入库）
python rag.py search "怎么请假"   # 试检索
python eval_rag.py               # 评测检索：Recall@k / Precision@k / MRR / Hit@1
python eval_rag.py --with-answer # 全评测：+ 准确率 / 忠实度 / 幻觉率 / 不可答正确率
```

评测集在 `eval_dataset.json`（12 题，含 2 题文档里没有的，测它会不会编造）。
日志在 `logs/`：ingest/search 明细 JSONL + 评测汇总 JSON。日志不记 Key。

## 已知差距（企业级阶段补）

- 子 Agent 串行执行，DeerFlow 是并行的（tools 节点需线程池改造）
- SSE 是节点级事件，正文逐字输出需 token 级 stream_mode="messages"
- 无中间件链、沙箱、长期记忆、评测与可观测
- checkpoint 本地 SQLite，上线换 PostgreSQL/MySQL
