# mini-agent

手写 harness 的企业级 AI Agent：工具循环、子 Agent 委派、RAG 知识库、评测与可观测、用户系统与 BYOK，已公网部署。

**在线演示**：https://mini-agent-web.go.altare.global （注册后填入自己的模型 API Key 即可使用，Key 只存浏览器本地，服务器用完即弃）

## 架构

```
浏览器 (index.html, SSE 逐字流式)
   │  EventSource 分型事件 token/tool_start/tool_end/done/error
FastAPI (server.py)
   ├─ 用户系统 auth.py（pbkdf2 哈希 + HMAC 令牌，强制登录）
   ├─ 会话/历史 sessions.py（按用户隔离，checkpoint 管模型上下文、sessions 管聊天记录）
   ├─ 限流（滑动窗口，按用户/IP；多副本时换 Redis）
   └─ Agent 图 mini_agent.py（LangGraph 手写 harness）
        ├─ lead Agent：工具循环 + 条件路由
        ├─ 子 Agent 委派 task 工具（上下文隔离、只回摘要、并行执行）
        ├─ web_search（Tavily）/ write_report（落盘报告）
        └─ search_knowledge → rag.py
             结构感知切块 → bge-m3 向量化 → ChromaDB
             向量+BM25 混合检索 → RRF 融合 → bge-reranker 重排
             相似度阈值门控（查不到就说没有，不编造）+ 检索缓存
可观测 trace.py：每次运行一条 trace，模型/工具 span 记耗时/token/成败
```

## 功能

- **Agent**：工具调用循环、子 Agent 并行委派、checkpoint 断点续聊（本地 SQLite，部署切 PostgreSQL）、token 级逐字流式、停止按钮真取消
- **RAG**：PDF/Markdown/TXT 上传入库（按用户隔离）、文档列表与删除、混合检索+重排+阈值门控、来源标注
- **用户与 BYOK**：注册登录、会话历史、多模型服务商（DeepSeek/OpenAI/硅基流动/Moonshot/任意 OpenAI 兼容接口），用户用自己的 Key 和额度，服务器不保存
- **工程化**：Agent 评测集与 RAG 评测集、trace 可观测、结构化日志、滑动窗口限流、Docker Compose 一键部署（app + PostgreSQL）

## 评测结果（本地实测）

RAG 评测集 12 题（10 可答 + 2 不可答）：

| 指标 | 基线（纯向量） | 升级后（混合检索+重排+阈值） |
|---|---|---|
| Recall@4 / Hit@1 / MRR | 1.0 | 1.0 |
| Precision@4 | 0.95 | 1.0 |
| 回答准确率 / 忠实度 | 1.0 / 1.0 | 1.0 / 1.0 |
| 幻觉率 | 0 | 0 |
| 不可答正确率 | 1.0 | 1.0 |
| 平均检索耗时 | 1.61s | 0.57s（缓存命中后毫秒级） |

Agent 评测集 10 题（知识库/联网/直接回答/委派/写报告/混合）：任务成功率 1.0，工具准确率 0.9 → 提示词修复后误调用例复跑通过。评测集是回归基线，不是能力证明。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 填入自己的 Key
uvicorn server:app --port 8001
# 打开 http://localhost:8001
```

Docker 部署：

```bash
docker compose up -d   # app + PostgreSQL，checkpoint 自动切 PG
```

## 技术栈

Python · LangGraph · FastAPI · ChromaDB · bge-m3 / bge-reranker（硅基流动）· Tavily · SQLite/PostgreSQL · 原生 JS + SSE

## 设计取舍

- **手写 harness 而非套框架模板**：工具循环、委派、流式、评测都自己实现，理解每一层在干什么
- **BYOK 而非平台付费**：用户自带 Key，成本与合规边界清晰，服务器零 Key 存储
- **单机内存限流/缓存**：当前规模够用，多副本时换 Redis，接口不变
- **查不到就说没有**：相似度阈值门控 + 提示词约束，宁可拒答不编造
