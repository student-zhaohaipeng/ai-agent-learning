"""企业级第 1 步：token 级逐字流式 + 前端页面。

M4 是节点级（一块一块），这版换 stream_mode=["messages","updates"] 双订阅：
- messages：模型逐 token 吐字 -> token 事件，前端逐字显示
- updates：节点跑完 -> tool/status 事件，前端单独一行显示进度
事件分型：token / tool_start / tool_end / status / done / error

运行：uvicorn server:app --port 8001
打开：http://localhost:8001
"""

import asyncio
import json
import os
import queue
import threading

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage

import trace
from mini_agent import graph

app = FastAPI()

SYSTEM_PROMPT = (
    "你是一个调研助手（lead）。内部文档、公司制度、产品手册类问题先用 search_knowledge 查知识库，回答标注来源文件，知识库没有就明确说没有、不要编造；最新外部信息和通用技术概念用 web_search，不要为这类问题查内部知识库；只有问题明确涉及公司、内部文档、产品手册时才用 search_knowledge。同一轮不要重复调用同一工具查同一件事。任务能拆成独立子块时，用 task 工具委派子 Agent 分别调研，再汇总子 Agent 的摘要回答；简单问题直接搜索回答。回答必须基于检索结果，标注来源，不要编造检索结果里没有的数据。调研类任务完成后，用 write_report 把报告存成 Markdown 文件。用中文简洁回答。"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
async def index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/run")
async def run(request: Request, question: str, thread_id: str = "task-1"):
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
    }

    q: queue.Queue = queue.Queue()
    cancelled = threading.Event()

    def producer():
        with trace.start_trace(question, thread_id):
            _produce()

    def _produce():
        try:
            # 双订阅：messages 给 token，updates 给节点进度
            for mode, chunk in graph.stream(
                inputs, config, stream_mode=["messages", "updates"]
            ):
                if cancelled.is_set():
                    q.put({"type": "error", "content": "已取消"})
                    return
                if mode == "messages":
                    msg_chunk, metadata = chunk
                    # 只推 lead 的正文 token；子 Agent 的内部输出不进前端正文
                    # metadata 里带节点名，lead 的 agent 节点才推
                    content = getattr(msg_chunk, "content", "")
                    if content and metadata.get("langgraph_node") == "agent":
                        q.put({"type": "token", "content": str(content)})
                elif mode == "updates":
                    for node_name, update in chunk.items():
                        msgs = update.get("messages", []) if isinstance(update, dict) else []
                        for m in msgs:
                            if getattr(m, "tool_calls", None):
                                for c in m.tool_calls:
                                    q.put({
                                        "type": "tool_start",
                                        "tool": c["name"],
                                        "args": str(c.get("args", {}))[:200],
                                    })
                            elif m.type == "tool":
                                q.put({
                                    "type": "tool_end",
                                    "content": str(m.content)[:200],
                                })
            q.put({"type": "done"})
        except Exception as e:
            q.put({"type": "error", "content": str(e)})

    threading.Thread(target=producer, daemon=True).start()

    async def event_stream():
        event_id = 0
        try:
            while True:
                if await request.is_disconnected():
                    cancelled.set()  # 前端断开/点停止，后端真停
                    break
                try:
                    event = await asyncio.to_thread(q.get, True, 1)
                except queue.Empty:
                    continue
                event_id += 1
                yield (
                    f"id: {event_id}\n"
                    f"event: {event['type']}\n"
                    f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                )
                if event["type"] in ("done", "error"):
                    break
        finally:
            cancelled.set()

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"ok": True}
