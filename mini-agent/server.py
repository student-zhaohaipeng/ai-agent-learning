"""M4：给 mini-agent 加 FastAPI + SSE 流式服务。

对照 DeerFlow：Gateway（API 服务）+ StreamBridge（事件推流）的极简版。
运行：uvicorn server:app --port 8001
测试：curl -N "http://localhost:8001/run?question=调研一下LangGraph&thread_id=task-3"
"""

import asyncio
import json
import queue
import threading

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage

from mini_agent import graph

app = FastAPI()

SYSTEM_PROMPT = (
    "你是一个调研助手（lead）。任务能拆成独立子块时，用 task 工具委派子 Agent 分别调研，再汇总子 Agent 的摘要回答；简单问题直接搜索回答。回答必须基于搜索结果，标注来源链接，不要编造搜索结果里没有的数据。调研类任务完成后，用 write_report 把报告存成 Markdown 文件。用中文简洁回答。"
)


@app.get("/run")
async def run(question: str, thread_id: str = "task-1"):
    """跑一次 Agent，执行过程以 SSE 事件流实时推送。"""
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
    }

    # graph.stream 是同步迭代器，放线程里跑，事件经队列传给异步响应
    # 对照 DeerFlow StreamBridge：生产者（图执行）和消费者（SSE 连接）解耦
    q: queue.Queue = queue.Queue()

    def producer():
        try:
            for chunk in graph.stream(inputs, config, stream_mode="updates"):
                # chunk 形如 {"agent": {"messages": [...]}}，节点名 -> 状态更新
                for node_name, update in chunk.items():
                    msgs = update.get("messages", []) if isinstance(update, dict) else []
                    for m in msgs:
                        event = {"node": node_name, "type": m.type}
                        if getattr(m, "tool_calls", None):
                            event["tool_calls"] = [c["name"] for c in m.tool_calls]
                        if m.content:
                            event["content"] = str(m.content)[:500]
                        q.put(event)
            q.put({"node": "end", "type": "done"})
        except Exception as e:
            q.put({"node": "error", "type": "error", "content": str(e)})

    threading.Thread(target=producer, daemon=True).start()

    async def event_stream():
        event_id = 0
        while True:
            try:
                event = await asyncio.to_thread(q.get, True, 15)
            except queue.Empty:
                yield ": heartbeat\n\n"  # 心跳：连接活着但暂时没事件
                continue
            event_id += 1
            # SSE 格式：id 行 + data 行 + 空行；id 供断线重连时 Last-Event-ID 对齐
            yield f"id: {event_id}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event["type"] in ("done", "error"):
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"ok": True}
