"""企业级第 4 步：可观测性——每次运行一条链路追踪（trace）。

一次运行 = 一条 trace，里面每个模型调用/工具调用是一个 span：
谁调的、调了什么、耗时多少、用了多少 token、成功还是失败。
运行结束整条写进 logs/traces.jsonl，并打印一行汇总。

企业里这层通常接 LangSmith / OpenTelemetry；本地学习自己实现，
原理一样：trace_id 串起整条链，span 记录每一步。
"""

import contextvars
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "logs", "traces.jsonl")

_current: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "current_trace", default=None
)


@contextmanager
def start_trace(question: str, thread_id: str = ""):
    """开始一条 trace；退出时落盘并打印汇总。嵌套调用复用外层 trace。"""
    if _current.get() is not None:
        yield _current.get()
        return
    trace = {
        "run_id": uuid.uuid4().hex[:12],
        "thread_id": thread_id,
        "question": question[:200],
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "spans": [],
    }
    token = _current.set(trace)
    started = time.time()
    try:
        yield trace
    finally:
        trace["seconds"] = round(time.time() - started, 3)
        trace["total_tokens"] = sum(s.get("tokens", 0) for s in trace["spans"])
        trace["model_calls"] = sum(1 for s in trace["spans"] if s["kind"] == "model")
        trace["tool_calls"] = sum(1 for s in trace["spans"] if s["kind"] == "tool")
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
        print(
            f"[trace {trace['run_id']}] {trace['seconds']}s "
            f"模型{trace['model_calls']}次 工具{trace['tool_calls']}次 "
            f"token={trace['total_tokens']}"
        )
        _current.reset(token)


@contextmanager
def span(kind: str, name: str, detail: str = ""):
    """记录一步：kind=model/tool，name=谁/什么工具。无 trace 时静默跳过。"""
    trace = _current.get()
    if trace is None:
        yield {}
        return
    record = {"kind": kind, "name": name, "detail": detail[:200]}
    started = time.time()
    try:
        yield record
        record["ok"] = True
    except Exception as e:
        record["ok"] = False
        record["error"] = str(e)[:200]
        raise
    finally:
        record["seconds"] = round(time.time() - started, 3)
        trace["spans"].append(record)
