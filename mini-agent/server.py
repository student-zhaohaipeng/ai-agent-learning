"""企业级第 1 步：token 级逐字流式 + 前端页面。

M4 是节点级（一块一块），这版换 stream_mode=["messages","updates"] 双订阅：
- messages：模型逐 token 吐字 -> token 事件，前端逐字显示
- updates：节点跑完 -> tool/status 事件，前端单独一行显示进度
事件分型：token / tool_start / tool_end / status / done / error

运行：uvicorn server:app --port 8001
打开：http://localhost:8001
"""

import asyncio
import hmac
import json
import os
import queue
import threading
import time
from collections import defaultdict, deque

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage

import auth
import guard
import mailer
import rag
import sessions
import trace
from mini_agent import graph

app = FastAPI()

# 限流：滑动窗口，按用户（未登录按 IP）。单机内存版，多副本上线换 Redis，接口不变。
RATE_LIMITS = {"/run": (20, 60), "/upload": (10, 60), "/auth/login": (10, 60), "/auth/register": (5, 60)}
_rate_hits: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def _rate_limited(key: str, limit: int, window: int, peek: bool = False) -> bool:
    now = time.time()
    with _rate_lock:
        hits = _rate_hits[key]
        while hits and hits[0] <= now - window:
            hits.popleft()
        if len(hits) >= limit:
            return True
        if not peek:
            hits.append(now)
        return False


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    rule = RATE_LIMITS.get(request.url.path)
    if rule:
        limit, window = rule
        uid = auth.verify_token(request.query_params.get("auth_token", ""))
        who = f"user-{uid}" if uid else f"ip-{request.client.host if request.client else '?'}"
        if _rate_limited(f"{request.url.path}:{who}", limit, window, peek=bool(request.headers.get("x-probe"))):
            return JSONResponse(
                {"error": "请求太频繁，请稍后再试"}, status_code=429
            )
    return await call_next(request)

SYSTEM_PROMPT = (
    "你是一个调研助手（lead）。内部文档、公司制度、产品手册类问题先用 search_knowledge 查知识库，回答标注来源文件，知识库没有就明确说没有、不要编造；最新外部信息和通用技术概念用 web_search，不要为这类问题查内部知识库；只有问题明确涉及公司、内部文档、产品手册时才用 search_knowledge。同一轮不要重复调用同一工具查同一件事。任务能拆成独立子块时，用 task 工具委派子 Agent 分别调研，再汇总子 Agent 的摘要回答；简单问题直接搜索回答。回答必须基于检索结果，标注来源，不要编造检索结果里没有的数据。调研类任务完成后，用 write_report 把报告存成 Markdown 文件。用中文简洁回答。"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.post("/auth/register")
async def register(request: Request):
    body = await request.json()
    if mailer.configured() and not mailer.verify_code(body.get("email", ""), body.get("code", "")):
        return JSONResponse({"error": "验证码错误或已过期"}, status_code=400)
    try:
        return auth.register(body.get("username", ""), body.get("password", ""), body.get("email", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/auth/login-by-email")
async def login_by_email(request: Request):
    body = await request.json()
    try:
        return auth.login_by_email(body.get("email", ""), body.get("password", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=401)


@app.post("/auth/login")
async def login(request: Request):
    body = await request.json()
    try:
        return auth.login(body.get("username", ""), body.get("password", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=401)


@app.post("/auth/reset-by-email")
async def reset_by_email(request: Request):
    body = await request.json()
    if mailer.configured() and not mailer.verify_code(body.get("email", ""), body.get("code", "")):
        return JSONResponse({"error": "验证码错误或已过期"}, status_code=400)
    try:
        return auth.reset_password_by_email(body.get("email", ""), body.get("password", ""))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/auth/reset")
async def reset(request: Request):
    body = await request.json()
    try:
        return auth.reset_password(
            body.get("username", ""), body.get("recovery_code", ""), body.get("password", "")
        )
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


def _page(name: str):
    # 页面不缓存：发新版后用户刷新即生效，避免旧页面顶替（2026-12-30 实测坑）
    return FileResponse(os.path.join(BASE_DIR, name), headers={"Cache-Control": "no-cache"})


@app.get("/")
async def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/chat")


@app.get("/login")
async def login_page():
    return _page("login.html")


@app.get("/chat")
async def chat_page():
    return _page("index.html")


@app.post("/auth/send-code")
async def send_code(request: Request):
    body = await request.json()
    email = body.get("email", "").strip()
    if not email:
        return JSONResponse({"error": "先填邮箱"}, status_code=400)
    if not mailer.configured():
        return {"ok": True, "smtp": False, "msg": "服务器未配 SMTP，跳过验证码"}
    try:
        mailer.send_code(email)
        return {"ok": True, "smtp": True}
    except Exception as e:
        return JSONResponse({"error": f"邮件发送失败：{e}"}, status_code=500)


def _authorized(request: Request) -> bool:
    """设了 MINI_AGENT_TOKEN 才鉴权；EventSource 不能带请求头，支持 ?token= 传参。"""
    expected = os.environ.get("MINI_AGENT_TOKEN", "")
    if not expected:
        return True
    # 已登录用户直接放行，不再叠加接口令牌（两道门冗余，2026-12-30 修）
    if auth.verify_token(request.query_params.get("auth_token", "")):
        return True
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    given = given or request.query_params.get("token", "")
    return hmac.compare_digest(given, expected)


@app.get("/run")
async def run(request: Request, question: str, thread_id: str = "task-1"):
    if request.headers.get("x-probe"):
        # 前端探活：只回状态，不跑 Agent（限流中间件已先判 429）
        if not _authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse({"ok": True})
    if not _authorized(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    user_id = auth.verify_token(request.query_params.get("auth_token", ""))
    if os.environ.get("MINI_AGENT_REQUIRE_LOGIN") == "1" and not user_id:
        return JSONResponse({"error": "login required"}, status_code=401)
    if user_id:
        thread_id = f"user-{user_id}-{thread_id}"  # 会话按用户隔离
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
    }

    injection = guard.detect_injection(question)
    if injection:
        rag.log_event("injection_detected", {"patterns": injection})
    session_id = request.query_params.get("session_id", "")
    if user_id and session_id:
        sessions.add_message(session_id, user_id, "user", question)

    q: queue.Queue = queue.Queue()
    cancelled = threading.Event()

    user_keys = {
        "deepseek": request.query_params.get("ds_key", ""),
        "tavily": request.query_params.get("tv_key", ""),
        "siliconflow": request.query_params.get("sf_key", ""),
        "model": request.query_params.get("model", ""),
        "base_url": request.query_params.get("base_url", ""),
    }

    def producer():
        auth.current_user_id.set(user_id)
        auth.current_user_keys.set({k: v for k, v in user_keys.items() if v})
        with trace.start_trace(question, thread_id):
            _produce()

    def _produce():
        answer_parts = []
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
                        answer_parts.append(str(content))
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
            if user_id and session_id and answer_parts:
                sessions.add_message(session_id, user_id, "assistant", "".join(answer_parts))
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


def _user_id(request: Request) -> str:
    return auth.verify_token(
        request.query_params.get("auth_token", "")
        or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    )


@app.get("/sessions")
async def list_sessions(request: Request):
    uid = _user_id(request)
    if not uid:
        return JSONResponse({"error": "login required"}, status_code=401)
    return {"sessions": sessions.list_sessions(uid)}


@app.post("/sessions")
async def create_session(request: Request):
    uid = _user_id(request)
    if not uid:
        return JSONResponse({"error": "login required"}, status_code=401)
    return sessions.create_session(uid)


@app.get("/sessions/{session_id}/messages")
async def session_messages(session_id: str, request: Request):
    uid = _user_id(request)
    msgs = sessions.get_messages(session_id, uid) if uid else None
    if msgs is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"messages": msgs}


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request):
    uid = _user_id(request)
    if not uid or not sessions.delete_session(session_id, uid):
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"ok": True}


@app.post("/upload")
async def upload(request: Request, file: UploadFile = File(...)):
    """上传文档入库到当前用户的知识库（.md/.txt/.pdf，限 10MB）。"""
    uid = _user_id(request)
    if not uid:
        return JSONResponse({"error": "login required"}, status_code=401)
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith((".md", ".txt", ".pdf")):
        return JSONResponse({"error": "只支持 .md/.txt/.pdf"}, status_code=400)
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        return JSONResponse({"error": "文件超过 10MB"}, status_code=400)
    upload_dir = os.path.join(BASE_DIR, "uploads", f"user-{uid}")
    os.makedirs(upload_dir, exist_ok=True)
    path = os.path.join(upload_dir, name)
    with open(path, "wb") as f:
        f.write(data)
    # 入库要调 embedding，用请求带的用户硅基流动 Key
    auth.current_user_id.set(uid)
    auth.current_user_keys.set(
        {"siliconflow": request.query_params.get("sf_key", "")}
        if request.query_params.get("sf_key")
        else {}
    )
    try:
        result = await asyncio.to_thread(
            rag.ingest_file, path, name, auth.knowledge_collection(uid)
        )
    except Exception as e:
        return JSONResponse({"error": f"入库失败：{e}"}, status_code=400)
    return {"ok": True, **result}


@app.get("/documents")
async def list_documents(request: Request):
    uid = _user_id(request)
    if not uid:
        return JSONResponse({"error": "login required"}, status_code=401)
    docs = await asyncio.to_thread(rag.list_documents, auth.knowledge_collection(uid))
    return {"documents": docs}


@app.delete("/documents")
async def delete_document(request: Request, file: str):
    uid = _user_id(request)
    if not uid:
        return JSONResponse({"error": "login required"}, status_code=401)
    result = await asyncio.to_thread(
        rag.delete_document, os.path.basename(file), auth.knowledge_collection(uid)
    )
    # 上传的原文件一并删，示例文档不在 uploads 里不受影响
    path = os.path.join(BASE_DIR, "uploads", f"user-{uid}", os.path.basename(file))
    if os.path.isfile(path):
        os.remove(path)
    return {"ok": True, **result}


@app.get("/health")
async def health():
    return {"ok": True}
