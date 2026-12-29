"""会话列表与历史记录：按用户存会话和消息，刷新/换设备能接着聊。

checkpoint 存的是 Agent 的内部状态（给模型恢复上下文），
这里存的是给人看的聊天记录（标题、消息列表），两份数据职责不同。
"""

import os
import sqlite3
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "sessions.db")


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL, "
        "created_at REAL NOT NULL, updated_at REAL NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS messages ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
        "role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL)"
    )
    return conn


def create_session(user_id: str, title: str = "新会话") -> dict:
    sid = uuid.uuid4().hex[:16]
    now = time.time()
    conn = _conn()
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
        (sid, str(user_id), title[:50], now, now),
    )
    conn.commit()
    conn.close()
    return {"id": sid, "title": title[:50]}


def list_sessions(user_id: str) -> list[dict]:
    conn = _conn()
    rows = conn.execute(
        "SELECT id, title, updated_at FROM sessions WHERE user_id = ? "
        "ORDER BY updated_at DESC LIMIT 50",
        (str(user_id),),
    ).fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "updated_at": r[2]} for r in rows]


def _owns(conn, session_id: str, user_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sessions WHERE id = ? AND user_id = ?",
        (session_id, str(user_id)),
    ).fetchone()
    return row is not None


def get_messages(session_id: str, user_id: str) -> list[dict] | None:
    conn = _conn()
    if not _owns(conn, session_id, user_id):
        conn.close()
        return None
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]


def add_message(session_id: str, user_id: str, role: str, content: str) -> bool:
    conn = _conn()
    if not _owns(conn, session_id, user_id):
        conn.close()
        return False
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (session_id, role, content, time.time()),
    )
    # 第一条用户消息当标题；每次更新时间，列表按最近排
    if role == "user":
        conn.execute(
            "UPDATE sessions SET title = CASE WHEN title = '新会话' THEN ? ELSE title END, "
            "updated_at = ? WHERE id = ?",
            (content[:30], time.time(), session_id),
        )
    else:
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (time.time(), session_id),
        )
    conn.commit()
    conn.close()
    return True


def delete_session(session_id: str, user_id: str) -> bool:
    conn = _conn()
    if not _owns(conn, session_id, user_id):
        conn.close()
        return False
    conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()
    return True
