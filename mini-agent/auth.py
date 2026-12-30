"""企业级第 6 步之一：用户系统与隔离（BYOK 的地基）。

- 注册/登录：用户名 + 密码，密码 pbkdf2 加盐哈希存 SQLite，不存明文
- 登录令牌：HMAC 签名的简版 JWT（不引第三方库，原理和 JWT 一样）
- 当前用户：contextvar 传递，工具层据此做知识库隔离

上线注意：MINI_AGENT_SECRET 必须设成长随机串，否则令牌可被伪造；
用户量大后 users 表迁 PostgreSQL，接口不变。
"""

import base64
import contextvars
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "users.db")
TOKEN_TTL = 7 * 24 * 3600  # 登录令牌有效期 7 天

# 当前请求的用户 id，server 在处理请求时设置，工具层读取做隔离
current_user_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_user_id", default=""
)


def _secret() -> bytes:
    return os.environ.get("MINI_AGENT_SECRET", "dev-only-change-me").encode()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS users ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "username TEXT UNIQUE NOT NULL, "
        "password_hash TEXT NOT NULL, "
        "created_at TEXT NOT NULL)"
    )
    return conn


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), 200_000
    ).hex()


def register(username: str, password: str, email: str = "") -> dict:
    username = username.strip()
    if len(username) < 2 or len(password) < 6:
        raise ValueError("用户名至少 2 位，密码至少 6 位")
    email = email.strip()
    if not re.match(r"^[1-9]\d{4,10}@qq\.com$", email, re.I):
        raise ValueError("只支持 QQ 邮箱注册")
    salt = secrets.token_hex(16)
    stored = f"{salt}${_hash_password(password, salt)}"
    conn = _conn()
    try:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, datetime('now'))",
            (username, stored),
        )
        conn.commit()
        user_id = str(cur.lastrowid)
    except sqlite3.IntegrityError:
        raise ValueError("用户名已被注册")
    finally:
        conn.close()
    recovery = secrets.token_hex(8)
    conn = _conn()
    conn.execute("CREATE TABLE IF NOT EXISTS recovery (user_id TEXT PRIMARY KEY, code_hash TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS user_email (user_id TEXT PRIMARY KEY, email TEXT)")
    conn.execute("INSERT OR REPLACE INTO user_email VALUES (?, ?)", (user_id, email))
    conn.execute("INSERT OR REPLACE INTO recovery VALUES (?, ?)",
                 (user_id, hashlib.sha256(recovery.encode()).hexdigest()))
    conn.commit(); conn.close()
    return {"user_id": user_id, "username": username, "token": make_token(user_id),
            "recovery_code": recovery}


def login(username: str, password: str) -> dict:
    conn = _conn()
    row = conn.execute(
        "SELECT id, password_hash FROM users WHERE username = ?", (username.strip(),)
    ).fetchone()
    conn.close()
    if not row:
        raise ValueError("用户名或密码错误")
    salt, expected = row[1].split("$", 1)
    if not hmac.compare_digest(_hash_password(password, salt), expected):
        raise ValueError("用户名或密码错误")
    user_id = str(row[0])
    return {"user_id": user_id, "username": username.strip(), "token": make_token(user_id)}


def make_token(user_id: str) -> str:
    payload = {"uid": user_id, "exp": int(time.time()) + TOKEN_TTL}
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_token(token: str) -> str:
    """验签并返回 user_id；无效或过期返回空串。"""
    try:
        body, sig = token.split(".", 1)
        expected = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return ""
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if payload["exp"] < time.time():
            return ""
        return str(payload["uid"])
    except Exception:
        return ""


def knowledge_collection(user_id: str) -> str:
    """每个用户一个知识库 collection，互不可见；未登录用公共库。"""
    return f"knowledge_user_{user_id}" if user_id else "mini_agent_knowledge"


# 当前请求的用户自带 Key（BYOK）：只在请求期间存在于内存，不落盘、不进日志
# 键名：deepseek / tavily / siliconflow；为空时回退到服务器 .env（本地开发）
current_user_keys: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "current_user_keys", default={}
)


def user_key(name: str, env_name: str) -> str:
    """优先用用户自带 Key，没有则回退服务器环境变量。"""
    return current_user_keys.get().get(name) or os.environ.get(env_name, "")


def reset_password(username: str, recovery_code: str, new_password: str) -> dict:
    """凭注册时的一次性恢复码重置密码，码用后失效并换新码。"""
    if len(new_password) < 6:
        raise ValueError("密码至少 6 位")
    conn = _conn()
    row = conn.execute("SELECT id FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if not row:
        conn.close(); raise ValueError("用户名或恢复码错误")
    user_id = str(row[0])
    conn.execute("CREATE TABLE IF NOT EXISTS recovery (user_id TEXT PRIMARY KEY, code_hash TEXT)")
    rec = conn.execute("SELECT code_hash FROM recovery WHERE user_id = ?", (user_id,)).fetchone()
    if not rec or not hmac.compare_digest(
        hashlib.sha256(recovery_code.strip().encode()).hexdigest(), rec[0]
    ):
        conn.close(); raise ValueError("用户名或恢复码错误")
    salt = secrets.token_hex(16)
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                 (f"{salt}${_hash_password(new_password, salt)}", user_id))
    new_recovery = secrets.token_hex(8)
    conn.execute("UPDATE recovery SET code_hash = ? WHERE user_id = ?",
                 (hashlib.sha256(new_recovery.encode()).hexdigest(), user_id))
    conn.commit(); conn.close()
    return {"ok": True, "recovery_code": new_recovery}


def reset_password_by_email(email: str, new_password: str) -> dict:
    """邮箱验证码验证通过后调用（验证码校验在 server 层）。"""
    if len(new_password) < 6:
        raise ValueError("密码至少 6 位")
    conn = _conn()
    conn.execute("CREATE TABLE IF NOT EXISTS user_email (user_id TEXT PRIMARY KEY, email TEXT)")
    row = conn.execute("SELECT user_id FROM user_email WHERE email = ?", (email.strip(),)).fetchone()
    if not row:
        conn.close(); raise ValueError("该邮箱未注册")
    salt = secrets.token_hex(16)
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?",
                 (f"{salt}${_hash_password(new_password, salt)}", row[0]))
    conn.commit(); conn.close()
    return {"ok": True}


def login_by_email(email: str, password: str) -> dict:
    conn = _conn()
    conn.execute("CREATE TABLE IF NOT EXISTS user_email (user_id TEXT PRIMARY KEY, email TEXT)")
    row = conn.execute("SELECT user_id FROM user_email WHERE email = ?", (email.strip(),)).fetchone()
    if not row:
        conn.close(); raise ValueError("该邮箱未注册")
    user = conn.execute("SELECT username FROM users WHERE id = ?", (row[0],)).fetchone()
    conn.close()
    return login(user[0], password)
