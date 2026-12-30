"""SMTP 邮箱验证码。配置在 .env：SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASS（授权码）。
没配 SMTP 时 configured() 为 False，上层降级走恢复码，本地开发不卡。
"""

import os
import random
import smtplib
import time
from email.message import EmailMessage

_codes: dict[str, tuple[str, float]] = {}  # email -> (code, expires_at)
TTL = 300  # 5 分钟


def configured() -> bool:
    return bool(os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASS"))


def send_code(email: str) -> None:
    code = f"{random.randint(0, 999999):06d}"
    _codes[email] = (code, time.time() + TTL)
    msg = EmailMessage()
    msg["Subject"] = "mini-agent 验证码"
    msg["From"] = os.environ["SMTP_USER"]
    msg["To"] = email
    msg.set_content(f"你的验证码是 {code}，5 分钟内有效。如非本人操作请忽略。")
    host = os.environ.get("SMTP_HOST", "smtp.qq.com")
    port = int(os.environ.get("SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, timeout=15) as smtp:
        smtp.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"])
        smtp.send_message(msg)


def verify_code(email: str, code: str) -> bool:
    item = _codes.get(email)
    if not item:
        return False
    saved, expires = item
    if time.time() > expires or saved != code.strip():
        return False
    del _codes[email]  # 一次性
    return True
