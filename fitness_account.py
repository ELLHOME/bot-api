"""
Аккаунты Силуэтики: вход через телеграм-бота и хранение данных приложения.

Вход: сайт берёт одноразовый код (/fitness/auth/start) и открывает бота по ссылке
t.me/<бот>?start=login_<код>. Бот спрашивает «Войти?», человек подтверждает кнопкой,
а сайт, опрашивая /fitness/auth/poll, получает ключ сессии. Подтверждение кнопкой
нужно, чтобы чужая ссылка не впустила постороннего в ваш аккаунт одним «Запустить».

Данные: один JSON-снимок на телеграм-аккаунт с номером версии (rev). Запись идёт
только поверх той версии, которую клиент видел, иначе 409 с текущим снимком —
так два устройства не затирают друг друга молча. Фото в снимок не входят.

Без DATABASE_URL можно задать FITNESS_ACCOUNTS_SQLITE=<файл> для локальной проверки.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

LOGIN_TTL = 600                       # секунд живёт код входа
SESSION_IDLE_TTL = 400 * 86400        # сессия без единого обращения больше года — забываем
MAX_DATA_BYTES = int(os.getenv("FITNESS_SYNC_MAX_BYTES", str(1_500_000)))
CODE_RE = re.compile(r"^[A-Za-z0-9_-]{16,40}$")

PG_URL = (os.getenv("DATABASE_URL") or "").strip()
LITE_PATH = (os.getenv("FITNESS_ACCOUNTS_SQLITE") or "").strip()
ENABLED = bool(PG_URL or LITE_PATH)

_schema_ready = False
_bot_name = (os.getenv("FITNESS_BOT_USERNAME") or "").strip().lstrip("@")
_tg_api = None

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fit_logins ("
    "code TEXT PRIMARY KEY, created_at BIGINT NOT NULL, status TEXT NOT NULL, "
    "tg_id TEXT, name TEXT, username TEXT)",
    "CREATE TABLE IF NOT EXISTS fit_sessions ("
    "token_hash TEXT PRIMARY KEY, tg_id TEXT NOT NULL, created_at BIGINT NOT NULL, "
    "last_seen BIGINT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS fit_users ("
    "tg_id TEXT PRIMARY KEY, name TEXT, username TEXT, data TEXT, prev_data TEXT, "
    "rev BIGINT NOT NULL DEFAULT 0, updated_at BIGINT, created_at BIGINT NOT NULL)",
)


def db_kind() -> str:
    """Где лежит база — без адреса и паролей, только чтобы понять, надёжна ли она."""
    if PG_URL:
        host = (urlparse(PG_URL).hostname or "").lower()
        if "render.com" in host or host.startswith("dpg-"):
            return "render"
        if "neon.tech" in host:
            return "neon"
        if "supabase" in host:
            return "supabase"
        return "other"
    return "sqlite" if LITE_PATH else "none"


class _Cur:
    """Один стиль параметров (%s) и для Postgres, и для SQLite."""

    def __init__(self, cur, lite: bool):
        self._cur = cur
        self._lite = lite

    def execute(self, sql: str, params: tuple = ()):
        self._cur.execute(sql.replace("%s", "?") if self._lite else sql, params)
        return self

    def fetchone(self):
        return self._cur.fetchone()

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount


@contextmanager
def _db():
    global _schema_ready
    if PG_URL:
        import psycopg2
        conn = psycopg2.connect(PG_URL, connect_timeout=5)
        lite = False
    else:
        import sqlite3
        conn = sqlite3.connect(LITE_PATH, timeout=5)
        lite = True
    try:
        cur = _Cur(conn.cursor(), lite)
        if not _schema_ready:
            for stmt in SCHEMA:
                cur.execute(stmt)
            _schema_ready = True
        yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now() -> int:
    return int(time.time())


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _bot_username() -> str:
    global _bot_name
    if not _bot_name and _tg_api:
        me = _tg_api("getMe", {}) or {}
        _bot_name = str((me.get("result") or {}).get("username") or "")
    return _bot_name


def _display_name(user: dict) -> str:
    name = " ".join(str(user.get(k) or "").strip() for k in ("first_name", "last_name")).strip()
    return name[:60] or "Без имени"


# ── Телеграм ─────────────────────────────────────────────────────────
def _send(chat_id: str, text: str, keyboard: list | None = None) -> None:
    payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
    if keyboard:
        payload["reply_markup"] = {"inline_keyboard": keyboard}
    if _tg_api:
        _tg_api("sendMessage", payload)


def _pending_login(cur, code: str):
    row = cur.execute(
        "SELECT created_at, status FROM fit_logins WHERE code = %s", (code,)
    ).fetchone()
    if not row or row[1] != "pending" or _now() - int(row[0]) > LOGIN_TTL:
        return None
    return row


def handle_tg(update: dict) -> bool:
    """Обрабатывает вход в Силуэтику. True — апдейт наш, дальше его не передаём."""
    cq = update.get("callback_query")
    if cq:
        data = str(cq.get("data") or "")
        if not data.startswith("fl:"):
            return False
        if _tg_api:
            _tg_api("answerCallbackQuery", {"callback_query_id": cq.get("id")})
        parts = data.split(":", 2)
        msg = cq.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        user = cq.get("from") or {}
        reply = "Вход в Силуэтику отменён."
        if ENABLED and len(parts) == 3 and CODE_RE.match(parts[2]) and user.get("id"):
            code = parts[2]
            try:
                with _db() as cur:
                    if not _pending_login(cur, code):
                        reply = "Эта ссылка для входа устарела. Нажмите «Войти через Telegram» в приложении ещё раз."
                    elif parts[1] == "y":
                        tg_id, name = str(user["id"]), _display_name(user)
                        username = str(user.get("username") or "")[:40]
                        cur.execute(
                            "UPDATE fit_logins SET status = 'ok', tg_id = %s, name = %s, username = %s "
                            "WHERE code = %s", (tg_id, name, username, code))
                        cur.execute(
                            "INSERT INTO fit_users (tg_id, name, username, rev, created_at) "
                            "VALUES (%s, %s, %s, 0, %s) ON CONFLICT (tg_id) DO UPDATE SET "
                            "name = EXCLUDED.name, username = EXCLUDED.username",
                            (tg_id, name, username, _now()))
                        reply = "Готово, вы вошли. Вернитесь в Силуэтику: данные подтянутся сами."
                    else:
                        cur.execute("UPDATE fit_logins SET status = 'declined' WHERE code = %s", (code,))
            except Exception as e:
                print(f"⚠️ Вход в Силуэтику не подтвердился: {e}")
                reply = "Не получилось подтвердить вход. Попробуйте ещё раз через минуту."
        if chat_id and msg.get("message_id") and _tg_api:
            _tg_api("editMessageText", {"chat_id": chat_id, "message_id": msg["message_id"], "text": reply})
        return True

    msg = update.get("message") or {}
    text = str(msg.get("text") or "").strip()
    if not text.startswith("/start login_"):
        return False
    chat_id = str((msg.get("chat") or {}).get("id", ""))
    code = text[len("/start login_"):].strip()
    if not chat_id:
        return True
    if not ENABLED or not CODE_RE.match(code):
        _send(chat_id, "Вход в Силуэтику сейчас недоступен. Попробуйте позже.")
        return True
    try:
        with _db() as cur:
            ok = bool(_pending_login(cur, code))
    except Exception as e:
        print(f"⚠️ Код входа в Силуэтику не проверен: {e}")
        ok = False
    if not ok:
        _send(chat_id, "Эта ссылка для входа устарела. Нажмите «Войти через Telegram» в приложении ещё раз.")
        return True
    _send(
        chat_id,
        "Вход в Силуэтику\n\nПодтвердите, что это вы нажали «Войти через Telegram» в приложении. "
        "Если вы этого не делали, нажмите «Отмена».",
        [[{"text": "Войти", "callback_data": f"fl:y:{code}"},
          {"text": "Отмена", "callback_data": f"fl:n:{code}"}]],
    )
    return True


# ── HTTP ─────────────────────────────────────────────────────────────
class SyncIn(BaseModel):
    baseRev: int = 0
    data: dict[str, Any] = {}


def _user_from(request: Request, cur):
    auth = request.headers.get("authorization") or ""
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if not token or len(token) > 100:
        return None
    th = _hash(token)
    row = cur.execute(
        "SELECT s.tg_id, s.last_seen, u.name, u.username FROM fit_sessions s "
        "JOIN fit_users u ON u.tg_id = s.tg_id WHERE s.token_hash = %s", (th,)
    ).fetchone()
    if not row:
        return None
    if _now() - int(row[1]) > SESSION_IDLE_TTL:
        cur.execute("DELETE FROM fit_sessions WHERE token_hash = %s", (th,))
        return None
    if _now() - int(row[1]) > 3600:
        cur.execute("UPDATE fit_sessions SET last_seen = %s WHERE token_hash = %s", (_now(), th))
    return {"tgId": row[0], "name": row[2] or "", "username": row[3] or "", "tokenHash": th}


def _public_user(user: dict) -> dict:
    return {"name": user["name"], "username": user["username"]}


def build_router(rate_ok, client_ip, tg_api=None) -> APIRouter:
    global _tg_api
    _tg_api = tg_api
    router = APIRouter(prefix="/fitness", tags=["fitness-account"])

    def off():
        return JSONResponse({"ok": False, "error": "Аккаунты сейчас недоступны."}, status_code=503)

    def limited(request: Request, bucket: str, limit: int):
        if rate_ok(client_ip(request), limit, bucket):
            return None
        return JSONResponse({"ok": False, "error": "Слишком много запросов. Подождите пару минут."}, status_code=429)

    def unauthorized():
        return JSONResponse({"ok": False, "error": "Нужно войти заново.", "auth": False}, status_code=401)

    def failed(e: Exception):
        print(f"⚠️ Аккаунт Силуэтики: {e}")
        return JSONResponse({"ok": False, "error": "Сервер не смог обратиться к базе. Попробуйте позже."}, status_code=503)

    @router.get("/auth/status")
    def auth_status():
        return {"ok": True, "enabled": ENABLED, "db": db_kind(), "bot": bool(_bot_username())}

    @router.post("/auth/start")
    def auth_start(request: Request):
        if not ENABLED:
            return off()
        blocked = limited(request, "faccstart", 12)
        if blocked:
            return blocked
        bot = _bot_username()
        if not bot:
            return JSONResponse({"ok": False, "error": "Бот сейчас недоступен. Попробуйте позже."}, status_code=503)
        code = secrets.token_urlsafe(18)
        try:
            with _db() as cur:
                cur.execute("DELETE FROM fit_logins WHERE created_at < %s", (_now() - LOGIN_TTL,))
                cur.execute(
                    "INSERT INTO fit_logins (code, created_at, status) VALUES (%s, %s, 'pending')",
                    (code, _now()))
        except Exception as e:
            return failed(e)
        return {"ok": True, "code": code, "link": f"https://t.me/{bot}?start=login_{code}", "expiresIn": LOGIN_TTL}

    @router.get("/auth/poll")
    def auth_poll(code: str, request: Request):
        if not ENABLED:
            return off()
        blocked = limited(request, "faccpoll", 600)
        if blocked:
            return blocked
        if not CODE_RE.match(code or ""):
            return {"ok": True, "status": "expired"}
        try:
            with _db() as cur:
                row = cur.execute(
                    "SELECT created_at, status, tg_id, name, username FROM fit_logins WHERE code = %s",
                    (code,)).fetchone()
                if not row or _now() - int(row[0]) > LOGIN_TTL:
                    return {"ok": True, "status": "expired"}
                if row[1] != "ok":
                    return {"ok": True, "status": row[1]}
                token = secrets.token_urlsafe(32)
                cur.execute(
                    "INSERT INTO fit_sessions (token_hash, tg_id, created_at, last_seen) VALUES (%s, %s, %s, %s)",
                    (_hash(token), row[2], _now(), _now()))
                # Ключ выдаётся один раз: второй опрос того же кода уже ничего не получит.
                cur.execute("DELETE FROM fit_logins WHERE code = %s", (code,))
                return {"ok": True, "status": "ok", "token": token,
                        "user": {"name": row[3] or "", "username": row[4] or ""}}
        except Exception as e:
            return failed(e)

    @router.post("/auth/logout")
    def auth_logout(request: Request):
        if not ENABLED:
            return off()
        try:
            with _db() as cur:
                user = _user_from(request, cur)
                if user:
                    cur.execute("DELETE FROM fit_sessions WHERE token_hash = %s", (user["tokenHash"],))
        except Exception as e:
            return failed(e)
        return {"ok": True}

    @router.get("/sync")
    def sync_get(request: Request):
        if not ENABLED:
            return off()
        blocked = limited(request, "faccsync", 240)
        if blocked:
            return blocked
        try:
            with _db() as cur:
                user = _user_from(request, cur)
                if not user:
                    return unauthorized()
                row = cur.execute(
                    "SELECT data, rev, updated_at FROM fit_users WHERE tg_id = %s", (user["tgId"],)
                ).fetchone()
        except Exception as e:
            return failed(e)
        data = json.loads(row[0]) if row and row[0] else None
        return {"ok": True, "user": _public_user(user), "rev": int(row[1] if row else 0),
                "updatedAt": int(row[2] or 0) if row else 0, "data": data}

    @router.post("/sync")
    def sync_put(body: SyncIn, request: Request):
        if not ENABLED:
            return off()
        blocked = limited(request, "faccsync", 240)
        if blocked:
            return blocked
        raw = json.dumps(body.data or {}, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode()) > MAX_DATA_BYTES:
            return JSONResponse({"ok": False, "error": "Слишком много данных для синхронизации."}, status_code=413)
        try:
            with _db() as cur:
                user = _user_from(request, cur)
                if not user:
                    return unauthorized()
                now = _now()
                cur.execute(
                    "UPDATE fit_users SET prev_data = data, data = %s, rev = rev + 1, updated_at = %s "
                    "WHERE tg_id = %s AND rev = %s",
                    (raw, now, user["tgId"], int(body.baseRev)))
                changed = cur.rowcount == 1
                row = cur.execute(
                    "SELECT data, rev, updated_at FROM fit_users WHERE tg_id = %s", (user["tgId"],)
                ).fetchone()
        except Exception as e:
            return failed(e)
        if not changed:
            return JSONResponse({
                "ok": False, "conflict": True, "rev": int(row[1]), "updatedAt": int(row[2] or 0),
                "data": json.loads(row[0]) if row[0] else None,
            }, status_code=409)
        return {"ok": True, "rev": int(row[1]), "updatedAt": int(row[2] or 0)}

    return router
