# -*- coding: utf-8 -*-
"""Minio AI Web 2.2 «Жёлтое солнце» — веб-сервер с НАТИВНЫМ контекстом 200K.

Стек:
  * Python (стандартная библиотека) — этот сервер;
  * llama.cpp (llama-server) + Qwen3.5 2B/0.8B GGUF — нативное внимание
    модели до 262 144 токенов, рабочее окно 204 800 токенов (200K);
  * web/ — интерфейс в духе DeepSeek/ChatGPT: сайдбар с историей чатов,
    стриминг ответов, markdown, тёмная/светлая темы, настройки.

Данные владельца (НЕ удаляются и НЕ сбрасываются):
  * web_chats.json    — история чатов веб-интерфейса;
  * chat_memory.json  — долгая память (читается; имя и факты добавляются в
                        системный промпт локальной модели);
  * out_chat_100m/    — старые веса Minio 88M (не используются этим сервером).

Публичный режим (--public): у каждого браузера своя сессия (cookie minio_sid),
свои чаты и настройки; личные файлы владельца не читаются.

Запуск: MinioWeb.exe | minio_web.bat | python web_server.py --open
"""
import argparse
import base64
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import llm_backend  # noqa: E402
import image_backend  # noqa: E402
from llm_backend import BackendError, LlamaBackend  # noqa: E402

APP_VERSION = "2.2.0"
APP_CODENAME = "Жёлтое солнце"
GITHUB_REPO = "MinionCVO/minio-ai"
ALLOWED_ORIGINS = {"https://minioncvo.github.io"}

WEB_DIR = os.path.join(HERE, "web")
CHATS_PATH = os.path.join(HERE, "web_chats.json")
MEMORY_PATH = os.path.join(HERE, "chat_memory.json")
MAX_BODY = 8 * 1024 * 1024          # 8 МБ на JSON-запрос (хватает на ~500K символов)
MAX_INPUT_CHARS = 600_000           # ~170K токенов одним сообщением
PUBLIC_MAX_INPUT_CHARS = 600_000    # 200K — главная фича, ограничение по окну модели
PUBLIC_RATE_LIMIT = 40
PUBLIC_RATE_WINDOW = 300

DEFAULT_SYSTEM_PROMPT = (
    "Ты — Minio AI, дружелюбный и честный помощник. Отвечай на языке пользователя, "
    "понятно и по делу. Если не уверен в факте — честно скажи об этом, не выдумывай. "
    "Оформляй ответ аккуратно: markdown, списки, короткие абзацы и блоки кода, где уместно. "
    "Ты умеешь создавать картинки: если просят нарисовать или сгенерировать изображение, не говори, что не умеешь — "
    "подскажи написать «нарисуй …» или нажать кнопку «Картинки»."
)
DEFAULT_SETTINGS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 1024,
    "system_prompt": "",
}
MONTHS_RU = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)

LOCK = threading.RLock()
LLM = None
IMAGE = None
BACKEND_CFG = {}
QUIET = False
STORE = {"active": None, "chats": {}, "settings": {}}

PUBLIC_MODE = False
SESSION_DIR = None
SESSIONS_FILE = None
SESSION_STORES = {}
PUBLIC_RATE = {}
UPDATE_CHECK_CACHE = {"ts": 0.0, "data": None}


# ---------------------------------------------------------------------------
#  Настройки и память
# ---------------------------------------------------------------------------
def _clean_settings(raw, public=False):
    raw = raw if isinstance(raw, dict) else {}
    out = dict(DEFAULT_SETTINGS)
    try:
        if "temperature" in raw:
            out["temperature"] = max(0.0, min(2.0, float(str(raw["temperature"]).replace(",", "."))))
        if "top_p" in raw:
            out["top_p"] = max(0.1, min(1.0, float(str(raw["top_p"]).replace(",", "."))))
        if "max_tokens" in raw:
            out["max_tokens"] = int(float(raw["max_tokens"]))
        if "system_prompt" in raw:
            out["system_prompt"] = str(raw.get("system_prompt") or "")[:4000]
    except (TypeError, ValueError):
        pass
    max_out = 2048 if public else 8192
    out["max_tokens"] = max(32, min(max_out, int(out.get("max_tokens") or 1024)))
    out["system_prompt"] = str(out.get("system_prompt") or "").strip()
    return out


def _settings_for(store):
    return _clean_settings((store or {}).get("settings") or {}, PUBLIC_MODE)


def _read_memory():
    """Прочитать chat_memory.json (только чтение, файл владельца не меняем)."""
    if PUBLIC_MODE:
        return {"name": None, "facts": []}
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
        name = data.get("name")
        facts = data.get("facts") if isinstance(data.get("facts"), list) else []
        return {"name": str(name) if name else None, "facts": [str(x) for x in facts[:50]]}
    except Exception:
        return {"name": None, "facts": []}


def _compose_system(store):
    s = _settings_for(store)
    base = s.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    if not PUBLIC_MODE:
        mem = _read_memory()
        name = mem.get("name")
        if name:
            base += f"\n\nПользователя зовут {name}."
        facts = mem.get("facts") or []
        if facts:
            base += "\nЧто известно о пользователе: " + "; ".join(facts[:20]) + "."
    now = time.localtime()
    base += (f"\n\nСегодня {now.tm_mday} {MONTHS_RU[now.tm_mon - 1]} {now.tm_year} г. "
             "Отвечай на языке пользователя.")
    return base


# ---------------------------------------------------------------------------
#  Хранилище чатов (личное или сессионное в публичном режиме)
# ---------------------------------------------------------------------------
def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _default_public_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "MinioAI", "public_data")


def _clean_chats(raw):
    chats = raw.get("chats") if isinstance(raw, dict) else {}
    if not isinstance(chats, dict):
        chats = {}
    for cid, c in list(chats.items()):
        if not isinstance(c, dict):
            chats.pop(cid, None)
            continue
        c.setdefault("id", cid)
        c.setdefault("title", "Новый чат")
        c.setdefault("created", _now_iso())
        c.setdefault("updated", c.get("created", _now_iso()))
        c.setdefault("updated_ts", 0.0)
        msgs = []
        for m in c.get("messages") or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            text = m.get("text")
            if not isinstance(text, str):
                text = "" if text is None else str(text)
            m["text"] = text
            m.setdefault("time", int(time.time()))
            msgs.append(m)
        c["messages"] = msgs
    active = raw.get("active") if isinstance(raw, dict) else None
    if active not in chats:
        active = None
    return chats, active


def _load_public_sessions():
    global SESSION_STORES
    data = {}
    try:
        with open(SESSIONS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    raw_sessions = data.get("sessions") if isinstance(data, dict) else {}
    if not isinstance(raw_sessions, dict):
        raw_sessions = {}
    stores = {}
    for sid, raw in raw_sessions.items():
        if not re.fullmatch(r"[a-f0-9]{32}", str(sid)) or not isinstance(raw, dict):
            continue
        chats, active = _clean_chats(raw)
        stores[sid] = {
            "active": active,
            "chats": chats,
            "settings": _clean_settings(raw.get("settings") if isinstance(raw.get("settings"), dict) else {}, True),
        }
    SESSION_STORES = stores


def _save_public_sessions_locked():
    if not SESSIONS_FILE:
        return
    try:
        os.makedirs(os.path.dirname(SESSIONS_FILE), exist_ok=True)
        tmp = SESSIONS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sessions": SESSION_STORES}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, SESSIONS_FILE)
    except Exception as e:  # noqa: BLE001
        print(f"[web] не удалось сохранить {SESSIONS_FILE}: {e}", flush=True)


def load_store():
    global STORE
    if PUBLIC_MODE:
        _load_public_sessions()
        STORE = {"active": None, "chats": {}, "settings": {}}
        return
    data = {}
    try:
        with open(CHATS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    chats, active = _clean_chats(data)
    STORE = {
        "active": active,
        "chats": chats,
        "settings": _clean_settings(data.get("settings") if isinstance(data, dict) and isinstance(data.get("settings"), dict) else {}, False),
    }


def save_store_locked():
    """Сохранить хранилище. Вызывается под LOCK."""
    if PUBLIC_MODE:
        _save_public_sessions_locked()
        return
    try:
        tmp = CHATS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(STORE, f, ensure_ascii=False, indent=1)
        os.replace(tmp, CHATS_PATH)
    except Exception as e:  # noqa: BLE001
        print(f"[web] не удалось сохранить {CHATS_PATH}: {e}", flush=True)


def _pick_store_locked(sid):
    if not PUBLIC_MODE:
        return STORE
    if not sid or sid not in SESSION_STORES:
        raise ValueError("Сессия не найдена — обнови страницу")
    st = SESSION_STORES[sid]
    st.setdefault("chats", {})
    st.setdefault("settings", dict(DEFAULT_SETTINGS))
    st["settings"] = _clean_settings(st.get("settings") or {}, True)
    return st


def _new_chat_obj(title="Новый чат"):
    cid = uuid.uuid4().hex[:12]
    return cid, {
        "id": cid,
        "title": title,
        "created": _now_iso(),
        "updated": _now_iso(),
        "updated_ts": time.time(),
        "messages": [],
    }


def _chat_title(text):
    t = re.sub(r"\s+", " ", (text or "").strip())
    return (t[:64] + "…") if len(t) > 64 else (t or "Новый чат")


def _chats_list(store):
    items = []
    for c in (store.get("chats") or {}).values():
        items.append({
            "id": c.get("id"),
            "title": c.get("title") or "Новый чат",
            "updated": c.get("updated"),
            "updated_ts": c.get("updated_ts") or 0,
            "count": len(c.get("messages") or []),
        })
    items.sort(key=lambda x: x.get("updated_ts") or 0, reverse=True)
    return items


def _ensure_chat_locked(store, chat_id):
    if chat_id and chat_id in store["chats"]:
        store["active"] = chat_id
        return chat_id, store["chats"][chat_id]
    cid, conv = _new_chat_obj()
    store["chats"][cid] = conv
    store["active"] = cid
    return cid, conv


def _check_public_rate(sid, cost=1):
    if not PUBLIC_MODE or not sid:
        return
    now = time.time()
    arr = [t for t in PUBLIC_RATE.get(sid, []) if now - t < PUBLIC_RATE_WINDOW]
    if len(arr) + cost > PUBLIC_RATE_LIMIT:
        raise PermissionError("Слишком много сообщений подряд. Подожди пару минут и попробуй снова.")
    arr.extend([now] * cost)
    PUBLIC_RATE[sid] = arr


# ---------------------------------------------------------------------------
#  Статус
# ---------------------------------------------------------------------------
def _image_lite():
    """Краткий статус генератора картинок для /api/status (без base64-картинки)."""
    if IMAGE is None:
        return {"available": False, "busy": False, "stage": "idle",
                "model": image_backend.MODEL_NAME, "public": bool(PUBLIC_MODE),
                "default_model": "", "models": []}
    with IMAGE.lock:
        return {
            "available": IMAGE.available(), "busy": bool(IMAGE.busy), "stage": IMAGE.stage,
            "model": image_backend.MODEL_NAME, "public": bool(IMAGE.public),
            "default_model": IMAGE.default_model(),
            "models": [
                {
                    "id": mid, "name": image_backend.MODELS[mid]["name"],
                    "desc": image_backend.MODELS[mid]["desc"],
                    "available": image_backend.model_available(mid),
                    "default": mid == IMAGE.default_model(),
                }
                for mid in image_backend.MODEL_ORDER
            ],
        }


def status_payload(sid=None):
    if LLM is not None:
        st = LLM.status()
    else:
        st = {"ready": False, "state": "starting", "progress": "Запуск…", "error": "",
              "model": "", "context": 0, "native_context": llm_backend.NATIVE_CONTEXT,
              "max_output": llm_backend.MAX_MAX_TOKENS, "default_max_tokens": llm_backend.DEFAULT_MAX_TOKENS}
    with LOCK:
        try:
            store = _pick_store_locked(sid)
        except Exception:
            store = None
        settings = _settings_for(store) if store is not None else _clean_settings({}, PUBLIC_MODE)
        chats_count = len(store.get("chats") or {}) if store is not None else 0
        mem = _read_memory() if not PUBLIC_MODE else {"name": None, "facts": []}
    if PUBLIC_MODE:
        st["max_output"] = 2048
        st["default_max_tokens"] = 1024
    st.update({
        "mode": "llm",
        "version": APP_VERSION,
        "codename": APP_CODENAME,
        "public": bool(PUBLIC_MODE),
        "settings": settings,
        "memory": mem,
        "user_name": mem.get("name"),
        "chats_count": chats_count,
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
        "max_input_chars": PUBLIC_MAX_INPUT_CHARS if PUBLIC_MODE else MAX_INPUT_CHARS,
        "rate_limit": PUBLIC_RATE_LIMIT if PUBLIC_MODE else 0,
        "archive": None,  # RAG-архива больше нет: контекст нативный
        "image": _image_lite(),
    })
    return st


# ---------------------------------------------------------------------------
#  Ход диалога: подготовка, стриминг, сохранение
# ---------------------------------------------------------------------------
def prepare_turn(sid, body):
    """Подготовить ход: сохранить реплику пользователя, собрать контекст.

    Возвращает dict с cid, messages (уже обрезанными под окно), settings и т.д.
    Модель не держит состояние между запросами: весь контекст передаётся в
    llama-server, поэтому каждый чат независим и окно — настоящее 200K.
    """
    if LLM is None:
        raise BackendError("Модель ещё не инициализирована")
    regenerate = bool(body.get("regenerate"))
    message = body.get("message")
    message = "" if message is None else str(message)
    message = message.replace("\r\n", "\n").strip()

    with LOCK:
        store = _pick_store_locked(sid)
        requested = body.get("chat_id")
        was_new = not (requested and requested in (store.get("chats") or {}))
        old_active = store.get("active")
        # Проверяем запрос ДО создания чата, чтобы ошибки не оставляли пустых чатов.
        if regenerate:
            if not requested or requested not in (store.get("chats") or {}):
                raise ValueError("Нечего перегенерировать")
        else:
            limit_chars = PUBLIC_MAX_INPUT_CHARS if PUBLIC_MODE else MAX_INPUT_CHARS
            if not message:
                raise ValueError("Пустое сообщение")
            if len(message) > limit_chars:
                raise ValueError(f"Слишком длинное сообщение ({len(message):,} символов). Лимит: {limit_chars:,}.".replace(",", " "))
            if PUBLIC_MODE:
                _check_public_rate(sid, 1)
        cid, conv = _ensure_chat_locked(store, requested)
        snapshot = [dict(m) for m in conv["messages"]]
        old_title = conv.get("title")
        if regenerate:
            if not conv["messages"]:
                raise ValueError("Нечего перегенерировать")
            while conv["messages"] and conv["messages"][-1].get("role") == "assistant":
                conv["messages"].pop()
            if not conv["messages"] or conv["messages"][-1].get("role") != "user":
                raise ValueError("Нет вопроса для повторного ответа")
            message = conv["messages"][-1].get("text", "")
        else:
            conv["messages"].append({"role": "user", "text": message, "kind": "chat", "time": int(time.time())})
            if conv.get("title") in ("", "Новый чат"):
                conv["title"] = _chat_title(message)
        settings = _settings_for(store)
        system = _compose_system(store)
        ctx_raw = [{"role": "system", "content": system}]
        for m in conv["messages"]:
            if m.get("role") in ("user", "assistant"):
                ctx_raw.append({"role": m["role"], "content": m.get("text") or ""})
        conv["updated"] = _now_iso()
        conv["updated_ts"] = time.time()
        title = conv.get("title") or "Новый чат"
        save_store_locked()

    # Токенизация и обрезка — вне LOCK (может занять секунды на огромном тексте).
    try:
        messages, trimmed, prompt_tokens = LLM.fit_messages(ctx_raw, settings["max_tokens"])
        if not any(m.get("role") == "user" for m in messages):
            raise BackendError("В контексте нет реплики пользователя.")
    except Exception:
        with LOCK:
            try:
                conv["messages"] = snapshot
                conv["title"] = old_title
                if was_new:
                    store["chats"].pop(cid, None)
                    store["active"] = old_active if old_active in store["chats"] else None
                save_store_locked()
            except Exception:
                pass
        raise

    return {
        "sid": sid, "store": store, "cid": cid, "messages": messages, "settings": settings,
        "title": title, "trimmed": int(trimmed), "prompt_tokens": int(prompt_tokens),
        "regenerate": regenerate,
    }


def stream_model_events(prep):
    """Генератор событий модели под общим замком генерации (один слот llama-server)."""
    s = prep["settings"]
    with LLM.gen_lock:
        for ev in LLM.stream_chat(
            prep["messages"], temperature=s["temperature"], top_p=s["top_p"],
            max_tokens=s["max_tokens"],
        ):
            yield ev


def finish_turn(sid, prep, text, usage, finish_reason="stop", stopped=False):
    """Сохранить ответ ассистента. Возвращает (chat, chats, title)."""
    with LOCK:
        store = _pick_store_locked(sid)
        conv = (store.get("chats") or {}).get(prep["cid"])
        if conv is None:
            return None, _chats_list(store), prep.get("title") or ""
        if text or not stopped:
            msg = {
                "role": "assistant",
                "text": text,
                "kind": "chat",
                "notice": "",
                "time": int(time.time()),
                "model": LLM.model_name if LLM is not None else "",
                "usage": usage,
                "finish_reason": finish_reason or "stop",
            }
            if stopped:
                msg["stopped"] = True
            conv["messages"].append(msg)
            conv["updated"] = _now_iso()
            conv["updated_ts"] = time.time()
            save_store_locked()
        return conv, _chats_list(store), conv.get("title") or "Новый чат"


def _usage_obj(usage):
    u = usage or {}
    p = int(u.get("prompt_tokens") or 0)
    c = int(u.get("completion_tokens") or 0)
    t = int(u.get("total_tokens") or (p + c))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def chat_sync(sid, body):
    """Нестриминговый /api/chat (для API-клиентов и тестов)."""
    prep = prepare_turn(sid, body)
    parts = []
    usage = {"prompt_tokens": prep["prompt_tokens"], "completion_tokens": 0, "total_tokens": prep["prompt_tokens"]}
    finish = "stop"
    try:
        for ev in stream_model_events(prep):
            if ev.get("type") == "delta":
                parts.append(ev.get("text") or "")
            elif ev.get("type") == "done":
                usage = _usage_obj(ev.get("usage"))
                finish = ev.get("finish_reason") or "stop"
    finally:
        pass
    text = "".join(parts)
    usage.setdefault("prompt_tokens", prep["prompt_tokens"])
    if not usage.get("total_tokens"):
        usage["total_tokens"] = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
    conv, chats, title = finish_turn(sid, prep, text, usage, finish, stopped=False)
    store = _pick_store_locked(sid)
    return {
        "reply": text, "chat": conv, "chats": chats, "title": title,
        "usage": usage, "finish_reason": finish, "context": int(LLM.context if LLM else 0),
        "trimmed": prep["trimmed"], "chat_id": prep["cid"],
        "status": status_payload(sid),
    }


# ---------------------------------------------------------------------------
#  Версия и обновления
# ---------------------------------------------------------------------------
def _local_build_sha():
    state_path = os.path.join(HERE, "update_state.json")
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            sha = str(json.load(f).get("commit") or "").strip()
            if sha:
                return sha
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "HEAD"], timeout=3,
            text=True, stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return ""


def check_update():
    """Сравнить локальную сборку с последним коммитом main в GitHub (кэш 60 с)."""
    now = time.time()
    cached = UPDATE_CHECK_CACHE.get("data")
    if cached and now - UPDATE_CHECK_CACHE.get("ts", 0) < 60:
        return dict(cached)
    current = _local_build_sha()
    result = {
        "version": APP_VERSION, "codename": APP_CODENAME,
        "current_commit": current[:12], "latest_commit": "", "latest_message": "",
        "update_available": False, "update_command": "MinioUpdate.bat",
        "repo": GITHUB_REPO, "error": "",
    }
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{GITHUB_REPO}/commits/main",
            headers={"User-Agent": "MinioAI/" + APP_VERSION, "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        latest = str(data.get("sha") or "")
        result["latest_commit"] = latest[:12]
        msg = ((data.get("commit") or {}).get("message") or "")
        result["latest_message"] = str(msg.splitlines()[0] if msg else "")[:140]
        if latest and current and latest != current:
            result["update_available"] = True
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    UPDATE_CHECK_CACHE.update({"ts": now, "data": result})
    return dict(result)


# ---------------------------------------------------------------------------
#  HTTP-слой
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "MinioWeb/2.2"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if QUIET:
            return
        sys.stderr.write("[web] %s %s\n" % (self.address_string(), fmt % args))
        sys.stderr.flush()

    # ---- CORS / cookies --------------------------------------------------
    def _cors_headers(self):
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return {}
        ok = (origin in ALLOWED_ORIGINS
              or origin.startswith("http://localhost")
              or origin.startswith("http://127.0.0.1")
              or origin.startswith("https://localhost")
              or origin.startswith("https://127.0.0.1"))
        if not ok:
            return {}
        h = {
            "Access-Control-Allow-Origin": origin,
            "Vary": "Origin",
            "Access-Control-Allow-Methods": "GET, POST, PATCH, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, X-Minio-Session",
            "Access-Control-Expose-Headers": "X-Minio-Session",
            "Access-Control-Max-Age": "600",
        }
        if (self.headers.get("Access-Control-Request-Private-Network") or "").lower() == "true":
            h["Access-Control-Allow-Private-Network"] = "true"
        return h

    def _cookie_header(self):
        if PUBLIC_MODE and getattr(self, "_new_sid", None):
            cookie = "minio_sid=" + self._new_sid + "; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000"
            if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https":
                cookie += "; Secure"
            return cookie
        return ""

    def _common_headers(self):
        h = {
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Frame-Options": "SAMEORIGIN",
        }
        # В публичном режиме клиент хранит id сессии сам (заголовок), чтобы
        # подключение с GitHub Pages работало даже без сторонних cookie.
        if PUBLIC_MODE and getattr(self, "_sid", None):
            h["X-Minio-Session"] = self._sid
        h.update(self._cors_headers())
        return h

    # ---- helpers ---------------------------------------------------------
    def _send_bytes(self, code, body, ctype, extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "no-cache")
        for k, v in self._common_headers().items():
            self.send_header(k, v)
        cookie = self._cookie_header()
        if cookie:
            self.send_header("Set-Cookie", cookie)
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        # Закрываем соединение после каждого ответа: надёжнее для SSE/стриминга.
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, body, "application/json; charset=utf-8")

    def _error(self, code, message):
        self._send_json({"error": str(message)}, code=code)

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        for k, v in self._common_headers().items():
            self.send_header(k, v)
        cookie = self._cookie_header()
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def _sse(self, obj):
        payload = json.dumps(obj, ensure_ascii=False)
        self.wfile.write(("data: " + payload + "\n\n").encode("utf-8"))
        self.wfile.flush()

    def _enter_public_session(self):
        sid = None
        hdr = (self.headers.get("X-Minio-Session") or "").strip().lower()
        if re.fullmatch(r"[a-f0-9]{32}", hdr):
            sid = hdr
        raw = self.headers.get("Cookie") or ""
        if sid is None and raw:
            try:
                jar = SimpleCookie()
                jar.load(raw)
                morsel = jar.get("minio_sid")
                val = morsel.value if morsel is not None else ""
                if re.fullmatch(r"[a-f0-9]{32}", val or ""):
                    sid = val
            except Exception:
                sid = None
        if sid is None:
            sid = uuid.uuid4().hex
            self._new_sid = sid
        self._sid = sid
        with LOCK:
            if sid not in SESSION_STORES:
                SESSION_STORES[sid] = {"active": None, "chats": {}, "settings": dict(DEFAULT_SETTINGS)}

    def _prepare_api(self, path):
        if PUBLIC_MODE and path.startswith("/api/"):
            self._enter_public_session()

    def _read_json(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0:
            return {}
        if n > MAX_BODY:
            raise ValueError("Слишком большой запрос")
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            raise ValueError("Некорректный JSON")
        if not isinstance(data, dict):
            raise ValueError("Ожидался JSON-объект")
        return data

    def _serve_file(self, base_dir, rel_name):
        safe = os.path.basename(urllib.parse.unquote(rel_name))
        if not safe or safe in (".", ".."):
            return self._error(404, "Файл не найден")
        path = os.path.join(base_dir, safe)
        if not os.path.isfile(path):
            if safe.startswith("api"):
                return self._error(404, "Не найдено")
            return self._send_bytes(404, "Файл не найден", "text/plain; charset=utf-8")
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json", "image/svg+xml", "application/manifest+json"):
            ctype += "; charset=utf-8"
        with open(path, "rb") as f:
            data = f.read()
        self._send_bytes(200, data, ctype)

    # ---- dispatch --------------------------------------------------------
    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

    def do_GET(self):
        try:
            return self._handle_GET()
        except Exception as e:  # noqa: BLE001
            try:
                return self._error(500, f"{type(e).__name__}: {e}")
            except Exception:
                pass

    def do_POST(self):
        try:
            return self._handle_POST()
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_sse_started", False):
                try:
                    return self._error(500, f"{type(e).__name__}: {e}")
                except Exception:
                    pass

    def do_PATCH(self):
        try:
            return self._handle_PATCH()
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    def do_DELETE(self):
        try:
            return self._handle_DELETE()
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- GET -------------------------------------------------------------
    def _handle_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            return self._serve_file(WEB_DIR, "index.html")
        if path in ("/favicon.ico", "/favicon.svg"):
            return self._serve_file(WEB_DIR, "favicon.svg")
        if path.startswith("/static/"):
            return self._serve_file(WEB_DIR, path[len("/static/"):])
        if path.startswith("/icons/"):
            return self._serve_file(os.path.join(WEB_DIR, "icons"), path[len("/icons/"):])
        if path.lstrip("/") in (
            "app.js", "styles.css", "avatar.svg", "manifest.webmanifest", "sw.js",
        ):
            return self._serve_file(WEB_DIR, path.lstrip("/"))
        if path == "/healthz":
            return self._send_json({"ok": True, "version": APP_VERSION})
        self._prepare_api(path)
        sid = getattr(self, "_sid", None)
        if path == "/api/status":
            return self._send_json(status_payload(sid))
        if path == "/api/image/status":
            if IMAGE is None:
                return self._send_json({"available": False, "busy": False, "stage": "idle",
                                        "model": image_backend.MODEL_NAME, "result": None})
            return self._send_json(IMAGE.status())
        if path == "/api/version":
            return self._send_json({
                "version": APP_VERSION, "codename": APP_CODENAME,
                "public": PUBLIC_MODE, "commit": _local_build_sha()[:12],
                "repo": GITHUB_REPO,
            })
        if path == "/api/update/check":
            return self._send_json(check_update())
        if path == "/api/memory":
            return self._send_json(_read_memory())
        if path == "/api/settings":
            with LOCK:
                store = _pick_store_locked(sid)
                return self._send_json({
                    "settings": _settings_for(store),
                    "defaults": dict(DEFAULT_SETTINGS),
                    "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
                    "public": PUBLIC_MODE,
                })
        if path == "/api/chats":
            with LOCK:
                store = _pick_store_locked(sid)
                return self._send_json({"chats": _chats_list(store), "active": store.get("active")})
        if path.startswith("/api/chats/"):
            cid = urllib.parse.unquote(path[len("/api/chats/"):]).strip("/")
            with LOCK:
                store = _pick_store_locked(sid)
                conv = (store.get("chats") or {}).get(cid)
                if not conv:
                    return self._error(404, "Чат не найден")
                return self._send_json({"chat": conv, "active": store.get("active")})
        return self._error(404, "Не найдено")

    # ---- POST ------------------------------------------------------------
    def _handle_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        self._prepare_api(path)
        sid = getattr(self, "_sid", None)
        if path in ("/api/chat/stream", "/api/chat"):
            body = self._read_json()
            if path == "/api/chat":
                try:
                    res = chat_sync(sid, body)
                except PermissionError as e:
                    return self._error(429, str(e))
                except (ValueError, BackendError) as e:
                    return self._error(400, str(e))
                return self._send_json(res)
            return self._handle_chat_stream(sid, body)
        if path == "/api/image/generate":
            body = self._read_json()
            if IMAGE is None:
                return self._error(503, "Генератор изображений не инициализирован.")
            if PUBLIC_MODE:
                return self._error(403, "Генерация изображений доступна только в локальной версии Minio AI.")
            try:
                job = IMAGE.start(body)
            except image_backend.ImageUnavailableError as e:
                return self._error(503, str(e))
            except image_backend.ImageBusyError as e:
                return self._error(409, str(e))
            except (image_backend.ImagePolicyError, ValueError) as e:
                return self._error(400, str(e))
            return self._send_json({"ok": True, "job_id": job["job_id"], "status": IMAGE.status()})
        if path == "/api/image/cancel":
            self._read_json()
            if IMAGE is None:
                return self._error(503, "Генератор изображений не инициализирован.")
            if PUBLIC_MODE:
                return self._error(403, "Генерация изображений доступна только в локальной версии Minio AI.")
            stopped = IMAGE.cancel()
            return self._send_json({"ok": True, "stopped": bool(stopped), "status": IMAGE.status()})
        if path == "/api/chats":
            body = self._read_json()
            with LOCK:
                store = _pick_store_locked(sid)
                cid, conv = _new_chat_obj(_chat_title(body.get("title") or "Новый чат"))
                store["chats"][cid] = conv
                store["active"] = cid
                save_store_locked()
                return self._send_json({"chat": conv, "chats": _chats_list(store), "active": cid})
        m = re.match(r"^/api/chats/([^/]+)/select$", path)
        if m:
            self._read_json()
            cid = urllib.parse.unquote(m.group(1))
            with LOCK:
                store = _pick_store_locked(sid)
                if cid not in (store.get("chats") or {}):
                    return self._error(404, "Чат не найден")
                store["active"] = cid
                save_store_locked()
                return self._send_json({
                    "chat": store["chats"][cid], "chats": _chats_list(store),
                    "active": cid, "status": status_payload(sid),
                })
        if path == "/api/settings":
            body = self._read_json()
            with LOCK:
                store = _pick_store_locked(sid)
                store["settings"] = _clean_settings(body, PUBLIC_MODE)
                save_store_locked()
                return self._send_json({"settings": store["settings"], "status": status_payload(sid)})
        if path == "/api/memory/clear":
            self._read_json()
            return self._error(403, "Память владельца (chat_memory.json) защищена и не изменяется веб-сервером.")
        if path == "/api/backend/retry":
            self._read_json()
            global LLM
            with LOCK:
                if LLM is not None and LLM.state != "error":
                    return self._send_json(status_payload(sid))
                try:
                    if LLM is not None:
                        LLM.stop()
                except Exception:
                    pass
                LLM = LlamaBackend(
                    device=BACKEND_CFG.get("device", "auto"),
                    context=BACKEND_CFG.get("context", 204800),
                    threads=BACKEND_CFG.get("threads") or None,
                    public=PUBLIC_MODE,
                )
                LLM.start()
                return self._send_json(status_payload(sid))
        return self._error(404, "Не найдено")

    def _handle_chat_stream(self, sid, body):
        try:
            prep = prepare_turn(sid, body)
        except PermissionError as e:
            return self._error(429, str(e))
        except (ValueError, BackendError) as e:
            return self._error(400, str(e))
        self._sse_started = True
        self._start_sse()
        cid = prep["cid"]
        usage = {"prompt_tokens": prep["prompt_tokens"], "completion_tokens": 0,
                 "total_tokens": prep["prompt_tokens"]}
        finish = "stop"
        parts = []
        aborted = False
        error_text = ""
        try:
            self._sse({
                "type": "meta", "chat_id": cid, "title": prep["title"],
                "regenerate": prep["regenerate"], "trimmed": prep["trimmed"],
                "prompt_tokens": prep["prompt_tokens"], "context": int(LLM.context),
                "model": LLM.model_name, "settings": prep["settings"],
            })
        except Exception:
            aborted = True

        gen = stream_model_events(prep)
        if not aborted:
            try:
                for ev in gen:
                    etype = ev.get("type")
                    if etype == "delta":
                        piece = ev.get("text") or ""
                        parts.append(piece)
                        self._sse({"type": "delta", "text": piece})
                    elif etype == "done":
                        usage = _usage_obj(ev.get("usage"))
                        finish = ev.get("finish_reason") or "stop"
                        break
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                aborted = True
            except BackendError as e:
                error_text = str(e) or "Ошибка модели"
            except Exception as e:  # noqa: BLE001
                error_text = f"{type(e).__name__}: {str(e)[:300]}"
            finally:
                try:
                    gen.close()
                except Exception:
                    pass

        if error_text:
            if not aborted:
                try:
                    self._sse({"type": "error", "message": error_text})
                except Exception:
                    pass
            return

        text = "".join(parts)
        usage.setdefault("prompt_tokens", prep["prompt_tokens"])
        if not usage.get("total_tokens"):
            usage["total_tokens"] = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        conv, chats, title = finish_turn(sid, prep, text, usage, finish, stopped=aborted)
        if not aborted:
            try:
                self._sse({
                    "type": "done", "chat_id": cid, "title": title, "usage": usage,
                    "finish_reason": finish, "context": int(LLM.context),
                    "trimmed": prep["trimmed"], "chat": conv, "chats": chats,
                    "stopped": bool(aborted),
                })
            except Exception:
                pass

    # ---- PATCH -----------------------------------------------------------
    def _handle_PATCH(self):
        path = urllib.parse.urlsplit(self.path).path
        self._prepare_api(path)
        sid = getattr(self, "_sid", None)
        m = re.match(r"^/api/chats/([^/]+)$", path)
        if not m:
            return self._error(404, "Не найдено")
        cid = urllib.parse.unquote(m.group(1))
        body = self._read_json()
        with LOCK:
            store = _pick_store_locked(sid)
            conv = (store.get("chats") or {}).get(cid)
            if not conv:
                return self._error(404, "Чат не найден")
            conv["title"] = _chat_title(body.get("title") or "Новый чат")
            conv["updated_ts"] = time.time()
            conv["updated"] = _now_iso()
            save_store_locked()
            return self._send_json({"chat": conv, "chats": _chats_list(store)})

    # ---- DELETE ----------------------------------------------------------
    def _handle_DELETE(self):
        path = urllib.parse.urlsplit(self.path).path
        self._prepare_api(path)
        sid = getattr(self, "_sid", None)
        m = re.match(r"^/api/chats/([^/]+)$", path)
        if not m:
            return self._error(404, "Не найдено")
        cid = urllib.parse.unquote(m.group(1))
        with LOCK:
            store = _pick_store_locked(sid)
            if cid not in (store.get("chats") or {}):
                return self._error(404, "Чат не найден")
            store["chats"].pop(cid, None)
            if store.get("active") == cid:
                items = _chats_list(store)
                store["active"] = items[0]["id"] if items else None
            save_store_locked()
            active = store.get("active")
            return self._send_json({
                "chats": _chats_list(store), "active": active,
                "chat": (store.get("chats") or {}).get(active),
                "status": status_payload(sid),
            })


# ---------------------------------------------------------------------------
#  Запуск
# ---------------------------------------------------------------------------
def main(argv=None):
    global LLM, IMAGE, QUIET, PUBLIC_MODE, SESSION_DIR, SESSIONS_FILE, BACKEND_CFG
    p = argparse.ArgumentParser(description="Minio AI Web — чат с нативным контекстом 200K (движок Minio)")
    p.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию только localhost)")
    p.add_argument("--port", type=int, default=8080, help="порт (по умолчанию 8080)")
    p.add_argument("--device", choices=["auto", "vulkan", "cuda", "cpu"], default="auto",
                   help="где считать модель (auto/vulkan — GPU через Vulkan, cpu — процессор)")
    p.add_argument("--ctx", type=int, default=int(os.environ.get("MINIO_LLM_CTX", "204800")),
                   help="размер нативного окна контекста в токенах (по умолчанию 204800)")
    p.add_argument("--threads", type=int, default=0, help="число потоков CPU (по умолчанию авто, до 8)")
    p.add_argument("--open", action="store_true", help="открыть браузер после запуска")
    p.add_argument("--quiet", action="store_true", help="не писать логи запросов")
    p.add_argument("--public", action="store_true",
                   help="публичный режим: у каждого посетителя свои чаты и настройки; файлы владельца не читаются")
    p.add_argument("--data-dir", default="", help="папка данных публичного режима")
    p.add_argument("--version", action="store_true", help="показать версию и выйти")
    args = p.parse_args(argv)
    if args.version:
        print(f"Minio AI Web {APP_VERSION} «{APP_CODENAME}»")
        return 0
    QUIET = args.quiet

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if args.public:
        PUBLIC_MODE = True
        SESSION_DIR = os.path.abspath(args.data_dir or _default_public_dir())
        try:
            os.makedirs(os.path.join(SESSION_DIR, "memory"), exist_ok=True)
        except Exception as e:  # noqa: BLE001
            print(f"Не удалось создать папку данных {SESSION_DIR}: {e}", flush=True)
            return 1
        SESSIONS_FILE = os.path.join(SESSION_DIR, "public_chats.json")

    print("=" * 68, flush=True)
    print(f"Minio AI Web {APP_VERSION} «{APP_CODENAME}»" + (" — ПУБЛИЧНЫЙ РЕЖИМ" if PUBLIC_MODE else ""), flush=True)
    print("Движок: Minio Engine + веса Minio 2B, нативное внимание модели 262 144 токена.", flush=True)

    load_store()
    mem = _read_memory()
    IMAGE = image_backend.ImageService(public=PUBLIC_MODE)
    device = "cpu" if args.device == "cpu" else "auto"
    BACKEND_CFG = {"device": device, "context": args.ctx, "threads": args.threads or None}
    LLM = LlamaBackend(
        device=device,
        context=args.ctx,
        threads=args.threads or None,
        public=PUBLIC_MODE,
    )
    LLM.start()

    show_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{show_host}:{args.port}/"
    if PUBLIC_MODE:
        print(f"Публичный режим: у каждого посетителя свои чаты и настройки. Данные: {SESSION_DIR}", flush=True)
    else:
        print(f"Память: chat_memory.json (имя: {mem.get('name') or 'не задано'}, фактов: {len(mem.get('facts') or [])}) — только чтение.", flush=True)
    print(f"Окно контекста: {args.ctx:,} токенов (нативное, без RAG-архива).".replace(",", " "), flush=True)
    print("Движок и модель лежат в папке runtime/ (движок Minio, веса Minio 2B, генератор картинок Minio Художник; логи — runtime/logs/).", flush=True)
    if not PUBLIC_MODE:
        print("Генератор картинок: Minio Художник · только безопасные (SFW) сцены, если движок установлен в runtime/sdcpp/.", flush=True)
    print(f"Открой в браузере: {url}", flush=True)
    print("Остановка: Ctrl+C в этом окне.", flush=True)
    print("=" * 68, flush=True)

    try:
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        print(f"Не удалось занять {args.host}:{args.port} ({e}). Возможно, Minio Web уже запущен: {url}", flush=True)
        try:
            LLM.stop()
        except Exception:
            pass
        return 1
    httpd.daemon_threads = True

    def _shutdown_backend():
        try:
            LLM.stop()
        except Exception:
            pass

    import atexit
    atexit.register(_shutdown_backend)
    if args.open:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\n[web] остановлено.", flush=True)
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
        _shutdown_backend()
    return 0


if __name__ == "__main__":
    sys.exit(main())
