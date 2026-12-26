# -*- coding: utf-8 -*-
"""Minio AI Web — локальный веб-сервер для 88M-чата Minio AI.

Стек:
  * Python  — этот сервер (стандартная библиотека, без Flask/FastAPI) и ИИ-ядро (chat.py);
  * JavaScript / HTML / CSS — интерфейс в папке web/ (дизайн в духе DeepSeek/ChatGPT);
  * C#      — нативный лаунчер MinioWeb.exe (MinioWeb.cs) для Windows.

Сервер слушает только 127.0.0.1. Данные:
  * web_chats.json          — история чатов веб-интерфейса;
  * chat_memory.json        — долгая память о пользователе (общая с chat.py);
  * out_chat_100m/          — веса 88M и онлайн-обучаемый LoRA-адаптер.
  * Фото из веб-чата не сохраняются в папке проекта: сервер обрабатывает их
    через временный файл в системном %TEMP% и сразу удаляет, а превью
    хранится только в браузере (IndexedDB), как в ChatGPT.

Запуск:  minio_web.bat   или   MinioWeb.exe   или   python web_server.py --open
"""
import argparse
import base64
import contextlib
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import tempfile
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
sys.path.insert(0, os.path.join(HERE, "pylib"))

APP_VERSION = "2.1.0"
APP_CODENAME = "Жёлтое солнце"
GITHUB_REPO = "MinionCVO/minio-ai"
ARCHIVE_MAX_TOKENS = 200_000
MAX_INPUT_PUBLIC = 4000
PUBLIC_RATE_LIMIT = 30
PUBLIC_RATE_WINDOW = 300

WEB_DIR = os.path.join(HERE, "web")
CHATS_PATH = os.path.join(HERE, "web_chats.json")
TEMP_PHOTO_DIR = os.path.join(tempfile.gettempdir(), "minio_ai_temp")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MAX_BODY = 32 * 1024 * 1024  # 32 МБ на запрос (фото в base64)
LOCK = threading.RLock()

CHAT = None
NET = None
STORE = {"active": None, "chats": {}}
QUIET = False

# Публичный многопользовательский режим (--public): у каждого браузера
# своя сессия (cookie minio_sid), свои чаты, память и настройки. Личные файлы
# владельца (web_chats.json, chat_memory.json) в этом режиме не читаются.
PUBLIC_MODE = False
SESSION_DIR = None
SESSIONS_FILE = None
SESSION_STORES = {}
SESSION_CUR_SID = None
SESSION_LOADED_KEY = None      # (sid, chat_id), какой контекст сейчас в CHAT
DEFAULT_SETTINGS = {}
PUBLIC_RATE = {}
UPDATE_CHECK_CACHE = {"ts": 0.0, "data": None}
ARCHIVE_STOP = set((
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по "
    "только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если "
    "или ни быть был него до вас нибудь опять уж вам сказал ведь там потом себя ничего ей "
    "может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто человек "
    "чего раз тоже себе под жизнь будет ж тогда кто этот того потому этого какой совсем "
    "ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда "
    "можно при наконец два об другой хоть после над больше тот через эти нас про всего "
    "них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть "
    "том нельзя такой им более всегда конечно всю между это чтобы также такая такие каких "
    "the a an of to in is are was were be been am on at for and or but with as by from "
    "this that it its i you he she we they me my your our not no yes do does did have has "
    "had will would can could should about into over than then them there what which who "
    "whom whose when where why how all any both each few more most other some such only own "
    "same so too very just".split()
))
ARCHIVE_STOP.update((
    "привет", "приветик", "здравствуй", "здравствуйте", "пока", "спасибо", "пожалуйста",
    "hello", "hi", "hey", "thanks", "thank", "please", "okay", "хорошо", "ладно", "давай",
))


# ---------------------------------------------------------------------------
#  Выбор устройства до импорта torch/chat
# ---------------------------------------------------------------------------
def _gpu_free_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        vals = [int(x) for x in re.findall(r"\d+", out)]
        return max(vals) if vals else 0
    except Exception:
        return 0


def _pick_device(choice):
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda"
    free = _gpu_free_mb()
    if free >= 1200:
        return "cuda"
    if free > 0:
        print(f"[web] на видеокарте свободно только {free} МБ — запускаю модель на CPU "
              f"(закрой старый chat.py/игры, чтобы освободить GPU).", flush=True)
    else:
        print("[web] CUDA недоступна — запускаю модель на CPU.", flush=True)
    return "cpu"


# ---------------------------------------------------------------------------
#  Хранилище чатов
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
        c.setdefault("messages", [])
        if not isinstance(c["messages"], list):
            c["messages"] = []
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
        settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
        stores[sid] = {"active": active, "chats": chats, "settings": settings}
    SESSION_STORES = stores


def _save_public_sessions():
    if not SESSIONS_FILE:
        return
    try:
        os.makedirs(os.path.dirname(SESSIONS_FILE), exist_ok=True)
        tmp = SESSIONS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sessions": SESSION_STORES}, f, ensure_ascii=False, indent=1)
        os.replace(tmp, SESSIONS_FILE)
    except Exception as e:
        print(f"[web] не удалось сохранить {SESSIONS_FILE}: {e}", flush=True)


def load_store():
    global STORE
    if PUBLIC_MODE:
        _load_public_sessions()
        STORE = {"active": None, "chats": {}}
        return
    data = {}
    try:
        with open(CHATS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    chats, active = _clean_chats(data)
    STORE = {"active": active, "chats": chats}


def save_store():
    if PUBLIC_MODE:
        if SESSION_CUR_SID is not None:
            _save_public_sessions()
        return
    try:
        tmp = CHATS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(STORE, f, ensure_ascii=False, indent=1)
        os.replace(tmp, CHATS_PATH)
    except Exception as e:
        print(f"[web] не удалось сохранить {CHATS_PATH}: {e}", flush=True)


def _apply_rng_locked():
    try:
        import numpy as _np
        CHAT.rng = _np.random.default_rng(CHAT.s["seed"])
    except Exception:
        pass


def enter_public_session(sid):
    """Сделать активным стор сессии sid (вызывается под LOCK)."""
    global STORE, SESSION_CUR_SID
    if sid not in SESSION_STORES:
        SESSION_STORES[sid] = {"active": None, "chats": {}, "settings": {}}
    store = SESSION_STORES[sid]
    store.setdefault("chats", {})
    store.setdefault("settings", {})
    SESSION_CUR_SID = sid
    STORE = store
    mem_dir = os.path.join(SESSION_DIR, "memory")
    try:
        os.makedirs(mem_dir, exist_ok=True)
    except Exception:
        pass
    if NET is not None:
        NET.MEMORY_PATH = os.path.join(mem_dir, sid + ".json")
    # У каждой сессии свои параметры генерации; по умолчанию — исходные.
    base = dict(DEFAULT_SETTINGS)
    saved = store.get("settings") or {}
    for key in ("tokens", "temperature", "top_k", "ctx", "seed"):
        if key in saved:
            base[key] = saved[key]
    base["tokens"] = max(1, min(600 if PUBLIC_MODE else 5000, int(base.get("tokens") or 200)))
    base["ctx"] = max(1, min(int(CHAT.block), int(base.get("ctx") or CHAT.block)))
    base["top_k"] = max(0, min(500, int(base.get("top_k") or 0)))
    base["temperature"] = max(0.05, min(3.0, float(base.get("temperature") or 0.6)))
    CHAT.s.update(base)
    _apply_rng_locked()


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
    return (t[:60] + "…") if len(t) > 60 else (t or "Новый чат")


def _chats_list():
    items = []
    for c in STORE["chats"].values():
        items.append({
            "id": c["id"],
            "title": c.get("title") or "Новый чат",
            "updated": c.get("updated"),
            "updated_ts": c.get("updated_ts") or 0,
            "count": len(c.get("messages") or []),
        })
    items.sort(key=lambda x: x.get("updated_ts") or 0, reverse=True)
    return items


# ---------------------------------------------------------------------------
#  Работа с моделью (всё под LOCK)
# ---------------------------------------------------------------------------
def _reload_profile_locked():
    """Подтянуть свежую долгую память из chat_memory.json (она общая с chat.py)."""
    prof = NET.load_memory()
    if not isinstance(prof, dict):
        prof = {}
    if not isinstance(prof.get("facts"), list):
        prof["facts"] = []
    prof.setdefault("name", None)
    CHAT.profile = prof
    CHAT.user_name = prof.get("name") or None


def _restore_chat_locked(cid):
    """Сбросить состояние модели под выбранный чат (контекст собирается перед каждым ходом)."""
    global SESSION_LOADED_KEY
    CHAT.reset()
    CHAT.pending_image = None
    _reload_profile_locked()
    SESSION_LOADED_KEY = (SESSION_CUR_SID, cid)


def ensure_chat_locked(chat_id=None):
    """Сделать chat_id активным (при необходимости переключить контекст модели)."""
    global SESSION_LOADED_KEY
    if chat_id and chat_id not in STORE["chats"]:
        chat_id = None
    cid = chat_id or STORE.get("active")
    if not cid or cid not in STORE["chats"]:
        cid, conv = _new_chat_obj()
        STORE["chats"][cid] = conv
        STORE["active"] = cid
        _restore_chat_locked(cid)
        save_store()
        return cid
    changed = False
    if STORE.get("active") != cid:
        STORE["active"] = cid
        changed = True
    if SESSION_LOADED_KEY != (SESSION_CUR_SID, cid):
        _restore_chat_locked(cid)
        changed = True
    if changed:
        save_store()
    return cid


# ---------------------------------------------------------------------------
#  Архив долгой памяти 200K: все диалоги -> поиск релевантных фрагментов
# ---------------------------------------------------------------------------
def _estimate_tokens(text):
    return max(1, int(len(text or "") / 3.3) + 1)


def _norm_terms(text):
    low = (text or "").lower().replace("ё", "е")
    out = set()
    for w in re.findall(r"[a-zа-я0-9]+", low):
        if len(w) < 3 or w in ARCHIVE_STOP:
            continue
        out.add(w[:5] if len(w) > 5 else w)
    return out


def _archive_pairs():
    """Пары «вопрос-ответ» из всех чатов (не старше 200 000 токенов)."""
    pairs = []
    for chat in (STORE.get("chats") or {}).values():
        msgs = chat.get("messages") or []
        i = 0
        while i < len(msgs) - 1:
            u, a = msgs[i], msgs[i + 1]
            if (u.get("role") == "user" and a.get("role") == "assistant"
                    and u.get("kind") in ("chat", "photo")
                    and a.get("kind") in ("chat", "photo")
                    and not str(u.get("text", "")).lstrip().startswith("/")):
                pairs.append({
                    "q": str(u.get("text", "")),
                    "a": str(a.get("text", "")),
                    "t": a.get("time") or u.get("time") or 0,
                    "chat": chat.get("title") or "Чат",
                })
                i += 2
            else:
                i += 1
    pairs.sort(key=lambda p: p["t"] or 0)
    kept = []
    total = 0
    for p in reversed(pairs):
        cost = _estimate_tokens(p["q"]) + _estimate_tokens(p["a"])
        if total + cost > ARCHIVE_MAX_TOKENS:
            break
        kept.append(p)
        total += cost
    kept.reverse()
    return kept, total


def _archive_stats():
    pairs, total = _archive_pairs()
    return {
        "max_tokens": ARCHIVE_MAX_TOKENS,
        "tokens": total,
        "pairs": len(pairs),
        "used_pct": round(100.0 * total / ARCHIVE_MAX_TOKENS, 1) if ARCHIVE_MAX_TOKENS else 0.0,
    }


def _retrieve_archive(query, k=2):
    qterms = _norm_terms(query)
    if not qterms:
        return []
    pairs, _ = _archive_pairs()
    if not pairs:
        return []
    qlow = (query or "").lower().strip()
    scored = []
    for idx, p in enumerate(pairs):
        qs = _norm_terms(p["q"])
        as_ = _norm_terms(p["a"])
        score = 0.0
        for t in qterms:
            if t in qs:
                score += 3.0
            if t in as_:
                score += 1.0
        if score <= 0:
            continue
        if len(qlow) >= 5 and (qlow in p["q"].lower() or qlow in p["a"].lower()):
            score += 4.0
        score += (idx / max(1, len(pairs))) * 0.2
        scored.append((score, idx, p))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [p for _, _, p in scored[:k]]


def _is_archive_question(text):
    low = (text or "").lower().replace("ё", "е")
    return bool(re.search(
        r"(?:что|о чем)\s+(?:я|мы)\s+(?:говорил|писа|спрашивал|обсуждал|рассказывал|упоминал)"
        r"|найди в (?:архиве|истории|памяти)"
        r"|поиск по (?:архиву|истории|памяти)"
        r"|что было в (?:архиве|истории|памяти)",
        low,
    ))


def _format_archive_answer(hits):
    lines = ["Нашёл в архиве памяти (до 200 000 токенов):"]
    for i, h in enumerate(hits[:3], 1):
        q = re.sub(r"\s+", " ", h["q"]).strip()
        a = re.sub(r"\s+", " ", h["a"]).strip()
        if len(q) > 130:
            q = q[:130].rstrip() + "…"
        if len(a) > 260:
            a = a[:260].rstrip() + "…"
        lines.append(f"{i}. Ты: «{q}»\n   Минио: «{a}»")
    return "\n".join(lines)


def _build_context_locked(cid, hits=None):
    """Собрать контекст хода: свежие реплики + релевантные фрагменты архива.

    Модель 88M по-прежнему видит окно ctx (<= block=512) токенов; архив
    200K работает как долгая память с поиском (RAG), а не как внимание 200K.
    """
    global SESSION_LOADED_KEY
    CHAT.reset()
    CHAT.pending_image = None
    _reload_profile_locked()
    SESSION_LOADED_KEY = (SESSION_CUR_SID, cid)
    conv = STORE["chats"].get(cid) or {}
    msgs = list(conv.get("messages") or [])
    if msgs and msgs[-1].get("role") == "user":
        msgs = msgs[:-1]  # текущая реплика уже сохранена, но ещё без ответа
    pairs = []
    i = 0
    while i < len(msgs) - 1:
        u, a = msgs[i], msgs[i + 1]
        if (u.get("role") == "user" and a.get("role") == "assistant"
                and u.get("kind") in ("chat", "photo")
                and a.get("kind") in ("chat", "photo")
                and not str(u.get("text", "")).lstrip().startswith("/")):
            pairs.append((str(u.get("text", "")), str(a.get("text", ""))))
            i += 2
        else:
            i += 1
    recent_text = "".join(f"> {q}\n< {a}\n" for q, a in pairs[-6:])
    tok = CHAT.tok
    ctx = max(1, min(int(CHAT.block), int(CHAT.s.get("ctx") or CHAT.block)))
    hits = hits or []
    archive_ids = []
    archive_budget = min(110, max(0, ctx // 4)) if (hits and ctx >= 48) else 0
    if archive_budget:
        remaining = archive_budget
        per_hit = max(24, archive_budget // len(hits))
        pieces = []
        for h in reversed(hits):  # самый релевантный — ближе к текущей реплике
            if remaining <= 0:
                break
            piece = f"> {h['q'][:140]}\n< {h['a'][:220]}\n"
            ids = list(tok.encode(piece))
            allowed = min(remaining, per_hit)
            ids = ids[:allowed]
            if ids:
                pieces.append(ids)
                remaining -= len(ids)
        for ids in pieces:
            archive_ids.extend(ids)
    recent_ids = list(tok.encode(recent_text)) if recent_text else []
    recent_budget = max(1, ctx - len(archive_ids) - 4)
    if len(recent_ids) > recent_budget:
        recent_ids = recent_ids[-recent_budget:]
    CHAT.history = list(archive_ids) + list(recent_ids)


def create_chat_locked(title="Новый чат"):
    cid, conv = _new_chat_obj(title)
    STORE["chats"][cid] = conv
    STORE["active"] = cid
    _restore_chat_locked(cid)
    save_store()
    return cid, conv


def delete_chat_locked(cid):
    STORE["chats"].pop(cid, None)
    if STORE.get("active") == cid:
        rest = _chats_list()
        if rest:
            STORE["active"] = rest[0]["id"]
            _restore_chat_locked(STORE["active"])
        else:
            cid2, conv = _new_chat_obj()
            STORE["chats"][cid2] = conv
            STORE["active"] = cid2
            _restore_chat_locked(cid2)
    save_store()


def extract_reply(out):
    """Из вывода chat.py вытащить (notice, reply): всё после последнего «Минио> »."""
    out = (out or "").replace("\r\n", "\n")
    marker = "Минио> "
    idx = out.rfind(marker)
    if idx >= 0:
        notice = out[:idx].strip()
        reply = out[idx + len(marker):].strip()
    else:
        notice = ""
        reply = out.strip()
    return notice, reply


def run_dialog_locked(line):
    """Пропустить реплику через chat.py, перехватив stdout. Вернуть (notice, reply)."""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            if line.lstrip().startswith("/"):
                ret = CHAT.handle_command(line)
                if ret is False:
                    print("Веб-чат не закрывается командой /exit — просто закрой вкладку.")
            else:
                CHAT.handle_dialog_line(line, echo_user=False)
    except Exception as e:  # noqa: BLE001 — чат не должен падать из-за одной реплики
        return "", f"Не получилось обработать сообщение: {type(e).__name__}: {str(e)[:300]}"
    notice, reply = extract_reply(buf.getvalue())
    if not reply:
        reply = "Готово." if line.lstrip().startswith("/") else "Я не знаю, что ответить. Спроси что-нибудь попроще."
    return notice, reply


def status_payload():
    with LOCK:
        st = {
            "model": os.path.basename(CHAT.model_path),
            "params": int(CHAT.num_params),
            "block": int(CHAT.block),
            "vocab": int(len(CHAT.tok)),
            "mode": CHAT.mode,
            "device": str(CHAT.device) if CHAT.device is not None else "cpu",
            "settings": dict(CHAT.s),
            "memory": {
                "name": (CHAT.profile or {}).get("name"),
                "facts": list((CHAT.profile or {}).get("facts") or []),
            },
            "user_name": CHAT.user_name or (CHAT.profile or {}).get("name"),
            "online": bool(CHAT.online is not None),
            "version": APP_VERSION,
            "codename": APP_CODENAME,
            "public": bool(PUBLIC_MODE),
        }
        if not PUBLIC_MODE:
            st["model_path"] = CHAT.model_path
        try:
            st["archive"] = _archive_stats()
        except Exception:
            st["archive"] = {"max_tokens": ARCHIVE_MAX_TOKENS, "tokens": 0, "pairs": 0, "used_pct": 0.0}
        if CHAT.online is not None:
            try:
                st["online_status"] = CHAT.online.status()
            except Exception:
                pass
        return st


def _store_user_message(conv, text, kind, image=None, image_key=None, image_name=None):
    msg = {"role": "user", "text": text, "kind": kind, "time": int(time.time())}
    if image:
        msg["image"] = image
    if image_key:
        msg["image_key"] = image_key
    if image_name:
        msg["image_name"] = image_name
    conv["messages"].append(msg)


def _public_filter_message(message):
    """Ограничения публичного режима: без обучения, файловых путей и опасных команд."""
    m = (message or "").strip()
    if not m:
        raise ValueError("Пустое сообщение")
    if len(m) > MAX_INPUT_PUBLIC:
        m = m[:MAX_INPUT_PUBLIC]
    if not PUBLIC_MODE:
        return m[:8000]
    low = m.lower()
    if m.startswith("/"):
        cmd = re.split(r"\s+", low, 1)[0]
        if cmd in ("/reset", "/help", "/show"):
            return m
        if cmd in ("/learn", "/forget"):
            raise ValueError("Онлайн-обучение отключено в публичной версии Minio AI.")
        if cmd in ("/photo", "/attach", "/detach"):
            raise ValueError("В публичной версии фото прикрепляй кнопкой со скрепкой — доступ к файлам на сервере закрыт.")
        raise ValueError("Команда " + cmd + " недоступна в публичной версии. Доступны /help, /show и /reset.")
    if re.match(r"^\s*(?:1\s*[:：]\s*[xх]|2\s*[:：]\s*[nн])(?:\s|$)", low):
        raise ValueError("Режимы онлайн-обучения (1:x и 2:n) отключены в публичной версии. Доступны обычный чат и поиск 1:n.")
    cand = m.strip().strip('"\'')
    if len(cand) <= 400 and cand.lower().endswith(IMG_EXT):
        try:
            exists = os.path.isfile(cand)
        except Exception:
            exists = False
        if exists:
            raise ValueError("Доступ к файлам на сервере закрыт в публичной версии.")
    return m


def _check_public_rate(cost=1):
    if not PUBLIC_MODE or SESSION_CUR_SID is None:
        return
    now = time.time()
    arr = [t for t in PUBLIC_RATE.get(SESSION_CUR_SID, []) if now - t < PUBLIC_RATE_WINDOW]
    if len(arr) + cost > PUBLIC_RATE_LIMIT:
        raise PermissionError("Слишком много сообщений подряд. Подожди пару минут и попробуй снова.")
    arr.extend([now] * cost)
    PUBLIC_RATE[SESSION_CUR_SID] = arr


def _search_mode(message):
    return bool(re.match(r"^\s*1\s*[:：]\s*[nн](?:\s|$)", (message or "").lower()))


def chat_turn(chat_id, message):
    with LOCK:
        message = _public_filter_message(message)
        _check_public_rate(1)
        cid = ensure_chat_locked(chat_id)
        conv = STORE["chats"][cid]
        kind = "command" if message.startswith("/") else "chat"
        # «Что я говорил про …?» — прямой ответ из архива 200K, без генерации.
        if kind == "chat" and not _search_mode(message) and _is_archive_question(message):
            hits = _retrieve_archive(message, k=3)
            _store_user_message(conv, message, kind)
            if conv.get("title") in ("", "Новый чат"):
                conv["title"] = _chat_title(message)
            if hits:
                reply = _format_archive_answer(hits)
                notice = f"Архив памяти 200K: найдено фрагментов — {len(hits)}"
            else:
                reply = ("В архиве памяти (до 200 000 токенов) пока нет подходящих фрагментов. "
                         "Архив пополняется по мере общения — просто расскажи или спроси, и я запомню.")
                notice = "Архив памяти 200K: ничего не найдено"
            conv["messages"].append({
                "role": "assistant", "text": reply, "kind": kind,
                "notice": notice, "time": int(time.time()),
            })
            conv["updated"] = _now_iso()
            conv["updated_ts"] = time.time()
            save_store()
            return {
                "reply": reply, "notice": notice, "chat": conv,
                "chats": _chats_list(), "status": status_payload(),
                "archive": {"mode": "lookup", "hits": len(hits)},
            }
        _store_user_message(conv, message, kind)
        if conv.get("title") in ("", "Новый чат") and kind == "chat":
            conv["title"] = _chat_title(message)
        hits = [] if kind == "command" or _search_mode(message) else _retrieve_archive(message, k=2)
        _build_context_locked(cid, hits)
        notice, reply = run_dialog_locked(message)
        conv["messages"].append({
            "role": "assistant", "text": reply, "kind": kind,
            "notice": notice or "", "time": int(time.time()),
        })
        conv["updated"] = _now_iso()
        conv["updated_ts"] = time.time()
        save_store()
        return {
            "reply": reply, "notice": notice or "", "chat": conv,
            "chats": _chats_list(), "status": status_payload(),
            "archive": {"mode": "retrieval" if hits else "none", "hits": len(hits)},
        }


def photo_turn_locked(chat_id, filename, data_b64, question="", image_key=None):
    question = (question or "").strip()[:1000 if not PUBLIC_MODE else 500]
    if not data_b64:
        raise ValueError("Пустой файл фото")
    if "," in data_b64 and data_b64.lstrip().startswith("data:"):
        data_b64 = data_b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_b64, validate=False)
    except Exception:
        raise ValueError("Не удалось декодировать файл фото")
    if not raw:
        raise ValueError("Пустой файл фото")
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("Фото больше 20 МБ — выбери файл поменьше")
    base = os.path.basename(filename or "photo.jpg")
    ext = os.path.splitext(base)[1].lower()
    if ext not in IMG_EXT:
        raise ValueError("Поддерживаются фото: " + ", ".join(IMG_EXT))
    key = re.sub(r"[^A-Za-z0-9_-]", "", str(image_key or ""))[:80] or None

    # Фото живёт только на время обработки во временной папке Windows (%TEMP%)
    # и удаляется сразу после ответа — в папке проекта ничего не остаётся.
    os.makedirs(TEMP_PHOTO_DIR, exist_ok=True)
    path = os.path.join(TEMP_PHOTO_DIR, f"{uuid.uuid4().hex}{ext}")
    with open(path, "wb") as f:
        f.write(raw)

    try:
        with LOCK:
            _check_public_rate(3)
            cid = ensure_chat_locked(chat_id)
            conv = STORE["chats"][cid]
            user_text = question or "Опиши это фото"
            _store_user_message(conv, user_text, "photo", image_key=key, image_name=base[:120])
            if conv.get("title") in ("", "Новый чат"):
                conv["title"] = _chat_title("Фото: " + user_text)
            lang = "ru"
            if question:
                lang = NET.detect_lang(question) or "ru"
                if lang != "ru" and NET.is_mostly_cyrillic(question):
                    lang = "ru"
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    CHAT._photo_turn(path, question, lang, after_note=False)
            except Exception as e:  # noqa: BLE001
                out_text = f"Минио> Не получилось посмотреть фото: {type(e).__name__}: {str(e)[:200]}"
            else:
                out_text = buf.getvalue()
            notice, reply = extract_reply(out_text)
            if not reply:
                reply = "Не получилось посмотреть фото."
            conv["messages"].append({
                "role": "assistant", "text": reply, "kind": "photo",
                "notice": notice or "", "time": int(time.time()),
            })
            conv["updated"] = _now_iso()
            conv["updated_ts"] = time.time()
            save_store()
            return {
                "reply": reply, "notice": notice or "", "chat": conv,
                "chats": _chats_list(), "status": status_payload(),
                "image_key": key,
            }
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def update_settings(body):
    with LOCK:
        s = CHAT.s
        max_tokens = 600 if PUBLIC_MODE else 5000
        try:
            if "tokens" in body:
                s["tokens"] = max(1, min(max_tokens, int(float(body["tokens"]))))
            if "temperature" in body:
                s["temperature"] = max(0.05, min(3.0, float(str(body["temperature"]).replace(",", "."))))
            if "top_k" in body:
                s["top_k"] = max(0, min(500, int(float(body["top_k"]))))
            if "ctx" in body:
                s["ctx"] = max(1, min(int(CHAT.block), int(float(body["ctx"]))))
            if "seed" in body:
                v = body["seed"]
                s["seed"] = None if v in (None, "") else int(float(v))
        except (TypeError, ValueError) as e:
            raise ValueError(f"Некорректное значение параметра: {e}")
        _apply_rng_locked()
        result = dict(s)
        if PUBLIC_MODE and SESSION_CUR_SID is not None:
            STORE["settings"] = {k: result[k] for k in ("tokens", "temperature", "top_k", "ctx", "seed") if k in result}
            save_store()
        return result


def clear_memory():
    with LOCK:
        CHAT.profile = {"name": None, "facts": []}
        CHAT.user_name = None
        CHAT.remembered_number = None
        CHAT._save_profile()
        return status_payload()


# ---------------------------------------------------------------------------
#  Версия и обновления (код обновляется без переустановки, данные сохраняются)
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
    with LOCK:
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
            result["latest_message"] = str(((data.get("commit") or {}).get("message") or "").splitlines()[0] if data.get("commit") else "")[:140]
            if latest and current and latest != current:
                result["update_available"] = True
            elif latest and not current:
                # Установка без .git: сверяем сохранённую версию с версией в репозитории.
                result["update_available"] = False
        except Exception as e:  # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {str(e)[:160]}"
        UPDATE_CHECK_CACHE.update({"ts": now, "data": result})
        return dict(result)


# ---------------------------------------------------------------------------
#  HTTP-слой
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "MinioWeb/2.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if QUIET:
            return
        sys.stderr.write("[web] %s %s\n" % (self.address_string(), fmt % args))
        sys.stderr.flush()

    # ---- helpers ---------------------------------------------------------
    def _send_bytes(self, code, body, ctype, extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        if PUBLIC_MODE and getattr(self, "_new_sid", None):
            cookie = "minio_sid=" + self._new_sid + "; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000"
            if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https":
                cookie += "; Secure"
            self.send_header("Set-Cookie", cookie)
        # Закрываем соединение после каждого ответа: иначе тело POST-запроса
        # (например "{}" у /select), которое обработчик не читал, остаётся в
        # сокете и следующий keep-alive запрос ломается ("{}GET ..." → 501).
        self.send_header("Connection", "close")
        self.close_connection = True
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, body, "application/json; charset=utf-8")

    def _error(self, code, message):
        self._send_json({"error": str(message)}, code=code)

    def _enter_public_session(self):
        sid = None
        raw = self.headers.get("Cookie") or ""
        if raw:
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
        enter_public_session(sid)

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
            return self._error(404, "Файл не найден")
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json", "image/svg+xml"):
            ctype += "; charset=utf-8"
        with open(path, "rb") as f:
            data = f.read()
        self._send_bytes(200, data, ctype)

    # ---- dispatch wrappers: один API-запрос за раз (RLock) ----------------
    def do_GET(self):
        with LOCK:
            return self._handle_GET()

    def do_POST(self):
        with LOCK:
            return self._handle_POST()

    def do_PATCH(self):
        with LOCK:
            return self._handle_PATCH()

    def do_DELETE(self):
        with LOCK:
            return self._handle_DELETE()

    # ---- GET -------------------------------------------------------------
    def _handle_GET(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._serve_file(WEB_DIR, "index.html")
            if path == "/favicon.ico":
                return self._serve_file(WEB_DIR, "favicon.svg")
            if path.startswith("/static/"):
                return self._serve_file(WEB_DIR, path[len("/static/"):])
            if path == "/healthz":
                return self._send_json({"ok": True, "version": APP_VERSION})
            self._prepare_api(path)
            if path == "/api/status":
                return self._send_json(status_payload())
            if path == "/api/version":
                return self._send_json({
                    "version": APP_VERSION, "codename": APP_CODENAME,
                    "public": PUBLIC_MODE, "commit": _local_build_sha()[:12],
                    "repo": GITHUB_REPO,
                })
            if path == "/api/update/check":
                return self._send_json(check_update())
            if path == "/api/chats":
                return self._send_json({"chats": _chats_list(), "active": STORE.get("active")})
            if path.startswith("/api/chats/"):
                cid = urllib.parse.unquote(path[len("/api/chats/"):]).strip("/")
                conv = STORE["chats"].get(cid)
                if not conv:
                    return self._error(404, "Чат не найден")
                return self._send_json({"chat": conv, "active": STORE.get("active")})
            if path == "/api/memory":
                return self._send_json({
                    "name": (CHAT.profile or {}).get("name"),
                    "facts": list((CHAT.profile or {}).get("facts") or []),
                })
            if path == "/api/settings":
                return self._send_json({"settings": dict(CHAT.s), "block": CHAT.block})
            return self._error(404, "Не найдено")
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- POST ------------------------------------------------------------
    def _handle_POST(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            self._prepare_api(path)
            if path == "/api/chat":
                body = self._read_json()
                res = chat_turn(body.get("chat_id"), body.get("message", ""))
                return self._send_json(res)
            if path == "/api/photo":
                body = self._read_json()
                res = photo_turn_locked(
                    body.get("chat_id"), body.get("filename", "photo.jpg"),
                    body.get("data", ""), body.get("question", ""),
                    body.get("image_key"),
                )
                return self._send_json(res)
            if path == "/api/chats":
                body = self._read_json()
                cid, conv = create_chat_locked(body.get("title") or "Новый чат")
                return self._send_json({"chat": conv, "chats": _chats_list(), "active": cid})
            m = re.match(r"^/api/chats/([^/]+)/select$", path)
            if m:
                self._read_json()  # дочитать тело запроса, даже если оно не нужно
                cid = urllib.parse.unquote(m.group(1))
                if cid not in STORE["chats"]:
                    return self._error(404, "Чат не найден")
                STORE["active"] = cid
                _restore_chat_locked(cid)
                save_store()
                return self._send_json({
                    "chat": STORE["chats"][cid], "chats": _chats_list(),
                    "active": cid, "status": status_payload(),
                })
            if path == "/api/settings":
                body = self._read_json()
                settings = update_settings(body)
                return self._send_json({"settings": settings, "status": status_payload()})
            if path == "/api/memory/clear":
                self._read_json()  # дочитать тело запроса, даже если оно не нужно
                return self._send_json({"status": clear_memory()})
            return self._error(404, "Не найдено")
        except PermissionError as e:
            return self._error(429, str(e))
        except ValueError as e:
            return self._error(400, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- PATCH -----------------------------------------------------------
    def _handle_PATCH(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            self._prepare_api(path)
            m = re.match(r"^/api/chats/([^/]+)$", path)
            if not m:
                return self._error(404, "Не найдено")
            cid = urllib.parse.unquote(m.group(1))
            body = self._read_json()
            conv = STORE["chats"].get(cid)
            if not conv:
                return self._error(404, "Чат не найден")
            title = _chat_title(body.get("title") or "Новый чат")
            conv["title"] = title
            conv["updated_ts"] = time.time()
            conv["updated"] = _now_iso()
            save_store()
            return self._send_json({"chat": conv, "chats": _chats_list()})
        except ValueError as e:
            return self._error(400, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- DELETE ----------------------------------------------------------
    def _handle_DELETE(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            self._prepare_api(path)
            m = re.match(r"^/api/chats/([^/]+)$", path)
            if not m:
                return self._error(404, "Не найдено")
            cid = urllib.parse.unquote(m.group(1))
            if cid not in STORE["chats"]:
                return self._error(404, "Чат не найден")
            delete_chat_locked(cid)
            active = STORE.get("active")
            return self._send_json({
                "chats": _chats_list(), "active": active,
                "chat": STORE["chats"].get(active),
                "status": status_payload(),
            })
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
#  Запуск
# ---------------------------------------------------------------------------
def _force_cpu():
    """Надёжно отключить CUDA до/после импорта torch.

    В этом PyTorch пустая строка CUDA_VISIBLE_DEVICES='' не отключает GPU,
    поэтому используем '-1', а если torch уже импортирован — подменяем
    torch.cuda.is_available (переменная окружения на импортированный torch
    уже не влияет).
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].cuda.is_available = lambda: False
        except Exception:
            pass


def build_chat(device_choice):
    """Создать Chat из chat.py. Возвращает (chat, реальное_устройство)."""
    global NET
    if device_choice == "cpu":
        _force_cpu()
    import chat as chat_mod
    NET = chat_mod.net
    args = argparse.Namespace(
        model="", tokens=200, temperature=0.6, top_k=20, ctx=0, seed=None,
        ask=False, once=False, mode="auto", prompt="",
    )
    ch = chat_mod.Chat(args)
    real = "cuda" if (ch.device is not None and str(ch.device).startswith("cuda")) else "cpu"
    return ch, real


def main(argv=None):
    global CHAT, QUIET, PUBLIC_MODE, SESSION_DIR, SESSIONS_FILE, DEFAULT_SETTINGS
    global SESSION_CUR_SID, SESSION_LOADED_KEY
    p = argparse.ArgumentParser(description="Minio AI Web — локальный и публичный веб-чат Minio AI")
    p.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию только localhost)")
    p.add_argument("--port", type=int, default=8080, help="порт (по умолчанию 8080)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="где считать модель")
    p.add_argument("--open", action="store_true", help="открыть браузер после запуска")
    p.add_argument("--quiet", action="store_true", help="не писать логи запросов")
    p.add_argument("--public", action="store_true",
                   help="публичный режим: у каждого посетителя свои чаты, память и настройки; файлы владельца не читаются")
    p.add_argument("--data-dir", default="", help="папка данных публичного режима (по умолчанию %%LOCALAPPDATA%%\\MinioAI\\public_data)")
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
        SESSION_CUR_SID = None
        SESSION_LOADED_KEY = None

    device = _pick_device(args.device)
    print("=" * 68, flush=True)
    print(f"Minio AI Web {APP_VERSION} «{APP_CODENAME}»" + (" — ПУБЛИЧНЫЙ РЕЖИМ" if PUBLIC_MODE else ""), flush=True)
    try:
        CHAT, real_device = build_chat(device)
    except Exception as e:  # noqa: BLE001
        if device != "cpu":
            print(f"[web] не удалось запустить модель на {device}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            print("[web] перезапускаю на CPU…", flush=True)
            try:
                CHAT, real_device = build_chat("cpu")
            except Exception as e2:  # noqa: BLE001
                print(f"Ошибка загрузки модели: {type(e2).__name__}: {e2}", flush=True)
                return 1
        else:
            print(f"Ошибка загрузки модели: {type(e).__name__}: {e}", flush=True)
            return 1
    DEFAULT_SETTINGS = dict(CHAT.s)
    load_store()
    if PUBLIC_MODE:
        # Никакого доступа к личной памяти владельца: у каждой сессии свой файл.
        NET.MEMORY_PATH = os.path.join(SESSION_DIR, "memory", "__none__.json")
        CHAT.profile = {"name": None, "facts": []}
        CHAT.user_name = None
    else:
        with LOCK:
            _reload_profile_locked()
    show_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{show_host}:{args.port}/"
    print(f"Модель: {os.path.relpath(CHAT.model_path, HERE)} "
          f"({CHAT.num_params:,} параметров, block={CHAT.block}, vocab={len(CHAT.tok)})", flush=True)
    print(f"Устройство: {real_device}", flush=True)
    print(f"Архив долгой памяти: до {ARCHIVE_MAX_TOKENS:,} токенов (поиск по всем чатам)".replace(",", " "), flush=True)
    if PUBLIC_MODE:
        print(f"Публичный режим: у каждого посетителя свои чаты, память и настройки.", flush=True)
        print(f"Данные сессий: {SESSION_DIR}", flush=True)
        print("Онлайн-обучение (1:x, 2:n, /learn) в публичном режиме отключено.", flush=True)
    else:
        mem = (CHAT.profile or {}).get("name")
        print(f"Память: chat_memory.json (имя: {mem or 'не задано'}, "
              f"фактов: {len((CHAT.profile or {}).get('facts') or [])})", flush=True)
    print(f"Открой в браузере: {url}", flush=True)
    print("Остановка: Ctrl+C в этом окне.", flush=True)
    print("=" * 68, flush=True)

    try:
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as e:
        print(f"Не удалось занять {args.host}:{args.port} ({e}). "
              f"Возможно, Minio Web уже запущен: {url}", flush=True)
        return 1
    httpd.daemon_threads = True
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\n[web] остановлено.", flush=True)
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
