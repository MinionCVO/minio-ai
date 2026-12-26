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
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pylib"))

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


def load_store():
    global STORE
    data = {}
    try:
        with open(CHATS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    chats = data.get("chats") if isinstance(data, dict) else {}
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
    active = data.get("active") if isinstance(data, dict) else None
    if active not in chats:
        active = None
    STORE = {"active": active, "chats": chats}


def save_store():
    try:
        tmp = CHATS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(STORE, f, ensure_ascii=False, indent=1)
        os.replace(tmp, CHATS_PATH)
    except Exception as e:
        print(f"[web] не удалось сохранить {CHATS_PATH}: {e}", flush=True)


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
    """Сбросить диалог модели и восстановить контекст выбранного чата из истории."""
    CHAT.reset()
    CHAT.pending_image = None
    _reload_profile_locked()
    conv = STORE["chats"].get(cid)
    if not conv:
        return
    msgs = conv.get("messages") or []
    for i in range(len(msgs) - 1):
        u, a = msgs[i], msgs[i + 1]
        if u.get("role") != "user" or a.get("role") != "assistant":
            continue
        if u.get("kind") != "chat" or a.get("kind") != "chat":
            continue
        CHAT.add_history(f"> {u.get('text', '')}\n< {a.get('text', '')}\n")


def ensure_chat_locked(chat_id=None):
    """Сделать chat_id активным (при необходимости переключить контекст модели)."""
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
    if STORE.get("active") != cid:
        STORE["active"] = cid
        _restore_chat_locked(cid)
        save_store()
    return cid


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
            "model_path": CHAT.model_path,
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
        }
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


def chat_turn(chat_id, message):
    message = (message or "").strip()
    if not message:
        raise ValueError("Пустое сообщение")
    if len(message) > 8000:
        message = message[:8000]
    with LOCK:
        cid = ensure_chat_locked(chat_id)
        conv = STORE["chats"][cid]
        kind = "command" if message.startswith("/") else "chat"
        _store_user_message(conv, message, kind)
        if conv.get("title") in ("", "Новый чат") and kind == "chat":
            conv["title"] = _chat_title(message)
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
        }


def photo_turn_locked(chat_id, filename, data_b64, question="", image_key=None):
    question = (question or "").strip()[:1000]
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
        try:
            if "tokens" in body:
                s["tokens"] = max(1, min(5000, int(float(body["tokens"]))))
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
        try:
            import numpy as _np
            CHAT.rng = _np.random.default_rng(s["seed"])
        except Exception:
            pass
        return dict(s)


def clear_memory():
    with LOCK:
        CHAT.profile = {"name": None, "facts": []}
        CHAT.user_name = None
        CHAT.remembered_number = None
        CHAT._save_profile()
        return status_payload()


# ---------------------------------------------------------------------------
#  HTTP-слой
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "MinioWeb/1.0"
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
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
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

    # ---- GET -------------------------------------------------------------
    def do_GET(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._serve_file(WEB_DIR, "index.html")
            if path == "/favicon.ico":
                return self._serve_file(WEB_DIR, "favicon.svg")
            if path.startswith("/static/"):
                return self._serve_file(WEB_DIR, path[len("/static/"):])
            if path == "/api/status":
                return self._send_json(status_payload())
            if path == "/api/chats":
                with LOCK:
                    return self._send_json({"chats": _chats_list(), "active": STORE.get("active")})
            if path.startswith("/api/chats/"):
                cid = urllib.parse.unquote(path[len("/api/chats/"):]).strip("/")
                with LOCK:
                    conv = STORE["chats"].get(cid)
                    if not conv:
                        return self._error(404, "Чат не найден")
                    return self._send_json({"chat": conv, "active": STORE.get("active")})
            if path == "/api/memory":
                with LOCK:
                    return self._send_json({
                        "name": (CHAT.profile or {}).get("name"),
                        "facts": list((CHAT.profile or {}).get("facts") or []),
                    })
            if path == "/api/settings":
                with LOCK:
                    return self._send_json({"settings": dict(CHAT.s), "block": CHAT.block})
            return self._error(404, "Не найдено")
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- POST ------------------------------------------------------------
    def do_POST(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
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
                with LOCK:
                    cid, conv = create_chat_locked(body.get("title") or "Новый чат")
                    return self._send_json({"chat": conv, "chats": _chats_list(), "active": cid})
            m = re.match(r"^/api/chats/([^/]+)/select$", path)
            if m:
                self._read_json()  # дочитать тело запроса, даже если оно не нужно
                cid = urllib.parse.unquote(m.group(1))
                with LOCK:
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
        except ValueError as e:
            return self._error(400, str(e))
        except Exception as e:  # noqa: BLE001
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- PATCH -----------------------------------------------------------
    def do_PATCH(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            m = re.match(r"^/api/chats/([^/]+)$", path)
            if not m:
                return self._error(404, "Не найдено")
            cid = urllib.parse.unquote(m.group(1))
            body = self._read_json()
            with LOCK:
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
    def do_DELETE(self):
        try:
            path = urllib.parse.urlsplit(self.path).path
            m = re.match(r"^/api/chats/([^/]+)$", path)
            if not m:
                return self._error(404, "Не найдено")
            cid = urllib.parse.unquote(m.group(1))
            with LOCK:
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
    global CHAT, QUIET
    p = argparse.ArgumentParser(description="Minio AI Web — локальный веб-чат (DeepSeek/ChatGPT-стиль)")
    p.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию только localhost)")
    p.add_argument("--port", type=int, default=8080, help="порт (по умолчанию 8080)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="где считать модель")
    p.add_argument("--open", action="store_true", help="открыть браузер после запуска")
    p.add_argument("--quiet", action="store_true", help="не писать логи запросов")
    args = p.parse_args(argv)
    QUIET = args.quiet

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    device = _pick_device(args.device)
    print("=" * 68, flush=True)
    print("Minio AI Web", flush=True)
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
    load_store()
    with LOCK:
        _reload_profile_locked()
    url = f"http://{args.host}:{args.port}/"
    print(f"Модель: {os.path.relpath(CHAT.model_path, HERE)} "
          f"({CHAT.num_params:,} параметров, block={CHAT.block}, vocab={len(CHAT.tok)})", flush=True)
    print(f"Устройство: {real_device}", flush=True)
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
