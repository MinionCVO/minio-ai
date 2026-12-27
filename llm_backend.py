# -*- coding: utf-8 -*-
"""Локальный LLM-бэкенд Minio AI: движок Minio + веса Minio 2B / 0.8B.

Модель Minio (2B или 0.8B, GGUF Q4_K_M) имеет НАТИВНОЕ окно внимания
262 144 токена (max_position_embeddings=262144). Minio AI запускает её с
окном 204 800 токенов (200K) — это настоящее внимание модели по всему
контексту, без RAG-архива и без обрезки до 512 токенов.

Модуль сам скачивает llama.cpp (Windows Vulkan/CPU сборка) и GGUF-модель в
папку runtime/ при первом запуске, запускает llama-server на 127.0.0.1 и
общается с ним по OpenAI-совместимому API со стримингом.
"""
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(HERE, "runtime")
LLAMA_DIR = os.path.join(RUNTIME_DIR, "llama")
MODELS_DIR = os.path.join(RUNTIME_DIR, "models")
LOGS_DIR = os.path.join(RUNTIME_DIR, "logs")

NATIVE_CONTEXT = 262144
DEFAULT_CONTEXT = int(os.environ.get("MINIO_LLM_CTX", "204800"))
DEFAULT_MAX_TOKENS = 1024
MAX_MAX_TOKENS = 8192

LLAMA_BUILD = "b13721"
LLAMA_URLS = {
    "vulkan": f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-win-vulkan-x64.zip",
    "cpu": f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip",
}
# Порядок предпочтения моделей: сначала 2B (умнее), затем 0.8B (легче).
MODEL_CANDIDATES = [
    ("Qwen3.5-2B-Q4_K_M.gguf",
     "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
     "Minio 2B"),
    ("Qwen3.5-0.8B-Q4_K_M.gguf",
     "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
     "Minio 0.8B"),
]

DEFAULT_SYSTEM_PROMPT = (
    "Ты — Minio AI, дружелюбный и честный помощник. Отвечай на языке пользователя, "
    "понятно и по делу. Если не уверен в факте — честно скажи об этом, не выдумывай. "
    "Оформляй ответ аккуратно: списки, короткие абзацы, при необходимости markdown. "
    "Ты умеешь создавать картинки: если просят нарисовать или сгенерировать изображение, не говори, что не умеешь — "
    "подскажи написать «нарисуй …» или нажать кнопку «Картинки»."
)


def _log(msg):
    try:
        sys.stdout.write("[llm] " + str(msg) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _human_size(n):
    n = float(n or 0)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if n < 1024 or unit == "ГБ":
            return (f"{n:.1f} {unit}" if unit != "Б" else f"{int(n)} Б")
        n /= 1024.0
    return f"{n:.1f} ГБ"


def _download(url, dest, what):
    """Скачать файл с прогрессом в лог. Возвращает True при успехе."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MinioAI/3.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            last = 0.0
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last > 3.0 or (total and got >= total):
                    last = now
                    pct = f" ({got * 100 // total}%)" if total else ""
                    _log(f"скачиваю {what}: {_human_size(got)}" + (f" из {_human_size(total)}" if total else "") + pct)
        if os.path.getsize(tmp) < 1024:
            raise IOError("файл слишком маленький")
        os.replace(tmp, dest)
        return True
    except Exception as e:  # noqa: BLE001
        _log(f"не удалось скачать {what}: {type(e).__name__}: {str(e)[:180]}")
        try:
            if os.path.isfile(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False


def _llama_exe(kind):
    return os.path.join(LLAMA_DIR, kind, "llama-server.exe" if os.name == "nt" else "llama-server")


def _has_llama(kind):
    return os.path.isfile(_llama_exe(kind))


def _ensure_llama(kind):
    if _has_llama(kind):
        return True
    if os.name != "nt" or kind not in LLAMA_URLS:
        return False
    zpath = os.path.join(LLAMA_DIR, kind + ".zip")
    if not (os.path.isfile(zpath) and os.path.getsize(zpath) > 1024 * 1024):
        _log(f"скачиваю llama.cpp ({kind})…")
        if not _download(LLAMA_URLS[kind], zpath, f"llama.cpp ({kind})"):
            return False
    try:
        dest = os.path.join(LLAMA_DIR, kind)
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(dest)
    except Exception as e:  # noqa: BLE001
        _log(f"не удалось распаковать llama.cpp ({kind}): {type(e).__name__}: {e}")
        return False
    return _has_llama(kind)


def _model_name(path):
    base = os.path.basename(path)
    low = base.lower()
    if "2b" in low:
        return "Minio 2B"
    if "0.8b" in low:
        return "Minio 0.8B"
    return base.rsplit(".", 1)[0]


def _quant_of(path):
    m = re.search(r"(Q\d+_K_[MSL]|Q\d+_\d|IQ\d+_\w+|Q\d+_K|F16|BF16)", os.path.basename(path))
    return m.group(1) if m else "GGUF"


def _pick_model(auto_download=True):
    """Выбрать файл модели: env → уже скачанные (2B, потом 0.8B) → скачать 2B."""
    env_path = os.environ.get("MINIO_LLM_MODEL", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    for fname, _url, _label in MODEL_CANDIDATES:
        p = os.path.join(MODELS_DIR, fname)
        if os.path.isfile(p) and os.path.getsize(p) > 50 * 1024 * 1024:
            return p
    if not auto_download:
        return ""
    for fname, url, label in MODEL_CANDIDATES:
        p = os.path.join(MODELS_DIR, fname)
        _log(f"модель {label} не найдена — скачиваю (~{ '1.2 ГБ' if '2B' in fname else '0.5 ГБ'})…")
        if _download(url, p, f"модель {label}"):
            return p
    return ""


def _free_port(preferred=None):
    candidates = [preferred] if preferred else []
    candidates += [18082, 18083, 18084, 18085, 0]
    for p in candidates:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", int(p)))
            port = s.getsockname()[1]
            s.close()
            return port
        except OSError:
            continue
    return 18082


def _gpu_name():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            timeout=4, text=True, stderr=subprocess.DEVNULL,
        )
        line = (out or "").strip().splitlines()
        if line:
            return line[0].strip()
    except Exception:
        pass
    return ""


def _assign_kill_on_close_job(proc):
    """Windows: привязать llama-server к Job Object, чтобы он гарантированно
    завершался вместе с процессом-сервером (даже при аварийном убийстве Python)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
        k32.CreateJobObjectW.restype = wt.HANDLE
        k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
        k32.SetInformationJobObject.restype = wt.BOOL
        k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
        k32.AssignProcessToJobObject.restype = wt.BOOL

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC_LIMIT(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wt.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wt.DWORD),
                ("SchedulingClass", wt.DWORD),
            ]

        class EXTENDED_LIMIT(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC_LIMIT),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = EXTENDED_LIMIT()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        if not k32.AssignProcessToJobObject(job, wt.HANDLE(int(proc._handle))):
            return None
        return job
    except Exception:
        return None


def estimate_tokens(text):
    return max(1, int(len(text or "") / 3.4) + 1)


def estimate_messages_tokens(messages):
    total = 8
    for m in messages or []:
        total += 6 + estimate_tokens(m.get("content") or "")
    return total


class BackendError(Exception):
    pass


class LlamaBackend:
    """Управление процессом llama-server и стриминговые запросы к нему."""

    def __init__(self, device="auto", context=None, threads=None, port=None, public=False):
        self.device_choice = (device or "auto").lower()
        self.want_context = int(context or DEFAULT_CONTEXT)
        self.threads = int(threads or max(2, min(8, (os.cpu_count() or 4))))
        self.preferred_port = port
        self.public = bool(public)
        self.lock = threading.RLock()
        self.gen_lock = threading.Lock()
        self.proc = None
        self.log_file = None
        self.port = None
        self.base = ""
        self.external = False
        self.state = "idle"          # idle|starting|loading|ready|error
        self.error = ""
        self.progress = ""
        self.model_path = ""
        self.model_name = ""
        self.quant = ""
        self.context = self.want_context
        self.native_context = NATIVE_CONTEXT
        self.device_label = ""
        self.backend_label = "Minio Engine"
        self.kind = ""
        self.loaded_at = 0.0
        self._thread = None
        self._stop = False
        self._job = None

    # ---- жизненный цикл -------------------------------------------------
    def start(self):
        """Запустить загрузку в фоне (сервер сразу отвечает на /api/status)."""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._boot, name="llama-boot", daemon=True)
        self._thread.start()

    def _set(self, state, progress="", error=""):
        with self.lock:
            self.state = state
            if progress:
                self.progress = progress
            if error:
                self.error = error

    def _boot(self):
        try:
            self._boot_inner()
        except Exception as e:  # noqa: BLE001
            _log(f"ошибка запуска бэкенда: {type(e).__name__}: {e}")
            self._set("error", error=f"{type(e).__name__}: {str(e)[:300]}")

    def _boot_inner(self):
        self._set("starting", "Проверяю окружение…")
        os.makedirs(LOGS_DIR, exist_ok=True)

        # Внешний llama-server (если уже запущен владельцем).
        ext = os.environ.get("MINIO_LLM_URL", "").rstrip("/")
        if ext:
            self._attach_external(ext)
            return

        use_cpu = self.device_choice in ("cpu",)
        if use_cpu:
            kinds = ["cpu"]
        elif os.name == "nt":
            kinds = ["vulkan", "cpu"]
        else:
            kinds = ["system", "cpu"]

        exe = ""
        for k in kinds:
            if k == "system":
                cand = shutil.which("llama-server")
                if cand:
                    exe, self.kind = cand, "system"
                    break
                continue
            if self.device_choice == "auto" and k == "vulkan" and platform.system() == "Windows":
                # Если Vulkan-сборки нет, а CPU уже есть — не тянем 30 МБ без нужды?
                # Нет: GPU в разы быстрее, пробуем Vulkan первым.
                pass
            self._set("starting", "Готовлю движок Minio…")
            if _ensure_llama(k):
                exe, self.kind = _llama_exe(k), k
                break
        if not exe:
            self._set("error", error="Не удалось подготовить движок Minio (нет интернета или сборка недоступна).")
            return

        self._set("starting", "Ищу модель Minio…")
        model = _pick_model(auto_download=True)
        if not model:
            self._set("error", error="Модель Minio не найдена и не скачалась. Проверь интернет и перезапусти Minio AI.")
            return
        self.model_path = model
        self.model_name = _model_name(model)
        self.quant = _quant_of(model)

        attempts = []
        gpu_ok = self.kind in ("vulkan", "system") and not use_cpu
        if gpu_ok:
            attempts.append((exe, self.kind, model, self.want_context, True, "Vulkan GPU"))
            # Если 2B не влезет в память — пробуем 0.8B (если есть), потом CPU.
            if "2B" in os.path.basename(model) or "2b" in os.path.basename(model):
                small = os.path.join(MODELS_DIR, "Qwen3.5-0.8B-Q4_K_M.gguf")
                if os.path.isfile(small) and os.path.abspath(small) != os.path.abspath(model):
                    attempts.append((exe, self.kind, small, self.want_context, True, "Vulkan GPU"))
                attempts.append((exe, self.kind, model, min(self.want_context, 131072), True, "Vulkan GPU"))
        cpuk = "cpu" if os.name == "nt" else "system"
        cpu_exe = _llama_exe("cpu") if os.name == "nt" else (shutil.which("llama-server") or "")
        if not cpu_exe and os.name == "nt":
            if _ensure_llama("cpu"):
                cpu_exe = _llama_exe("cpu")
        if cpu_exe and os.path.isfile(cpu_exe):
            attempts.append((cpu_exe, cpuk, model, min(self.want_context, 65536), False, "CPU"))

        errors = []
        for exe_i, kind_i, model_i, ctx_i, gpu_i, label_i in attempts:
            if self._stop:
                return
            try:
                self._launch_and_wait(exe_i, kind_i, model_i, ctx_i, gpu_i, label_i)
                return
            except Exception as e:  # noqa: BLE001
                msg = f"{label_i}: {type(e).__name__}: {str(e)[:200]}"
                _log("попытка не удалась — " + msg)
                errors.append(msg)
                self._kill_proc()
        self._set("error", error="Не удалось запустить модель. " + " | ".join(errors[-2:]))

    def _attach_external(self, url):
        self._set("loading", "Подключаюсь к движку Minio…")
        self.external = True
        self.base = url
        self.port = 0
        self._wait_health(60)
        self._read_props()
        self._set("ready", "Готово")

    def _launch_and_wait(self, exe, kind, model, ctx, gpu, label):
        port = _free_port(self.preferred_port)
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.model_path = model
        self.model_name = _model_name(model)
        self.quant = _quant_of(model)
        self.context = int(ctx)
        self.kind = kind
        args = [
            exe, "-m", model, "--host", "127.0.0.1", "--port", str(port),
            "-c", str(int(ctx)), "-t", str(self.threads),
            "--jinja", "-np", "1", "--alias", "minio",
            "--reasoning-budget", "0",
        ]
        if gpu:
            args += ["-ngl", "99", "-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        else:
            args += ["-ngl", "0", "-fa", "off", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        log_path = os.path.join(LOGS_DIR, "llama-server.log")
        self._log_file = open(log_path, "ab")
        self._log_file.write(("\n=== %s | %s | %s | ctx=%s ===\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), label, os.path.basename(model), ctx)).encode("utf-8"))
        self._log_file.flush()
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            args, cwd=HERE, stdout=self._log_file, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=creation,
        )
        self._job = _assign_kill_on_close_job(self.proc)
        self.backend_label = "Minio Engine · " + ("Vulkan" if gpu else "CPU")
        if gpu:
            gname = _gpu_name()
            self.device_label = (gname + " · Vulkan") if gname else "Vulkan GPU"
        else:
            self.device_label = "CPU"
        self._set("loading", f"Загружаю {self.model_name} ({self.quant}) в память… ({label})")
        _log(f"запускаю llama-server: {label}, {os.path.basename(model)}, ctx={ctx}, port={port}")
        self._wait_health(240)
        self._read_props()
        self.loaded_at = time.time()
        self._set("ready", "Готово")
        _log(f"модель готова: {self.model_name} ({self.quant}), ctx={self.context}, устройство: {self.device_label}")

    def _wait_health(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._stop:
                raise BackendError("остановлено")
            if self.proc is not None and self.proc.poll() is not None:
                tail = self._log_tail()
                raise BackendError("Движок Minio завершился (код %s)%s" % (self.proc.returncode, (": " + tail) if tail else ""))
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.7)
        raise BackendError("Движок Minio не ответил за %s с" % timeout)

    def _log_tail(self, n=3):
        try:
            with open(os.path.join(LOGS_DIR, "llama-server.log"), "rb") as f:
                data = f.read()[-2500:].decode("utf-8", "replace")
            lines = [ln.strip() for ln in data.splitlines() if ln.strip() and not ln.startswith("===")]
            return " / ".join(lines[-n:])[:400]
        except Exception:
            return ""

    def _read_props(self):
        try:
            with urllib.request.urlopen(self.base + "/props", timeout=10) as r:
                props = json.loads(r.read().decode("utf-8", "replace"))
        except Exception:
            return
        nctx = ((props.get("default_generation_settings") or {}).get("n_ctx"))
        if isinstance(nctx, int) and nctx > 0:
            self.context = nctx
        mp = props.get("model_path") or ""
        if mp and not self.model_name:
            self.model_name = _model_name(mp)
        alias = props.get("model_alias") or ""
        if alias and alias != "minio":
            pass

    def _kill_proc(self):
        proc, self.proc = self.proc, None
        job, self._job = self._job, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except Exception:
                        proc.kill()
            except Exception:
                pass
        if job:
            try:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(int(job)))
            except Exception:
                pass
        try:
            if self._log_file:
                self._log_file.close()
        except Exception:
            pass
        self._log_file = None

    def stop(self):
        self._stop = True
        self._kill_proc()

    def wait_ready(self, timeout=0):
        """Дождаться готовности (для тестов/CLI)."""
        deadline = time.time() + timeout if timeout else None
        while True:
            st = self.status()
            if st["state"] in ("ready", "error"):
                return st
            if deadline and time.time() > deadline:
                return st
            time.sleep(0.5)

    # ---- статус ---------------------------------------------------------
    def status(self):
        with self.lock:
            return {
                "ready": self.state == "ready",
                "state": self.state,
                "progress": self.progress,
                "error": self.error,
                "model": self.model_name,
                "model_file": os.path.basename(self.model_path) if self.model_path else "",
                "quant": self.quant,
                "context": int(self.context or self.want_context),
                "native_context": int(self.native_context),
                "max_output": MAX_MAX_TOKENS,
                "default_max_tokens": DEFAULT_MAX_TOKENS,
                "device": self.device_label,
                "backend": self.backend_label,
                "engine": "Minio Engine",
                "external": self.external,
            }

    # ---- запросы к llama-server -----------------------------------------
    def _require_ready(self):
        if self.state != "ready" or not self.base:
            if self.state == "error":
                raise BackendError(self.error or "Модель не запущена")
            raise BackendError("Модель ещё загружается…")

    def tokenize(self, text):
        self._require_ready()
        data = json.dumps({"content": text or ""}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + "/tokenize", data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            obj = json.loads(r.read().decode("utf-8", "replace"))
        return len(obj.get("tokens") or [])

    def count_prompt_tokens(self, messages):
        """Точный размер промпта в токенах (через шаблон чата llama-server)."""
        try:
            self._require_ready()
            data = json.dumps({
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False},
            }, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(self.base + "/apply-template", data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                obj = json.loads(r.read().decode("utf-8", "replace"))
            prompt = obj.get("prompt")
            if isinstance(prompt, str):
                return self.tokenize(prompt)
        except Exception:
            pass
        return estimate_messages_tokens(messages)

    def fit_messages(self, messages, max_output_tokens):
        """Оставить в окне модели максимум истории: system + самые свежие реплики.

        Окно НАТИВНОЕ (200K+), поэтому обрезаются только реально не влезающие
        старые сообщения. Для длинных диалогов размер считается ТОЧНО через
        токенизатор llama-server (apply-template + tokenize).
        Возвращает (messages, trimmed_count, tokens_in_prompt).
        """
        limit = max(256, int(self.context or self.want_context) - int(max_output_tokens or 0) - 256)
        msgs = [{"role": m.get("role"), "content": m.get("content") or ""} for m in messages if m.get("role") in ("system", "user", "assistant")]
        system = [m for m in msgs if m["role"] == "system"]
        rest = [m for m in msgs if m["role"] != "system"]
        est = estimate_messages_tokens(msgs)

        def exact(cur):
            try:
                return self.count_prompt_tokens(cur)
            except Exception:
                return estimate_messages_tokens(cur)

        # Короткие диалоги не тратят время на HTTP-раунд к токенизатору.
        need_exact = (est > limit * 0.72 or est > 40000 or len(rest) > 80)
        total = exact(system + rest) if need_exact else est
        if total <= limit:
            return system + rest, 0, int(total)

        # Слишком большой контекст: проверяем, влезает ли хотя бы последняя реплика.
        last_cur = system + rest[-1:]
        last_total = exact(last_cur) if rest else exact(system)
        if last_total > limit:
            raise BackendError(
                "Сообщение не помещается в окно контекста 200K. Сократи текст или начни новый чат."
            )
        # Двоичный поиск: сколько самых старых реплик убрать, чтобы влезло точно.
        lo, hi = 0, max(0, len(rest) - 1)
        while lo < hi:
            mid = (lo + hi) // 2
            if exact(system + rest[mid:]) <= limit:
                hi = mid
            else:
                lo = mid + 1
        k = lo
        # Контекст диалога должен начинаться с реплики пользователя.
        while k < len(rest) and rest[k]["role"] != "user":
            k += 1
        if k >= len(rest):
            cur = system
            total = exact(cur) if system else 0
        else:
            cur = system + rest[k:]
            total = exact(cur)
        if total > limit:
            raise BackendError(
                "Сообщение не помещается в окно контекста 200K. Сократи текст или начни новый чат."
            )
        trimmed = len(msgs) - len(cur)
        return cur, trimmed, int(total)

    def stream_chat(self, messages, temperature=0.7, top_p=0.9, max_tokens=DEFAULT_MAX_TOKENS):
        """Стрим ответа. Генератор событий: delta / done (usage, finish_reason)."""
        self._require_ready()
        body = {
            "model": "minio",
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": float(max(0.0, min(2.0, float(temperature)))),
            "top_p": float(max(0.1, min(1.0, float(top_p)))),
            "max_tokens": int(max(8, min(MAX_MAX_TOKENS, int(max_tokens)))),
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        finish = ""
        usage = None
        timings = None
        try:
            resp = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as e:
            try:
                raw = e.read().decode("utf-8", "replace")
                obj = json.loads(raw)
                emsg = (obj.get("error") or {}).get("message") if isinstance(obj.get("error"), dict) else obj.get("error")
                emsg = emsg or raw[:300]
            except Exception:
                emsg = f"HTTP {e.code}"
            raise BackendError(str(emsg)[:400])
        except Exception as e:  # noqa: BLE001
            raise BackendError(f"Движок Minio недоступен: {type(e).__name__}: {str(e)[:160]}")
        try:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("error"):
                    err = obj["error"]
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    raise BackendError(str(msg)[:400])
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0] or {}
                    delta = ch.get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield {"type": "delta", "text": piece}
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
        finally:
            try:
                resp.close()
            except Exception:
                pass
        if not usage and timings:
            pn = int(timings.get("prompt_n") or 0) + int(timings.get("cache_n") or 0)
            cn = int(timings.get("predicted_n") or 0)
            usage = {"prompt_tokens": pn, "completion_tokens": cn, "total_tokens": pn + cn}
        if not usage:
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        out_usage = {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        if not out_usage["total_tokens"]:
            out_usage["total_tokens"] = out_usage["prompt_tokens"] + out_usage["completion_tokens"]
        yield {"type": "done", "usage": out_usage, "finish_reason": finish or "stop"}


__all__ = [
    "LlamaBackend", "BackendError", "DEFAULT_SYSTEM_PROMPT", "NATIVE_CONTEXT",
    "DEFAULT_CONTEXT", "DEFAULT_MAX_TOKENS", "MAX_MAX_TOKENS", "estimate_tokens",
]
