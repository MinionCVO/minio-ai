# -*- coding: utf-8 -*-
"""Minio AI — генератор безопасных (SFW) изображений на Anima Turbo v1.2b.

Движок: stable-diffusion.cpp (sd-cli.exe, CUDA 12) в runtime/sdcpp.
Модель: Anima Turbo v1.2b Q8_0 + текстовый энкодер Qwen3-0.6B-Base + Qwen-Image VAE.
Генерация идёт в отдельном процессе и не блокирует чат; готовая картинка
отдаётся в браузер как data URL и не сохраняется в папке проекта.
Только безопасные (SFW) сцены: эротика, обнажённость и жестокость отклоняются.
"""
from __future__ import annotations

import atexit
import base64
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SDCPP_DIR = os.path.join(HERE, "runtime", "sdcpp")
MODELS_DIR = os.path.join(SDCPP_DIR, "models")
SD_CLI = os.path.join(SDCPP_DIR, "sd-cli.exe")
MODEL_NAME = "Anima Turbo v1.2b"
DIFFUSION_MODEL = os.path.join(MODELS_DIR, "diffusion_models", "anima-turbo-v1.2b-Q8_0.gguf")
VAE_MODEL = os.path.join(MODELS_DIR, "vae", "qwen_image_vae.safetensors")
TEXT_ENCODER = os.path.join(MODELS_DIR, "text_encoders", "Qwen3-0.6B-Base.Q8_0.gguf")

TEMP_DIR = os.path.join(tempfile.gettempdir(), "minio_ai_temp", "images")
MAX_PROMPT = 1500
STEPS_MIN = 6
STEPS_MAX = 14

# Размеры проверены на GTX 1050 Ti 4 ГБ (--offload-to-cpu).
SIZES = {
    768: {"width": 768, "height": 768, "steps": 8, "eta": 75, "label": "768×768 · быстрее (~1–1,5 мин)"},
    1024: {"width": 1024, "height": 1024, "steps": 8, "eta": 140, "label": "1024×1024 · качество (~2–2,5 мин)"},
}

QUALITY_PREFIX = "masterpiece, best quality, safe, "
DEFAULT_NEGATIVE = (
    "nsfw, nude, naked, explicit, sexual, erotic, lingerie, underwear, cleavage, "
    "nipples, genitals, blood, gore, violence, text, watermark, logo, low quality, "
    "worst quality, blurry, deformed, extra limbs, bad anatomy"
)

# --- SFW-фильтр (серверный, не обходится через API) --------------------------
_SFW_PATTERNS = [
    # русский
    r"\b(?:секс\w*|сексуальн\w*|порн\w*|эрот\w*|ню|обнаж[её]н\w*|обнаж\w*|раздет\w*|раздева\w*|"
    r"интим\w*|орги\w*|минет\w*|член\w*|вагин\w*|пенис\w*|груд[ьия]\w*|сиськ\w*|попк[аиуе]\b|"
    r"ягодиц\w*|соск\w*|эрекц\w*|мастурб\w*|сперм\w*|пошл\w*|разврат\w*|стриптиз\w*|проститут\w*|"
    r"трахат\w*|трахн\w*|еб(?:ать|ет|ут|ал|алась|ля)\w*|пизд\w*|изнасил\w*|педофил\w*|лоли\w*|"
    r"фетиш\w*|бдсм\w*|хентай\w*|гол(?:ая|ой|ые|ую|ый|ого|ым|ых)\b|обезглавл\w*|расчлен\w*|трупы?\b)",
    # английский
    r"\b(?:nsfw|nude|nudes|naked|sex|sexual|sexy|porn|porno|erotic|erotica|explicit|hentai|ecchi|"
    r"lingerie|underwear|panties|bra|bikini|topless|nipples?|breasts?|boobs?|cleavage|genitals?|"
    r"genitalia|penis|vagina|pussy|cock|dick|orgasm|fetish|bdsm|bondage|stripper|prostitut\w*|rape|"
    r"incest|loli|shota|seductive|sensual|thong|busty|milf|ahegao|rule34|gore|guro|dismember\w*|"
    r"snuff|r-?18|xxx)\b",
    r"(?:18\+|18\s*plus)",
]
_SFW_RE = [re.compile(p, re.IGNORECASE | re.UNICODE) for p in _SFW_PATTERNS]
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class ImagePolicyError(ValueError):
    """Запрос нарушает SFW-правила генератора."""


class ImageBusyError(RuntimeError):
    """Уже идёт генерация."""


class ImageUnavailableError(RuntimeError):
    """Генератор недоступен (нет весов или публичный режим)."""


def check_sfw(text):
    """Отклонить сексуальный/жестокий запрос. Возвращает нормализованный текст."""
    s = str(text or "").replace("ё", "е").replace("Ё", "Е")
    for rx in _SFW_RE:
        m = rx.search(s)
        if m:
            raise ImagePolicyError(
                "Генератор Minio AI создаёт только безопасные (SFW) изображения: без эротики, "
                "обнажённости, сексуального и жестокого контента (сработало слово «" + m.group(0)[:40] + "»). "
                "Опиши другую, безопасную сцену."
            )
    return str(text or "").strip()


def _strip_ansi(s):
    return _ANSI_RE.sub("", s or "")


def _assign_job(proc):
    """Windows Job Object: дочерний sd-cli завершится вместе с сервером."""
    try:
        if os.name != "nt":
            return None
        from llm_backend import _assign_kill_on_close_job  # noqa: WPS433
        return _assign_kill_on_close_job(proc)
    except Exception:
        return None


def _close_job(job):
    try:
        if job and os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(int(job)))
    except Exception:
        pass


class ImageService:
    """Одна фоновая задача генерации; статус опрашивается через /api/image/status."""

    def __init__(self, public=False):
        self.public = bool(public)
        self.lock = threading.RLock()
        self.busy = False
        self.job = None
        self.last = None
        self.last_elapsed = 0.0
        self.stage = "idle"          # idle|loading|sampling|vae|done|error|cancelled
        self.progress = ""
        self.percent = 0
        self.error = ""
        self.started = 0.0
        self._stop_req = False
        self.proc = None
        self._job_obj = None
        self._log_file = None
        self._kill_at = 0.0
        self._thread = None
        atexit.register(self.shutdown)

    # ---- доступность / статус ------------------------------------------
    def available(self):
        if self.public:
            return False
        return all(os.path.isfile(p) for p in (SD_CLI, DIFFUSION_MODEL, VAE_MODEL, TEXT_ENCODER))

    def status(self):
        with self.lock:
            j = self.job
            busy_elapsed = round(time.time() - self.started, 1) if self.busy and self.started else 0
            return {
                "available": self.available(),
                "public": self.public,
                "model": MODEL_NAME,
                "engine": "stable-diffusion.cpp · CUDA",
                "device": "NVIDIA GeForce GTX 1050 Ti · CUDA (offload)",
                "sfw_only": True,
                "busy": self.busy,
                "stage": self.stage,
                "progress": self.progress,
                "percent": int(self.percent or 0),
                "error": self.error,
                "job_id": j["job_id"] if j else None,
                "prompt": j["prompt"] if j else "",
                "elapsed": busy_elapsed if self.busy else round(self.last_elapsed or 0, 1),
                "sizes": [
                    {"size": k, "width": v["width"], "height": v["height"],
                     "default_steps": v["steps"], "eta": v["eta"], "label": v["label"]}
                    for k, v in SIZES.items()
                ],
                "steps_min": STEPS_MIN, "steps_max": STEPS_MAX, "max_prompt": MAX_PROMPT,
                "result": self.last,
            }

    def _set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)

    # ---- запуск / отмена ------------------------------------------------
    def start(self, body):
        with self.lock:
            if self.public:
                raise ImageUnavailableError("Генерация изображений доступна только в локальной версии Minio AI.")
            if not self.available():
                raise ImageUnavailableError(
                    "Генератор изображений не установлен: нет runtime/sdcpp или весов Anima Turbo v1.2b."
                )
            if self.busy:
                raise ImageBusyError("Уже идёт генерация изображения — дождись окончания или нажми «Остановить».")

            raw_prompt = str(body.get("prompt") or "")
            raw_prompt = raw_prompt.replace("\r\n", "\n").strip()
            if len(raw_prompt) < 3:
                raise ValueError("Опиши, что нарисовать (минимум 3 символа).")
            if len(raw_prompt) > MAX_PROMPT:
                raise ValueError(f"Слишком длинное описание: максимум {MAX_PROMPT} символов.")
            prompt = check_sfw(raw_prompt)
            prompt = re.sub(r"\s+", " ", prompt)

            try:
                size = int(body.get("size") or 1024)
            except (TypeError, ValueError):
                size = 0
            if size not in SIZES:
                raise ValueError("Доступные размеры: 768×768 и 1024×1024.")
            cfg = SIZES[size]

            try:
                steps = int(body.get("steps") or cfg["steps"])
            except (TypeError, ValueError):
                steps = cfg["steps"]
            steps = max(STEPS_MIN, min(STEPS_MAX, steps))

            raw_seed = body.get("seed", -1)
            try:
                seed = int(raw_seed)
            except (TypeError, ValueError):
                seed = -1
            if seed < 0:
                seed = secrets.randbelow(2 ** 31 - 1)

            job_id = uuid.uuid4().hex[:12]
            job = {
                "job_id": job_id, "prompt": prompt, "raw_prompt": raw_prompt,
                "width": cfg["width"], "height": cfg["height"], "size": size,
                "steps": steps, "seed": seed,
            }
            self.job = job
            self.busy = True
            self._stop_req = False
            self.stage = "loading"
            self.progress = "Запускаю Anima Turbo…"
            self.percent = 2
            self.error = ""
            self.started = time.time()
            self.last_elapsed = 0.0
            self.last = None
            self._thread = threading.Thread(target=self._run, args=(job,), name="minio-image", daemon=True)
            self._thread.start()
            return job

    def cancel(self):
        with self.lock:
            if not self.busy:
                return False
            self._stop_req = True
            self.stage = "cancelling"
            self.progress = "Останавливаю генерацию…"
            proc = self.proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
        return True

    def shutdown(self):
        try:
            with self.lock:
                proc = self.proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
        except Exception:
            pass

    # ---- рабочий поток --------------------------------------------------
    def _parse_log(self, path):
        try:
            with open(path, "rb") as f:
                try:
                    f.seek(-6000, os.SEEK_END)
                except OSError:
                    f.seek(0)
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return
        text = _strip_ansi(text)
        with self.lock:
            if self._stop_req:
                return
        if "vae_decode" in text or ("VAE" in text and "decode" in text):
            self._set(stage="vae", progress="Декодирую изображение…", percent=95)
            return
        bars = re.findall(r"\|\s*(\d+)/(\d+)\s*-\s*[\d.]+\s*s/it", text)
        if bars:
            cur, total = bars[-1]
            cur, total = int(cur), int(total)
            pct = 5 + int(85 * (cur / max(1, total)))
            mins = ""
            m = re.search(r"ETA\s+(\d+:\d+)", text)
            if m:
                mins = " · осталось ~" + m.group(1)
            self._set(stage="sampling", progress=f"Рисую: шаг {cur} / {total}{mins}", percent=min(90, pct))
        elif "loading" in text.lower() or True:
            # Пока нет шагов — идёт загрузка весов в память.
            with self.lock:
                if self.stage == "loading":
                    self.percent = 4

    def _run(self, job):
        os.makedirs(TEMP_DIR, exist_ok=True)
        jid = job["job_id"]
        out_path = os.path.join(TEMP_DIR, f"gen_{jid}.png")
        log_path = os.path.join(TEMP_DIR, f"gen_{jid}.log")
        cmd = [
            SD_CLI,
            "--diffusion-model", DIFFUSION_MODEL,
            "--vae", VAE_MODEL,
            "--llm", TEXT_ENCODER,
            "-p", QUALITY_PREFIX + job["prompt"],
            "-n", DEFAULT_NEGATIVE,
            "--cfg-scale", "1.0",
            "--steps", str(job["steps"]),
            "--sampling-method", "euler",
            "-H", str(job["height"]), "-W", str(job["width"]),
            "--offload-to-cpu",
            "-s", str(job["seed"]),
            "-o", out_path,
        ]
        logf = None
        proc = None
        rc = None
        cancelled = False
        try:
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            logf = open(log_path, "wb")
            proc = subprocess.Popen(
                cmd, cwd=SDCPP_DIR, stdout=logf, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=creation,
            )
            with self.lock:
                self.proc = proc
                self._log_file = logf
                self._job_obj = _assign_job(proc)
                if self._stop_req:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            last_parse = 0.0
            while proc.poll() is None:
                now = time.time()
                if now - last_parse > 0.45:
                    last_parse = now
                    logf.flush()
                    self._parse_log(log_path)
                if self._stop_req and proc.poll() is None:
                    # Даём процессу завершиться после terminate(); иначе kill().
                    if not self._kill_at:
                        self._kill_at = now + 2.5
                    elif now > self._kill_at:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                time.sleep(0.25)
            rc = proc.returncode
            cancelled = bool(self._stop_req)
            if logf:
                try:
                    logf.close()
                except Exception:
                    pass
                logf = None

            if cancelled:
                self._set(stage="cancelled", progress="Генерация отменена", percent=0,
                          error="Генерация отменена", busy=False, proc=None, job=None,
                          started=0.0, last_elapsed=round(time.time() - self.started, 1) if self.started else 0.0)
                return

            if rc == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 1000:
                with open(out_path, "rb") as f:
                    raw = f.read()
                elapsed = round(time.time() - self.started, 1)
                meta = {
                    "job_id": jid, "prompt": job["raw_prompt"], "width": job["width"],
                    "height": job["height"], "steps": job["steps"], "seed": job["seed"],
                    "elapsed": elapsed, "model": MODEL_NAME,
                }
                result = {
                    "job_id": jid,
                    "image": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
                    "bytes": len(raw), "meta": meta,
                }
                with self.lock:
                    self.last = result
                    self.last_elapsed = elapsed
                    self.busy = False
                    self.proc = None
                    self.started = 0.0
                    self.stage = "done"
                    self.progress = "Готово"
                    self.percent = 100
                    self.error = ""
                    self.job = None
                return

            # Ошибка sd-cli: показываем хвост лога без ANSI-мусора.
            tail = ""
            try:
                with open(log_path, "rb") as f:
                    raw_log = f.read()[-4000:].decode("utf-8", "replace")
                lines = [ln.strip() for ln in _strip_ansi(raw_log).splitlines() if ln.strip()]
                tail = " / ".join(lines[-3:])[:360]
            except Exception:
                pass
            elapsed = round(time.time() - self.started, 1) if self.started else 0.0
            msg = f"Anima Turbo завершилась с кодом {rc}" + (f": {tail}" if tail else ".")
            self._set(stage="error", progress="Ошибка генерации", percent=0, error=msg,
                      busy=False, proc=None, job=None, started=0.0, last_elapsed=elapsed)
        except Exception as e:  # noqa: BLE001
            elapsed = round(time.time() - self.started, 1) if self.started else 0.0
            self._set(stage="error", progress="Ошибка генерации", percent=0,
                      error=f"{type(e).__name__}: {str(e)[:300]}", busy=False, proc=None, job=None,
                      started=0.0, last_elapsed=elapsed)
        finally:
            try:
                if logf:
                    logf.close()
            except Exception:
                pass
            with self.lock:
                job_obj, self._job_obj = self._job_obj, None
                self.proc = None
                self._kill_at = 0
            _close_job(job_obj)
            for p in (out_path, log_path):
                try:
                    os.remove(p)
                except OSError:
                    pass


if __name__ == "__main__":
    # Небольшая CLI-проверка: python image_backend.py "prompt" [size] [steps] [seed]
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    svc = ImageService(public=False)
    print("available:", svc.available(), "model:", MODEL_NAME)
    if len(sys.argv) > 1:
        p = sys.argv[1]
        size = int(sys.argv[2]) if len(sys.argv) > 2 else 768
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else SIZES.get(size, SIZES[768])["steps"]
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else -1
        job = svc.start({"prompt": p, "size": size, "steps": steps, "seed": seed})
        print("job:", job["job_id"], "seed:", job["seed"])
        while True:
            st = svc.status()
            print(f"  [{st['percent']:3d}%] {st['stage']}: {st['progress']}", flush=True)
            if not st["busy"]:
                break
            time.sleep(1.5)
        st = svc.status()
        if st["result"]:
            out = os.path.join(tempfile.gettempdir(), "minio_ai_temp", "images", "cli_" + st["result"]["job_id"] + ".png")
            raw = base64.b64decode(st["result"]["image"].split(",", 1)[1])
            with open(out, "wb") as f:
                f.write(raw)
            print("OK", out, len(raw), "bytes in", st["result"]["meta"]["elapsed"], "s")
        else:
            print("FAILED:", st["error"])
