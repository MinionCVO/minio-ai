# -*- coding: utf-8 -*-
"""Minio AI — генератор безопасных (SFW) изображений Minio Художник.

Локальный движок в runtime/sdcpp (sd-cli.exe, CUDA 12) и веса четырёх моделей
в runtime/sdcpp/models:
  * Z-Image Turbo (6B, GGUF Q4_K + Qwen3-4B Instruct 2507 Q4_K_M) — универсальная;
  * FLUX.2 Klein 4B (GGUF Q4_0 + Qwen3-4B Q4_K_M + FLUX.2 VAE) — фотореализм и текст;
  * Anima Turbo 1.2B (GGUF Q8_0 + Qwen3-0.6B Base) — аниме-стиль;
  * Illustrious XL v2.0 (SDXL, GGUF Q4_K_S) — аниме / SDXL.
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
MODEL_NAME = "Minio Художник"
TEMP_DIR = os.path.join(tempfile.gettempdir(), "minio_ai_temp", "images")
MAX_PROMPT = 1500
ETA_SAMPLING = 1

ANIMA_NEGATIVE = (
    "nsfw, nude, naked, explicit, sexual, erotic, lingerie, underwear, cleavage, "
    "nipples, genitals, blood, gore, violence, text, watermark, logo, low quality, "
    "worst quality, blurry, deformed, extra limbs, bad anatomy"
)
ANIME_PREFIX = "masterpiece, best quality, safe, "


def _p(rel):
    return os.path.join(MODELS_DIR, rel.replace("/", os.sep))


def _sizes(z768, z1024):
    """Размеры для модели: (steps, eta, label) для 768 и 1024."""
    s768, e768, l768 = z768
    s1024, e1024, l1024 = z1024
    return {
        768: {"width": 768, "height": 768, "steps": s768, "eta": e768, "label": l768},
        1024: {"width": 1024, "height": 1024, "steps": s1024, "eta": e1024, "label": l1024},
    }


# Каталог локальных моделей. Порядок = порядок в списке (первая доступная — по умолчанию).
MODELS = {
    "zimage": {
        "name": "Z-Image Turbo",
        "full_name": "Minio Художник · Z-Image Turbo",
        "desc": "Z-Image Turbo · универсальная, быстрая",
        "kind": "diffusion_llm",
        "diffusion": _p("diffusion_models/z_image_turbo-Q4_K.gguf"),
        "vae": _p("vae/ae.safetensors"),
        "llm": _p("text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        "prefix": "",
        "negative": "",
        "cfg": "1.0",
        "sampler": "euler",
        "steps_min": 6, "steps_max": 12, "steps": 8,
        "sizes": _sizes(
            (8, 150, "768×768 · ~4–6 мин"),
            (8, 240, "1024×1024 · ~7–10 мин"),
        ),
    },
    "klein": {
        "name": "FLUX.2 Klein 4B",
        "full_name": "Minio Художник · FLUX.2 Klein 4B",
        "desc": "FLUX.2 Klein 4B · фотореализм, текст на картинке",
        "kind": "diffusion_llm",
        "diffusion": _p("diffusion_models/flux-2-klein-4b-Q4_0.gguf"),
        "vae": _p("vae/flux2-vae.safetensors"),
        "llm": _p("text_encoders/Qwen3-4B-Q4_K_M.gguf"),
        "prefix": "",
        "negative": "",
        "cfg": "1.0",
        "sampler": "euler",
        "steps_min": 4, "steps_max": 8, "steps": 4,
        "sizes": _sizes(
            (4, 150, "768×768 · ~2–3 мин"),
            (4, 240, "1024×1024 · ~4–6 мин"),
        ),
    },
    "anima": {
        "name": "Anima",
        "full_name": "Minio Художник · Anima",
        "desc": "Anima · аниме-стиль",
        "kind": "diffusion_llm",
        "diffusion": _p("diffusion_models/anima-turbo-v1.2b-Q8_0.gguf"),
        "vae": _p("vae/qwen_image_vae.safetensors"),
        "llm": _p("text_encoders/Qwen3-0.6B-Base.Q8_0.gguf"),
        "prefix": ANIME_PREFIX,
        "negative": ANIMA_NEGATIVE,
        "cfg": "1.0",
        "sampler": "euler",
        "steps_min": 6, "steps_max": 14, "steps": 8,
        "sizes": _sizes(
            (8, 75, "768×768 · ~2–2,5 мин"),
            (8, 140, "1024×1024 · ~3–4 мин"),
        ),
    },
    "illustrious": {
        "name": "Illustrious XL v2.0 (SDXL)",
        "full_name": "Minio Художник · Illustrious XL v2.0 (SDXL)",
        "desc": "Illustrious XL v2.0 · аниме / SDXL",
        "kind": "checkpoint",
        "checkpoint": _p("diffusion_models/illustrious-xl-v2.0-Q4_K_S.gguf"),
        "prefix": ANIME_PREFIX,
        "negative": ANIMA_NEGATIVE,
        "cfg": "5.5",
        "sampler": "dpm++2m",
        "steps_min": 16, "steps_max": 30, "steps": 24,
        "sizes": _sizes(
            (24, 180, "768×768 · ~7–9 мин"),
            (24, 300, "1024×1024 · ~12–16 мин"),
        ),
    },
}
MODEL_ORDER = list(MODELS.keys())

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


def model_files(model_id):
    spec = MODELS.get(model_id) or {}
    if not spec:
        return []
    if spec["kind"] == "checkpoint":
        return [SD_CLI, spec["checkpoint"]]
    return [SD_CLI, spec["diffusion"], spec["vae"], spec["llm"]]


def missing_files(model_id):
    """Каких файлов не хватает модели (пути относительно models/)."""
    out = []
    for p in model_files(model_id):
        if not os.path.isfile(p):
            base = os.path.basename(p)
            if p == SD_CLI:
                out.append("sd-cli.exe")
            else:
                try:
                    rel = os.path.relpath(p, MODELS_DIR).replace(os.sep, "/")
                except ValueError:
                    rel = base
                out.append(rel)
    return out


def model_available(model_id):
    return model_id in MODELS and not missing_files(model_id)


def default_model_id():
    for mid in MODEL_ORDER:
        if model_available(mid):
            return mid
    return MODEL_ORDER[0]


def model_sizes(model_id):
    spec = MODELS.get(model_id) or MODELS[MODEL_ORDER[0]]
    return spec["sizes"]


def _model_view(model_id, selected_id=None):
    spec = MODELS[model_id]
    miss = missing_files(model_id)
    return {
        "id": model_id,
        "name": spec["name"],
        "full_name": spec["full_name"],
        "desc": spec["desc"],
        "available": not miss,
        "missing": miss,
        "default": model_id == default_model_id(),
        "steps": spec["steps"],
        "steps_min": spec["steps_min"], "steps_max": spec["steps_max"],
        "cfg": float(spec["cfg"]), "sampler": spec["sampler"],
        "sizes": [
            {"size": k, "width": v["width"], "height": v["height"],
             "steps": v["steps"], "eta": v["eta"], "label": v["label"]}
            for k, v in spec["sizes"].items()
        ],
    }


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
        self.model_id = None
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
        return any(model_available(mid) for mid in MODEL_ORDER)

    def default_model(self):
        return default_model_id()

    def status(self):
        with self.lock:
            j = self.job
            busy_elapsed = round(time.time() - self.started, 1) if self.busy and self.started else 0
            cur = (j["model"] if j else None) or self.model_id or default_model_id()
            if cur not in MODELS:
                cur = default_model_id()
            spec = MODELS[cur]
            return {
                "available": self.available(),
                "public": self.public,
                "model": MODEL_NAME,
                "current_model": cur,
                "default_model": default_model_id(),
                "engine": "Minio Художник · CUDA (sd.cpp)",
                "device": "NVIDIA GeForce GTX 1050 Ti · CUDA (offload)",
                "sfw_only": True,
                "busy": self.busy,
                "stage": self.stage,
                "progress": self.progress,
                "percent": int(self.percent or 0),
                "error": self.error,
                "job_id": j["job_id"] if j else None,
                "prompt": j["prompt"] if j else "",
                "model_id": j["model"] if j else None,
                "elapsed": busy_elapsed if self.busy else round(self.last_elapsed or 0, 1),
                "models": [_model_view(mid, cur) for mid in MODEL_ORDER],
                "sizes": [
                    {"size": k, "width": v["width"], "height": v["height"],
                     "default_steps": v["steps"], "steps": v["steps"], "eta": v["eta"], "label": v["label"]}
                    for k, v in spec["sizes"].items()
                ],
                "steps_min": spec["steps_min"], "steps_max": spec["steps_max"],
                "max_prompt": MAX_PROMPT,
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
            if self.busy:
                raise ImageBusyError("Уже идёт генерация изображения — дождись окончания или нажми «Остановить».")

            model_id = str(body.get("model") or "").strip().lower()
            if not model_id:
                model_id = default_model_id()
            if model_id not in MODELS:
                raise ValueError("Неизвестная модель «" + model_id[:40] + "». Доступны: " + ", ".join(
                    MODELS[m]["name"] for m in MODEL_ORDER) + ".")
            spec = MODELS[model_id]
            if not model_available(model_id):
                miss = missing_files(model_id)
                avail = [MODELS[m]["name"] for m in MODEL_ORDER if model_available(m)]
                raise ImageUnavailableError(
                    "Модель " + spec["name"] + " не установлена: не хватает файлов " + ", ".join(miss[:6])
                    + ((" и ещё " + str(len(miss) - 6)) if len(miss) > 6 else "")
                    + ". Доступные модели: " + (", ".join(avail) if avail else "пока ни одной (нет весов в runtime/sdcpp/models).")
                )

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
            if size not in spec["sizes"]:
                raise ValueError("Доступные размеры для " + spec["name"] + ": " + " и ".join(
                    f"{k}×{k}" for k in sorted(spec["sizes"])) + ".")
            cfg = spec["sizes"][size]

            default_steps = cfg.get("steps", spec["steps"])
            try:
                steps = int(body.get("steps") or default_steps)
            except (TypeError, ValueError):
                steps = default_steps
            steps = max(spec["steps_min"], min(spec["steps_max"], steps))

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
                "model": model_id, "model_name": spec["full_name"],
            }
            self.job = job
            self.model_id = model_id
            self.busy = True
            self._stop_req = False
            self.stage = "loading"
            self.progress = "Запускаю " + spec["name"] + "…"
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
    def _parse_log(self, path, model_id):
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
        else:
            with self.lock:
                if self.stage == "loading":
                    self.percent = 4

    def _build_cmd(self, job, out_path):
        spec = MODELS[job["model"]]
        prompt_text = (spec.get("prefix") or "") + job["prompt"]
        cmd = [SD_CLI]
        if spec["kind"] == "checkpoint":
            cmd += ["-m", spec["checkpoint"]]
        else:
            cmd += ["--diffusion-model", spec["diffusion"], "--vae", spec["vae"], "--llm", spec["llm"]]
        cmd += ["-p", prompt_text]
        neg = spec.get("negative") or ""
        if neg:
            cmd += ["-n", neg]
        cmd += [
            "--cfg-scale", str(spec["cfg"]),
            "--steps", str(job["steps"]),
            "--sampling-method", str(spec["sampler"]),
            "-H", str(job["height"]), "-W", str(job["width"]),
            "--offload-to-cpu",
            "-s", str(job["seed"]),
            "-o", out_path,
        ]
        return cmd

    def _run(self, job):
        os.makedirs(TEMP_DIR, exist_ok=True)
        jid = job["job_id"]
        out_path = os.path.join(TEMP_DIR, f"gen_{jid}.png")
        log_path = os.path.join(TEMP_DIR, f"gen_{jid}.log")
        cmd = self._build_cmd(job, out_path)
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
                    self._parse_log(log_path, job["model"])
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
                    "elapsed": elapsed, "model": job["model_name"], "model_id": job["model"],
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
            msg = f"{job['model_name']} завершился с кодом {rc}" + (f": {tail}" if tail else ".")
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
    # Небольшая CLI-проверка: python image_backend.py "prompt" [size] [steps] [seed] [model]
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    svc = ImageService(public=False)
    print("available:", svc.available(), "model:", MODEL_NAME, "default:", svc.default_model())
    for mid in MODEL_ORDER:
        print(" ", mid, MODELS[mid]["name"], "OK" if model_available(mid) else ("missing: " + ", ".join(missing_files(mid))))
    if len(sys.argv) > 1:
        p = sys.argv[1]
        size = int(sys.argv[2]) if len(sys.argv) > 2 else 768
        mid = sys.argv[5].lower() if len(sys.argv) > 5 else svc.default_model()
        spec = MODELS.get(mid) or MODELS[svc.default_model()]
        default_steps = spec["sizes"].get(size, {}).get("steps", spec["steps"])
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else default_steps
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else -1
        job = svc.start({"prompt": p, "size": size, "steps": steps, "seed": seed, "model": mid})
        print("job:", job["job_id"], "seed:", job["seed"], "model:", job["model"])
        while True:
            st = svc.status()
            print(f"  [{st['percent']:3d}%] {st['stage']}: {st['progress']}", flush=True)
            if not st["busy"]:
                break
            time.sleep(1.5)
        st = svc.status()
        if st["result"]:
            out = os.path.join(TEMP_DIR, "cli_" + st["result"]["job_id"] + ".png")
            raw = base64.b64decode(st["result"]["image"].split(",", 1)[1])
            with open(out, "wb") as f:
                f.write(raw)
            print("OK", out, len(raw), "bytes in", st["result"]["meta"]["elapsed"], "s", st["result"]["meta"]["model"])
        else:
            print("FAILED:", st["error"])
