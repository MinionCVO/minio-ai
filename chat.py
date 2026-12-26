# -*- coding: utf-8 -*-
"""
Minio AI - interactive chat / text continuation console.

The model is a small char-level GPT: it continues the text you type
(it is NOT instruction-tuned yet). It keeps the dialogue history in memory
and feeds the last `ctx` characters to the model as prompt.

Settings can be changed with CLI flags or inside the chat:
  /set tokens 300      how many characters to generate
  /set temp 0.8        temperature (higher = more random)
  /set topk 40         top-k sampling (0 = off)
  /set ctx 80          how many previous characters to feed (<= model block)
  /set seed 42         RNG seed
  /reset               clear dialogue history
  /show                print current settings
  /exit                quit
"""
import argparse
import ast
import datetime
import json
import math
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pylib"))

import numpy as np  # noqa: E402
import minio  # noqa: E402
import net_skills as net  # noqa: E402
import vision_skills as vision  # noqa: E402

DEFAULT_CHAT_100M = os.path.join(HERE, "out_chat_100m", "minio_chat.pt")
DEFAULT_CHAT_BIG = os.path.join(HERE, "out_chat_big", "minio_chat.pt")
DEFAULT_CHAT_BIG_BEST = os.path.join(HERE, "out_chat_big", "minio_best.pt")
DEFAULT_CHAT_MODEL = os.path.join(HERE, "out_chat", "minio.npz")
DEFAULT_CHAT_BEST = os.path.join(HERE, "out_chat", "minio_best.npz")
DEFAULT_BASE_MODEL = os.path.join(HERE, "out", "minio.npz")
MAX_HISTORY_CHARS = 200_000


class Chat:
    def __init__(self, args):
        if args.model:
            self.model_path = args.model
        elif os.path.exists(DEFAULT_CHAT_100M):
            self.model_path = DEFAULT_CHAT_100M
        elif os.path.exists(DEFAULT_CHAT_BIG):
            self.model_path = DEFAULT_CHAT_BIG
        elif os.path.exists(DEFAULT_CHAT_BIG_BEST):
            self.model_path = DEFAULT_CHAT_BIG_BEST
        elif os.path.exists(DEFAULT_CHAT_BEST):
            self.model_path = DEFAULT_CHAT_BEST
        elif os.path.exists(DEFAULT_CHAT_MODEL):
            self.model_path = DEFAULT_CHAT_MODEL
        else:
            self.model_path = DEFAULT_BASE_MODEL
        if not os.path.exists(self.model_path):
            raise SystemExit(f"Model not found: {self.model_path}. Train first (minio.bat train ...).")
        self.torch_model = None
        self.device = None
        self.ckpt_step = None
        self.is_torch = self.model_path.lower().endswith((".pt", ".pth"))
        if self.is_torch:
            self._load_torch_model()
        else:
            self.model = minio.MinioGPT.load(self.model_path)
            self.block = int(self.model.block)
            self.num_params = int(self.model.num_params() if callable(self.model.num_params) else self.model.num_params)
        vocab_path = os.path.join(os.path.dirname(self.model_path), "vocab.json")
        self.tok = minio.load_tokenizer(vocab_path)
        # BPE checkpoints are chat models (" > user / < reply " format).
        # The old char-level Pushkin/Shakespeare model is a continuation model.
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.tokenizer_type = json.load(f).get("type", "char")
        self.mode = "dialog" if self.tokenizer_type == "bpe" or "out_chat" in self.model_path else "cont"
        if args.mode != "auto":
            self.mode = args.mode
        self.args = args
        self.s = {
            "tokens": args.tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "ctx": min(max(1, args.ctx or self.block), self.block),
            "seed": args.seed,
            "stop_nl": True,
        }
        self.rng = np.random.default_rng(self.s["seed"])
        self.history = []  # list[int]
        self.last_translate = None  # "en" or "ru": direction of the last translation
        # Долгая память о пользователе (chat_memory.json): имя и факты.
        self.profile = net.load_memory()
        if not isinstance(self.profile.get("facts"), list):
            self.profile["facts"] = []
        self.profile.setdefault("name", None)
        self.user_name = self.profile.get("name")  # имя в приглашении
        self.last_capital = None  # (genitive country, answer)
        self.remembered_number = None
        self._pending_rude = False
        self._allow_followup = False
        self._translated_this_turn = False
        # Онлайн-дообучение (LoRA-адаптер поверх 88M) и прикреплённое фото.
        self.online = None
        self.pending_image = None
        self._init_online_learner()

    def _init_online_learner(self):
        """Подключить онлайн-дообучение к PyTorch-модели (адаптер подхватывается с диска)."""
        self.online = None
        if not self.is_torch or self.torch_model is None:
            return
        try:
            import online_learn as ol
            self.online = ol.OnlineLearner(
                self.torch_model, self.tok, os.path.dirname(self.model_path), self.device
            )
        except Exception as e:  # без адаптера чат всё равно должен работать
            print(f"[онлайн-обучение] недоступно: {e}")
            self.online = None

    def _load_torch_model(self):
        """Load a big PyTorch checkpoint (out_chat_big/minio_best.pt)."""
        try:
            import torch  # noqa: F401
            from train_gpu import MinioTorchGPT
        except Exception as e:  # pragma: no cover
            raise SystemExit(
                f"Не удалось загрузить PyTorch-модель {self.model_path}: {e}\n"
                "Нужен torch (см. README, раздел про большую модель)."
            )
        ck = torch.load(self.model_path, map_location="cpu", weights_only=False)
        cfg = dict(ck["config"])
        cfg.pop("arch", None)
        model = MinioTorchGPT(**cfg)
        model.load_state_dict(ck["model"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.torch_model = model.to(self.device).eval()
        self.block = int(model.block)
        self.num_params = int(model.num_params())
        self.ckpt_step = ck.get("step")

    def next_logits(self, cond):
        """Logits for the next token given a list of context token ids."""
        if self.torch_model is None:
            return self.model._forward_logits(np.asarray(cond, dtype=np.int32)[None, :])[0, -1].astype(np.float64)
        import torch
        idx = torch.tensor([list(cond)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self.torch_model(idx)
            else:
                logits = self.torch_model(idx)
        return logits[0, -1].float().cpu().numpy().astype(np.float64)

    # -- helpers ------------------------------------------------------------
    def user_label(self):
        """Имя в приглашении: имя, которое назвал пользователь, иначе «Пользователь»."""
        return self.user_name or "Пользователь"

    def settings_line(self):
        s = self.s
        return (
            f"tokens={s['tokens']}  temperature={s['temperature']:.2f}  "
            f"top-k={s['top_k']}  ctx={s['ctx']}  seed={s['seed']}  "
            f"block={self.block}  history={len(self.history)} ток."
        )

    def add_history(self, text):
        self.history.extend(self.tok.encode(text).tolist())
        if len(self.history) > MAX_HISTORY_CHARS:
            self.history = self.history[-MAX_HISTORY_CHARS:]

    def reset(self):
        # /reset очищает текущий диалог и имя в приглашении; долгая память
        # (chat_memory.json) остаётся, пока пользователь не скажет «забудь обо мне».
        self.history = []
        self.last_translate = None
        self.user_name = None
        self.last_capital = None
        self.remembered_number = None
        self._pending_rude = False
        self._allow_followup = False
        self._translated_this_turn = False
        if self.s["seed"] is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = np.random.default_rng(self.s["seed"])

    # -- generation ---------------------------------------------------------
    def generate(self, budget=None):
        s = self.s
        n_new = s["tokens"] if budget is None else budget
        generated = []
        dialog = self.mode == "dialog"
        stop_nl = s["stop_nl"] if dialog else False
        # seed prompt if history is empty
        prompt_ids = list(self.history[-s["ctx"] :]) if self.history else [self.tok.stoi.get("\n", 0)]
        nl_id = self.tok.stoi.get("\n")
        pieces = []
        for _ in range(max(0, n_new)):
            cond = prompt_ids[-self.block :]
            logits = self.next_logits(cond)
            logits = logits / max(s["temperature"], 1e-4)
            k = s["top_k"]
            if k and k < logits.size:
                kth = np.partition(logits, -k)[-k]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = minio.softmax_last(logits)
            nxt = int(self.rng.choice(len(probs), p=probs))
            if stop_nl and nxt == nl_id:
                break
            prompt_ids.append(nxt)
            generated.append(nxt)
            tok_str = self.tok.itos[nxt] if isinstance(self.tok.itos, list) else self.tok.itos.get(nxt, "\ufffd")
            if dialog:
                pieces.append(tok_str)
            else:
                sys.stdout.write(tok_str)
                sys.stdout.flush()
        text = "".join(pieces)
        if dialog:
            if not generated:
                text = "Я не знаю, что ответить. Спроси что-нибудь попроще."
            elif self._PROFANITY_RE.search(text) or self._INSULT_RE.search(text):
                # Модель могла научиться ругательствам из старых данных —
                # в чате заменяем такую реплику на спокойную и не пишем её в историю.
                text = str(self.rng.choice(self._SAFE_REPLIES))
                safe = self.tok.encode(text + ("\n" if stop_nl else "")).tolist()
                self.history.extend(safe)
                generated = []
            sys.stdout.write(text + "\n")
            sys.stdout.flush()
            if generated:
                if stop_nl:
                    generated.append(nl_id)
                self.history.extend(generated)
        else:
            if not generated:
                sys.stdout.write("Я не знаю, что ответить. Спроси что-нибудь попроще.")
                sys.stdout.flush()
            if generated:
                self.history.extend(generated)
            sys.stdout.write("\n")
            sys.stdout.flush()
        if len(self.history) > MAX_HISTORY_CHARS:
            self.history = self.history[-MAX_HISTORY_CHARS:]

    def generate_dialog_reply(self, budget=None):
        """Сгенерировать ответ модели в режиме диалога и вернуть строку (без печати)."""
        s = self.s
        n_new = s["tokens"] if budget is None else budget
        prompt_ids = list(self.history[-s["ctx"]:]) if self.history else [self.tok.stoi.get("\n", 0)]
        nl_id = self.tok.stoi.get("\n")
        pieces = []
        for _ in range(max(0, n_new)):
            cond = prompt_ids[-self.block:]
            logits = self.next_logits(cond)
            logits = logits / max(s["temperature"], 1e-4)
            k = s["top_k"]
            if k and k < logits.size:
                kth = np.partition(logits, -k)[-k]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = minio.softmax_last(logits)
            nxt = int(self.rng.choice(len(probs), p=probs))
            if nxt == nl_id:
                break
            prompt_ids.append(nxt)
            if isinstance(self.tok.itos, list):
                pieces.append(self.tok.itos[nxt])
            else:
                pieces.append(self.tok.itos.get(nxt, "\ufffd"))
        return "".join(pieces).strip()

    # -- commands -----------------------------------------------------------
    def cmd_set(self, parts):
        if len(parts) < 2:
            print("Использование: /set tokens 300 | /set temp 0.8 | /set topk 40 | /set ctx 80 | /set seed 42")
            return
        key = parts[0].lower()
        val = parts[1].replace(",", ".")
        try:
            if key in ("tokens", "n"):
                self.s["tokens"] = max(1, min(5000, int(float(val))))
            elif key in ("temp", "temperature", "t"):
                self.s["temperature"] = max(0.05, min(3.0, float(val)))
            elif key in ("topk", "top-k", "k"):
                self.s["top_k"] = max(0, min(500, int(float(val))))
            elif key in ("ctx", "context"):
                v = int(float(val))
                if v > self.block:
                    print(f"Внимание: модель сейчас видит максимум {self.block} символов (block). Ставлю ctx={self.block}.")
                self.s["ctx"] = max(1, min(self.block, v))
            elif key == "seed":
                self.s["seed"] = int(float(val))
                self.rng = np.random.default_rng(self.s["seed"])
            else:
                print(f"Неизвестный параметр: {key}")
                return
        except ValueError:
            print("Не удалось разобрать значение. Пример: /set temp 0.9")
            return
        print("OK: " + self.settings_line())

    def print_help(self):
        print(
            "\nКоманды:\n"
            "  /reset          очистить историю, имя пользователя и запомненное число\n"
            "  /history        показать последние сохранённые токены\n"
            "  /show           показать текущие настройки (для продвинутых)\n"
            "  /exit           выйти\n"
            "\nРежимы в начале сообщения:\n"
            "  1:n <запрос>    только поиск в интернете; ответ на языке запроса\n"
            "  1:x <запрос>    поиск в интернете + дообучить 88M-адаптер на этом запросе и ответе\n"
            "  2:n <реплика>   обычный ответ + дообучить адаптер на твоей реплике и ответе\n"
            "\nФото:\n"
            "  /photo <путь> [вопрос]   посмотреть фото и ответить на вопрос о нём\n"
            "  /attach <путь>           прикрепить фото; следующий вопрос будет о нём\n"
            "  /detach                  открепить фото\n"
            "  (можно просто отправить путь к картинке — Минио опишет её и прикрепит)\n"
            "\nОнлайн-обучение (LoRA-адаптер, базовые веса 88M не меняются):\n"
            "  /learn                        статус онлайн-обучения\n"
            "  /learn <запрос> => <ответ>    научить вручную\n"
            "  /learn on | off               включить / выключить\n"
            "  /forget                       забыть всё онлайн-выученное\n"
            "\nПросто напиши сообщение и нажми Enter.\n"
            "Имя пользователя обновляется сам: скажи «меня зовут Андрей» — и приглашение станет «Андрей>».\n"
            "Веб-интерфейс (как у ChatGPT/DeepSeek): запусти minio_web.bat или MinioWeb.exe.\n"
        )

    def handle_command(self, line):
        stripped = line.strip()
        parts = stripped[1:].split()
        if not parts:
            return True
        cmd = parts[0].lower()
        rest = parts[1:]
        # Всё после имени команды (с пробелами и регистром) — для /learn, /photo.
        raw_rest = stripped[1:].strip()[len(parts[0]):].strip()
        if cmd in ("exit", "quit", "q"):
            return False
        if cmd in ("help", "h", "?"):
            self.print_help()
        elif cmd == "reset":
            self.reset()
            print("История очищена.")
        elif cmd == "show":
            print(self.settings_line())
        elif cmd == "history":
            if not self.history:
                print("(история пуста)")
            else:
                text = self.tok.decode(self.history[-2000:])
                print(f"[история: {len(self.history)} ток., последние {len(text)} симв.:]\n{text}")
        elif cmd == "set":
            self.cmd_set(rest)
        elif cmd in ("photo", "фото", "pic", "picture"):
            self.cmd_photo(raw_rest)
        elif cmd in ("attach", "прикрепи", "прикрепить"):
            self.cmd_attach(raw_rest)
        elif cmd in ("detach", "открепи", "открепить"):
            if self.pending_image:
                self.pending_image = None
                print(self._ui("detach_ok", "ru"))
            else:
                print(self._ui("no_photo", "ru"))
        elif cmd in ("draw", "нарисуй", "нарисовать", "generate", "сгенерируй",
                     "imglearn", "imgtrain", "trainimg", "styles", "стили", "style", "стиль"):
            print("Генерация картинок (SD-Turbo), внешний сервис и обучение картинок удалены из Minio AI.")
        elif cmd in ("learn", "online", "обучение"):
            self.cmd_online(raw_rest)
        elif cmd in ("forget",):
            if self.online is None:
                print(self._online_unavailable_ru())
            else:
                self.online.reset()
                self.history = []
                print("Онлайн-выученное забыто: адаптер и журнал удалены, 88M снова базовая (без LoRA).")
        else:
            print(f"Неизвестная команда /{cmd}. Введи /help.")
        return True

    # -- startup prompt -----------------------------------------------------
    @staticmethod
    def _ask(prompt, default):
        while True:
            sys.stdout.write(f"{prompt} [{default}]: ")
            sys.stdout.flush()
            raw = sys.stdin.readline()
            if raw == "":
                return default
            raw = raw.strip().replace(",", ".")
            if raw == "":
                return default
            try:
                return float(raw) if isinstance(default, float) else int(float(raw))
            except ValueError:
                print("  Некорректное число, попробуй ещё раз.")

    def ask_settings(self):
        print("Настройки (Enter = значение по умолчанию):")
        self.s["tokens"] = max(1, min(5000, int(self._ask("Сколько символов генерировать (tokens)", self.s["tokens"]))))
        self.s["temperature"] = max(0.05, min(3.0, float(self._ask("Температура (temp)", self.s["temperature"]))))
        self.s["top_k"] = max(0, min(500, int(self._ask("Top-k (0 = выкл.)", self.s["top_k"]))))
        ctx = int(self._ask(f"Контекст в символах (ctx, макс. {self.block})", self.s["ctx"]))
        self.s["ctx"] = max(1, min(self.block, ctx))
        self.rng = np.random.default_rng(self.s["seed"])

    def banner(self):
        print("=" * 64)
        if self.is_torch:
            print(f"Minio AI — GPT (PyTorch, {self.num_params:,} параметров, block={self.block}, vocab={len(self.tok)})")
        else:
            print(f"Minio AI — NumPy GPT ({self.num_params:,} параметров, block={self.block}, vocab={len(self.tok)})")
        if self.mode == "dialog":
            print("Режим: диалог. Пиши сообщение и нажимай Enter; имя в приглашении обновится само.")
            print("Поиск: 1:n <запрос> — из интернета; 1:x <запрос> — поиск + дообучение; 2:n <реплика> — дообучение на реплике.")
            print("Фото: /photo <путь> [вопрос] или /attach <фото>. Веб-интерфейс: minio_web.bat. Подробнее — /help.")
        else:
            print("Режим: продолжение текста (модель не обучена как чат-ассистент).")
        print("Команды: /help, /reset, /exit")
        print("=" * 64)

    # -- язык, small talk, время, качество ответа -----------------------------
    _FOREIGN_RUDE_RE = re.compile(
        r"(?i)\b(?:fuck(?:ing|ed|er|you)?|shit|bitch|asshole|bastard|dick|cunt|"
        r"motherfucker|idiot|stupid|moron|dumb|suck(?:s)?)\b"
    )
    _GREETINGS = {
        "привет", "здравствуй", "здравствуйте", "хай", "приветствую", "салют",
        "здарова", "приветик", "ку", "доброе утро", "добрый день", "добрый вечер",
        "доброго времени суток", "доброго дня", "доброго вечера",
    }
    _HOW_ARE_YOU = {
        "как дела", "как ты", "как настроение", "как жизнь", "как сам", "как сама",
        "как оно", "как твои дела", "как у тебя дела", "как поживаешь", "как вы",
        "как у тебя настроение", "как делишки", "как твои",
    }
    _POSITIVE_STATE = {
        "у меня все хорошо", "у меня все отлично", "у меня все нормально",
        "у меня все неплохо", "у меня тоже все хорошо", "у меня тоже хорошо",
        "у меня отлично", "у меня хорошо", "все хорошо", "все отлично",
        "все нормально", "неплохо", "нормально", "отлично", "замечательно",
        "прекрасно", "у меня все супер", "супер", "класс",
    }
    _NEGATIVE_STATE = {
        "у меня все плохо", "у меня плохо", "все плохо", "плохо", "ужасно",
        "так себе", "не очень", "хуже некуда", "отвратительно", "паршиво",
    }
    _THANKS = {
        "спасибо", "спасибо большое", "большое спасибо", "благодарю", "спс",
        "пасиб", "пасибо", "от души", "спасибо тебе", "благодарю тебя",
        "спасибо за помощь",
    }
    _BYE = {
        "пока", "до свидания", "прощай", "до встречи", "увидимся",
        "спокойной ночи", "доброй ночи", "до завтра", "пока пока", "всего доброго",
        "счастливо", "до скорого",
    }
    _SORRY = {"извини", "прости", "сорри", "извиняюсь", "прошу прощения", "извините"}
    _WHAT_DOING = {
        "чем занимаешься", "что делаешь", "чем занят", "чем занята",
        "что ты делаешь", "чем ты занимаешься", "что поделываешь",
    }
    _OK = {"ок", "окей", "ладно", "договорились", "понятно", "ясно", "ага", "угу", "идет"}
    _WHAT_NEW = {"что нового", "какие новости", "что новенького", "как новости"}
    _MONTHS_RU = [
        "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
        "сентября", "октября", "ноября", "декабря",
    ]
    _WEEKDAYS_RU = [
        "понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье",
    ]
    _WEB_MISS = [
        "Я поискал в интернете, но ничего надёжного не нашёл. Попробуй спросить по-другому.",
        "В интернете я не нашёл короткого ответа на этот вопрос. Может, уточнишь?",
        "Не получилось найти понятный ответ. Спроси иначе или о чём-нибудь другом.",
    ]
    _CHAT_FALLBACKS = [
        "Понял тебя. Расскажи немного подробнее?",
        "Хм, интересно. А что ты сам об этом думаешь?",
        "Я пока не совсем понял. Можешь переформулировать?",
        "Слушаю тебя. Продолжай, пожалуйста.",
        "Понимаю. Давай поговорим об этом спокойнее и подробнее.",
    ]

    # -- режимы 1:n / 1:x / 2:n, фото, онлайн-обучение ----
    _MODE_PREFIX_RE = re.compile(r"^\s*(1|2)\s*[:;]\s*([nNxXхХнН])\s*(.*)$", re.DOTALL)
    _VALID_MODES = ("1:n", "1:x", "2:n")
    _IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
    _NO_IMAGE_RE = re.compile(
        r"^\s*(?:"
        r"3\s*[:;]\s*[nNsSсСнН]\b|"
        r"/?(?:нарисуй|нарисуйте|нарисовать|намалюй|draw|paint|zeichne|dessine|dibuja|disegna)\b|"
        r"(?:сгенерируй|сгенерируйте|создай|сделай|покажи)\s+(?:мне\s+)?(?:картинку|картинка|изображение|рисунок|фото|фотографию|арт)\b|"
        r"(?:generate|create|make|show)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|photo|drawing)\b"
        r")",
        re.IGNORECASE | re.DOTALL,
    )
    _NO_IMAGE_REPLY = (
        "Генерация картинок удалена из Minio AI (SD-Turbo и внешний сервис отключены). "
        "Могу помочь с текстом, поиском, переводом, памятью и описанием фото."
    )
    _PHOTO_Q_RE = re.compile(
        r"(?iu)^\s*(?:(?:а|и|ну|and|so|well)\s+)?(?:что|кто|где|когда|какой|какая|какое|какие|сколько|как|почему|зачем|"
        r"чей|чья|чьё|чьи|есть\s+ли|видно\s+ли|можно\s+ли|опиши|опишите|расскажи|расскажите|"
        r"посмотри|ответь|what|who|where|when|which|why|how|whose|is|are|was|were|does|do|"
        r"can|could|describe|tell|ist|sind|wo|wie|was|welche|quel|quelle|qu[eé]|qui[eé]n|"
        r"d[oó]nde|co|jaki|jaka|jakie|gdzie|kiedy)\b"
    )
    _LEARN_BAD_RE = re.compile(
        r"[^\x00-\x7f\u00a0-\u024f\u0400-\u04ff\u2010-\u203a\u2116\u20bd\u2190-\u21ff\u2600-\u27bf\ufe0f]"
    )
    _LEARN_INVISIBLE_RE = re.compile(
        r"[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
    )
    _LEARN_SPACE_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
    _LEARN_COMBINING_RE = re.compile(r"[\u0300-\u036f]")
    _LEARN_LATIN_SPECIAL = {
        "ß": "ss", "ẞ": "SS", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
        "ø": "o", "Ø": "O", "đ": "d", "Đ": "D", "ð": "d", "Ð": "D",
        "þ": "th", "Þ": "Th", "ł": "l", "Ł": "L", "ı": "i",
    }
    _LEARN_IPA = {
        "ɑ": "a", "ɐ": "a", "ɒ": "o", "ɔ": "o", "ə": "e", "ɚ": "er",
        "ɛ": "e", "ɜ": "e", "ɝ": "er", "ɡ": "g", "ɪ": "i", "ɨ": "i",
        "ʏ": "y", "ʊ": "u", "ʌ": "a", "ɯ": "u", "ɵ": "o", "ɤ": "o",
        "ɘ": "e", "ɞ": "e", "ɶ": "oe", "ʉ": "u", "ʃ": "sh", "ʒ": "zh",
        "θ": "th", "ð": "d", "ŋ": "ng", "ɲ": "ny", "ʎ": "l", "ɾ": "r",
        "ɹ": "r", "ʁ": "r", "ʀ": "r", "ʂ": "sh", "ʐ": "zh", "ħ": "h",
        "ʍ": "w", "ɥ": "y", "ɸ": "f", "β": "v", "χ": "kh", "ɣ": "g",
        "ʋ": "v", "ɻ": "r", "ɽ": "r", "ʈ": "t", "ɖ": "d", "ɳ": "n",
        "ɭ": "l", "ɟ": "j", "ʄ": "j", "ʔ": "", "ʕ": "",
    }
    _LEARN_KEEP_PUNCT = set("«»—")
    _WEATHER_WORD_RE = re.compile(r"(?iu)(?:погод|weather|forecast|температура\s+на\s+улице)")
    _WEATHER_CITY_RE = re.compile(
        r"(?i:(?:погода|погоду|погоде|погоды|прогноз\s+погоды|weather|forecast)\b"
        r"[^.!?]{0,60}?(?:\b(?:в|во|для|по|in|for|at)\s+))"
        r"([А-ЯЁA-Z][\w\-]+(?:\s+[А-ЯЁA-Z][\w\-]+){0,2})"
    )
    _WEATHER_STOP = {
        "какая", "какой", "какое", "погода", "погоду", "прогноз", "weather", "what",
        "whats", "what's", "the", "is", "in", "forecast", "сегодня", "завтра",
        "послезавтра", "сейчас", "на", "у", "меня", "скажи", "подскажи", "how", "s",
    }
    _UI_RU = {
        "searching": "Ищу в интернете: «{q}»…",
        "search_found": "Вот что нашлось в интернете: {text}",
        "search_miss": "Не получилось найти ответ в интернете. Проверь подключение к сети или переформулируй запрос.",
        "prefix_empty": "Напиши запрос после {mode}, например: {mode} что такое фотосинтез.",
        "learned": "\n[онлайн-обучение] пример добавлен в адаптер 88M: всего примеров {examples}, шагов {updates}, loss {loss:.2f}.",
        "learn_failed": "\n[онлайн-обучение] пропущено: {err}.",
        "photo_plain": "На фото: {cap}.",
        "photo_with_q": "На фото: {cap}. Ответ на вопрос: {ans}.",
        "photo_q_fail": "На фото: {cap}. А точно ответить на вопрос не получилось: модель для вопросов по фото недоступна или не поняла его.",
        "photo_err": "Не получилось посмотреть фото: {err}",
        "attach_ok": "Фото прикреплено: {path}\nТеперь задай вопрос о нём (или /detach, чтобы открепить).",
        "attach_bad": "Не нашёл файл с фото: {raw}",
        "fallback_ask": "Напиши, что сделать: «1:n …» (поиск), «1:x …» (поиск + обучение), «2:n …» (обучение на реплике) или /photo <путь>.",
        "photo_more": "(Можно задать ещё один вопрос по этому фото или открепить его командой /detach.)",
        "vqa_download": "Первый раз загружаю модель для вопросов по фото (около 450 МБ, один раз)…",
        "no_photo": "Сейчас нет прикреплённого фото. Используй /attach <путь> или /photo <путь> [вопрос].",
    }
    _UI_EN = {
        "searching": "Searching the web for “{q}”…",
        "search_found": "Here's what I found online: {text}",
        "search_miss": "I couldn't find an answer online. Check your connection or rephrase the query.",
        "prefix_empty": "Write a query after {mode}, for example: {mode} what is photosynthesis",
        "learned": "\n[online learning] example added to the 88M adapter: {examples} examples in total, {updates} steps, loss {loss:.2f}.",
        "learn_failed": "\n[online learning] skipped: {err}.",
        "photo_plain": "In the photo: {cap}.",
        "photo_with_q": "In the photo: {cap}. Answer to your question: {ans}.",
        "photo_q_fail": "In the photo: {cap}. I couldn't answer the question precisely: the VQA model is unavailable or didn't understand it.",
        "photo_err": "Couldn't look at the photo: {err}",
        "attach_ok": "Photo attached: {path}\nNow ask a question about it (or /detach to remove it).",
        "attach_bad": "I couldn't find an image file: {raw}",
        "fallback_ask": "Tell me what to do: “1:n …” (web search), “1:x …” (search + learning), “2:n …” (learn from your message) or /photo <path>.",
        "photo_more": "(You can ask one more question about this photo or detach it with /detach.)",
        "vqa_download": "Downloading the VQA model for photo questions for the first time (about 450 MB, one-time)…",
        "no_photo": "There is no attached photo right now. Use /attach <path> or /photo <path> [question].",
    }

    def _ui(self, key, lang, **kw):
        """Служебная фраза на языке пользователя (ru/en — готовые шаблоны, иные — перевод)."""
        lang = (lang or "ru").split("-")[0].lower()
        ru = self._UI_RU.get(key, "")
        en = self._UI_EN.get(key, ru)
        try:
            if lang == "ru":
                return ru.format(**kw)
            if lang == "en":
                return en.format(**kw)
            filled = ru.format(**kw)
            tr = net.translate(filled, "ru", lang)
            if tr and tr.strip():
                return tr.strip()
        except Exception:
            pass
        try:
            return en.format(**kw)
        except Exception:
            return en

    def _online_unavailable_ru(self):
        return (
            "Онлайн-обучение недоступно: загружена не PyTorch-модель "
            "(нужен out_chat_100m/minio_chat.pt) или не установлен torch."
        )

    def _learn_normalize_text(self, text):
        """Подготовить текст к BPE-токенизатору 88M перед онлайн-обучением.

        Убираем невидимые символы и знаки ударения, заменяем типографские
        кавычки/тире/дроби и индексы (CO₂, x²) на понятные ASCII, латиницу с
        диакритикой транслитерируем (ä → ae, é → e). Буквы неподдерживаемых
        алфавитов (CJK, греческий, арабский и т.п.) оставляем — их отсечёт
        _LEARN_BAD_RE и честно откажет в обучении. Символы без букв (эмодзи,
        пиктограммы, мат. знаки), которых нет в BPE-словаре, отбрасываем.
        """
        if not text:
            return ""
        s = unicodedata.normalize("NFC", str(text))
        s = s.replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-")
        s = s.replace("\u2013", "-").replace("\u2212", "-")
        s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201a", "'").replace("\u201b", "'")
        s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u201e", '"').replace("\u201f", '"')
        s = s.replace("\u2026", "...")
        s = s.replace("\u2022", "-").replace("\u00b7", "-")
        s = s.replace("\u2192", "->").replace("\u2190", "<-")
        s = self._LEARN_SPACE_RE.sub(" ", s)
        s = self._LEARN_INVISIBLE_RE.sub("", s)
        s = self._LEARN_COMBINING_RE.sub("", s)
        out = []
        for ch in s:
            o = ord(ch)
            if o < 128 or ch in self._LEARN_KEEP_PUNCT:
                out.append(ch)
                continue
            # Нижние/верхние индексы (CO₂, x²): заменяем обычными цифрами.
            if 0x2080 <= o <= 0x2089:
                out.append(str(o - 0x2080))
                continue
            if o == 0x2070:
                out.append("0")
                continue
            if o in (0x00b9, 0x00b2, 0x00b3):
                out.append({0x00b9: "1", 0x00b2: "2", 0x00b3: "3"}[o])
                continue
            if 0x2074 <= o <= 0x2079:
                out.append(str(o - 0x2070))
                continue
            # Латинские буквы с диакритикой -> ASCII (BPE-словарь 88M их не содержит).
            if 0x00c0 <= o <= 0x024f or 0x1e00 <= o <= 0x1eff:
                if ch in self._LEARN_LATIN_SPECIAL:
                    out.append(self._LEARN_LATIN_SPECIAL[ch])
                    continue
                base = unicodedata.normalize("NFKD", ch)
                base = "".join(c for c in base if ord(c) < 128 and c.isalpha())
                if base:
                    out.append(base)
                    continue
            # МФА-транскрипция ([ɔtawɑ], [ˈwɔːtə]) — фонетика для латиницы:
            # транслитерируем/отбрасываем, чтобы 1:x мог учиться на сниппете.
            if 0x0250 <= o <= 0x02ff:
                mapped = self._LEARN_IPA.get(ch)
                if mapped is None:
                    base = unicodedata.normalize("NFKD", ch)
                    mapped = "".join(
                        c for c in base if ord(c) < 128 and c.isalnum()
                    )
                out.append(mapped)
                continue
            # Буквы неизвестных алфавитов оставляем для честного отказа.
            if unicodedata.category(ch).startswith("L"):
                out.append(ch)
                continue
            # Прочие не-ASCII символы (эмодзи, мат. знаки, валюты) не в BPE — убираем.
        s = "".join(out)
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r" *\n *", "\n", s)
        return s.strip()

    def _learnable_text(self, text):
        """Проверить, что BPE-токенизатор 88M вообще представляет этот текст."""
        t = self._learn_normalize_text(text)
        if not re.sub(r"\s+", "", t):
            return False
        return not bool(self._LEARN_BAD_RE.search(t))

    def _online_learn(self, prompt, reply, mode):
        """Дообучить LoRA-адаптер на паре (prompt, reply). Вернуть (статистика_или_None, ошибка)."""
        # «needs the PyTorch model»
        if self.online is None:
            return None, "needs the PyTorch model"
        if not self.online.enabled:
            return None, "online learning is off (/learn on)"
        # В веб-цитатах бывают знаки ударения, невидимые символы, индексы и
        # типографские кавычки: приводим текст к тому, что понимает BPE 88M.
        prompt = self._learn_normalize_text(prompt)
        reply = self._learn_normalize_text(reply)
        if not prompt or not reply:
            return None, "empty text after normalization"
        if not self._learnable_text(prompt) or not self._learnable_text(reply):
            return None, "alphabet is not supported by the 88M tokenizer (use Russian or English)"
        try:
            st = self.online.learn(prompt, reply, mode=mode)
            return st, None
        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:120]}"

    def _learn_note(self, prompt, reply, lang, lang_hint, mode):
        ui_lang = lang_hint or lang or "ru"
        st, err = self._online_learn(prompt, reply, mode)
        if st:
            print(self._ui(
                "learned", ui_lang, examples=st["examples"], updates=st["updates"],
                loss=float(st.get("loss_end") or 0.0),
            ))
        else:
            print(self._ui("learn_failed", ui_lang, err=err or "?"))

    def cmd_online(self, raw):
        raw = (raw or "").strip()
        if self.online is None:
            print(self._online_unavailable_ru())
            return
        low = raw.lower()
        if low in ("on", "вкл", "включить", "1"):
            self.online.enabled = True
            print("Онлайн-обучение включено.")
            return
        if low in ("off", "выкл", "выключить", "0"):
            self.online.enabled = False
            print("Онлайн-обучение выключено (адаптер и журнал сохранены).")
            return
        if not raw:
            st = self.online.status()
            print("Онлайн-обучение 88M (LoRA-адаптер поверх базовой модели):")
            print(f"  включено: {'да' if st['enabled'] else 'нет'}; адаптер на диске: {'да' if st['adapter'] else 'нет'}")
            print(f"  примеров в журнале: {st['examples']}; шагов обучения: {st['updates']}; "
                  f"последний loss: {'—' if st['last_loss'] is None else round(st['last_loss'], 3)}")
            print(f"  обучаемых параметров: {st['trainable'] or 1179648:,} (rank 8, только LoRA; базовые веса не меняются)")
            print(f"  файлы: {st['adapter_path']} и online_data.jsonl рядом")
            return
        m = re.match(r"^(.+?)\s*(?:=>|->|→)\s*(.+)$", raw, flags=re.S)
        if not m:
            print("Использование: /learn <вопрос> => <ответ>\n"
                  "Например: /learn Что такое фотосинтез? => Фотосинтез — это процесс, при котором растения превращают свет в энергию.")
            return
        prompt, reply = m.group(1).strip(), m.group(2).strip()
        st, err = self._online_learn(prompt, reply, "manual")
        if st:
            print(f"Хорошо, научился: примеров {st['examples']}, шагов {st['updates']}, "
                  f"loss {st['loss_end']:.2f} (было {st['loss_start']:.2f}).")
        else:
            print(f"Не получилось: {err}")

    def _existing_image_arg(self, text, require_image_ext=False):
        """Вернуть абсолютный путь, если text — путь к существующему файлу-картинке."""
        s = (text or "").strip().strip('"').strip("'").strip()
        if not s or "\n" in s or len(s) > 400:
            return None
        if s.lower().startswith("file://"):
            s = urllib.parse.unquote(s[7:])
            if re.match(r"^/[A-Za-z]:", s):
                s = s[1:]
        is_img_name = s.lower().endswith(self._IMG_EXT)
        if require_image_ext and not is_img_name:
            return None
        cands = []
        if os.path.isabs(s):
            cands.append(s)
        else:
            cands.extend([os.path.join(HERE, s), os.path.abspath(s), os.path.expanduser(s)])
        for c in cands:
            try:
                if os.path.isfile(c) and (is_img_name or require_image_ext is False):
                    # Не-картинку принимаем, только если это точно файл с изображением по расширению.
                    if is_img_name or not require_image_ext:
                        return os.path.abspath(c)
            except OSError:
                continue
        return None

    def _split_photo_arg(self, raw):
        """'/photo <путь> [вопрос]' -> (путь_или_None, вопрос). Понимает кавычки и пробелы в пути."""
        raw = (raw or "").strip()
        if not raw:
            return None, ""
        m = re.match(r'^(?:"([^"]+)"|\'([^\']+)\')\s*(.*)$', raw, flags=re.S)
        if m:
            p = self._existing_image_arg(m.group(1) or m.group(2))
            q = (m.group(3) or "").strip()
            return (p, q) if p else (None, "")
        p = self._existing_image_arg(raw)
        if p:
            return p, ""
        idxs = [i for i, ch in enumerate(raw) if ch == " "]
        for i in reversed(idxs):
            p = self._existing_image_arg(raw[:i].strip())
            if p:
                return p, raw[i:].strip()
        # Путь может не существовать — вернём его начало для честного сообщения об ошибке.
        if raw.lower().endswith(self._IMG_EXT):
            return None, ""
        return None, ""

    def cmd_attach(self, raw):
        raw = (raw or "").strip()
        path = self._existing_image_arg(raw)
        if not path:
            print("Не нашёл файл с фото. Использование: /attach <путь к картинке>\n"
                  "Пример: /attach C:\\Users\\Minion\\Pictures\\cat.jpg")
            return
        self.pending_image = path
        print(self._ui("attach_ok", "ru", path=path))

    def cmd_photo(self, raw):
        raw = (raw or "").strip()
        if not raw:
            if self.pending_image:
                self._photo_turn(self.pending_image, "", "ru", after_note=True)
            else:
                print("Использование: /photo <путь к картинке> [вопрос]\n"
                      "Например: /photo C:\\Users\\Minion\\Pictures\\cat.jpg какого цвета кот?\n"
                      "Если фото уже прикреплено (/attach), можно просто написать вопрос.")
            return
        path, question = self._split_photo_arg(raw)
        if not path:
            print(self._ui("attach_bad", "ru", raw=raw[:200]))
            return
        self.pending_image = path
        q = (question or "").strip()
        lang = "ru"
        if q:
            lang = net.detect_lang(q) or "ru"
            if lang != "ru" and net.is_mostly_cyrillic(q):
                lang = "ru"
        self._photo_turn(path, q, lang, after_note=True)

    def _photo_turn(self, path, question, lang, echo_user=False, echo_line=None, after_note=False):
        """Описать фото и/или ответить на вопрос о нём (BLIP + ViLT), на языке пользователя."""
        lang = (lang or "ru").split("-")[0].lower() or "ru"
        if echo_user and echo_line is not None:
            sys.stdout.write(f"{self.user_label()}> {echo_line}\n")
        q = (question or "").strip()
        try:
            cap = vision.describe_image(path, lang)
        except Exception as e:
            print("Минио> " + self._ui("photo_err", lang, err=str(e)[:220]))
            return
        cap = (cap or "").strip().rstrip(" .!…").strip()
        if not cap:
            print("Минио> " + self._ui("photo_err", lang, err="empty caption"))
            return
        ans = None
        if q:
            if not vision.vqa_available():
                print(self._ui("vqa_download", lang))
                sys.stdout.flush()
            try:
                ans = vision.answer_question(path, q, lang)
            except Exception:
                ans = None
        if q:
            if ans and str(ans).strip():
                ans_s = str(ans).strip().rstrip(" .!…")
                result = self._ui("photo_with_q", lang, cap=cap, ans=ans_s)
            else:
                result = self._ui("photo_q_fail", lang, cap=cap)
        else:
            result = self._ui("photo_plain", lang, cap=cap)
        print(f"Минио> {result}")
        if after_note:
            print(self._ui("photo_more", lang))
        self.add_history(f"> {q or 'посмотри на фото'}\n< {cap}\n")

    def _looks_like_photo_question(self, line):
        """Похоже ли сообщение на вопрос о прикреплённом фото (а не на болтовню)."""
        s = (line or "").strip()
        if not s:
            return False
        if self.smalltalk_answer(s) is not None:
            return False
        low = s.lower()
        photo_words = r"фот|картин|изображен|снимк|рисун|photo|picture|image|snapshot|foto|bild|imagen"
        if re.match(
            r"^(?:расскажи|расскажите|tell)\b.*\b(?:анекдот|стих|сказк|шутк|истори|новост|"
            r"рецепт|факт|joke|story|poem|news|recipe|fact)",
            low,
        ) and not re.search(photo_words, low):
            return False
        if "?" in s or "？" in s:
            return True
        return bool(self._PHOTO_Q_RE.match(s))

    def _handle_pending_photo_question(self, line, echo_user=False):
        path = self.pending_image
        self.pending_image = None
        lang = net.detect_lang(line) or "ru"
        if lang != "ru" and net.is_mostly_cyrillic(line):
            lang = "ru"
        self._photo_turn(path, line, lang, echo_user=echo_user, echo_line=line)

    def _handle_mode_prefix(self, mode, rest, orig_line, echo_user=False):
        """Режимы 1:n (поиск), 1:x (поиск + обучение), 2:n (ответ + обучение)."""
        if echo_user:
            sys.stdout.write(f"{self.user_label()}> {orig_line}\n")
        rest = (rest or "").strip()
        if not rest:
            print(self._ui("prefix_empty", "ru", mode=mode))
            return
        lang = net.detect_lang(rest) or "ru"
        if lang != "ru" and net.is_mostly_cyrillic(rest):
            lang = "ru"
        if mode == "2:n":
            self._normal_answer(rest, echo_user=False, learn=True, learn_lang=lang)
            return
        # 1:n и 1:x — поиск в интернете на языке пользователя.
        print(self._ui("searching", lang, q=rest))
        sys.stdout.flush()
        try:
            text, out_lang = net.search_web(rest, lang)
        except Exception:
            text, out_lang = None, lang
        if not text:
            print("Минио> " + self._ui("search_miss", lang))
            self.add_history(f"> {rest}\n< (поиск в интернете ничего не дал)\n")
            return
        label_lang = lang
        try:
            if out_lang and out_lang != lang and net.detect_lang(text) == out_lang:
                label_lang = out_lang
        except Exception:
            pass
        ans = self._ui("search_found", label_lang, text=text)
        self.add_history(f"> {rest}\n< {text}\n")
        if mode == "1:x":
            st, err = self._online_learn(rest, text, "1:x")
            if st:
                ans += self._ui(
                    "learned", label_lang, examples=st["examples"], updates=st["updates"],
                    loss=float(st.get("loss_end") or 0.0),
                )
            else:
                ans += self._ui("learn_failed", label_lang, err=err or "?")
        print(f"Минио> {ans}")

    def _normal_answer(self, line, echo_user=False, learn=False, learn_lang=None):
        """Обычный ход диалога: навыки/интернет/перевод, иначе — 88M-модель с проверкой ответа."""
        ru_line, lang = self._prepare_input(line)
        ans = self.answer_ru(ru_line)
        if ans is not None:
            out = self._to_user_lang(ans, lang)
            if echo_user:
                sys.stdout.write(f"{self.user_label()}> {line}\n")
            print(f"Минио> {out}")
            self.add_history(f"> {ru_line}\n< {ans}\n")
            if learn:
                self._learn_note(ru_line, ans, lang, learn_lang, "2:n")
            return
        if echo_user:
            sys.stdout.write(f"{self.user_label()}> {line}\nМинио> ")
        else:
            sys.stdout.write("Минио> ")
        sys.stdout.flush()
        self.add_history("> " + ru_line + "\n<")
        try:
            reply = self.generate_dialog_reply()
        except KeyboardInterrupt:
            print("\n[генерация прервана]")
            return
        if self._reply_is_bad(reply, ru_line):
            reply = self._fallback_reply(ru_line)
        out = self._to_user_lang(reply, lang)
        print(out)
        self.history.extend(self.tok.encode(reply + "\n").tolist())
        if len(self.history) > MAX_HISTORY_CHARS:
            self.history = self.history[-MAX_HISTORY_CHARS:]
        if learn:
            self._learn_note(ru_line, reply, lang, learn_lang, "2:n")

    def _is_translation_request(self, line):
        """Похоже ли сообщение на просьбу перевести слово/фразу."""
        low = line.lower().replace("ё", "е")
        if re.search(r"\b(переведи|перевести|переведите|перевод|translate)\b", low):
            return True
        if re.search(
            r"\bhow\s+(?:do\s+you|to|would\s+you)\s+say\b|\bhow\s+to\s+say\b|"
            r"\bwhat\s+does\b.*\bmean\b",
            low,
        ):
            return True
        m = re.search(r"\bwhat\s+is\b.*\bin\s+([a-zà-ÿ-]+)\b", low)
        if m and net.find_lang(m.group(1)):
            # «What is "cat" in German?» — просьба о переводе, а не вопрос
            # вроде «What is the weather in London?» (London — не язык).
            return True
        if net.find_lang(low) and re.search(
            r"как\s+(?:будет|сказать|пишется|звучит|переводится|по-|на\s)|"
            r"\bпо-[а-яa-z]+\b|\bна\s+[а-яa-z]+\s*(?:язык)?\b",
            low,
        ):
            return True
        return False

    def _prepare_input(self, line):
        """Для сообщения не на русском: вернуть (русский_текст, язык_пользователя)."""
        self._pending_rude = False
        s = line.strip()
        if self.mode != "dialog":
            return s, None
        if self._is_translation_request(s):
            return s, None
        lang = net.detect_lang(s)
        if not lang or lang == "ru":
            return s, None
        # Русский с вкраплениями латиницы не переводим; украинский,
        # белорусский, болгарский и сербский — тоже кириллица, но их переводим.
        if lang not in ("uk", "be", "bg", "sr", "mk") and net.is_mostly_cyrillic(s):
            return s, None
        if self._FOREIGN_RUDE_RE.search(s.lower()):
            # грубость на чужом языке: спокойный ответ из _RUDE_REPLIES,
            # потом он будет переведён обратно на язык пользователя
            self._pending_rude = True
            return s, lang
        # «My name is John» / «Call me Alice»: сохраняем имя как написал
        # пользователь (латиницей), а не переводим его на русский.
        m = re.match(
            r"^(?:my\s+name(?:\s+is|'s)|call\s+me|i(?:'m|\s+am)\s+called)\s+"
            r"([A-Za-z][A-Za-z' -]{1,29})\s*[.!]?$",
            s,
            flags=re.IGNORECASE,
        )
        if m and lang == "en":
            nm = m.group(1).strip()
            if 1 <= len(nm.split()) <= 3:
                return f"Меня зовут {nm}", lang
        mapped = net.foreign_smalltalk(s)
        if mapped:
            return mapped, lang
        ru = net.translate(s, "auto", "ru")
        if not ru or not ru.strip():
            # Короткий кулдаун сети после сбоя gtx: пробуем ещё раз.
            time.sleep(3.2)
            ru = net.translate(s, "auto", "ru")
        if ru and ru.strip():
            return ru.strip(), lang
        return s, None

    def _to_user_lang(self, text, lang):
        """Перевести ответ с русского на язык пользователя (если он не русский)."""
        if not lang or lang == "ru" or not text:
            return text
        try:
            out = net.translate(text, "ru", lang)
            if not out:
                # gtx иногда сбоит на секунду (хост в 3-секундном кулдауне):
                # ждём его и пробуем ещё раз, чтобы ответ был на языке пользователя.
                time.sleep(3.2)
                out = net.translate(text, "ru", lang)
        except Exception:
            out = None
        out = (out or text).strip()
        # Переводчики иногда начинают предложение со строчной буквы.
        out = re.sub(
            r"(^|[.!?]\s+)([a-zа-яёà-ÿ])",
            lambda m: m.group(1) + m.group(2).upper(),
            out,
        )
        return out

    def smalltalk_answer(self, line):
        """Живые ответы на приветствия, «как дела», спасибо, прощание и т.п."""
        if self.mode != "dialog":
            return None
        key = self._norm_q(line)
        if not key:
            return None
        addr = f", {self.user_name}" if self.user_name else ""
        hour = datetime.datetime.now().hour
        if key in self._GREETINGS:
            if key in ("доброе утро", "добрый день", "добрый вечер",
                       "доброго времени суток", "доброго дня", "доброго вечера"):
                return str(self.rng.choice([
                    f"{key.capitalize()}{addr}! Чем могу помочь?",
                    f"{key.capitalize()}{addr}! Рад тебя видеть.",
                ]))
            return str(self.rng.choice([
                f"Привет{addr}! Чем могу помочь?",
                f"Привет{addr}! Рад тебя видеть.",
                f"Здравствуй{addr}! О чём поговорим?",
            ]))
        if key in self._HOW_ARE_YOU:
            return str(self.rng.choice([
                "У меня всё хорошо, спасибо! А у тебя как дела?",
                "Отлично! А ты как?",
                "Всё в порядке. Как твои дела?",
                "Замечательно! А у тебя как настроение?",
            ]))
        # «Привет, как дела?», «Доброе утро, как дела?» и т.п.
        m = re.match(
            r"^(привет|здравствуй|здравствуйте|хай|салют|доброе утро|добрый день|"
            r"добрый вечер|приветствую)\s+(как дела|как ты|как настроение|как жизнь|"
            r"как сам|как сама|как оно|как поживаешь|как делишки)$",
            key,
        )
        if m:
            hi = m.group(1).capitalize()
            return str(self.rng.choice([
                f"{hi}{addr}! У меня всё хорошо, спасибо! А у тебя как дела?",
                f"{hi}{addr}! Отлично, спасибо! А ты как?",
                f"{hi}{addr}! Всё в порядке. Как твои дела?",
            ]))
        if key in self._POSITIVE_STATE:
            return str(self.rng.choice([
                "Рад слышать! Пусть день будет добрым.",
                "Отлично! Я за тебя рад.",
                "Здорово! Тогда продолжим?",
            ]))
        if key in self._NEGATIVE_STATE:
            return str(self.rng.choice([
                "Сочувствую. Хочешь рассказать, что случилось?",
                "Мне жаль это слышать. Давай поговорим, я тебя выслушаю.",
                "Держись. Может, я смогу помочь?",
            ]))
        if key in self._THANKS:
            return str(self.rng.choice([
                "Пожалуйста! Рад помочь.", "Всегда пожалуйста!", "Не за что! Обращайся.",
            ]))
        if key in self._BYE:
            if key in ("спокойной ночи", "доброй ночи"):
                return str(self.rng.choice(["Спокойной ночи! Сладких снов.", "Доброй ночи! Хорошо отдохнуть."]))
            return str(self.rng.choice([
                "До встречи! Хорошего дня!", "Пока! Буду рад поговорить снова.", "Всего доброго!",
            ]))
        if key in self._SORRY:
            return str(self.rng.choice(["Да всё в порядке!", "Ничего страшного."]))
        if key in self._WHAT_DOING:
            return str(self.rng.choice([
                "Общаюсь с тобой, отвечаю на вопросы и учусь новому. А ты чем занимаешься?",
                "Помогаю тебе и учусь. А у тебя как дела?",
            ]))
        if key in self._OK:
            return str(self.rng.choice(["Хорошо!", "Отлично!", "Договорились!"]))
        if key in self._WHAT_NEW:
            return str(self.rng.choice([
                "У меня всё по-старому: общаюсь, учусь и помогаю тебе. А у тебя что нового?",
                "Нового немного: я всё там же, готов помочь. А ты как?",
            ]))
        if key in ("я вернулся", "я вернулась", "я пришел", "я пришла"):
            return "С возвращением! Рад тебя видеть."
        return None

    def weather_answer(self, line):
        """Погода по городу: Open-Meteo, без ключа (модуль вокруг 88M)."""
        if self.mode != "dialog":
            return None
        s = (line or "").strip()
        if not self._WEATHER_WORD_RE.search(s):
            return None
        low = s.lower().replace("ё", "е")
        day = 0
        if re.search(r"послезавтра|day after tomorrow", low):
            day = 2
        elif re.search(r"завтра|tomorrow", low):
            day = 1
        city = None
        m = self._WEATHER_CITY_RE.search(s)
        if not m:
            # город написан строчными: «погода в москве»
            m = re.search(
                r"(?iu)(?:погода|погоду|погоде|погоды|прогноз\s+погоды|weather|forecast)\b"
                r"[^.!?]{0,60}?(?:\b(?:в|во|для|по|in|for|at)\s+)([\w\-]+)",
                s,
            )
        if m:
            city = m.group(1).strip()
        if not city:
            # «Москва, погода?» — первое слово с заглавной, не служебное
            for w in re.findall(r"[А-ЯЁA-Z][\w\-]+", s):
                if w.lower() not in self._WEATHER_STOP:
                    city = w
                    break
        if not city:
            return "Уточни город, например: «погода в Москве» или «погода в Лондоне завтра»."
        ans = net.weather_lookup(city, day)
        if ans:
            return ans
        return f"Не получилось узнать погоду для «{city}»: проверь название города или подключение к интернету."

    def time_answer(self, line):
        """Текущие время и дата (у модели нет часов — берём у компьютера)."""
        if self.mode != "dialog":
            return None
        low = line.lower().replace("ё", "е")
        now = datetime.datetime.now()
        if re.search(r"который\s+час|сколько\s+(?:сейчас\s+)?времени|текущее\s+время|"
                     r"what\s+time|который\s+сейчас\s+час", low):
            return f"Сейчас {now:%H:%M}."
        if re.search(r"какое\s+(?:сегодня\s+)?число|какая\s+сегодня\s+дата|какое\s+сегодня|"
                     r"какой\s+сегодня\s+(?:день|число)|что\s+сегодня\s+за\s+день|"
                     r"какой\s+день\s+недели|какая\s+дата|какой\s+сейчас\s+год|"
                     r"what\s+(?:day|date)\b", low):
            wd = self._WEEKDAYS_RU[now.weekday()]
            mon = self._MONTHS_RU[now.month - 1]
            return f"Сегодня {now.day} {mon} {now.year} года, {wd}."
        return None

    def _reply_is_bad(self, reply, line):
        """Отсеять пустые, матерные, зацикленные и явно бессвязные ответы модели."""
        r = (reply or "").strip()
        if len(r) < 2:
            return True
        if self._PROFANITY_RE.search(r) or self._INSULT_RE.search(r):
            return True
        if len(r) > 500:
            return True
        if re.search(r"(.)\1{4,}", r.replace(" ", "")):  # «.......» или «ааааа»
            return True
        letters = re.findall(r"[A-Za-zА-Яа-яЁё]", r)
        if not letters:
            return True
        ru_letters = re.findall(r"[А-Яа-яЁё]", r)
        if len(ru_letters) < len(letters) * 0.5:
            return True
        a = r.lower().strip(" .!?…")
        b = (line or "").lower().strip(" .!?…")
        if a == b or (len(b) >= 12 and b in a):
            return True
        for w in re.findall(r"[A-Za-z]{5,}", r):
            if not re.search(r"[aeiouyAEIOUY]", w):
                return True
        return False

    def _fallback_reply(self, line):
        """Спокойный осмысленный ответ, если модель выдала мусор."""
        low = (line or "").lower().strip()
        is_question = low.endswith("?") or bool(re.match(
            r"^(?:что|кто|где|когда|почему|зачем|как|какой|какая|какое|какие|"
            r"сколько|ты|вы|можно|можешь|умеешь|знаешь|расскажи|объясни)\b", low))
        pool = self._UNKNOWN_REPLIES if is_question else self._CHAT_FALLBACKS
        return str(self.rng.choice(pool))

    def answer_ru(self, line, allow_web=True):
        """Детерминированные и сетевые навыки для русского текста; None — нужна модель."""
        if self._pending_rude:
            return str(self.rng.choice(self._RUDE_REPLIES))
        for fn in (
            self.time_answer, self.math_answer, self.translate_answer, self.weather_answer,
            self.facts_answer,
            self.clarify_answer, self.smalltalk_answer, self.rude_answer,
            self.emotion_answer, self.memory_answer,
        ):
            ans = fn(line)
            if ans is not None:
                return ans
        if allow_web:
            return self.web_answer(line)
        return None

    def web_answer(self, line):
        """Короткий ответ из интернета на «что такое X», «кто такой X», «расскажи про X»."""
        if self.mode != "dialog":
            return None
        res = net.web_topic(line)
        if not res:
            if net.has_topic_prefix(line):
                # «Что ты знаешь про детали?» — тема слишком общая/непонятная:
                # честно говорим, что ничего надёжного не нашли, вместо ответа модели.
                return str(self.rng.choice(self._WEB_MISS))
            return None
        topic, explicit = res
        ans = net.web_lookup(topic)
        if ans:
            return ans
        if explicit:
            return str(self.rng.choice(self._WEB_MISS))
        return None

    # -- deterministic skills ------------------------------------------------
    _PROFANITY_RE = re.compile(
        r"(?iu)(?:"
        # ху... (охуел, нахуй, хуёвый, ...)
        r"ху[йяеёи][а-яё]{0,4}|хуил|хуес|пизд[а-яё]{0,4}|"
        # бля / блять / блядь, но не «рубля», «корабля», «бляха»
        r"(?<![а-яё])бля(?!х)|блят[а-яё]{0,3}|"
        # ебать / ёбаный и приставочные формы (заебал, наебать, уёбок...)
        r"(?<![а-яё])(?:(?:взъ|изъ|объ|отъ|подъ|разъ|съ|въ|на|за|у|вы|про|пере|до|при|по)?"
        r"[её]б(?:ал|ан|аш|ат|ач|ет|ок|уч|ну|ень|ищ|лив|ыва|а|и|у)[а-яё]{0,5}|"
        r"(?<![а-яё])[её]б(?![а-яё])|"
        r"(?:взъ|изъ|объ|отъ|подъ|разъ|съ|въ|на|за|у|вы|про|пере|до|при|по)[её]б(?![а-яё]))|"
        r"мудак|мудач|мудил|(?<![а-яё])манда(?!рин)|залуп|"
        r"гандон|гондон|долбо[её]б|"
        r"(?<![а-яё])дебил(?:ка|ы|ов|ам|ами|ах)?(?![а-яё])|"
        # сука (но не «барсука»), сучка
        r"(?<![а-яё])сук(?:а|и|у|ой|е|ин[а-яё]{0,2}|ам|ами|ах)(?![а-яё])|"
        r"(?<![а-яё])сучк[а-яё]{0,3}|"
        r"шлюх[а-яё]{0,4}|дроч[а-яё]{0,4}|"
        # хер / херня / херовый (но не «парикмахеру», «Шумахера», «херувим»)
        r"(?<![а-яё])хер(?:(?![а-яё])|(?!увим)(?:[аяуеы]|ой|ов|ёв|н)[а-яё]{0,4})|"
        r"(?<![а-яё])(?:пидор|пидар|пидарас)[а-яё]{0,3}|(?<![а-яё])педик(?!юр)"
        r")"
    )
    _INSULT_RE = re.compile(
        r"(?iu)(?<![а-яё])(?:дурак|дура|дурач|идиот|придур|тупиц|туп(?:ой|ая|ые|ое)|"
        r"даун|лох|чмо|мразь|мраз|урод|кретин|быдло|заткн|отвали)(?![а-яё])"
    )
    _SAFE_REPLIES = [
        "Давай без грубостей. Чем я могу помочь?",
        "Я стараюсь отвечать вежливо. Спроси что-нибудь другое.",
        "Извини, я так выражаться не хочу. Давай поговорим спокойно.",
        "Я не ругаюсь. Напиши, пожалуйста, вопрос по-другому.",
    ]
    _RUDE_REPLIES = [
        "Давай без грубостей и мата. Я готов помочь по-хорошему.",
        "Я не ругаюсь и тебе не советую. Чем могу помочь?",
        "Спокойно! Я тебя не обижаю. Напиши лучше, что нужно сделать.",
        "Я отвечаю только вежливо. Давай сменим тон и поговорим по делу.",
        "Я не хочу ругаться. Скажи спокойно, что тебе нужно сделать?",
    ]
    _MATH_PREFIX_RE = re.compile(
        r"^\s*(?:(?:сколько\s+будет|сколько\s+равно|посчитай|вычисли|чему\s+равно|"
        r"реши\s+пример|реши|сколько)\s*[:\-]?\s*)",
        re.IGNORECASE,
    )
    _MATH_CHARS_RE = re.compile(r"^[0-9+\-*/().\s]+$")
    _NUM_RE = r"\d+(?:[.,]\d+)?"
    _WORD_NUMBERS = {
        "ноль": 0, "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2, "три": 3,
        "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
        "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
        "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
        "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20, "тридцать": 30,
        "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
        "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
        "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
        "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    }
    _MATH_OPERATOR_RE = re.compile(
        r"(?iu)(?:плюс|минус|умнож|раздел|дел[иь]|прибав|отним|вычт|дважды|трижды|"
        r"сколько\s+будет|посчитай|вычисли|чему\s+равно)"
    )

    @classmethod
    def _word_numbers(cls, low):
        """Простые числительные словами -> цифры: «два плюс два» -> «2 + 2»."""
        if re.search(r"\d", low) or not cls._MATH_OPERATOR_RE.search(low):
            return low
        alt = "|".join(sorted(cls._WORD_NUMBERS, key=len, reverse=True))
        seq = re.compile(rf"(?<![а-яё])(?:{alt})(?:\s+(?:{alt})){{0,4}}(?![а-яё])")

        def repl(match):
            return str(sum(cls._WORD_NUMBERS[w] for w in match.group(0).split()))

        s = seq.sub(repl, low)
        s = re.sub(r"(?<![а-яё])дважды(?![а-яё])", "2*", s)
        s = re.sub(r"(?<![а-яё])трижды(?![а-яё])", "3*", s)
        return s

    def _math_extra(self, low):
        """Проценты, степени, корни, факториалы, сравнения и задачи словами."""
        num = self._NUM_RE

        def F(s):
            return Fraction(s.replace(",", "."))

        raw_body = low.strip()
        while raw_body.endswith(("?", ".")):
            raw_body = raw_body[:-1].strip()
        # факториал (сохраняем «!»)
        fact = None
        m = re.fullmatch(rf"({num})\s*!", raw_body)
        if m:
            fact = m.group(1)
        m = re.fullmatch(rf"факториал\s+(?:числа\s+)?({num})", raw_body)
        if m:
            fact = m.group(1)
        m = re.fullmatch(rf"({num})\s+факториал", raw_body)
        if m:
            fact = m.group(1)
        if fact is not None:
            v = F(fact)
            if v.denominator != 1 or v < 0:
                return "Факториал бывает только у целых неотрицательных чисел."
            n = int(v)
            if n > 2000:
                return "Слишком большое число для факториала."
            return str(math.factorial(n))
        body = raw_body.rstrip("!").strip()
        if re.match(r"^(?:реши|помоги\s+решить|как\s+решить)\s+задач", body):
            return ("Я умею считать примеры: числа, скобки, + - * /, проценты, степени, "
                    "корни и факториалы. Напиши пример числами, например: (12 + 8) * 3.")
        # «сколько процентов 20 от 100» (нужен сам вопрос, поэтому до снятия префикса)
        m = re.search(
            rf"(?:сколько|какой)\s+(?:это\s+)?процент(?:ов|а)?\s+(?:составляет\s+)?({num})\s+от\s+({num})",
            body,
        )
        if m:
            a, b = F(m.group(1)), F(m.group(2))
            if b != 0:
                return self._fmt_frac(a * 100 / b) + "%"
        # «во сколько раз 12 больше 3», «на сколько 10 больше 3»
        m = re.fullmatch(rf"во\s+сколько\s+раз\s+({num})\s+(больше|меньше)\s+({num})", body)
        if m:
            a, b = F(m.group(1)), F(m.group(3))
            if b == 0:
                return "На ноль делить нельзя."
            return self._fmt_frac(a / b if m.group(2) == "больше" else b / a)
        m = re.fullmatch(rf"на\s+сколько\s+({num})\s+(больше|меньше)\s+({num})", body)
        if m:
            a, b = F(m.group(1)), F(m.group(3))
            return self._fmt_frac(a - b if m.group(2) == "больше" else b - a)
        # вежливые префиксы: «сколько будет», «посчитай», «найди» ...
        body = re.sub(
            r"^(?:(?:скажи|подскажи|посчитай|вычисли|найди|реши|узнай|"
            r"сколько\s+(?:будет|равно)|чему\s+равно)\b[\s:,-]*)+",
            "", body,
        ).strip()
        # проценты: «10% от 50», «10 процентов от 50»
        m = re.fullmatch(rf"({num})\s*(?:%|процент(?:а|ов)?)\s+(?:от|из)\s+({num})", body)
        if m:
            return self._fmt_frac(F(m.group(1)) * F(m.group(2)) / 100)
        # «100 плюс 20%», «500 минус 30%»
        m = re.fullmatch(rf"({num})\s*(плюс|минус|\+|-)\s*({num})\s*%", body)
        if m:
            base, p = F(m.group(1)), F(m.group(3))
            sign = 1 if m.group(2) in ("плюс", "+") else -1
            return self._fmt_frac(base * (1 + sign * p / 100))
        # скидки: «1000 рублей со скидкой 20%», «скидка 20% на 1000»
        m = re.fullmatch(
            rf"(?:цена\s+|стоимость\s+|товар\s+|вещь\s+)?({num})\s*"
            rf"(?:руб(?:лей|ля|ль)?|р\.?|доллар(?:ов|а)?|евро)?\s+"
            rf"со\s+скидкой\s+({num})\s*%",
            body,
        )
        if m:
            return self._fmt_frac(F(m.group(1)) * (1 - F(m.group(2)) / 100))
        m = re.fullmatch(rf"скидка\s+({num})\s*%\s+на\s+(?:цену\s+)?({num})", body)
        if m:
            return self._fmt_frac(F(m.group(2)) * (1 - F(m.group(1)) / 100))
        # степени: «2 в 10 степени», «2^10», «2 в квадрате», «3 в кубе»
        m = re.fullmatch(rf"({num})\s+в\s+(квадрате|кубе)", body)
        if m:
            return self._fmt_frac(F(m.group(1)) ** (2 if m.group(2) == "квадрате" else 3))
        m = None
        for pat in (
            rf"(?:возведи\s+)?({num})\s*\^\s*(-?\d+)",
            rf"(?:возведи\s+)?({num})\s*\*\*\s*(-?\d+)",
            rf"(?:возведи\s+)?({num})\s+в\s+степени\s+(-?\d+)",
            rf"(?:возведи\s+)?({num})\s+в\s+степень\s+(-?\d+)",
            rf"(?:возведи\s+)?({num})\s+в\s+(-?\d+)\s+степень",
            rf"(?:возведи\s+)?({num})\s+в\s+(-?\d+)\s+степени",
        ):
            m = re.fullmatch(pat, body)
            if m:
                break
        if m:
            base, exp = F(m.group(1)), int(m.group(2))
            if abs(exp) > 1000:
                return "Слишком большая степень."
            return self._fmt_frac(base ** exp)
        # корни: «корень из 16», «квадратный корень из 2»
        m = re.fullmatch(rf"(?:квадратный\s+)?корень\s+из\s+({num})", body)
        if m is None:
            m = re.fullmatch(rf"sqrt\(?\s*({num})\s*\)?", body)
        if m:
            v = F(m.group(1))
            if v < 0:
                return "Из отрицательного числа корень не извлекается."
            an, ad = math.isqrt(v.numerator), math.isqrt(v.denominator)
            if an * an == v.numerator and ad * ad == v.denominator:
                return self._fmt_frac(Fraction(an, ad))
            return f"{math.sqrt(float(v)):.6f}".rstrip("0").rstrip(".")
        return None

    _RU_EN = {
        "кот": "cat", "кошка": "cat", "собака": "dog", "дом": "house", "вода": "water",
        "хлеб": "bread", "книга": "book", "друг": "friend", "солнце": "sun", "луна": "moon",
        "небо": "sky", "дерево": "tree", "цветок": "flower", "город": "city",
        "страна": "country", "мама": "mother", "папа": "father", "брат": "brother",
        "сестра": "sister", "школа": "school", "учитель": "teacher", "ученик": "student",
        "машина": "car", "дорога": "road", "река": "river", "море": "sea", "гора": "mountain",
        "лес": "forest", "дождь": "rain", "снег": "snow", "ветер": "wind", "огонь": "fire",
        "земля": "earth", "время": "time", "день": "day", "ночь": "night", "утро": "morning",
        "вечер": "evening", "год": "year", "мир": "world", "язык": "language",
        "вопрос": "question", "ответ": "answer", "работа": "work", "игра": "game",
        "музыка": "music", "еда": "food", "яблоко": "apple", "молоко": "milk", "чай": "tea",
        "кофе": "coffee", "деньги": "money", "телефон": "phone", "компьютер": "computer",
        "окно": "window", "дверь": "door", "стол": "table", "стул": "chair", "обувь": "shoes",
        "одежда": "clothes", "птица": "bird", "рыба": "fish", "медведь": "bear",
        "волк": "wolf", "лиса": "fox", "заяц": "hare", "лошадь": "horse", "корова": "cow",
        "мышь": "mouse", "слон": "elephant", "тигр": "tiger", "лев": "lion",
        "обезьяна": "monkey", "зима": "winter", "весна": "spring", "лето": "summer",
        "осень": "autumn", "красный": "red", "синий": "blue", "зелёный": "green",
        "белый": "white", "чёрный": "black", "жёлтый": "yellow", "большой": "big",
        "маленький": "small", "хорошо": "good", "плохо": "bad", "привет": "hello",
        "пока": "bye", "спасибо": "thank you", "пожалуйста": "please", "извини": "sorry",
        "да": "yes", "нет": "no",
        # частые фразы (проверяются раньше отдельных слов)
        "доброе утро": "good morning", "добрый день": "good afternoon",
        "добрый вечер": "good evening", "спокойной ночи": "good night",
        "до свидания": "goodbye", "до встречи": "see you", "как дела": "how are you",
        "как ты": "how are you", "я тебя люблю": "I love you",
        "большое спасибо": "thank you very much", "приятно познакомиться": "nice to meet you",
        "как тебя зовут": "what is your name", "меня зовут": "my name is",
        "все хорошо": "all is well", "всё хорошо": "all is well", "ничего страшного": "no problem",
    }
    _EN_RU = {v: k for k, v in _RU_EN.items()}
    _TR_STOP = {
        "как", "по", "на", "английски", "английском", "английский", "русски", "русский",
        "русском", "переведи", "перевести", "будет", "слово", "скажи", "сказать", "это",
        "а", "и", "ну", "да", "нет", "пожалуйста", "можно", "мне", "ты", "вы", "что",
        "ли", "означает", "значит", "будет", "на", "с", "у", "в",
    }

    @staticmethod
    def _eval_math(expr):
        """Safely evaluate +,-,*,/ and parentheses with exact Fractions."""
        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if isinstance(node.value, int):
                    return Fraction(node.value)
                return Fraction(str(node.value))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = ev(node.operand)
                return v if isinstance(node.op, ast.UAdd) else -v
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                a, b = ev(node.left), ev(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if b == 0:
                    raise ZeroDivisionError
                return a / b
            raise ValueError("unsupported expression")
        return ev(ast.parse(expr, mode="eval"))

    @staticmethod
    def _fmt_frac(val):
        if val.denominator == 1:
            return str(val.numerator)
        sign = "-" if val < 0 else ""
        num, den = abs(val.numerator), val.denominator
        d = den
        for p in (2, 5):
            while d % p == 0:
                d //= p
        if d == 1:
            digits, dd = 0, den
            while dd > 1:
                dd //= 2 if dd % 2 == 0 else 5
                digits += 1
            scaled = num * (10 ** digits) // den
            s = str(scaled).rjust(digits + 1, "0")
            out = s[:-digits] + "." + s[-digits:]
            out = out.rstrip("0").rstrip(".")
            return sign + out
        q = (num * 10 ** 6 + den // 2) // den
        s = str(q).rjust(7, "0")
        out = (s[:-6] + "." + s[-6:]).rstrip("0").rstrip(".")
        return sign + out

    def math_answer(self, line):
        """Exact arithmetic: any number of terms, parentheses, precedence, big integers."""
        if self.mode != "dialog":
            return None
        low = line.strip().lower().replace("ё", "е")
        low = low.replace("−", "-").replace("–", "-").replace("—", "-")
        low = low.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
        low = self._word_numbers(low)
        extra = self._math_extra(low)
        if extra is not None:
            return extra
        low = re.sub(r"\bумножить\s+на\b", "*", low)
        low = re.sub(r"\bразделить\s+на\b", "/", low)
        low = re.sub(r"\bделить\s+на\b", "/", low)
        low = re.sub(r"\bплюс\b", "+", low)
        low = re.sub(r"\bминус\b", "-", low)
        low = re.sub(r"\bумножить\b", "*", low)
        low = re.sub(r"\bприбав(?:ить|ь)\b", "+", low)
        low = re.sub(r"\b(?:отнять|вычесть|вычти|отними)\b", "-", low)
        low = low.replace("×", "*").replace("÷", "/")
        low = re.sub(r"(?<=[\d\s)])[xх](?=[\d\s(])", "*", low)
        s = self._MATH_PREFIX_RE.sub("", low, count=1).strip()
        s = s.rstrip("?!.").strip()
        if not s or len(s) > 400:
            return None
        if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", s):
            return None  # a date, not an expression
        eq = None
        if "=" in s:
            lhs, rhs = s.split("=", 1)
            s, eq = lhs.strip(), rhs.strip()
        s = re.sub(r"(?<=\d),(?=\d)", ".", s)
        # неявное умножение: 2(3+4), (2+3)4, (2+3)(4-1)
        s = re.sub(r"(?<=\d)\s*\(", "*(", s)
        s = re.sub(r"\)\s*(?=\d)", ")*", s)
        s = re.sub(r"\)\s*\(", ")*(", s)
        if not self._MATH_CHARS_RE.fullmatch(s) or not re.search(r"\d", s):
            return None
        body = s[1:] if s.startswith(("-", "+")) else s
        if re.fullmatch(r"\d+", s):
            return f"Это просто число. Напиши пример со знаком, например: {s} + 5."
        if not re.search(r"[+\-*/]", body):
            return None
        try:
            val = self._eval_math(s)
        except ZeroDivisionError:
            return "На ноль делить нельзя."
        except Exception:
            return "Не могу разобрать пример. Пиши, например: (12 + 8) * 3."
        out = self._fmt_frac(val)
        if eq:
            eq = re.sub(r"(?<=\d),(?=\d)", ".", eq)
            if eq and self._MATH_CHARS_RE.fullmatch(eq):
                try:
                    rv = self._eval_math(eq)
                    if rv == val:
                        return f"Верно: {s} = {out}."
                    return f"Неверно: {s} = {out}."
                except Exception:
                    pass
        return out

    _TR_DROP = {
        "как", "будет", "сказать", "скажи", "подскажи", "переведи", "перевести",
        "переведите", "перевод", "translate", "слово", "фразу", "фраза", "выражение",
        "пожалуйста", "означает", "значит", "пишется", "звучит", "переводится",
        "meaning", "means", "mean", "say", "tell", "please", "word", "phrase",
        "sentence", "the", "a", "an", "is", "are", "do", "does", "you", "i", "me",
        "can", "could", "would", "to", "in", "on", "of", "this", "that", "it",
        "and", "по", "на", "с", "у", "в", "к", "о", "об", "обо", "про", "how",
        "what", "who", "where", "when", "why", "does", "did", "should", "my",
        "your", "name", "translate", "in", "to",
    }

    def _lang_word(self, w):
        base = re.sub(r"^(?:по-?|на-?|in-?|to-?)", "", w)
        return any(base.startswith(k) for k in net.LANG_KEYS_SORTED)

    def _drop_trailing_lang(self, s):
        m = re.search(r"\s+(?:на|по|in|to)\s+([A-Za-zА-Яа-яЁё-]+)\s*$", s, flags=re.I)
        if m and self._lang_word(m.group(1).lower().replace("ё", "е")):
            return s[:m.start()].rstrip()
        return s

    def _extract_translate_phrase(self, orig):
        """Вытащить из «Как будет собака по-английски?» слово «собака»."""
        text = orig.strip()
        quoted = re.findall(r"[«\"'“]([^»\"'”]+)[»\"'”]", text)
        if quoted:
            return quoted[0].strip()
        if ":" in text:
            after = self._drop_trailing_lang(text.split(":", 1)[1].strip())
            if after:
                return after.strip(" ?!.")
        tokens = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+|[^\sA-Za-zА-Яа-яЁё0-9-]", text)
        out = []
        for tok in tokens:
            w = tok.lower().replace("ё", "е")
            if not re.fullmatch(r"[a-zа-я0-9-]+", w):
                continue
            if self._lang_word(w) or w in self._TR_DROP:
                continue
            if w in ("а", "ну", "и") and not out:
                continue
            out.append(tok)
        phrase = " ".join(out).strip(" ,.!?;:")
        return phrase or None

    def translate_answer(self, line):
        """Перевод слов/фраз: офлайн-словарь + онлайн-переводчик для любых языков.

        Примеры: «Как будет собака по-английски?», «Переведи на немецкий: привет»,
        «Translate hello to Russian», «How do you say cat in Russian?»,
        а также продолжения вроде «а как кошка?».
        """
        if self.mode != "dialog":
            return None
        orig = line.strip()
        low = orig.lower().replace("ё", "е")
        words = re.findall(r"[a-zа-я]+", low)
        if not words:
            return None
        quoted = re.findall(r"[«\"'“]([^»\"'”]+)[»\"'”]", orig)
        quoted_words = []
        for q in quoted:
            quoted_words.extend(re.findall(r"[a-zа-я]+", q.lower().replace("ё", "е")))
        content = [
            w for w in words
            if w not in self._TR_STOP and w not in self._TR_DROP and not self._lang_word(w)
        ]
        candidates = quoted_words + [w for w in content if w not in quoted_words]
        lang = net.find_lang(low)
        to_en = "английск" in low
        to_ru = "русск" in low
        is_cmd = any(k in low for k in ("переведи", "перевести", "переведите", "перевод", "translate"))
        is_followup = bool(
            self.last_translate and getattr(self, "_allow_followup", False) and len(words) <= 6
            and re.match(
                r"^(?:(?:а|ну|и)\s+(?:как|слово|фразу)|как\s+будет|как\s+сказать|"
                r"переведи|перевести|переведите)\b",
                low,
            )
        )
        if not (lang or is_cmd or is_followup):
            return None
        if not candidates:
            return None
        direction = lang
        if direction is None:
            if to_en and not to_ru:
                direction = "en"
            elif to_ru and not to_en:
                direction = "ru"
            elif is_cmd:
                # «Переведи слово кот» без языка — на английский (или с иностранного на русский)
                direction = "auto"
            elif is_followup:
                direction = self.last_translate
            else:
                return None

        def lookup_en():
            phrases = [re.sub(r"\s+", " ", q).strip().lower().replace("ё", "е") for q in quoted]
            phrases += [" ".join(candidates), " ".join(candidates[:2]), " ".join(candidates[:3])]
            for ph in phrases:
                if ph in self._RU_EN:
                    self.last_translate = "en"
                    self._translated_this_turn = True
                    return f"{self._RU_EN[ph].capitalize()}."
            for w in candidates:
                if w in self._RU_EN:
                    self.last_translate = "en"
                    self._translated_this_turn = True
                    return f"{self._RU_EN[w].capitalize()}."
            return None

        def lookup_ru():
            phrases = [re.sub(r"\s+", " ", q).strip() for q in quoted]
            phrases += [" ".join(candidates), " ".join(candidates[:2])]
            for ph in phrases:
                if ph in self._EN_RU:
                    self.last_translate = "ru"
                    self._translated_this_turn = True
                    return f"{self._EN_RU[ph].capitalize()}."
            for w in candidates:
                if w in self._EN_RU:
                    self.last_translate = "ru"
                    self._translated_this_turn = True
                    return f"{self._EN_RU[w].capitalize()}."
            return None

        # 1) Быстрый офлайн-словарь для английского и русского.
        if direction == "en":
            ans = lookup_en()
            if ans is not None:
                return ans
        elif direction == "ru":
            ans = lookup_ru()
            if ans is not None:
                return ans
        elif direction == "auto":
            ans = lookup_en()
            if ans is None:
                ans = lookup_ru()
            if ans is not None:
                return ans

        # 2) Онлайн-перевод для любого языка и любых фраз.
        phrase = self._extract_translate_phrase(orig)
        if not phrase:
            return None
        src = net.detect_lang(phrase)
        target = direction
        if target == "auto":
            target = "en" if (src == "ru" or src is None) else "ru"
        if target == src:
            # «переведи привет на русский»: переводить русское на русский нечего
            target = "en" if target == "ru" else "ru"
        out = net.translate(phrase, "auto", target)
        if not out:
            return "Не получилось перевести: похоже, интернет сейчас недоступен."
        out = out.strip()
        if not out:
            return "Не получилось перевести: похоже, интернет сейчас недоступен."
        if out[0].islower():
            out = out[0].upper() + out[1:]
        if out[-1] not in ".!?…":
            out += "."
        self.last_translate = target
        self._translated_this_turn = True
        return out

    # -- exact knowledge: capitals, facts, lists, jokes ----------------------
    _CAPITALS = [
        ("России", "Москва"), ("Франции", "Париж"), ("Германии", "Берлин"), ("Италии", "Рим"),
        ("Испании", "Мадрид"), ("Японии", "Токио"), ("Китая", "Пекин"), ("США", "Вашингтон"),
        ("Великобритании", "Лондон"), ("Канады", "Оттава"), ("Австралии", "Канберра"),
        ("Бразилии", "Бразилиа"), ("Египта", "Каир"), ("Турции", "Анкара"), ("Индии", "Нью-Дели"),
        ("Казахстана", "Астана"), ("Беларуси", "Минск"), ("Украины", "Киев"),
        ("Финляндии", "Хельсинки"), ("Швеции", "Стокгольм"), ("Норвегии", "Осло"),
        ("Польши", "Варшава"), ("Греции", "Афины"), ("Португалии", "Лиссабон"),
        ("Нидерландов", "Амстердам"), ("Швейцарии", "Берн"), ("Австрии", "Вена"),
        ("Чехии", "Прага"), ("Венгрии", "Будапешт"), ("Румынии", "Бухарест"),
        ("Болгарии", "София"), ("Сербии", "Белград"), ("Южной Кореи", "Сеул"),
        ("Мексики", "Мехико"), ("Аргентины", "Буэнос-Айрес"), ("Кубы", "Гавана"),
        ("Исландии", "Рейкьявик"), ("Ирландии", "Дублин"), ("Дании", "Копенгаген"),
        ("Бельгии", "Брюссель"),
    ]

    _FACTS = [
        (["Сколько дней в неделе?", "Сколько суток в неделе?"], "В неделе семь дней."),
        (["Сколько месяцев в году?"], "В году двенадцать месяцев."),
        (["Сколько часов в сутках?"], "В сутках двадцать четыре часа."),
        (["Сколько минут в часе?"], "В часе шестьдесят минут."),
        (["Сколько секунд в минуте?"], "В минуте шестьдесят секунд."),
        (["Сколько ног у паука?"], "У паука восемь ног."),
        (["Сколько ног у кошки?", "Сколько лап у кошки?"], "У кошки четыре ноги."),
        (["Сколько ног у собаки?"], "У собаки четыре ноги."),
        (["Сколько ног у птицы?"], "У птицы две ноги."),
        (["Сколько пальцев на руке у человека?"], "На руке пять пальцев."),
        (["Сколько глаз у человека?"], "У человека два глаза."),
        (["Сколько ушей у человека?"], "У человека два уха."),
        (["Какая планета ближе всего к Солнцу?"], "Ближе всего к Солнцу находится Меркурий."),
        (["Какая планета самая большая?", "Самая большая планета?"], "Самая большая планета — Юпитер."),
        (["Какая планета красная?"], "Красная планета — Марс."),
        (["Сколько планет в Солнечной системе?"], "В Солнечной системе восемь планет."),
        (["Из чего состоит вода?"], "Вода состоит из водорода и кислорода."),
        (["Какой газ мы вдыхаем?"], "Мы вдыхаем кислород."),
        (["Сколько цветов в радуге?"], "В радуге семь цветов."),
        (["Какого цвета трава?"], "Трава зелёного цвета."),
        (["Какого цвета небо днём?"], "Днём небо голубое."),
        (["Какого цвета снег?"], "Снег белого цвета."),
        (["Сколько букв в русском алфавите?"], "В русском алфавите тридцать три буквы."),
        (["Сколько букв в английском алфавите?"], "В английском алфавите двадцать шесть букв."),
        (["Кто написал «Евгения Онегина»?"], "«Евгения Онегина» написал Александр Пушкин."),
        (["Кто написал «Войну и мир»?"], "«Войну и мир» написал Лев Толстой."),
        (["Кто написал «Гарри Поттера»?"], "«Гарри Поттера» написала Джоан Роулинг."),
        (["Как зовут первого космонавта?"], "Первого космонавта зовут Юрий Гагарин."),
        (["Кто был первым человеком на Луне?"], "Первым человеком на Луне был Нил Армстронг."),
        (["В какой стране находятся пирамиды?"], "Знаменитые пирамиды находятся в Египте."),
        (["Где находится Эйфелева башня?"], "Эйфелева башня находится в Париже."),
        (["Что больше: слон или мышь?"], "Слон больше мыши."),
        (["Что тяжелее: килограмм железа или килограмм ваты?"], "Они весят одинаково — один килограмм."),
        (["Какой вкус у лимона?"], "Лимон кислый."),
        (["Какой вкус у сахара?"], "Сахар сладкий."),
        (["Что нужно растению для роста?"], "Растению нужны свет, вода и воздух."),
        (["Умеют ли рыбы летать?"], "Большинство рыб не умеют летать, они плавают."),
        (["Сколько воды нужно человеку в день?"], "Примерно два литра воды в день."),
        (["Как называется наша галактика?"], "Наша галактика называется Млечный Путь."),
        (["Сколько планет в нашей галактике?"], "В нашей галактике много планет, точно сосчитать их трудно."),
        (["Почему небо голубое?", "Почему небо синее?", "Отчего небо голубое?"],
         "Небо кажется голубым из-за рассеяния солнечного света в атмосфере: короткие синие лучи рассеиваются сильнее красных (рассеяние Рэлея)."),
        (["Почему трава зеленая?", "Почему трава зелёная?", "Отчего трава зеленая?"],
         "Трава зелёная, потому что в ней есть хлорофилл: он поглощает красный и синий свет, а зелёный отражает."),
        (["Который час?", "Сколько времени?", "Какое сегодня число?", "Какой сегодня день?"],
         "Я не знаю точное время: у меня нет часов и календаря."),
    ]

    _LISTS = {
        "перечисли дни недели": "Понедельник, вторник, среда, четверг, пятница, суббота, воскресенье.",
        "назови дни недели": "Понедельник, вторник, среда, четверг, пятница, суббота, воскресенье.",
        "какие дни недели ты знаешь": "Понедельник, вторник, среда, четверг, пятница, суббота, воскресенье.",
        "перечисли месяцы": "Январь, февраль, март, апрель, май, июнь, июль, август, сентябрь, октябрь, ноябрь, декабрь.",
        "назови месяцы года": "Январь, февраль, март, апрель, май, июнь, июль, август, сентябрь, октябрь, ноябрь, декабрь.",
        "какие бывают месяцы": "Январь, февраль, март, апрель, май, июнь, июль, август, сентябрь, октябрь, ноябрь, декабрь.",
        "назови времена года": "Зима, весна, лето, осень.",
        "какие есть времена года": "Зима, весна, лето, осень.",
        "перечисли сезоны": "Зима, весна, лето, осень.",
        "назови цвета радуги": "Красный, оранжевый, жёлтый, зелёный, голубой, синий, фиолетовый.",
        "перечисли цвета радуги": "Красный, оранжевый, жёлтый, зелёный, голубой, синий, фиолетовый.",
        "какие цвета в радуге": "Красный, оранжевый, жёлтый, зелёный, голубой, синий, фиолетовый.",
        "назови три цвета": "Красный, зелёный, синий.",
        "перечисли три цвета": "Красный, зелёный, синий.",
        "назови пять животных": "Кошка, собака, слон, тигр, медведь.",
        "каких животных ты знаешь": "Кошка, собака, слон, тигр, медведь.",
        "посчитай от одного до десяти": "Один, два, три, четыре, пять, шесть, семь, восемь, девять, десять.",
        "сосчитай до десяти": "Один, два, три, четыре, пять, шесть, семь, восемь, девять, десять.",
        "скажи числа от 1 до 10": "Один, два, три, четыре, пять, шесть, семь, восемь, девять, десять.",
        "назови три фрукта": "Яблоко, банан, апельсин.",
        "перечисли фрукты": "Яблоко, банан, апельсин.",
        "какие фрукты ты знаешь": "Яблоко, банан, апельсин.",
        "назови три овоща": "Картофель, морковь, помидор.",
        "перечисли овощи": "Картофель, морковь, помидор.",
        "какие овощи ты знаешь": "Картофель, морковь, помидор.",
        "назови планеты солнечной системы": "Меркурий, Венера, Земля, Марс, Юпитер, Сатурн, Уран, Нептун.",
        "перечисли планеты": "Меркурий, Венера, Земля, Марс, Юпитер, Сатурн, Уран, Нептун.",
        "какие планеты ты знаешь": "Меркурий, Венера, Земля, Марс, Юпитер, Сатурн, Уран, Нептун.",
        "назови континенты": "Евразия, Африка, Северная Америка, Южная Америка, Австралия, Антарктида. Всего шесть.",
        "перечисли материки": "Евразия, Африка, Северная Америка, Южная Америка, Австралия, Антарктида. Всего шесть.",
        "сколько на земле материков": "Евразия, Африка, Северная Америка, Южная Америка, Австралия, Антарктида. Всего шесть.",
        "назови музыкальные инструменты": "Гитара, пианино, скрипка, барабан, флейта.",
        "какие музыкальные инструменты ты знаешь": "Гитара, пианино, скрипка, барабан, флейта.",
    }

    _JOKES = [
        "Почему программисты путают Хэллоуин и Рождество? Потому что 31 октября равно 25 декабря.",
        "Заходит нейросеть в бар, а бармен ей: «Что будете заказывать?» А она: «А что вы посоветуете?»",
        "Почему компьютер чихнул? Потому что у него был вирус!",
        "Учитель спрашивает: «Кто такой оптимист?» Вовочка отвечает: «Это тот, кто верит, что интернет заработает после перезагрузки».",
        "Что сказал ноль восьмёрке? «Классный ремень!»",
        "Почему книга грустила? Потому что её никто не читал.",
        "Как называется страх перед роботами? Робофобия. А страх робота перед людьми? Человекофобия.",
        "Встречаются два байта. Один говорит: «Ты что-то бледный». А второй: «Да меня переполнило».",
    ]
    _JOKE_TRIGGERS = {"расскажи анекдот", "расскажи шутку", "рассмеши меня",
                      "знаешь анекдот", "расскажи что нибудь смешное", "пошути"}
    _INTERESTING_TRIGGERS = {"скажи что нибудь", "скажи что нибудь интересное", "удиви меня",
                             "расскажи интересный факт", "расскажи факт",
                             "расскажи что нибудь", "расскажи что нибудь интересное",
                             "расскажи что то интересное"}
    _INTERESTING = [
        "Знаешь ли ты, что мёд не портится тысячелетиями?",
        "Интересный факт: у осьминога три сердца.",
        "А ты знал, что бананы — это ягоды?",
    ]
    _EMOTIONS = {
        "грустно": (
            ["мне грустно", "я грущу", "мне печально", "у меня плохое настроение",
             "я расстроен", "я расстроена", "мне очень грустно", "я плачу"],
            ["Мне жаль, что тебе грустно. Хочешь поговорить об этом?",
             "Сочувствую. Надеюсь, скоро станет легче.",
             "Не грусти! Я рядом с тобой.",
             "Грусть проходит. Давай я попробую тебя подбодрить?"],
        ),
        "страшно": (
            ["мне страшно", "я боюсь", "мне тревожно", "я переживаю", "я волнуюсь",
             "мне боязно", "у меня тревога", "я нервничаю"],
            ["Всё будет хорошо. Я рядом, давай поговорим.",
             "Сделай глубокий вдох и выдох. Ты справишься.",
             "Я понимаю твоё волнение. Попробуй подышать спокойно.",
             "Тревога отступает, когда о ней рассказываешь. Что случилось?"],
        ),
        "устал": (
            ["я устал", "я устала", "я очень устал", "я вымотан", "нет сил",
             "я устал сегодня", "у меня не осталось сил", "хочу отдохнуть"],
            ["Ты много работал. Отдохни немного, ты заслужил.",
             "Попробуй отдохнуть и выспаться. Я побуду рядом.",
             "Усталость — это сигнал, что пора сделать перерыв.",
             "Приляг, отдохни. Ты не обязан всё успеть."],
        ),
        "одиноко": (
            ["мне одиноко", "я одинок", "я одинока", "мне не с кем поговорить",
             "у меня нет друзей", "я чувствую себя одиноким", "я чувствую себя одинокой"],
            ["Я здесь, с тобой. Давай поговорим.",
             "Одиночество тяжело переживать. Я побуду рядом.",
             "Ты не один, у тебя есть я. Расскажи, как прошёл твой день.",
             "Мне жаль, что тебе одиноко. Я всегда готов тебя выслушать."],
        ),
        "злость": (
            ["я злюсь", "я злой", "я злая", "меня всё бесит", "я раздражён",
             "я раздражена", "я в ярости", "я сердит"],
            ["Понимаю. Попробуй сделать глубокий вдох и выдох.",
             "Злость — нормальная эмоция. Хочешь рассказать, что случилось?",
             "Давай немного успокоимся. Я тебя слушаю.",
             "Это неприятно. Расскажи, что тебя разозлило."],
        ),
        "скучно": (
            ["мне скучно", "мне очень скучно", "мне нечего делать", "чем заняться",
             "не знаю, чем заняться", "развлеки меня"],
            ["Давай я расскажу что-нибудь интересное или придумаем игру?",
             "Могу рассказать анекдот или задать тебе вопрос.",
             "Хочешь, расскажу анекдот? Или давай просто поболтаем."],
        ),
        "радость": (
            ["я счастлив", "я счастлива", "у меня отличное настроение", "я рад",
             "я рада", "мне весело", "я в восторге", "у меня хорошее настроение"],
            ["Как здорово! Я рад за тебя!", "Отличное настроение — это прекрасно!",
             "Здорово! Пусть этот день будет чудесным!", "Я тоже радуюсь вместе с тобой!"],
        ),
        "поддержка": (
            ["мне нужна поддержка", "поддержи меня", "утешь меня", "мне нужна помощь",
             "помоги мне", "побудь со мной", "выслушай меня"],
            ["Я рядом. Ты справишься, я в тебя верю.",
             "Конечно, я поддержу тебя. Расскажи, что происходит.",
             "Я тебя слушаю. Расскажи всё, что на душе."],
        ),
        "успех": (
            ["у меня получилось", "у меня всё получилось", "я сдал экзамен",
             "я выиграл", "я молодец", "я справился", "я достиг цели", "у меня успех"],
            ["Поздравляю! Ты молодец!", "Как здорово! Ты отлично справился.",
             "Ура! Я очень рад за тебя!", "Ты большой молодец! Я горжусь тобой."],
        ),
    }
    _KB = None
    _EMOTION_KB = None
    _UNKNOWN_REPLIES = [
        "Я не знаю. Мои знания очень ограничены.",
        "К сожалению, я этого не знаю. Давай поговорим о чём-нибудь простом.",
        "Я не могу ответить на этот вопрос. Но я умею считать, переводить слова и поддерживать разговор.",
        "Я маленькая модель и не знаю этого. Могу ответить на простые вопросы.",
    ]
    _UNKNOWN_ROOTS = (
        "квантов", "темная материя", "темной материи", "черная дыра", "черной дыре",
        "теория относительности", "гравитац", "днк", "вакцин", "криптовалют",
        "политик", "президент", "выбор", "погод", "курс доллар", "акци", "калори",
        "пицц", "уравнен", "площадь круга", "теорема пифагор", "смысл жизни",
        "будущее", "сериал", "футбол", "вторая мировая", "петр первый", "возрождени",
        "солнечная система", "двигатель внутреннего сгорания", "атом", "материя",
        "болезн", "депресс", "программист", "бизнес", "отпуск", "заработ", "миллион",
        "сочин", "стихотворен", "сказк", "рассказ", "космос",
    )
    _CLARIFY = {
        "что": "Уточни, пожалуйста, вопрос. Например: «что ты умеешь?» или «что такое луна?»",
        "а": "Я слушаю. Напиши вопрос или фразу целиком.",
        "ну": "Я слушаю. Напиши вопрос или фразу целиком.",
        "что ты": "Я Минио — языковая модель. Умею считать, переводить слова и отвечать на простые вопросы.",
        "ты что": "Я Минио — языковая модель. Умею считать, переводить слова и отвечать на простые вопросы.",
        "кто": "Я Минио. А если ты спрашиваешь о ком-то другом, уточни вопрос.",
        "как": "Уточни вопрос: «как дела?», «как тебя зовут?» или «как по-английски кошка?»",
    }
    # Постоянные ответы о себе: в длинном контексте сеть может перепутать имя
    # собеседника со своим, поэтому эти вопросы отвечаются детерминированно.
    _IDENTITY = {
        "кто ты": "Я Минио — маленькая языковая модель. Я живу на твоём компьютере.",
        "ты кто": "Я Минио — маленькая языковая модель. Я живу на твоём компьютере.",
        "кто ты такой": "Я Минио — маленькая языковая модель. Я живу на твоём компьютере.",
        "кто ты такая": "Я Минио — маленькая языковая модель. Я живу на твоём компьютере.",
        "скажи кто ты": "Я Минио — маленькая языковая модель. Я живу на твоём компьютере.",
        "как тебя зовут": "Меня зовут Минио.",
        "как твое имя": "Меня зовут Минио.",
        "тебя как зовут": "Меня зовут Минио.",
        "как тебя называть": "Зови меня Минио.",
        "что ты умеешь": "Я умею считать, переводить слова и фразы на разные языки, искать короткие ответы в интернете, запоминать имя и факты о тебе и поддерживать разговор.",
        "что ты можешь": "Я умею считать, переводить слова и фразы на разные языки, искать короткие ответы в интернете, запоминать имя и факты о тебе и поддерживать разговор.",
        "чем ты можешь помочь": "Я умею считать, переводить слова и фразы на разные языки, искать короткие ответы в интернете, запоминать имя и факты о тебе и поддерживать разговор.",
        "расскажи что ты умеешь": "Я умею считать, переводить слова и фразы на разные языки, искать короткие ответы в интернете, запоминать имя и факты о тебе и поддерживать разговор.",
        "сколько тебе лет": "Я совсем молодой: меня недавно обучили.",
        "а сколько тебе лет": "Я совсем молодой: меня недавно обучили.",
        "кто тебя создал": "Меня создал пользователь на этом компьютере. Я локальная модель.",
        "кто твой создатель": "Меня создал пользователь на этом компьютере. Я локальная модель.",
        "ты робот": "Я искусственный интеллект. Пока маленькая модель, но учусь.",
        "ты человек": "Нет, я искусственный интеллект. Я Минио, языковая модель.",
        "ты бот": "Я Минио, локальная языковая модель. Не человек, но стараюсь помочь.",
        "ты нейросеть": "Да, я нейросеть. Меня зовут Минио.",
    }

    # Короткие реплики «я <слово>», где <слово> — не имя, а обычный ответ.
    # Нужны, чтобы «я устал», «я думаю», «я рад» не превращали пользователя в «Устал>».
    _NAME_LEAD_RE = re.compile(
        r"^(?:(?:нет|не|ой|ой-ой|да|ну|а|ладно|хорошо|погоди|подожди|стоп|"
        r"кстати|теперь|привет|слушай|значит|давай|вообще|так|просто)"
        r"\b[\s,!.:;-]*)+",
        re.IGNORECASE,
    )
    _NAME_TRIGGER_RE = re.compile(
        r"^(?:меня\s+зовут|мо[её]\s+имя|зови\s+меня|можешь\s+звать\s+меня|"
        r"можешь\s+называть\s+меня|можно\s+называть\s+меня|можно\s+звать\s+меня|"
        r"называй\s+меня|зови\s+просто)\s+(.+)$",
        re.IGNORECASE,
    )
    _NAME_TAIL_STOP = {"пожалуйста", "давай", "ладно", "ок", "окей", "спасибо", "пожалуй", "плиз"}
    _NOT_NAMES = {
        "думаю", "устал", "устала", "рад", "рада", "злой", "злая", "сердит", "сердита",
        "счастлив", "счастлива", "грустно", "весело", "скучно", "страшно", "тревожно",
        "одинок", "одинока", "боюсь", "волнуюсь", "переживаю", "нервничаю", "плачу",
        "хочу", "могу", "знаю", "не", "тут", "здесь", "дома", "готов", "готова",
        "тоже", "нормально", "хорошо", "плохо", "согласен", "согласна", "против",
        "за", "это", "всё", "все", "просто", "уже", "ещё", "еще", "опять", "снова",
        "занят", "занята", "свободен", "свободна", "новичок", "новичок", "человек",
        "робот", "бот", "нейросеть", "ии", "студент", "студентка", "школьник",
        "программист", "программистка", "разработчик", "пользователь", "гость",
        "попробую", "постараюсь", "понял", "поняла", "слышу", "вижу", "помню", "забыл",
    }

    @staticmethod
    def _norm_q(line):
        s = line.strip().lower().replace("ё", "е")
        s = re.sub(r"[^a-zа-я0-9\s]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    @classmethod
    def _build_kb(cls):
        kb = {}
        for gen, city in cls._CAPITALS:
            g = cls._norm_q(gen)
            ans = f"Столица {gen} — {city}."
            for pat in (
                "какая столица {g}", "столица {g}", "назови столицу {g}",
                "столица {g} это какой город", "какой город является столицей {g}",
                "какой город столица {g}", "какая столица у {g}", "столица у {g}",
            ):
                kb[pat.format(g=g)] = ans
        for qs, ans in cls._FACTS:
            for q in qs:
                kb[cls._norm_q(q)] = ans
        kb.update(cls._LISTS)
        return kb

    @classmethod
    def _build_emotion_kb(cls):
        kb = {}
        for replies in cls._EMOTIONS.values():
            for phrase in replies[0]:
                kb[cls._norm_q(phrase)] = replies[1]
        return kb

    def emotion_answer(self, line):
        """Поддержка на частые эмоциональные фразы: модель может перепутать настроение."""
        if self.mode != "dialog":
            return None
        key = self._norm_q(line)
        if not key:
            return None
        if self._EMOTION_KB is None:
            type(self)._EMOTION_KB = self._build_emotion_kb()
        replies = self._EMOTION_KB.get(key)
        if replies is None:
            return None
        return self.rng.choice(replies)

    def facts_answer(self, line):
        """Exact answers for capitals, simple facts and lists known by the corpus."""
        if self.mode != "dialog":
            return None
        key = self._norm_q(line)
        if not key:
            return None
        if self._KB is None:
            type(self)._KB = self._build_kb()
        ans = self._KB.get(key)
        if ans is not None:
            if key.startswith(("какая столица", "столица", "назови столицу", "какой город")):
                for gen, city in self._CAPITALS:
                    if key.endswith(self._norm_q(gen)):
                        self.last_capital = (self._norm_q(gen), ans)
                        break
            return ans
        # follow-up like "а Японии?" / "а Япония?" / "а Китай?" after a capital question
        tail = key[2:].strip() if key.startswith("а ") else key
        if tail and (self.last_capital or len(tail.split()) <= 2):
            for gen, city in self._CAPITALS:
                g = self._norm_q(gen)
                stem = g[:4] if len(g) >= 4 else g
                if tail == g or (len(tail) >= 4 and tail.startswith(stem)):
                    self.last_capital = (g, f"Столица {gen} — {city}.")
                    return self.last_capital[1]
        # «Где ты живёшь?», «Ты меня понимаешь?», «Ты тут?» — постоянные ответы о себе.
        if re.search(
            r"\bгде\s+(?:ты|вы)\s+жив(?:ешь|ете)|\b(?:ты|вы)\s+где\s+жив(?:ешь|ете)|"
            r"\bгде\s+(?:твой|ваш)\s+дом|\bоткуда\s+(?:ты|вы)\b",
            key,
        ):
            return "Я живу на твоём компьютере. Иногда я ищу ответы в интернете."
        if re.search(
            r"\b(?:ты|вы)\s+меня\s+(?:понимаешь|понимаете|слышишь|слышите)|"
            r"\b(?:ты|вы)\s+(?:понимаешь|понимаете)\s+меня|"
            r"\b(?:ты|вы)\s+тут\b|\b(?:ты|вы)\s+здесь\b",
            key,
        ):
            return str(self.rng.choice([
                "Я здесь и слушаю тебя. Если что-то не так — переформулируй, пожалуйста.",
                "Да, я тебя слышу. Расскажи подробнее.",
                "Я тут. Чем могу помочь?",
            ]))
        if re.search(
            r"\bпомоги(?:те)?(?:\s+мне)?\b|\bпомочь\s+мне\b|"
            r"\b(?:можешь|можете|можно|не\s+могли\s+бы\s+вы)\b.*\bпомочь\b|"
            r"\bнужна\s+(?:твоя\s+|ваша\s+)?помощь\b",
            key,
        ):
            return str(self.rng.choice([
                "Конечно, я помогу. Напиши, что нужно сделать.",
                "Да, конечно! Расскажи, с чем помочь.",
                "Я готов помочь. Опиши задачу, пожалуйста.",
            ]))
        if re.search(r"^(?:какая\s+(?:сейчас\s+|сегодня\s+)?погода|погода\s+(?:сегодня|завтра|сейчас|в|на)|прогноз\s+погоды|"
                     r"какая\s+погода|что\s+с\s+погодой)\b", key):
            return "Уточни город, например: «погода в Москве» или «погода в Лондоне завтра»."
        key = self._norm_q(line)
        if key in self._JOKE_TRIGGERS:
            return self.rng.choice(self._JOKES)
        if key in self._INTERESTING_TRIGGERS:
            return self.rng.choice(self._INTERESTING)
        # Незнакомые темы теперь ищутся в интернете (web_answer) — см. net_skills.py.
        return None

    def clarify_answer(self, line):
        """Ответы на слишком короткие/неполные реплики, чтобы модель не выдумывала числа."""
        if self.mode != "dialog":
            return None
        key = self._norm_q(line)
        if not key:
            return None
        ans = self._CLARIFY.get(key)
        if ans is None:
            ans = self._IDENTITY.get(key)
        return ans

    def rude_answer(self, line):
        """Спокойный ответ на мат или оскорбление вместо подражания грубости."""
        if self.mode != "dialog":
            return None
        low = line.strip().lower().replace("ё", "е")
        if self._PROFANITY_RE.search(low) or self._INSULT_RE.search(low):
            return str(self.rng.choice(self._RUDE_REPLIES))
        return None

    def _save_profile(self):
        net.save_memory(self.profile)

    @staticmethod
    def _age_phrase(n):
        n = abs(int(n))
        if 11 <= n % 100 <= 14:
            return f"{n} лет"
        if n % 10 == 1:
            return f"{n} год"
        if n % 10 in (2, 3, 4):
            return f"{n} года"
        return f"{n} лет"

    def _add_fact(self, kind, text, single=True):
        """Сохранить факт о пользователе в долгую память (chat_memory.json)."""
        text = text.strip(" .,!?;:")
        if not text:
            return None
        facts = self.profile.setdefault("facts", [])
        if single:
            facts = [f for f in facts if f.get("kind") != kind]
            facts.append({"kind": kind, "text": text})
        else:
            if not any(f.get("kind") == kind and f.get("text") == text for f in facts):
                facts.append({"kind": kind, "text": text})
        self.profile["facts"] = facts[-40:]
        self._save_profile()
        return text

    def _facts_of(self, kind):
        out = []
        for f in self.profile.get("facts", []):
            k = f.get("kind", "")
            if k == kind or (kind.endswith("*") and k.startswith(kind[:-1])):
                if f.get("text"):
                    out.append(f["text"])
        return out

    @staticmethod
    def _sentences(values):
        return " ".join(v[:1].upper() + v[1:] + ("" if v.endswith((".", "!", "?")) else ".") for v in values)

    def _memory_summary(self):
        """Связный рассказ о том, что бот помнит о пользователе."""
        parts = []
        nm = self.user_name or self.profile.get("name")
        if nm:
            parts.append(f"Тебя зовут {nm}.")
        facts = self._facts_of("*")
        if facts:
            parts.append(self._sentences(facts))
        if self.remembered_number is not None:
            parts.append(f"Ты просил запомнить число {self.remembered_number}.")
        if not parts:
            return "Я пока мало о тебе знаю. Расскажи, как тебя зовут и что ты любишь."
        return " ".join(parts)

    def memory_answer(self, line):
        """Долгая память: имя, факты о пользователе, запомненное число."""
        if self.mode != "dialog":
            return None
        low = line.strip().lower().replace("ё", "е")
        orig = line.strip()
        name = None
        cleaned = self._NAME_LEAD_RE.sub("", orig).strip()
        cleaned = re.sub(
            r"^(?:запомни|запиши|сохрани)(?:\s*,?\s*что)?\s+", "", cleaned, flags=re.IGNORECASE
        ).strip()

        def _parse_name(raw):
            raw = raw.strip(" \t.,!?:;\"'«»")
            raw = re.sub(r"\s+", " ", raw)
            raw = re.sub(r"^(?:просто|можно\s+просто)\s+", "", raw, flags=re.IGNORECASE)
            words = raw.split(" ")
            while len(words) > 1 and words[-1].lower().strip(".,!?") in self._NAME_TAIL_STOP:
                words.pop()
            if not (1 <= len(words) <= 3):
                return None
            out_words = []
            for w in words:
                if not re.fullmatch(r"[A-Za-zА-ЯЁа-яё][A-Za-zА-ЯЁа-яё-]{0,29}", w):
                    return None
                if w.islower() or w.isupper() or (w[0].isupper() and w[1:].islower()):
                    w = w[:1].upper() + w[1:].lower()
                else:
                    w = w[:1].upper() + w[1:]
                out_words.append(w)
            if out_words[0].lower() in self._NOT_NAMES:
                return None
            return " ".join(out_words)

        # «меня зовут Андрей», «нет, зови меня Эль Батчо», «можешь звать меня Катя»,
        # «моё имя Оля», «зови меня ЭльБатчо», «запомни, что меня зовут Андрей»
        m = self._NAME_TRIGGER_RE.match(cleaned)
        if m:
            name = _parse_name(m.group(1))
        if name is None:
            m = re.match(r"^меня\s+(.+?)\s+зовут\b", cleaned, flags=re.IGNORECASE)
            if m:
                name = _parse_name(m.group(1))
        if name is None:
            # «я — Андрей», «я: Андрей» (только с явным тире/двоеточием, чтобы не ловить «я думаю»)
            m = re.match(
                r"^я\s*(?:—|-|–|:)\s*([А-ЯЁA-Z][а-яёa-z-]{1,29}"
                r"(?:\s+[А-ЯЁA-Z][а-яёa-z-]{1,29}){0,2})\b",
                cleaned,
            )
            if m:
                name = _parse_name(m.group(1))
        if name is None:
            # Короткая реплика «А я Minion» / «Я Андрей»: только имя и ничего больше.
            m = re.match(
                r"^(?:а\s+)?я\s+([A-Za-zА-ЯЁ][A-Za-zА-Яа-яЁё-]{1,29})\s*[.!]?$",
                cleaned,
                flags=re.IGNORECASE,
            )
            if m and m.group(1).lower() not in self._NOT_NAMES:
                name = _parse_name(m.group(1))
        if name is not None:
            old = self.user_name or self.profile.get("name")
            self.user_name = name
            self.profile["name"] = name
            self._save_profile()
            if old and old != name:
                return f"Хорошо, теперь я буду звать тебя {name}."
            if old == name:
                return f"Помню, тебя зовут {name}."
            return f"Приятно познакомиться, {name}!"
        if re.search(r"как\s+меня\s+зовут|мое\s+имя|ты\s+помнишь\s+мое\s+имя|как\s+мое\s+имя", low):
            nm = self.user_name or self.profile.get("name")
            if nm:
                return f"Тебя зовут {nm}."
            return "Я пока не знаю твоего имени. Как тебя зовут?"
        m = re.match(r"^(?:запомни|запиши|сохрани)\s+(?:число\s+|цифру\s+)?(-?\d+)\b", low)
        if m:
            self.remembered_number = m.group(1)
            return f"Хорошо, я запомнил число {self.remembered_number}."
        if re.search(r"какое\s+число\s+(?:я\s+)?(?:просил\s+|сказал\s+)?запомнить|какое\s+число\s+ты\s+запомнил|назови\s+число.*запомнить", low):
            if self.remembered_number is not None:
                return f"Ты просил запомнить число {self.remembered_number}."
            return "Ты ещё не просил меня запомнить число."

        # --- забыть всё о пользователе ---
        if re.search(
            r"^(?:забудь\s+(?:обо\s+мне|всё|все|меня|что\s+я\s+говорил)|"
            r"очисти\s+память|сотри\s+память|удали\s+(?:мои\s+)?данные|забудь\s+всю\s+память)\b",
            low,
        ):
            self.profile = {"name": None, "facts": []}
            self.user_name = None
            self.remembered_number = None
            self._save_profile()
            return "Хорошо, я забыл всё, что ты мне рассказывал."

        # --- вопросы о том, что бот помнит ---
        if re.search(
            r"что\s+ты\s+(?:обо\s+мне\s+знаешь|знаешь\s+обо\s+мне|помнишь\s+обо\s+мне|"
            r"помнишь\s+про\s+меня|знаешь\s+про\s+меня)|расскажи\s+(?:мне\s+)?обо\s+мне|"
            r"что\s+я\s+(?:тебе\s+)?рассказывал|что\s+ты\s+(?:обо\s+мне\s+)?помнишь|"
            r"что\s+ты\s+запомнил(?:\s+обо\s+мне)?",
            low,
        ):
            return self._memory_summary()
        if re.search(r"что\s+я\s+(?:не\s+люблю|ненавижу)|что\s+мне\s+не\s+нравится", low):
            vals = self._facts_of("hate")
            return self._sentences(vals) if vals else "Ты не рассказывал, что тебе не нравится."
        if re.search(r"что\s+я\s+(?:люблю|обожаю)|что\s+мне\s+нравится|что\s+я\s+предпочитаю", low):
            vals = self._facts_of("love")
            if vals:
                return self._sentences(vals)
            fav = self._facts_of("favorite*")
            if fav:
                return self._sentences(fav)
            return "Ты пока не рассказывал, что тебе нравится."
        if re.search(r"где\s+я\s+живу|откуда\s+я", low):
            vals = self._facts_of("live")
            return self._sentences(vals) if vals else "Ты не рассказывал, где живёшь."
        if re.search(r"сколько\s+мне\s+лет|сколько\s+мне\s+годов", low):
            vals = self._facts_of("age")
            return self._sentences(vals) if vals else "Ты не говорил, сколько тебе лет."
        if re.search(r"что\s+у\s+меня\s+есть", low):
            vals = self._facts_of("have")
            return self._sentences(vals) if vals else "Ты не рассказывал, что у тебя есть."
        if re.search(r"кем\s+я\s+работаю|где\s+я\s+работаю", low):
            vals = self._facts_of("work")
            return self._sentences(vals) if vals else "Ты не рассказывал о своей работе."
        if re.search(r"где\s+я\s+учусь|что\s+я\s+изучаю", low):
            vals = self._facts_of("study")
            return self._sentences(vals) if vals else "Ты не рассказывал, где учишься."
        m = re.match(
            r"^(?:какой|какая|какое|какие)\s+(?:(?:у\s+меня|мой|моя|моё|мое|мои)\s+)?"
            r"любим(?:ый|ая|ое|ые)\s+([A-Za-zА-Яа-яЁё-]+)",
            low,
        )
        if m:
            thing = m.group(1)
            vals = self._facts_of(f"favorite:{thing}")
            if vals:
                return self._sentences(vals)
            return f"Ты не говорил, какой у тебя любимый {thing}."
        if re.match(r"^(?:какой|какая|какое|какие)\b", low) and "любим" in low:
            vals = self._facts_of("favorite*")
            if vals:
                return self._sentences(vals)
            return "Ты пока не рассказывал о своих любимых вещах."

        # --- новые факты о пользователе ---
        if re.match(r"^я\s+тебя\s+(?:очень\s+|правда\s+)?люблю\b", low):
            return "И я тебя люблю! Мне очень приятно."
        m = re.match(r"^я\s+(?:не\s+люблю|ненавижу|терпеть\s+не\s+могу)\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("hate", f"ты не любишь {val}", single=False)
                return f"Понял, ты не любишь {val}."
        m = re.match(r"^я\s+(?:очень\s+|правда\s+)?(?:люблю|обожаю)\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val.lower() in ("тебя", "тебе"):
                return "И я тебя люблю! Мне очень приятно."
            if val and len(val) <= 80:
                self._add_fact("love", f"ты любишь {val}", single=False)
                return f"Хорошо, запомнил: ты любишь {val}."
        m = re.match(r"^мне\s+(?:очень\s+|правда\s+)?нравится\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("love", f"тебе нравится {val}", single=False)
                return f"Хорошо, запомнил: тебе нравится {val}."
        m = re.match(r"^я\s+(?:сейчас\s+)?живу\s+в\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("live", f"ты живёшь в {val}", single=True)
                return f"Запомнил: ты живёшь в {val}."
        m = re.match(r"^мне\s+(\d{1,3})\s*(?:лет|года|годика|год)\b", low)
        if m:
            phrase = self._age_phrase(int(m.group(1)))
            self._add_fact("age", f"тебе {phrase}", single=True)
            return f"Запомнил: тебе {phrase}."
        m = re.match(r"^у\s+меня\s+есть\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("have", f"у тебя есть {val}", single=False)
                return f"Хорошо, запомнил: у тебя есть {val}."
        m = re.match(r"^я\s+работаю\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("work", f"ты работаешь {val}", single=True)
                return f"Понял, ты работаешь {val}."
        m = re.match(r"^я\s+(?:учусь|обучаюсь)\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and len(val) <= 80:
                self._add_fact("study", f"ты учишься {val}", single=True)
                return f"Понял, ты учишься {val}."
        m = re.match(
            r"^(?:мой|моя|моё|мое)\s+любим(?:ый|ая|ое)\s+([A-Za-zА-Яа-яЁё-]+)\s*[—\-–:]\s*(.+)$",
            orig,
            flags=re.IGNORECASE,
        )
        if m:
            thing = m.group(1).lower().replace("ё", "е")
            val = m.group(2).strip(" .,!?;:")
            if val and len(val) <= 80:
                text = f"твой любимый {thing} — {val}"
                self._add_fact(f"favorite:{thing}", text, single=True)
                return f"Запомнил: твой любимый {thing} — {val}."

        # --- произвольная заметка: «запомни, что ...» ---
        m = re.match(r"^(?:запомни|запиши|сохрани)(?:\s*,?\s*что)?\s*[:,]?\s+(.+)$", orig, flags=re.IGNORECASE)
        if m:
            val = m.group(1).strip(" .,!?;:")
            if val and not re.match(r"^(?:число|цифру)?\s*-?\d+\b", val):
                self._add_fact("note", f"ты просил запомнить: {val}", single=False)
                return f"Хорошо, запомнил: {val}."
        return None

    # -- main loop ----------------------------------------------------------
    def handle_dialog_line(self, line, echo_user=False):
        """Один ход диалога: префиксы 1:n/1:x/2:n, фото, иначе обычный ответ."""
        line = (line or "").strip()
        if not line:
            return
        # «а как кошка?» переводится с прошлого направления, только если
        # предыдущая реплика пользователя была именно переводом.
        self._allow_followup = bool(getattr(self, "_translated_this_turn", False))
        self._translated_this_turn = False

        # 0) Запросы на генерацию картинок: функция удалена вместе с SD-Turbo и сервисом.
        if self._NO_IMAGE_RE.match(line):
            print(f"Минио> {self._NO_IMAGE_REPLY}")
            return

        # 1) Префиксы режимов: 1:n / 1:x / 2:n (латинские или похожие кириллические буквы).
        pm = self._MODE_PREFIX_RE.match(line)
        if pm:
            sub = pm.group(2).lower()
            sub = {"х": "x", "н": "n"}.get(sub, sub)
            mode = f"{pm.group(1)}:{sub}"
            if mode in self._VALID_MODES:
                self._handle_mode_prefix(mode, pm.group(3), line, echo_user=echo_user)
                return

        # 2) Есть прикреплённое фото и сообщение — вопрос о нём.
        if self.pending_image and self._looks_like_photo_question(line):
            self._handle_pending_photo_question(line, echo_user=echo_user)
            return

        # 3) Строка — путь к существующему изображению: описать и прикрепить.
        if len(line) <= 400:
            img_path = self._existing_image_arg(line, require_image_ext=False)
            if img_path and img_path.lower().endswith(self._IMG_EXT):
                self.pending_image = img_path
                self._photo_turn(img_path, "", "ru", echo_user=echo_user, echo_line=line, after_note=False)
                return

        self._normal_answer(line, echo_user=echo_user)

    def run(self):
        if self.args.ask:
            self.ask_settings()
        self.banner()
        if self.args.prompt:
            if self.mode == "dialog":
                self.handle_dialog_line(self.args.prompt, echo_user=True)
            else:
                self.add_history(self.args.prompt)
                sys.stdout.write(self.args.prompt)
                sys.stdout.flush()
                self.generate()
            if self.args.once:
                return
        while True:
            try:
                line = input(f"\n{self.user_label()}> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not line.strip():
                continue
            if line.lstrip().startswith("/"):
                if not self.handle_command(line):
                    return
                continue
            if self.mode == "dialog":
                self.handle_dialog_line(line)
            else:
                self.add_history(line + "\n")
                try:
                    self.generate()
                except KeyboardInterrupt:
                    print("\n[генерация прервана]")


def main(argv=None):
    p = argparse.ArgumentParser(description="Minio AI chat console")
    p.add_argument("--prompt", "-p", type=str, default="", help="начальный текст/запрос")
    p.add_argument("--tokens", "-n", type=int, default=200, help="сколько символов сгенерировать (default 200)")
    p.add_argument("--temperature", "-t", type=float, default=0.6, help="температура (default 0.6)")
    p.add_argument("--top-k", "-k", type=int, default=20, help="top-k (0 = выкл., default 20)")
    p.add_argument("--ctx", type=int, default=0, help="контекст в символах (default = block модели)")
    p.add_argument("--seed", type=int, default=None, help="seed генератора")
    p.add_argument("--ask", action="store_true", help="спросить настройки при запуске")
    p.add_argument("--once", action="store_true", help="сгенерировать по --prompt и выйти")
    p.add_argument("--model", type=str, default="", help="путь к чекпоинту (default out_chat/minio.npz, иначе out/minio.npz)")
    p.add_argument("--mode", type=str, default="auto", choices=["auto", "dialog", "cont"], help="режим: dialog (чат), cont (продолжение текста), auto")
    args = p.parse_args(argv)
    if args.once and not args.prompt:
        p.error("--once требует --prompt")
    Chat(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
