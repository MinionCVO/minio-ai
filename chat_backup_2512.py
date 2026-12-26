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
import json
import math
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pylib"))

import numpy as np  # noqa: E402
import minio  # noqa: E402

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
        self.user_name = None
        self.last_capital = None  # (genitive country, answer)
        self.remembered_number = None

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
        self.history = []
        self.last_translate = None
        self.user_name = None
        self.last_capital = None
        self.remembered_number = None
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
            "Просто напиши сообщение и нажми Enter.\n"
            "Имя пользователя обновляется сам: скажи «меня зовут Андрей» — и приглашение станет «Андрей>».\n"
            "Токены, температура и top-k уже подобраны автоматически, выбирать их при запуске не нужно.\n"
        )

    def handle_command(self, line):
        parts = line.strip()[1:].split()
        if not parts:
            return True
        cmd = parts[0].lower()
        rest = parts[1:]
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
        else:
            print("Режим: продолжение текста (модель не обучена как чат-ассистент).")
        print("Команды: /help, /reset, /exit")
        print("=" * 64)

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

    def translate_answer(self, line):
        """Exact dictionary translation; remembers direction for follow-ups like 'а как кошка?'."""
        if self.mode != "dialog":
            return None
        low = line.strip().lower().replace("ё", "е")
        words = re.findall(r"[a-zа-я]+", low)
        if not words:
            return None
        quoted = re.findall(r"[«\"']([^»\"']+)[»\"']", low)
        quoted_words = []
        for q in quoted:
            quoted_words.extend(re.findall(r"[a-zа-я]+", q))
        content = [w for w in words if w not in self._TR_STOP]
        candidates = quoted_words + [w for w in content if w not in quoted_words]
        if not candidates:
            return None
        to_en = "английск" in low
        to_ru = "русск" in low
        if to_en and not to_ru:
            direction = "en"
        elif to_ru and not to_en:
            direction = "ru"
        elif "переведи" in low or "перевести" in low:
            direction = self.last_translate or "auto"
        elif self.last_translate and len(words) <= 6:
            # short follow-up without an explicit language: use previous direction
            direction = self.last_translate
        else:
            return None
        explicit = to_en or to_ru

        def lookup_en():
            for w in candidates:
                if w in self._RU_EN:
                    self.last_translate = "en"
                    return f"{self._RU_EN[w].capitalize()}."
            return None

        def lookup_ru():
            phrases = [re.sub(r"\s+", " ", q).strip() for q in quoted]
            phrases += [" ".join(candidates), " ".join(candidates[:2])]
            for ph in phrases:
                if ph in self._EN_RU:
                    self.last_translate = "ru"
                    return f"{self._EN_RU[ph].capitalize()}."
            for w in candidates:
                if w in self._EN_RU:
                    self.last_translate = "ru"
                    return f"{self._EN_RU[w].capitalize()}."
            return None

        if direction == "en":
            ans = lookup_en()
            if ans is None and not explicit:
                ans = lookup_ru()
            return ans
        if direction == "ru":
            ans = lookup_ru()
            if ans is None and not explicit:
                ans = lookup_en()
            return ans
        # auto for bare "переведи ..."
        ans = lookup_en()
        if ans is None:
            ans = lookup_ru()
        return ans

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
                             "расскажи интересный факт", "расскажи факт"}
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
        "что ты умеешь": "Я умею считать, отвечать на простые вопросы, переводить слова и поддерживать разговор.",
        "что ты можешь": "Я умею считать, отвечать на простые вопросы, переводить слова и поддерживать разговор.",
        "чем ты можешь помочь": "Я умею считать, отвечать на простые вопросы, переводить слова и поддерживать разговор.",
        "расскажи что ты умеешь": "Я умею считать, отвечать на простые вопросы, переводить слова и поддерживать разговор.",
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
        if key in self._JOKE_TRIGGERS:
            return self.rng.choice(self._JOKES)
        if key in self._INTERESTING_TRIGGERS:
            return self.rng.choice(self._INTERESTING)
        # незнакомые темы из корпуса («расскажи квантовую физику» и т.п.) —
        # честно признаёмся, что не знаем, вместо случайного ответа модели
        if any(root in key for root in self._UNKNOWN_ROOTS):
            return self.rng.choice(self._UNKNOWN_REPLIES)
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

    def memory_answer(self, line):
        """Долгая память: имя пользователя (обновляется из его слов) и запомненное число."""
        if self.mode != "dialog":
            return None
        low = line.strip().lower().replace("ё", "е")
        orig = line.strip()
        name = None
        cleaned = self._NAME_LEAD_RE.sub("", orig).strip()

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
        # «моё имя Оля», «зови меня ЭльБатчо»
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
            old = self.user_name
            self.user_name = name
            if old and old != name:
                return f"Хорошо, теперь я буду звать тебя {name}."
            return f"Приятно познакомиться, {name}!"
        if re.search(r"как\s+меня\s+зовут|мое\s+имя|ты\s+помнишь\s+мое\s+имя|как\s+мое\s+имя", low):
            if self.user_name:
                return f"Тебя зовут {self.user_name}."
            return "Я пока не знаю твоего имени. Как тебя зовут?"
        m = re.match(r"^(?:запомни|запиши|сохрани)\s+(?:число\s+|цифру\s+)?(-?\d+)\b", low)
        if m:
            self.remembered_number = m.group(1)
            return f"Хорошо, я запомнил число {self.remembered_number}."
        if re.search(r"какое\s+число\s+(?:я\s+)?(?:просил\s+|сказал\s+)?запомнить|какое\s+число\s+ты\s+запомнил|назови\s+число.*запомнить", low):
            if self.remembered_number is not None:
                return f"Ты просил запомнить число {self.remembered_number}."
            return "Ты ещё не просил меня запомнить число."
        return None

    # -- main loop ----------------------------------------------------------
    def run(self):
        if self.args.ask:
            self.ask_settings()
        self.banner()
        if self.args.prompt:
            if self.mode == "dialog":
                ans = self.math_answer(self.args.prompt)
                if ans is None:
                    ans = self.translate_answer(self.args.prompt)
                if ans is None:
                    ans = self.facts_answer(self.args.prompt)
                if ans is None:
                    ans = self.clarify_answer(self.args.prompt)
                if ans is None:
                    ans = self.rude_answer(self.args.prompt)
                if ans is None:
                    ans = self.emotion_answer(self.args.prompt)
                if ans is None:
                    ans = self.memory_answer(self.args.prompt)
                if ans is not None:
                    label = self.user_label()
                    sys.stdout.write(f"{label}> " + self.args.prompt.strip() + "\nМинио> " + ans + "\n")
                    self.add_history(f"> {self.args.prompt.strip()}\n< {ans}\n")
                    if self.args.once:
                        return
                else:
                    self.add_history("> " + self.args.prompt.strip() + "\n<")
                    sys.stdout.write(f"{self.user_label()}> " + self.args.prompt.strip() + "\nМинио> ")
                    sys.stdout.flush()
                    self.generate()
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
                ans = self.math_answer(line)
                if ans is None:
                    ans = self.translate_answer(line)
                if ans is None:
                    ans = self.facts_answer(line)
                if ans is None:
                    ans = self.clarify_answer(line)
                if ans is None:
                    ans = self.rude_answer(line)
                if ans is None:
                    ans = self.emotion_answer(line)
                if ans is None:
                    ans = self.memory_answer(line)
                if ans is not None:
                    print(f"Минио> {ans}")
                    self.add_history(f"> {line.strip()}\n< {ans}\n")
                    continue
                self.add_history("> " + line.strip() + "\n<")
                sys.stdout.write("Минио> ")
                sys.stdout.flush()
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
