# -*- coding: utf-8 -*-
"""Сетевые навыки и долгая память для chat.py (Minio AI).

Модуль не трогает веса нейросети: он даёт чату то, чего нет в 88M-модели:
  * определение языка и онлайн-перевод (Google gtx, запасной — MyMemory);
  * поиск коротких энциклопедических ответов (DuckDuckGo Instant Answer);
  * постоянную память о пользователе в chat_memory.json.

Все сетевые вызовы с коротким таймаутом и кэшем: без интернета чат просто
продолжает работать на локальных навыках и модели.
"""
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_CACHE_PATH = os.path.join(HERE, "web_cache.json")
MEMORY_PATH = os.path.join(HERE, "chat_memory.json")

_UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
    )
}
_TIMEOUT = 6
_CACHE = {}
_WEB_CACHE = None
_LAST_FAIL = {}  # хост -> время последней ошибки (кулдаун отдельно по каждому сервису)
_FAIL_COOLDOWN = 3.0


# ---------------------------------------------------------------------------
# HTTP / кэш
# ---------------------------------------------------------------------------
def http_get(url, timeout=_TIMEOUT, cache_key=None, headers=None):
    """GET -> str. При сетевой ошибке бросает исключение (его ловят вызывающие)."""
    key = cache_key or url
    if key in _CACHE:
        return _CACHE[key]
    host = urllib.parse.urlsplit(url).netloc
    if time.time() - _LAST_FAIL.get(host, 0.0) < _FAIL_COOLDOWN:
        raise OSError("network temporarily unavailable")
    try:
        hdrs = dict(_UA)
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
        _CACHE[key] = text
        return text
    except Exception:
        _LAST_FAIL[host] = time.time()
        raise


def http_post(url, fields, timeout=_TIMEOUT, headers=None, cache_key=None):
    """POST (application/x-www-form-urlencoded) -> str с тем же кулдауном по хосту."""
    key = cache_key or (url + "?" + urllib.parse.urlencode(fields))
    if key in _CACHE:
        return _CACHE[key]
    host = urllib.parse.urlsplit(url).netloc
    if time.time() - _LAST_FAIL.get(host, 0.0) < _FAIL_COOLDOWN:
        raise OSError("network temporarily unavailable")
    try:
        hdrs = dict(_UA)
        hdrs["Content-Type"] = "application/x-www-form-urlencoded"
        hdrs.setdefault("Referer", url)
        if headers:
            hdrs.update(headers)
        data = urllib.parse.urlencode(fields).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
        _CACHE[key] = text
        return text
    except Exception:
        _LAST_FAIL[host] = time.time()
        raise


# ---------------------------------------------------------------------------
# Языки: названия, определение, перевод
# ---------------------------------------------------------------------------
# Ключи — основы слов, которые могут встретиться в вопросе («по-английски»,
# «на немецкий», "in French", "to Spanish" и т.п.).
LANG_NAMES = {
    "английск": "en", "англ": "en", "english": "en",
    "русск": "ru", "рус": "ru", "russian": "ru",
    "немецк": "de", "german": "de", "deutsch": "de",
    "французск": "fr", "french": "fr", "francais": "fr", "français": "fr",
    "испанск": "es", "spanish": "es", "espanol": "es", "español": "es",
    "итальянск": "it", "итал": "it", "italian": "it",
    "португальск": "pt", "portuguese": "pt", "portugues": "pt",
    "польск": "pl", "polish": "pl",
    "украинск": "uk", "ukrainian": "uk",
    "белорусск": "be", "belarusian": "be",
    "турецк": "tr", "turkish": "tr",
    "китайск": "zh-CN", "китай": "zh-CN", "chinese": "zh-CN",
    "японск": "ja", "japanese": "ja",
    "корейск": "ko", "korean": "ko",
    "арабск": "ar", "arabic": "ar",
    "хинди": "hi", "hindi": "hi",
    "нидерландск": "nl", "голландск": "nl", "dutch": "nl",
    "шведск": "sv", "swedish": "sv",
    "чешск": "cs", "czech": "cs",
    "греческ": "el", "greek": "el",
    "иврит": "he", "hebrew": "he",
    "казахск": "kk", "kazakh": "kk",
    "грузинск": "ka", "georgian": "ka",
    "армянск": "hy", "armenian": "hy",
    "финск": "fi", "finnish": "fi",
    "норвежск": "no", "norwegian": "no",
    "датск": "da", "danish": "da",
    "венгерск": "hu", "hungarian": "hu",
    "румынск": "ro", "romanian": "ro",
    "болгарск": "bg", "bulgarian": "bg",
    "сербск": "sr", "serbian": "sr",
    "хорватск": "hr", "croatian": "hr",
    "литовск": "lt", "lithuanian": "lt",
    "латышск": "lv", "latvian": "lv",
    "эстонск": "et", "estonian": "et",
    "персидск": "fa", "фарси": "fa", "persian": "fa", "farsi": "fa",
    "узбекск": "uz", "uzbek": "uz",
    "азербайджанск": "az", "azerbaijani": "az",
    "таджикск": "tg", "киргизск": "ky", "казахск": "kk",
    "молдавск": "ro", "тайск": "th", "thai": "th",
    "вьетнамск": "vi", "vietnamese": "vi",
    "индонезийск": "id", "indonesian": "id",
    "малайск": "ms", "суахили": "sw", "латынь": "la", "латинск": "la", "latin": "la",
    "хинди": "hi", "hindi": "hi", "бенгальск": "bn", "урду": "ur",
}
# Длинные ключи проверяем раньше коротких («китайск» раньше «китай»).
LANG_KEYS_SORTED = sorted(LANG_NAMES, key=len, reverse=True)


def find_lang(text):
    """Код языка, упомянутого в тексте (например, «по-немецки» -> 'de').

    Ключ должен быть началом слова, а не случайной подстрокой:
    «грустно» не содержит упоминания русского языка, а «по-русски» — содержит.
    """
    low = text.lower().replace("ё", "е")
    words = re.findall(r"[a-zà-ÿа-я]+", low)
    # длинные ключи проверяем раньше коротких («китайск» раньше «китай»)
    for w in words:
        for key in LANG_KEYS_SORTED:
            if w.startswith(key):
                return LANG_NAMES[key]
    return None


_STOP_LATIN = {
    "en": {"the", "is", "are", "am", "was", "were", "how", "what", "who", "where",
           "when", "why", "you", "your", "i", "i'm", "my", "me", "we", "they",
           "hello", "hi", "hey", "please", "thank", "thanks", "can", "could",
           "do", "does", "did", "name", "and", "to", "of", "in", "it", "this",
           "that", "with", "for", "good", "have", "has", "not", "be", "will",
           "tell", "about", "from", "want", "know", "love", "like"},
    "de": {"der", "die", "das", "und", "ist", "wie", "was", "wer", "wo", "ich",
           "du", "nicht", "guten", "gute", "tag", "nacht", "abend", "morgen",
           "danke", "bitte", "heiße", "heisst", "geht", "gehts", "dein", "mein",
           "mir", "dir", "ein", "eine", "mit", "für", "von", "ich", "bin", "bist",
           "haben", "möchte", "kannst", "müde", "traurig", "liebe", "dich", "auf",
           "wiedersehen", "tschüss", "tschuss", "vielen", "dank", "sehr", "gut",
           "schlecht", "langweilig"},
    "fr": {"le", "la", "les", "et", "est", "comment", "quoi", "qui", "je", "tu",
           "vous", "nous", "bonjour", "bonsoir", "bonne", "nuit", "au", "revoir",
           "bientôt", "bientot", "à", "merci", "mon", "ton", "pour", "pas", "ça",
           "va", "salut", "suis", "es", "avec", "une", "un", "des",
           "m'appelle", "appelles", "t'appelles", "t'aime", "vais", "très",
           "bien", "triste", "fatigué", "fatigue", "oui", "non"},
    "es": {"el", "la", "los", "las", "y", "es", "como", "qué", "que", "quien",
           "quién", "yo", "tú", "hola", "gracias", "buenos", "buenas", "días",
           "dias", "tardes", "noches", "mi", "tu", "por", "favor", "soy", "estás",
           "estas", "estoy", "cómo", "bien", "me", "llamo", "llamas", "tal",
           "triste", "cansado", "quiero", "amo"},
    "it": {"il", "lo", "la", "e", "è", "come", "che", "chi", "io", "tu", "ciao",
           "grazie", "buongiorno", "buonasera", "buonanotte", "arrivederci",
           "presto", "mio", "tuo", "per", "sono", "stai", "bene", "mi", "chiamo",
           "favore", "triste", "stanco", "ti", "amo"},
    "pt": {"o", "a", "os", "as", "e", "é", "como", "que", "quem", "eu", "você",
           "olá", "obrigado", "bom", "dia", "meu", "seu", "estou", "bem", "tudo"},
    "pl": {"i", "jest", "jak", "co", "kto", "ja", "ty", "cześć", "dziękuję",
           "dzień", "dobry", "mój", "twój", "się", "się", "masz", "mam", "jak",
           "się", "masz"},
    "tr": {"ve", "bir", "nasıl", "ne", "kim", "ben", "sen", "merhaba",
           "teşekkür", "iyi", "günler", "adın", "benim", "senin", "var", "yok"},
    "uk": {"і", "є", "як", "що", "хто", "я", "ти", "привіт", "дякую", "добрий",
           "день", "мене", "звати", "справи", "добре"},
    "nl": {"de", "het", "een", "en", "is", "hoe", "wat", "wie", "ik", "jij",
           "hallo", "dank", "goedemorgen", "mijn", "jouw", "gaat", "het"},
    "sv": {"och", "är", "hur", "vad", "vem", "jag", "du", "hej", "tack", "god",
           "morgon", "mitt", "din", "mår", "bra"},
}

_SCRIPT_LANGS = [
    (r"[\u3040-\u30ff]", "ja"),   # хирагана/катакана
    (r"[\uac00-\ud7af]", "ko"),   # хангыль
    (r"[\u4e00-\u9fff]", "zh-CN"),
    (r"[\u0600-\u06ff]", "ar"),
    (r"[\u0590-\u05ff]", "he"),
    (r"[\u0370-\u03ff]", "el"),
    (r"[\u0900-\u097f]", "hi"),
    (r"[\u10a0-\u10ff]", "ka"),
    (r"[\u0530-\u058f]", "hy"),
]


def is_mostly_cyrillic(text):
    cyr = len(re.findall(r"[\u0400-\u04FF]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    return cyr > 0 and cyr >= lat


def detect_lang(text):
    """Грубое определение языка текста: ru, uk, en, de, fr, es, ... или None."""
    text = (text or "").strip()
    if not text:
        return None
    if not re.search(r"[^\W\d_]", text, re.UNICODE):
        return None
    for pat, code in _SCRIPT_LANGS:
        if re.search(pat, text):
            return code
    cyr = len(re.findall(r"[А-Яа-яЁёІіЇїЄєҐґ]", text))
    lat = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž]", text))
    if cyr > lat:
        low = text.lower()
        if re.search(r"[јљњћџђ]", low):
            return "sr"
        if re.search(r"[ѓќѕ]", low):
            return "mk"
        if "ў" in low:
            return "be"
        if re.search(
            r"[іїєґ]|\b(привіт|дякую|будь ласка|як справи|як тебе звати|як вас звати|"
            r"добрий|вечір|ранку|звати|хто ти|мене звати|у мене|мені|тобі|кохаю|"
            r"побачення|зустрічі)\b",
            low,
        ):
            return "uk"
        if re.search(
            r"\b(здравей|здравейте|благодаря|моля|как си|как сте|добър|сутринта|"
            r"лека нощ|обичам те|тъжно ми е|довиждане|как се казваш|кои си ти|"
            r"уморен съм|добре съм|много благодаря)\b",
            low,
        ):
            return "bg"
        return "ru"
    if lat == 0:
        return None
    low = text.lower()
    words = re.findall(r"[a-zà-ÿā-ž']+", low)
    if not words:
        return "en"
    scores = {code: 0.0 for code in _STOP_LATIN}
    for w in words:
        weight = 1.0 if len(w) > 1 else 0.25
        for code, stop in _STOP_LATIN.items():
            if w in stop:
                scores[code] += weight
    # Диакритика — сильная подсказка для близких языков.
    boosts = {
        "de": r"[ßäöü]", "es": r"[ñ¿¡]", "fr": r"[çœèêëîï]", "pt": r"[ãõ]",
        "pl": r"[ąęłżźćńś]", "tr": r"[ışğ]", "sv": r"[å]", "da": r"[øæ]",
        "no": r"[øæ]", "cs": r"[řěů]", "ro": r"[ăâîșț]",
    }
    for code, pat in boosts.items():
        if code in scores and re.search(pat, low):
            scores[code] += 1.5
    best = max(scores, key=scores.get)
    if scores[best] >= 1.0:
        return best
    return "en"


# Частые реплики на других языках: переводим сразу в русский эквивалент,
# чтобы онлайн-переводчик не путал «Wie geht es dir?» с «как это работает».
_FOREIGN_SMALLTALK = {
    # English
    "hello": "привет", "hi": "привет", "hey": "привет", "hi there": "привет",
    "hello there": "привет", "good morning": "доброе утро",
    "good afternoon": "добрый день", "good evening": "добрый вечер",
    "good night": "спокойной ночи", "how are you": "как дела",
    "how are you doing": "как дела", "how are you today": "как дела",
    "how's it going": "как дела", "hows it going": "как дела", "what's up": "как дела",
    "hello how are you": "привет как дела", "hi how are you": "привет как дела",
    "hey how are you": "привет как дела", "hello how are you doing": "привет как дела",
    "good morning how are you": "доброе утро как дела",
    "wie geht es dir": "как дела",
    "whats up": "как дела", "thanks": "спасибо", "thank you": "спасибо",
    "thank you very much": "большое спасибо", "thanks a lot": "большое спасибо",
    "bye": "пока", "goodbye": "до свидания", "good bye": "до свидания",
    "see you": "до встречи", "see you later": "до встречи", "see ya": "пока",
    "sorry": "извини", "excuse me": "извини", "what is your name": "как тебя зовут",
    "what's your name": "как тебя зовут", "who are you": "кто ты",
    "how are you?": "как дела", "nice to meet you": "приятно познакомиться",
    "i love you": "я тебя люблю", "i'm sad": "мне грустно", "i am sad": "мне грустно",
    "i'm tired": "я устал", "i am tired": "я устал", "i'm bored": "мне скучно",
    "i am bored": "мне скучно", "i'm happy": "я счастлив", "i am happy": "я счастлив",
    "i'm fine": "у меня все хорошо", "i am fine": "у меня все хорошо",
    "i'm good": "у меня все хорошо", "i am good": "у меня все хорошо",
    "i'm ok": "у меня все хорошо", "i am ok": "у меня все хорошо",
    # Deutsch
    "hallo": "привет", "guten tag": "добрый день", "guten morgen": "доброе утро",
    "guten abend": "добрый вечер", "gute nacht": "спокойной ночи",
    "wie geht es dir": "как дела", "wie geht's": "как дела", "wie gehts": "как дела",
    "wie geht es ihnen": "как дела", "wie geht es euch": "как дела",
    "hallo wie geht es dir": "привет как дела", "hallo wie geht's": "привет как дела",
    "hallо wie gehts": "привет как дела", "hallo wie gehts": "привет как дела",
    "guten morgen wie geht es dir": "доброе утро как дела",
    "danke": "спасибо", "danke schön": "спасибо", "danke schon": "спасибо",
    "vielen dank": "большое спасибо", "tschüss": "пока", "tschuss": "пока",
    "auf wiedersehen": "до свидания", "bis bald": "до встречи",
    "wie heißt du": "как тебя зовут", "wie heisst du": "как тебя зовут",
    "wer bist du": "кто ты", "mir ist langweilig": "мне скучно",
    "es tut mir leid": "извини", "ich liebe dich": "я тебя люблю",
    "mir geht es gut": "у меня все хорошо", "ich bin müde": "я устал",
    "ich bin traurig": "мне грустно",
    # Français
    "bonjour": "привет", "salut": "привет", "bonsoir": "добрый вечер",
    "bonne nuit": "спокойной ночи", "comment ça va": "как дела",
    "comment ca va": "как дела", "ça va": "как дела", "ca va": "как дела",
    "comment vas-tu": "как дела", "comment allez-vous": "как дела",
    "bonjour ça va": "привет как дела", "salut ça va": "привет как дела",
    "bonjour comment ça va": "привет как дела", "salut comment ça va": "привет как дела",
    "bonsoir comment ça va": "добрый вечер, как дела",
    "merci": "спасибо", "merci beaucoup": "большое спасибо",
    "au revoir": "до свидания", "à bientôt": "до встречи", "a bientot": "до встречи",
    "comment tu t'appelles": "как тебя зовут", "comment t'appelles-tu": "как тебя зовут",
    "qui es-tu": "кто ты", "je t'aime": "я тебя люблю",
    "je suis triste": "мне грустно", "je suis fatigué": "я устал",
    "je vais bien": "у меня все хорошо", "ça va bien": "у меня все хорошо",
    # Español
    "hola": "привет", "buenos días": "доброе утро", "buenos dias": "доброе утро",
    "buenas tardes": "добрый день", "buenas noches": "спокойной ночи",
    "cómo estás": "как дела", "como estas": "как дела", "qué tal": "как дела",
    "que tal": "как дела", "cómo te va": "как дела", "como te va": "как дела",
    "hola cómo estás": "привет как дела", "hola como estas": "привет как дела",
    "hola qué tal": "привет как дела", "hola que tal": "привет как дела",
    "buenos días cómo estás": "доброе утро как дела",
    "gracias": "спасибо", "muchas gracias": "большое спасибо", "adiós": "до свидания",
    "adios": "до свидания", "hasta luego": "до встречи", "hasta pronto": "до встречи",
    "cómo te llamas": "как тебя зовут", "como te llamas": "как тебя зовут",
    "quién eres": "кто ты", "quien eres": "кто ты", "te quiero": "я тебя люблю",
    "estoy triste": "мне грустно", "estoy cansado": "я устал", "estoy bien": "у меня все хорошо",
    # Italiano
    "ciao": "привет", "buongiorno": "доброе утро", "buonasera": "добрый вечер",
    "buonanotte": "спокойной ночи", "come stai": "как дела", "come va": "как дела",
    "ciao come stai": "привет как дела", "ciao come va": "привет как дела",
    "buongiorno come stai": "доброе утро как дела",
    "grazie": "спасибо", "grazie mille": "большое спасибо", "arrivederci": "до свидания",
    "a presto": "до встречи", "come ti chiami": "как тебя зовут", "chi sei": "кто ты",
    "ti amo": "я тебя люблю", "sono triste": "мне грустно", "sono stanco": "я устал",
    "sto bene": "у меня все хорошо",
    # Українська
    "привіт": "привет", "добрий день": "добрый день", "доброго ранку": "доброе утро",
    "добрий вечір": "добрый вечер", "на добраніч": "спокойной ночи",
    "як справи": "как дела", "як ти": "как дела", "як ваше": "как дела",
    "дякую": "спасибо", "дуже дякую": "большое спасибо", "будь ласка": "пожалуйста",
    "до побачення": "до свидания", "до зустрічі": "до встречи",
    "як тебе звати": "как тебя зовут", "як вас звати": "как вас зовут",
    "хто ти": "кто ты", "я тебе кохаю": "я тебя люблю", "мені сумно": "мне грустно",
    "я втомився": "я устал", "я втомилася": "я устала", "мені страшно": "мне страшно",
    "мені нудно": "мне скучно", "у мене все добре": "у меня все хорошо",
    "у мене все гаразд": "у меня все хорошо", "все добре": "у меня все хорошо",
    "дякую тобі": "спасибо тебе",
    # Български
    "здравей": "привет", "здравейте": "здравствуйте", "добър ден": "добрый день",
    "добро утро": "доброе утро", "добър вечер": "добрый вечер",
    "лека нощ": "спокойной ночи", "как си": "как дела", "как сте": "как дела",
    "благодаря": "спасибо", "много благодаря": "большое спасибо",
    "довиждане": "до свидания", "как се казваш": "как тебя зовут",
    "кои си ти": "кто ты", "обичам те": "я тебя люблю",
    "тъжно ми е": "мне грустно", "уморен съм": "я устал",
    "добре съм": "у меня все хорошо", "моля": "пожалуйста",
}

_FOREIGN_NORM_RE = re.compile(r"[^\w\s'’-]+", re.UNICODE)


def foreign_smalltalk(text):
    """Если реплика — частая фраза на другом языке, вернуть её русский эквивалент."""
    s = (text or "").strip().lower().replace("ё", "е").replace("’", "'")
    s = s.replace(",", " ")
    s = _FOREIGN_NORM_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return _FOREIGN_SMALLTALK.get(s)


def translate(text, sl="auto", tl="ru"):
    """Онлайн-перевод через Google gtx (запасной — MyMemory). None при ошибке."""
    if text is None:
        return None
    text = text.strip()
    if not text:
        return ""
    if sl == tl:
        return text
    if len(text) > 1800:
        text = text[:1800]
    q = urllib.parse.quote(text)
    url = (
        "https://translate.googleapis.com/translate_a/single"
        f"?client=gtx&sl={urllib.parse.quote(sl)}&tl={urllib.parse.quote(tl)}&dt=t&q={q}"
    )
    try:
        raw = http_get(url, timeout=_TIMEOUT)
        data = json.loads(raw)
        out = "".join(seg[0] for seg in data[0] if seg and seg[0])
        out = out.strip()
        if out:
            return out
    except Exception:
        pass
    # Запасной вариант — MyMemory (только с явным исходным языком).
    if sl not in ("auto", ""):
        try:
            pair = urllib.parse.quote(f"{sl}|{tl}")
            url2 = f"https://api.mymemory.translated.net/get?q={q}&langpair={pair}"
            data2 = json.loads(http_get(url2, timeout=_TIMEOUT))
            out = ((data2.get("responseData") or {}).get("translatedText") or "").strip()
            if out:
                return out
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Знания из интернета (DuckDuckGo Instant Answer API)
# ---------------------------------------------------------------------------
_GENERIC_TOPICS = {
    "детали", "вещи", "дела", "это", "то", "все", "всё", "что то", "что-то",
    "что нибудь", "что-нибудь", "новости", "планы", "жизнь", "смысл", "суть",
    "штука", "тема", "вопрос", "ответ", "слова", "текст", "информация",
    "данные", "файлы", "модули", "память", "настроение", "погода", "время",
    "сегодня", "завтра", "вчера", "дела", "успехи", "проблемы", "мысли",
    "чувства", "ощущения", "впечатления", "планы", "идеи", "мечты", "цели",
}

_TOPIC_OVERRIDES = {
    "космос": "outer space",
    "космосе": "outer space",
    "космоса": "outer space",
    "любовь": "Love",
    "любви": "Love",
    "смысл жизни": "meaning of life",
    "счастье": "happiness",
    "дружба": "friendship",
    "искусственный интеллект": "artificial intelligence",
    "интернет": "Internet",
    "время": "time",
    "вода": "water",
    "огонь": "fire",
    "земля": "Earth planet",
    "луна": "Moon",
    "солнце": "Sun",
    "человек": "human",
    "жизнь": "life",
    "мозг": "human brain",
    "деньги": "money",
    "нейросеть": "artificial neural network",
    "нейросети": "artificial neural network",
    "нейронная сеть": "artificial neural network",
    "смерть": "death",
    "музыка": "music",
    "животные": "animal",
    "кошки": "cat",
    "собаки": "dog",
    "python": "Python programming language",
}

# Приведение падежных форм темы к именительному (для Википедии и Bing).
_TOPIC_CANON = {
    "космосе": "космос", "космоса": "космос", "космос": "космос",
    "любви": "любовь", "любовь": "любовь",
}
_BING_STOP = {"что", "такое", "кто", "такой", "такая", "это", "про", "для", "как", "расскажи"}


# Явные «поисковые» зачины: после них остаток фразы — тема запроса.
_TOPIC_PREFIX_RE = re.compile(
    r"^(?:"
    r"а\s+|ну\s+|и\s+|скажи\s+(?:пожалуйста\s+)?|"
    r"расскажи(?:-ка)?(?:\s+мне)?(?:\s+пожалуйста)?|"
    r"что\s+ты\s+знаешь|что\s+известно|что\s+такое|что\s+означает|что\s+значит|"
    r"кто\s+так(?:ой|ая|ие|ое)|"
    r"объясни(?:-ка)?|опиши|дай\s+определение|определение|"
    r"мне\s+интересно|хочу\s+узнать|поищи|найди|загугли|погугли|рецепт|"
    r"как\s+(?:приготовить|сварить|сделать|испечь|пожарить|запечь|заварить|"
    r"нарисовать|написать|построить)|"
    r"как\s+работает|как\s+устроен(?:а|о|ы)?|где\s+находится|"
    r"когда\s+(?:родился|родилась|появился|появилась|был|была|было|"
    r"произошло|построили|построена|построен|основан|основана)|"
    r"из\s+чего\s+состоит|зачем\s+нуж(?:ен|на|но|ны)|почему|"
    r"чем\s+отличается|в\s+чём\s+разница|в\s+чем\s+разница|какая\s+разница|"
    r"правда\s+ли"
    r")\s+(?:такое\s+|это\s+)?",
    re.IGNORECASE,
)
_QUESTION_START_RE = re.compile(
    r"^(?:что|кто|где|когда|почему|зачем|как|какой|какая|какое|какие|"
    r"сколько|из\s+чего|чем|правда\s+ли|расскажи|объясни|опиши|найди|поищи)\b",
    re.IGNORECASE,
)
# Для этих вопросов в поиск идёт вся фраза («why is the sky blue»), а не одно слово.
_FULL_QUESTION_RE = re.compile(
    r"^(?:почему|зачем|как\s+работает|как\s+устроен(?:а|о|ы)?|где\s+находится|"
    r"когда\s+|из\s+чего\s+состоит|зачем\s+нуж|чем\s+отличается|"
    r"в\s+ч[её]м\s+разница|в\s+чем\s+разница|какая\s+разница|правда\s+ли|"
    r"сколько\s+(?:лет|весит|стоит|длится|человек|планет|зубов|ног))\b",
    re.IGNORECASE,
)


def has_topic_prefix(line):
    """Начинается ли реплика с явного «расскажи про…», «что такое…», «что ты знаешь про…»."""
    return bool(_TOPIC_PREFIX_RE.match((line or "").strip()))


def web_topic(line):
    """Вернуть (тема, явный_поисковый_зачин) или None, если это не вопрос о знаниях."""
    s = (line or "").strip()
    if not s:
        return None
    m = _TOPIC_PREFIX_RE.match(s)
    explicit = bool(m)
    if m and _FULL_QUESTION_RE.match(s):
        topic = s
    elif m:
        topic = s[m.end():].strip()
    elif s.endswith(("?", "？")) and _QUESTION_START_RE.match(s):
        topic = s
    else:
        return None
    topic = re.sub(r"^(?:про|о|об|обо|насчёт|насчет|по\s+поводу)\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"[?!.…]+\s*$", "", topic).strip().strip("«»\"'")
    if not topic or len(topic) > 120 or len(topic) < 3:
        return None
    key = topic.lower().replace("ё", "е").strip()
    if key in _GENERIC_TOPICS:
        return None
    return topic, explicit


def _cache_load():
    global _WEB_CACHE
    if _WEB_CACHE is None:
        try:
            with open(WEB_CACHE_PATH, "r", encoding="utf-8") as f:
                _WEB_CACHE = json.load(f)
            if not isinstance(_WEB_CACHE, dict):
                _WEB_CACHE = {}
        except Exception:
            _WEB_CACHE = {}
    return _WEB_CACHE


def _cache_save():
    try:
        tmp = WEB_CACHE_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_WEB_CACHE, f, ensure_ascii=False, indent=1)
        os.replace(tmp, WEB_CACHE_PATH)
    except Exception:
        pass


def _ddg_lookup(query, timeout=_TIMEOUT):
    url = (
        "https://api.duckduckgo.com/?q="
        + urllib.parse.quote(query)
        + "&format=json&no_html=1&skip_disambig=1&kl=wt-wt"
    )
    raw = http_get(url, timeout=timeout)
    data = json.loads(raw)
    candidates = []
    for key in ("AbstractText", "Answer", "Abstract"):
        val = (data.get(key) or "").strip()
        if val:
            candidates.append(val)
    if not candidates:
        for item in data.get("RelatedTopics") or []:
            if isinstance(item, dict):
                txt = (item.get("Text") or "").strip()
                if txt:
                    candidates.append(txt)
                    break
                for sub in item.get("Topics") or []:
                    if isinstance(sub, dict) and (sub.get("Text") or "").strip():
                        candidates.append(sub["Text"].strip())
                        break
                if candidates:
                    break
    if not candidates:
        definition = (data.get("Definition") or "").strip()
        if definition and not definition.startswith("-"):
            candidates.append(definition)
    if not candidates:
        return None
    return candidates[0]


def _trim(text, limit=430):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = ""
    for sent in sentences:
        if out and len(out) + 1 + len(sent) > limit:
            break
        out = (out + " " + sent).strip()
        if len(out) >= limit:
            break
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0].rstrip(",;:-—") + "…"
    return out


def _wiki_page(topic, lang="ru", timeout=_TIMEOUT):
    """Первый связный абзац статьи мобильной Википедии или None."""
    title = (topic or "").strip().replace(" ", "_")
    if not title:
        return None
    url = f"https://{lang}.m.wikipedia.org/wiki/" + urllib.parse.quote(title, safe="")
    try:
        raw = http_get(url, timeout=timeout)
    except Exception:
        return None
    body = re.sub(
        r"<(script|style|table|noscript|sup)\b[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I
    )
    paras = re.findall(r"<p\b[^>]*>(.*?)</p>", body, flags=re.S | re.I)
    bad = (
        "неоднозначност", "может означать", "может относиться", "список значений",
        "значения термина", "русская фамилия", "топоним", "населённый пункт",
        "населенный пункт", "disambiguation", "may refer to", "can refer to",
        '"template"', '"wt"', '"href"', "{{", "}}",
    )
    chunks = []
    for p in paras:
        t = html.unescape(re.sub(r"<[^>]+>", " ", p))
        t = re.sub(r"\[\s*\d+\s*\]", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) < 50 or len(t) > 1200:
            continue
        low = t.lower()
        if any(m in low for m in bad):
            continue
        letters = len(re.findall(r"[^\W\d_]", t, flags=re.UNICODE))
        if letters < len(t) * 0.5:
            continue
        chunks.append(t)
        if sum(len(x) for x in chunks) >= 900:
            break
    return " ".join(chunks) if chunks else None


def _wiki_lookup(topic, timeout=_TIMEOUT):
    """Статья мобильной Википедии (ru, затем en) с ответом на русском."""
    low = topic.lower().strip()
    if detect_lang(topic) == "ru":
        text = _wiki_page(_TOPIC_CANON.get(low, topic), "ru", timeout)
        if text:
            return text
        en_title = _TOPIC_OVERRIDES.get(low) or translate(topic, "ru", "en") or topic
        text = _wiki_page(en_title, "en", timeout)
        if text:
            return translate(text, "en", "ru")
        return None
    text = _wiki_page(topic, "en", timeout) or _wiki_page(topic, "ru", timeout)
    if not text:
        return None
    if detect_lang(text) != "ru":
        return translate(text, "auto", "ru") or text
    return text


def _bing_lookup(query, timeout=_TIMEOUT):
    """Первый осмысленный сниппет из выдачи Bing (запасной вариант)."""
    low = query.lower().replace("ё", "е")
    words = re.findall(r"[а-яa-z]{4,}", low)
    needles = {
        w[:5] for w in words if w not in _BING_STOP
    }
    url = (
        "https://www.bing.com/search?q=" + urllib.parse.quote(query)
        + "&setlang=ru&cc=ru"
    )
    raw = http_get(url, timeout=timeout)
    for block in re.findall(r'<li class="b_algo".*?</li>', raw, flags=re.S):
        tm = re.search(r"<h2[^>]*>(.*?)</h2>", block, flags=re.S)
        title = html.unescape(re.sub(r"<[^>]+>", " ", tm.group(1))) if tm else ""
        title = re.sub(r"\s+", " ", title).strip()
        for p in re.findall(r"<p[^>]*>(.*?)</p>", block, flags=re.S):
            t = html.unescape(re.sub(r"<[^>]+>", " ", p))
            t = re.sub(r"\s+", " ", t).strip()
            t = re.sub(
                r"^\d{1,2}\s+[а-яё]{3,8}\.?\s*\d{4}\s*(?:г\.)?\s*[·•]\s*", "", t, flags=re.I
            )
            t = re.sub(r"\s*Подробнее\s*$", "", t, flags=re.I)
            t = re.sub(r"\s*…\s*$", "", t)
            if not (80 <= len(t) <= 700):
                continue
            # Сниппет должен быть про тему, а не случайная выдача Bing.
            hay = (title + " " + t).lower().replace("ё", "е")
            if needles and not any(n in hay for n in needles):
                continue
            if not t.endswith((".", "!", "?")):
                t += "."
            return t
    return None


def web_lookup(topic, timeout=_TIMEOUT):
    """Найти короткий ответ по теме (на русском). None, если ничего нет."""
    topic = (topic or "").strip()
    if not topic:
        return None
    cache = _cache_load()
    ck = "q:" + topic.lower().replace("ё", "е")
    if cache.get(ck):
        return cache[ck]
    out = None
    # 1) Мобильная Википедия: точные энциклопедические абзацы.
    try:
        text = _wiki_lookup(topic, timeout=timeout)
        if text:
            out = _trim(text)
    except Exception:
        out = None
    # 2) DuckDuckGo Instant Answer: короткие abstracts (запасной источник).
    if not out:
        try:
            if detect_lang(topic) == "ru":
                en = (
                    _TOPIC_OVERRIDES.get(topic.lower().strip())
                    or translate(topic, "ru", "en")
                    or topic
                )
            else:
                en = topic
            text = _ddg_lookup(en, timeout=timeout)
            if text:
                if detect_lang(text) != "ru":
                    out = translate(text, "auto", "ru") or text
                else:
                    out = text
                out = _trim(out)
        except Exception:
            out = None
    # 3) Bing: обычные поисковые сниппеты, если оба API притормозили.
    if not out:
        try:
            low = topic.lower().strip()
            if detect_lang(topic) == "ru":
                q = _TOPIC_CANON.get(low, topic)
            else:
                q = translate(topic, "auto", "ru") or topic
            text = _bing_lookup(q, timeout=timeout)
            if text:
                if detect_lang(text) != "ru":
                    out = translate(text, "auto", "ru") or text
                else:
                    out = text
                out = _trim(out)
        except Exception:
            out = None
    if out:
        cache[ck] = out
        _cache_save()
    return out


# ---------------------------------------------------------------------------
# Общий интернет-поиск (режимы 1:n / 1:x) и генерация картинок
# ---------------------------------------------------------------------------
_SEARCH_STOP = {
    "что", "такое", "кто", "такой", "такая", "такое", "какое", "какая", "какой",
    "какие", "где", "когда", "почему", "зачем", "как", "сколько", "ли", "это",
    "про", "для", "или", "при", "над", "под", "без", "между", "через", "после",
    "перед", "расскажи", "подскажи", "скажи", "найди", "поищи", "пожалуйста",
    "the", "what", "who", "where", "when", "why", "how", "is", "are", "was",
    "were", "a", "an", "of", "in", "on", "for", "to", "and", "or", "with",
    "about", "tell", "me", "please", "does", "do", "did", "can", "could",
    "which", "this", "that", "there", "from", "by", "at", "it",
}
_WIKI_LANGS = {"ru", "en", "uk", "be", "de", "fr", "es", "it", "pt", "pl", "tr", "bg", "sr", "mk", "kk"}
_WIKI_SKIP_PREFIX = (
    "служебная:", "википедия:", "файл:", "категория:", "портал:", "обсуждение:",
    "special:", "wikipedia:", "file:", "category:", "help:", "portal:", "talk:",
    "template:", "шаблон:", "справка:", "user:", "участник:",
)
_WIKI_API_UA = {"User-Agent": "MinioAI/1.0 (local educational chat assistant; contact: minio.local@example.com)"}
_WIKI_DOWN_UNTIL = 0.0
_WIKI_DOWN_COOLDOWN = 180.0
_DDG_HTML_COOLDOWN = 180.0
_DDG_HTML_BLOCKED_UNTIL = 0.0
_DDG_LITE_URL = "https://lite.duckduckgo.com/lite/"
_DDG_LITE_DOWN_UNTIL = 0.0
_DDG_LITE_COOLDOWN = 90.0
_SEARXNG_URL = "https://searxng.world/search"
_SEARXNG_DOWN_UNTIL = 0.0
_SEARXNG_COOLDOWN = 90.0
_SEARCH_TITLE_STOP = {
    "about", "with", "from", "this", "that", "what", "when", "where", "which",
    "who", "whom", "whose", "why", "how", "your", "their", "there", "here",
    "про", "для", "как", "какая", "какой", "какое", "какие", "что", "такое",
    "такой", "такая", "кто", "где", "когда", "почему", "зачем", "сколько",
    "это", "его", "она", "они", "оно", "или", "при", "над", "под", "без",
    "между", "через", "после", "перед", "наша", "нашей", "наши", "ваш", "ваша",
    "сайт", "портал", "книги", "читать", "онлайн", "все", "всё",
}
_SEARCH_Q_RE = re.compile(
    r"(?iu)\b(?:кто|что|как(?:ой|ая|ое|ие|их|им|ую|ого|ому)?|где|когда|почему|зачем|"
    r"сколько|чей|чья|чьё|чьи|who|what|where|when|why|how|which|whose)\b"
)
# Конкретный прямой ответ: столица, автор, изобретатель, определение через тире.
_SEARCH_SPECIFIC_RE = re.compile(
    r"(?iu)(?:—\s*это|–\s*это|"
    r"\b(?:is|are|was|were)\s+[a-z]{3,}ed\s+by\b|"
    r"\b(?:written|invented|created|built|discovered|founded|painted|composed|"
    r"designed|directed|produced|made)\s+by\b|"
    r"\brefers\s+to\b|\bwrote\b|\bauthor\b|\bcapital\s+(?:city|of)\b|"
    r"\bis\s+the\s+capital\b|\bHauptstadt\b|\b(?:напис|автор|сочинил)|\bстолиц|"
    r"это\s+(?:процесс|город|столица|страна|роман|произведение|спутник|реакция))"
)
# Общее определение «X is a/the ...» — полезно, только если X относится к запросу.
_SEARCH_GENERIC_RE = re.compile(
    r"(?iu)\bis\s+(?:a|an|the|how|when|where|what)\b|\bare\s+(?:a|an|the)\b"
)
# Глагол-связка для «X — это ...» / «X is ...» в начале сниппета.
_LINK_VERB_RE = re.compile(
    r"(?iu)\b(?:is|are|was|were|became|becomes|refers\s+to|means)\b|"
    r"(?:—|–|-)\s*это\b|\bэто\b"
)
_QA_BAD_START_RE = re.compile(
    r"(?iu)^(?:why|how|what|who|where|when|which|is|are|do|does|did|can|could|"
    r"should|would|почему|как|что|кто|где|когда|зачем|какой|какая|какое|какие|"
    r"сколько|ли|asked\s+by|last\s+updated|answered\s+by|read\s+more|"
    r"спросил|спрашивает|подробнее|читайте)\b"
)
# Хвост сниппета-«вопроса»: плееры, викторины, видео, скобки, ссылки — не ответ.
_QA_BAD_ANS_RE = re.compile(
    r"(?iu)\b(?:video|quiz|youtube|watch|puzzle|guess|plays?\s+from|"
    r"trivia|видео|квиз|викторин|тест)\b|\b\d{1,2}:\d{2}\b|[?();]"
)


def _search_needles(query):
    low = (query or "").lower().replace("ё", "е")
    words = re.findall(r"[а-яa-z]{4,}", low)
    needles = []
    for w in words:
        if w in _SEARCH_STOP:
            continue
        stem = w[:5]
        if stem not in needles:
            needles.append(stem)
    return needles


def _clean_snippet(text):
    t = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(
        r"^(?:\d{1,2}\s+[а-яё]{3,8}\.?\s*\d{4}\s*(?:г\.)?|"
        r"\d{1,2}\s+[A-Za-z]{3,9}\.?\s+\d{4}|\d{4}\s*г\.?)\s*[·•]\s*",
        "", t, flags=re.I,
    )
    t = re.sub(r"\[\s*(?:note|citation\s+needed|edit|прим\.?)\s*\d*\s*\]", "", t, flags=re.I)
    t = re.sub(r"\s*(?:Подробнее|Read more|Подробнее…)\s*$", "", t, flags=re.I)
    t = re.sub(r"\s*…\s*$", "", t)
    t = re.sub(r"^[?？]\s*", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _bing_snippets(query, lang="ru", timeout=_TIMEOUT, limit=2):
    """Несколько сниппетов Bing по запросу (для режимов 1:n / 1:x)."""
    lang = (lang or "ru").split("-")[0].lower()
    if lang == "ru":
        locale = "&setlang=ru&cc=ru"
    elif lang == "en":
        locale = "&setlang=en&cc=us"
    elif lang in _WIKI_LANGS:
        locale = "&setlang=" + lang
    else:
        locale = "&setlang=en&cc=us"
    url = "https://www.bing.com/search?q=" + urllib.parse.quote(query) + locale
    raw = http_get(url, timeout=timeout)
    needles = _search_needles(query)
    snippets = []
    seen = set()
    for block in re.findall(r'<li class="b_algo".*?</li>', raw, flags=re.S):
        tm = re.search(r"<h2[^>]*>(.*?)</h2>", block, flags=re.S)
        title = html.unescape(re.sub(r"<[^>]+>", " ", tm.group(1))) if tm else ""
        title = re.sub(r"\s+", " ", title).strip()
        for p in re.findall(r"<p[^>]*>(.*?)</p>", block, flags=re.S):
            t = _clean_snippet(p)
            if not (50 <= len(t) <= 650):
                continue
            low = (title + " " + t).lower().replace("ё", "е")
            if needles and not any(n in low for n in needles):
                continue
            key = t[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            if not t.endswith((".", "!", "?", "…")):
                t += "."
            snippets.append(t)
            if len(snippets) >= limit:
                return snippets
    return snippets


def _wiki_api_json(url, timeout=_TIMEOUT):
    global _WIKI_DOWN_UNTIL
    if time.time() < _WIKI_DOWN_UNTIL:
        raise OSError("wikipedia temporarily unavailable")
    try:
        raw = http_get(url, timeout=timeout, headers=_WIKI_API_UA)
    except Exception:
        # Википедия может быть временно недоступна у провайдера: не тормозим
        # каждый поиск таймаутом, а сначала пробуем другие источники.
        _WIKI_DOWN_UNTIL = time.time() + _WIKI_DOWN_COOLDOWN
        raise
    return json.loads(raw)


def _wiki_api_lookup(query, lang="ru", timeout=_TIMEOUT):
    """Поиск по API Википедии (вежливый User-Agent) + краткое содержание статьи."""
    lang = (lang or "ru").split("-")[0].lower()
    if lang not in _WIKI_LANGS:
        return None
    q = (query or "").strip()
    if not q:
        return None
    needles = _search_needles(q)
    meaningful = [
        w for w in re.findall(r"[а-яёa-z0-9]{3,}", q.lower().replace("ё", "е"))
        if w not in _SEARCH_STOP
    ]
    sq = " ".join(meaningful) if meaningful else q
    if len(sq) < 3:
        sq = q
    queries = [q] if len(meaningful) <= 1 or sq.lower() == q.lower() else [q, sq]
    seen = set()
    ordered = []
    for query_text in queries:
        url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch="
            + urllib.parse.quote(query_text)
            + "&format=json&utf8=1&srlimit=6"
        )
        try:
            data = _wiki_api_json(url, timeout)
        except Exception:
            continue
        hits = (data.get("query") or {}).get("search") or []
        for h in hits:
            title = (h.get("title") or "").strip()
            if not title or title in seen:
                continue
            low = title.lower().replace("ё", "е")
            if any(low.startswith(p) for p in _WIKI_SKIP_PREFIX) or ":" in title:
                continue
            seen.add(title)
            snippet = re.sub(r"<[^>]+>", "", h.get("snippet") or "").lower().replace("ё", "е")
            score = sum(1 for n in needles if n in (low + " " + snippet))
            score += sum(1 for n in needles if n in low) * 2
            ordered.append((score, title))
        # Если в первой выдаче есть релевантные хиты — дальше не ищем.
        if any(sc > 0 for sc, _ in ordered):
            break
    if not ordered:
        return None
    relevant = [(sc, t) for sc, t in ordered if sc > 0]
    candidates = relevant if relevant else ordered
    best = None
    for idx, (score, title) in enumerate(candidates[:3]):
        try:
            s = _wiki_api_json(
                f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/"
                + urllib.parse.quote(title.replace(" ", "_"), safe=""),
                timeout,
            )
        except Exception:
            continue
        if (s.get("type") or "") == "disambiguation":
            continue
        ext = (s.get("extract") or "").strip()
        if len(ext) < 40:
            continue
        low = ext.lower()
        if any(b in low for b in ("неоднозначност", "может означать", "список значений", "disambiguation")):
            continue
        ext_score = score + sum(1 for n in needles if n in low.replace("ё", "е")) * 2
        rank = (ext_score, -idx)
        if best is None or rank > best[0]:
            best = (rank, ext)
        # Верхний результат Википедии обычно самый точный; если он релевантен — берём.
        if ext_score > 0:
            break
    if not best:
        return None
    return _trim(best[1], limit=540)


def _ddg_html_search(query, lang="ru", timeout=_TIMEOUT, limit=2):
    """DuckDuckGo HTML (POST). При анти-бот ответе 202/403 уходит на кулдаун."""
    global _DDG_HTML_BLOCKED_UNTIL
    if time.time() < _DDG_HTML_BLOCKED_UNTIL:
        return []
    lang = (lang or "ru").split("-")[0].lower()
    kl = {"ru": "ru-ru", "en": "us-en"}.get(lang, "wt-wt")
    fields = {"q": query, "kl": kl}
    headers = {
        "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8" if lang == "ru" else "en-US,en;q=0.9",
        "Referer": "https://html.duckduckgo.com/",
    }
    try:
        raw = http_post("https://html.duckduckgo.com/html/", fields, timeout=timeout, headers=headers)
    except Exception:
        return []
    if "result__a" not in raw:
        _DDG_HTML_BLOCKED_UNTIL = time.time() + _DDG_HTML_COOLDOWN
        return []
    needles = _search_needles(query)
    out = []
    seen = set()
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        flags=re.S,
    )
    for href, title, snip in pattern.findall(raw):
        title_t = _clean_snippet(title)
        snip_t = _clean_snippet(snip)
        if len(snip_t) < 40:
            continue
        hay = (title_t + " " + snip_t).lower().replace("ё", "е")
        if needles and not any(n in hay for n in needles):
            continue
        if not snip_t.endswith((".", "!", "?", "…")):
            snip_t += "."
        key = snip_t[:60].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(snip_t)
        if len(out) >= limit:
            break
    return out


def _search_title_main(title):
    """Основная часть заголовка без названия сайта («... — Википедия»)."""
    t = re.split(r"\s+(?:[-—–|])\s+", (title or "").strip())[0]
    return t.strip(" -—–|")


def _search_title_tokens(title):
    t = _search_title_main(title).lower().replace("ё", "е")
    return [
        w for w in re.findall(r"[a-zа-я0-9]{4,}", t)
        if w not in _SEARCH_TITLE_STOP
    ]


def _shorten_qa(text):
    """«Вопрос? Короткий ответ.» — оставить вопрос и первый ответ, отрезав хвост."""
    qi = text.find("?")
    if qi < 0 or qi > 140:
        return text
    rest = text[qi + 1:].lstrip()
    m = re.match(r"(.+?[.!?…])(?:\s|$)", rest)
    if not m:
        return text
    ans = m.group(1).strip()
    if not _qa_answer_ok(ans):
        return text
    return text[:qi + 1] + " " + ans


def _qa_answer_ok(ans):
    """Ответ после вопроса — короткая содержательная фраза без мусора."""
    ans = (ans or "").strip()
    if not (4 <= len(ans) <= 88):
        return False
    head = ans.lstrip("\"“”«»'‘’ ")
    if not head[:1].isalnum():
        return False
    if _QA_BAD_START_RE.match(head) or _QA_BAD_ANS_RE.search(ans):
        return False
    return True


def _qa_is_direct(snippet, norm_snip, needles):
    """Сниппет вида «Вопрос? Короткий ответ.» с ключевыми словами запроса."""
    if "?" not in snippet or not needles:
        return False
    if re.match(r"(?i)^(?:isbn|doi\b|archived\b|retrieved\b)", snippet):
        return False
    qpart = norm_snip.split("?", 1)[0]
    if (len(qpart) > 150 or not _SEARCH_Q_RE.search(qpart)
            or not all(n in qpart for n in needles)):
        return False
    rest = norm_snip.split("?", 1)[1].lstrip()
    m = re.match(r"(.+?[.!?…])(?:\s|$)", rest)
    if not m:
        return False
    return _qa_answer_ok(m.group(1))


def _rank_search_results(results, query, limit=1):
    """Выбрать самые подходящие сниппеты из выдачи поисковика.

    results: [(title, snippet), ...] в порядке выдачи. Учитываем совпадение
    ключевых слов запроса, определение в начале («X — это ...», «X is ...»),
    прямой ответ («is the capital of», «was invented by»), пары «вопрос? ответ»
    и завершённость фразы; штрафуем цитаты/библиографию. Обрывки фраз
    («... is the capital of Canada») дополняем заголовком.
    """
    needles = _search_needles(query)
    scored = []
    seen = set()
    for idx, (title, snippet) in enumerate(results or []):
        title = _clean_snippet(title).replace("\u0301", "").replace("\u0300", "")
        raw_snip = snippet or ""
        snippet = _clean_snippet(raw_snip).replace("\u0301", "").replace("\u0300", "")
        if len(snippet) < 15:
            continue
        norm_title = title.lower().replace("ё", "е")
        norm_snip = snippet.lower().replace("ё", "е")
        hay = norm_title + " " + norm_snip
        hits = [n for n in needles if n in hay]
        if needles and not hits:
            continue
        score = 5 * len(hits)
        if needles and len(hits) == len(needles):
            score += 6
        # Библиография/цитаты и обрывки указателей — плохой ответ для чата.
        if re.match(
            r"(?i)^(?:isbn|doi\b|archived\b|retrieved\b|jump\s+to\b|"
            r"reason\s*\d|answer\s*:|question\b|click\s+here\b)",
            snippet,
        ):
            score -= 12 if snippet[:1].lower() in "idar" or snippet.lower().startswith("isbn") else 3
        elif re.search(r"(?i)\bISBN\s+97[89]|\bdoi:\s*10\.", snippet):
            score -= 6
        # Сноски вида [3] в вики-сниппетах: живой текст без них читается лучше.
        score -= min(3, len(re.findall(r"\[\d{1,2}\]", snippet)))
        # Викторины/видео/плееры — не ответ на вопрос.
        if re.search(
            r"(?iu)\b(?:quiz|trivia|video|youtube|puzzle|guess)\b|"
            r"\b\d{1,2}:\d{2}\b|▶|►",
            snippet,
        ):
            score -= 4
        # «Вопрос? Короткий ответ.» — частый формат хороших ответов.
        qa_direct = _qa_is_direct(snippet, norm_snip, needles)
        if qa_direct:
            score += 4
        # Конкретный прямой ответ: «— это», «is the capital of», «написал».
        has_specific = bool(_SEARCH_SPECIFIC_RE.search(norm_snip))
        if has_specific:
            score += 3
        main_title = _search_title_main(title)
        toks = _search_title_tokens(title)
        # Сниппет начинается с самого предмета статьи: «Ottawa, the capital...»,
        # «Photosynthesis is ...», «Канберра — город ...».
        if main_title and len(main_title) >= 3:
            mt = main_title.lower().replace("ё", "е")
            if re.match(re.escape(mt) + r"(?:\s*[,:(—–-]|\s+is\b|\s+was\b)", norm_snip):
                score += 3
        first_tok = re.match(r"[a-zа-я0-9]{4,}", norm_snip)
        pre = first_tok.group(0)[:4] if first_tok else ""
        needle_subj = bool(pre) and pre in {n[:4] for n in needles}
        title_subj = bool(pre) and pre in {t[:4] for t in toks}
        # Общее определение («Photosynthesis is a system...», «Hall is a town...»)
        # засчитываем только когда подлежащее связано с запросом или заголовком.
        if (needle_subj or title_subj) and _SEARCH_GENERIC_RE.search(norm_snip):
            score += 3
        # Сильное определение в начале: «Photosynthesis is ...», «Ottawa, the
        # capital of Canada, is ...», «Фотосинтез — это ...».
        if ((needle_subj or (title_subj and has_specific))
                and _LINK_VERB_RE.search(norm_snip[:40])):
            score += 4
        # Завершённое предложение информативнее обрезанного на полуслове.
        if raw_snip.rstrip().endswith((".", "!", "?")):
            score += 1
        # Оставляем вопрос и короткий ответ, отрезая хвост выдачи.
        if qa_direct:
            snippet = _shorten_qa(snippet)
            norm_snip = snippet.lower().replace("ё", "е")
        # Если сниппет — обрывок фразы или в нём нет главного слова заголовка,
        # добавляем заголовок, чтобы ответ был понятен без перехода на сайт.
        fragment = (not snippet[:1].isalpha()) or snippet[:1].islower()
        title_missing = False
        if not fragment and needles:
            if toks:
                if any(tok[:4] in norm_snip for tok in toks):
                    score += 2  # страница явно про то же, что в заголовке
                else:
                    title_missing = True
        text = snippet
        if main_title and (fragment or title_missing):
            if fragment and re.match(
                r"(?i)^(?:is|are|was|were|has|have|had|can|could|will|would|"
                r"became|becomes|means|refers|lies|located|situated)\b",
                snippet,
            ):
                text = f"{main_title} {snippet}"
            else:
                text = f"{main_title}: {snippet}"
        key = re.sub(r"\W+", " ", text.lower()).strip()[:80]
        if key in seen:
            continue
        seen.add(key)
        if not text.endswith((".", "!", "?", "…")):
            text += "."
        scored.append((score, -idx, text))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [text for _, _, text in scored[:max(1, limit)]]


def _searxng_search(query, lang="ru", timeout=_TIMEOUT, limit=2):
    """Поиск через публичный SearXNG (HTML). При блокировке — кулдаун."""
    global _SEARXNG_DOWN_UNTIL
    if time.time() < _SEARXNG_DOWN_UNTIL:
        return []
    lang = (lang or "ru").split("-")[0].lower()
    lang_code = {"ru": "ru-RU", "en": "en-US"}.get(lang, "en-US")
    url = (
        _SEARXNG_URL + "?q=" + urllib.parse.quote(query)
        + "&language=" + lang_code
    )
    headers = {
        "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8" if lang == "ru" else "en-US,en;q=0.9",
        "Referer": _SEARXNG_URL,
    }
    try:
        raw = http_get(url, timeout=timeout, headers=headers)
    except Exception:
        _SEARXNG_DOWN_UNTIL = time.time() + min(30.0, _SEARXNG_COOLDOWN)
        return []
    if "result__a" not in raw and "result__snippet" not in raw:
        _SEARXNG_DOWN_UNTIL = time.time() + _SEARXNG_COOLDOWN
        return []
    results = []
    for art in re.findall(r'<article[^>]*class="result[^"]*"[^>]*>(.*?)</article>', raw, flags=re.S):
        tm = re.search(r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>', art, flags=re.S)
        sm = re.search(r'<p[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</p>', art, flags=re.S)
        if not tm:
            continue
        results.append((
            _clean_snippet(tm.group(1)),
            _clean_snippet(sm.group(1)) if sm else "",
        ))
    out = _rank_search_results(results, query, limit=limit)
    if not out:
        _SEARXNG_DOWN_UNTIL = time.time() + min(30.0, _SEARXNG_COOLDOWN)
    return out


def _ddg_lite_search(query, lang="ru", timeout=_TIMEOUT, limit=2):
    """Лёгкая HTML-выдача DuckDuckGo (GET). Устойчива к анти-боту кулдауном."""
    global _DDG_LITE_DOWN_UNTIL
    if time.time() < _DDG_LITE_DOWN_UNTIL:
        return []
    lang = (lang or "ru").split("-")[0].lower()
    kl = {"ru": "ru-ru", "en": "us-en"}.get(lang, "wt-wt")
    url = _DDG_LITE_URL + "?q=" + urllib.parse.quote(query) + "&kl=" + kl
    headers = {
        "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8" if lang == "ru" else "en-US,en;q=0.9",
        "Referer": _DDG_LITE_URL,
    }
    try:
        raw = http_get(url, timeout=timeout, headers=headers)
    except Exception:
        _DDG_LITE_DOWN_UNTIL = time.time() + 30.0
        return []
    if "result-link" not in raw:
        # Анти-бот страница DDG («anomaly»): не долбим сервис.
        _DDG_LITE_DOWN_UNTIL = time.time() + _DDG_LITE_COOLDOWN
        return []
    results = []
    for tm, sm in re.findall(
        r"<a[^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>"
        r".*?<td[^>]*class=['\"]result-snippet['\"][^>]*>(.*?)</td>",
        raw, flags=re.S,
    ):
        results.append((_clean_snippet(tm), _clean_snippet(sm)))
    return _rank_search_results(results, query, limit=limit)


def _bing_rss_search(query, lang="ru", timeout=_TIMEOUT, limit=2):
    """Запасной вариант: RSS-выдача Bing (без HTML-мусора)."""
    lang = (lang or "ru").split("-")[0].lower()
    url = "https://www.bing.com/search?format=rss&q=" + urllib.parse.quote(query)
    if lang == "ru":
        url += "&setlang=ru&cc=ru"
    elif lang == "en":
        url += "&setlang=en&cc=us"
    try:
        raw = http_get(url, timeout=timeout)
    except Exception:
        return []
    results = []
    for item in re.findall(r"<item>(.*?)</item>", raw, flags=re.S):
        tm = re.search(r"<title>(.*?)</title>", item, flags=re.S)
        dm = re.search(r"<description>(.*?)</description>", item, flags=re.S)
        title = html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", tm.group(1))) if tm else ""
        desc = html.unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", dm.group(1))) if dm else ""
        results.append((_clean_snippet(title), _clean_snippet(desc)))
    return _rank_search_results(results, query, limit=limit)


def search_web(query, lang="ru", timeout=_TIMEOUT):
    """Найти в интернете ответ на произвольный запрос и вернуть (текст, язык).

    Источники по очереди: публичный SearXNG, лёгкая выдача DuckDuckGo,
    API Википедии, DuckDuckGo HTML, RSS Bing и DDG Instant Answer.
    Используется режимами 1:n / 1:x. При недоступности сервиса — кулдаун,
    чтобы не ждать таймаут на каждом запросе.
    """
    query = " ".join((query or "").split()).strip()
    if not query:
        return None, lang
    lang = (lang or "ru").split("-")[0].lower()
    if lang not in _WIKI_LANGS:
        lang = "en"
    cache = _cache_load()
    ck = "s:" + lang + ":" + query.lower().replace("ё", "е")
    if cache.get(ck):
        return cache[ck], lang

    def _search_in(q, l):
        # 1) SearXNG: свежие сниппеты нескольких поисковиков, с проверкой релевантности.
        try:
            snips = _searxng_search(q, l, timeout=min(timeout, 8), limit=1)
            if snips:
                return _trim(snips[0], limit=540)
        except Exception:
            pass
        # 2) DuckDuckGo Lite: быстрый запасной вариант.
        try:
            snips = _ddg_lite_search(q, l, timeout=min(timeout, 6), limit=1)
            if snips:
                return _trim(snips[0], limit=540)
        except Exception:
            pass
        # 3) Википедия: энциклопедические факты (если API доступен).
        try:
            text = _wiki_api_lookup(q, l, timeout=min(timeout, 4))
            if text:
                return text
        except Exception:
            pass
        # 4) DuckDuckGo HTML POST.
        try:
            snips = _ddg_html_search(q, l, timeout=timeout, limit=2)
            if snips:
                text = " ".join(snips[:2] if len(snips[0]) < 260 else snips[:1])
                return _trim(text, limit=540)
        except Exception:
            pass
        # 5) RSS Bing (отфильтрован по ключевым словам запроса).
        try:
            snips = _bing_rss_search(q, l, timeout=timeout, limit=1)
            if snips:
                return _trim(snips[0], limit=540)
        except Exception:
            pass
        # 6) DuckDuckGo Instant Answer (короткие определения).
        try:
            text = _ddg_lookup(q, timeout=timeout)
            if text:
                return _trim(text, limit=520)
        except Exception:
            pass
        return None

    if lang in ("ru", "en"):
        out = _search_in(query, lang)
        out_lang = lang
    else:
        en_q = translate(query, "auto", "en") or query
        text = _search_in(en_q, "en")
        out = None
        out_lang = "en"
        if text:
            if detect_lang(text) != lang:
                tr = translate(text, "auto", lang)
                out = (tr or text).strip() if tr else text
            else:
                out = text
            out_lang = lang
    if out:
        cache[ck] = out
        _cache_save()
    return out, out_lang


WMO_CODES_RU = {
    0: "ясно", 1: "в основном ясно", 2: "переменная облачность", 3: "облачно",
    45: "туман", 48: "изморозь", 51: "слабая морось", 53: "морось", 55: "сильная морось",
    56: "ледяная морось", 57: "сильная ледяная морось", 61: "небольшой дождь",
    63: "дождь", 65: "сильный дождь", 66: "ледяной дождь", 67: "сильный ледяной дождь",
    71: "небольшой снег", 73: "снег", 75: "сильный снег", 77: "снежные зёрна",
    80: "небольшие ливни", 81: "ливни", 82: "сильные ливни", 85: "небольшой снегопад",
    86: "сильный снегопад", 95: "гроза", 96: "гроза с градом", 99: "сильная гроза с градом",
}


_CITY_FIXES = {
    "питере": "Санкт-Петербург", "петербурге": "Санкт-Петербург", "питер": "Санкт-Петербург",
    "нижнем новгороде": "Нижний Новгород", "великом новгороде": "Великий Новгород",
    "нью-йорке": "Нью-Йорк", "нью йорке": "Нью-Йорк",
}
_RU_CITY_ENDINGS = (
    ("ами", ("",)), ("ями", ("",)), ("ах", ("",)), ("ях", ("",)),
    ("ого", ("",)), ("ому", ("",)), ("ыми", ("",)), ("ими", ("",)),
    ("ых", ("", "ый")), ("их", ("", "ий")), ("ым", ("", "ый")), ("им", ("", "ий")),
    ("ую", ("ая", "яя")), ("юю", ("яя",)), ("ой", ("а", "я")), ("ей", ("я",)),
    ("ою", ("а",)), ("ею", ("я",)), ("ом", ("", "ий")), ("ем", ("", "ий")),
    ("ы", ("а",)), ("и", ("ь", "а", "я")), ("у", ("а", "я")), ("ю", ("я",)),
    ("е", ("", "а", "я")),
)


def _city_geo_ok(form, res):
    """Похож ли результат геокодинга на искомый город.

    Отсекаем «Казанак» вместо «Казань» и «Москверо» вместо «Москва»:
    допускаем точное совпадение или окончание в 1–2 буквы у реального
    населённого пункта («Москв» → «Москва», «Соч» → «Сочи»).
    """
    name = res.get("name") or ""
    norm = lambda s: re.sub(r"[\s\-ьйъы]+", "", (s or "").lower().replace("ё", "е"))
    a, b = norm(form), norm(name)
    if not a or not b:
        return False
    if a == b:
        return True
    # Только типичное окончание именительного падежа: «москв» → «москва»,
    # «соч» → «сочи», «казан» → «казань». Иначе «москве» → «москверо» ложно совпадает.
    if not (0 < len(b) - len(a) <= 2 and b.startswith(a) and res.get("population")):
        return False
    return (b[len(a):] in ("а", "я", "ь", "и", "ы", "й", "о", "е"))


def _geo_pick(form, results):
    """Лучший результат геокодинга для формы названия или None."""
    for res in results or []:
        if res.get("latitude") is not None and _city_geo_ok(form, res):
            return res
    return None


def _word_city_forms(word):
    low = word.lower()
    forms = [word]
    for end, repls in _RU_CITY_ENDINGS:
        if low.endswith(end) and len(low) - len(end) >= 3:
            for r in repls:
                cand = word[: len(word) - len(end)] + r
                if cand and cand not in forms:
                    forms.append(cand)
    return forms


def city_forms(city):
    """Варианты названия города: «в Москве» -> Москва, «Лондоне» -> Лондон и т.п."""
    c = (city or "").strip(" .,!?:;\"'«»()").strip()
    if not c:
        return []
    fix = _CITY_FIXES.get(c.lower())
    if fix:
        return [fix]
    words = c.split()
    if len(words) == 1:
        return _word_city_forms(words[0])
    # Для составных названий («Нижнем Новгороде») перебираем формы слов.
    import itertools
    per_word = [_word_city_forms(w) for w in words[:2]]
    out = []
    for combo in itertools.product(*per_word):
        cand = " ".join(combo)
        if cand not in out:
            out.append(cand)
    return out[:24]


def weather_lookup(city, day_offset=0, timeout=_TIMEOUT):
    """Погода по городу через Open-Meteo (бесплатно, без ключа). None при неудаче."""
    city = (city or "").strip(" .,!?:;")
    if not city:
        return None
    try:
        geo = None
        for form in city_forms(city):
            # Для латиницы запрашиваем английские названия (London → London),
            # для кириллицы — русские (Москва → Москва).
            geo_lang = "ru" if re.search(r"[А-Яа-яЁё]", form) else "en"
            geo_url = (
                "https://geocoding-api.open-meteo.com/v1/search?name="
                + urllib.parse.quote(form) + "&count=5&language=" + geo_lang + "&format=json"
            )
            try:
                data = json.loads(http_get(geo_url, timeout=timeout))
            except Exception:
                continue
            res = _geo_pick(form, data.get("results"))
            if res:
                geo = res
                break
        if not geo:
            return None
        res = geo
        lat, lon = res.get("latitude"), res.get("longitude")
        name = res.get("name") or city
        country = res.get("country") or ""
        f_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
            "&daily=temperature_2m_max,temperature_2m_min,weather_code"
            f"&timezone=auto&forecast_days={max(2, min(4, day_offset + 1))}"
        )
        data = json.loads(http_get(f_url, timeout=timeout))
    except Exception:
        return None
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    # «в городе Москва» — грамматически верно для любого падежа исходного запроса.
    where = f"городе {name} ({country})" if country else f"городе {name}"
    if day_offset <= 0:
        t = cur.get("temperature_2m")
        feels = cur.get("apparent_temperature")
        code = cur.get("weather_code")
        wind = cur.get("wind_speed_10m")
        if t is None:
            return None
        desc = WMO_CODES_RU.get(int(code), "") if code is not None else ""
        parts = [f"Сейчас в {where}: {round(float(t)):+d} °C".replace("+-", "-")]
        if desc:
            parts[0] += f", {desc}"
        if feels is not None:
            parts.append(f"ощущается как {round(float(feels)):+d} °C".replace("+-", "-"))
        if wind is not None:
            parts.append(f"ветер {float(wind):.1f} м/с")
        text = ", ".join(parts) + "."
        dates = daily.get("time") or []
        tmax, tmin = daily.get("temperature_2m_max") or [], daily.get("temperature_2m_min") or []
        if dates and tmax and tmin and len(dates) > 0:
            text += f" Сегодня от {round(float(tmin[0])):+d} до {round(float(tmax[0])):+d} °C.".replace("+-", "-")
        return text
    # завтра / послезавтра
    dates = daily.get("time") or []
    tmax, tmin = daily.get("temperature_2m_max") or [], daily.get("temperature_2m_min") or []
    codes = daily.get("weather_code") or []
    idx = min(day_offset, len(dates) - 1)
    if idx < 0 or idx >= len(dates) or idx >= len(tmax) or idx >= len(tmin):
        return None
    desc = WMO_CODES_RU.get(int(codes[idx]), "") if idx < len(codes) and codes[idx] is not None else ""
    when = "Завтра" if day_offset == 1 else "Послезавтра"
    text = f"{when} в {where}: от {round(float(tmin[idx])):+d} до {round(float(tmax[idx])):+d} °C".replace("+-", "-")
    if desc:
        text += f", {desc}"
    return text + "."


# ---------------------------------------------------------------------------
# Долгая память о пользователе
# ---------------------------------------------------------------------------
def load_memory():
    try:
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return data
    except Exception:
        return {}


def save_memory(data):
    try:
        tmp = MEMORY_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, MEMORY_PATH)
    except Exception:
        pass
