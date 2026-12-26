# -*- coding: utf-8 -*-
"""
Minio AI — зрение (готовые модели из интернета).

Что умеет:
  * describe_image(path)      — описание фотографии (BLIP image captioning,
                                 ~950 МБ, скачивается один раз в models/);
  * answer_question(path, q)  — ответ на вопрос по фото (ViLT VQA, ~450 МБ).

Генерация картинок (SD-Turbo) и внешний сервис удалены из проекта.
Никакого обучения «под фото» не требуется: используются предобученные
модели с Hugging Face. Это отдельные модели вокруг 88M-чата, его веса
(out_chat_100m/minio_chat.pt) не меняются. Модели грузятся лениво, при
первом запросе; найденное кэшируется в папке `models/` этого проекта.
"""
import io
import os
import re
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
IMAGES_DIR = os.path.join(HERE, "out_images")

CAPTION_REPO = "Salesforce/blip-image-captioning-base"
VQA_REPO = "dandelin/vilt-b32-finetuned-vqa"
# Готовые кэши моделей (скачаны заранее в models/<имя>).
CAPTION_CACHE = os.path.join(MODELS_DIR, "blip-image-captioning-base")
VQA_CACHE = os.path.join(MODELS_DIR, "vilt-vqa")

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_lock = threading.RLock()
_caption_model = None
_caption_proc = None
_caption_device = None
_vqa_model = None
_vqa_proc = None
_vqa_device = None


class VisionUnavailable(RuntimeError):
    pass


def _torch():
    try:
        import torch
        return torch
    except Exception as e:  # pragma: no cover
        raise VisionUnavailable(f"не установлен torch ({e})")


def _pick_device(torch, min_free_mb=1500):
    if torch.cuda.is_available():
        try:
            free, _total = torch.cuda.mem_get_info()
            if free >= min_free_mb * 1024 * 1024:
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def _load_pretrained(cls_name, repo, cache_dir=None, local_first=True):
    import transformers
    cls = getattr(transformers, cls_name, None)
    if cls is None:
        raise VisionUnavailable(
            f"в установленной версии transformers нет {cls_name} "
            f"({getattr(transformers, '__version__', '?')})"
        )
    cdir = cache_dir or MODELS_DIR
    if local_first:
        try:
            return cls.from_pretrained(repo, cache_dir=cdir, local_files_only=True)
        except Exception:
            pass
    return cls.from_pretrained(repo, cache_dir=cdir)


def _load_processor(cls_name, repo, cache_dir=None, local_first=True):
    import transformers
    cls = getattr(transformers, cls_name, None)
    if cls is None:
        raise VisionUnavailable(f"в transformers нет {cls_name}")
    cdir = cache_dir or MODELS_DIR
    if local_first:
        try:
            return cls.from_pretrained(repo, cache_dir=cdir, local_files_only=True)
        except Exception:
            pass
    return cls.from_pretrained(repo, cache_dir=cdir)


def _has_weights(cache_dir, min_bytes=100 * 1024 * 1024):
    """Есть ли в кэше уже скачанные веса (суммарно не меньше min_bytes)."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return False
    total = 0
    for root, _dirs, files in os.walk(cache_dir):
        for f in files:
            if f.endswith((".bin", ".safetensors")):
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        if total >= min_bytes:
            return True
    return False


def caption_available():
    """Скачана ли модель описания фото (BLIP, ~950 МБ)."""
    return _has_weights(CAPTION_CACHE)


def vqa_available():
    """Скачана ли модель вопросов по фото (ViLT, ~450 МБ)."""
    return _has_weights(VQA_CACHE)


def _open_image(path):
    if not path or not os.path.exists(path):
        raise VisionUnavailable(f"файл с фото не найден: {path}")
    if os.path.isdir(path):
        raise VisionUnavailable("нужен файл изображения, а не папка")
    try:
        from PIL import Image, ImageOps
    except Exception as e:
        raise VisionUnavailable(f"не установлена библиотека Pillow ({e}); выполни: pip install pillow")
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        # Огромные фото уменьшаем, чтобы не забивать память (модели видят 384–512 px).
        if max(img.size) > 1600:
            img.thumbnail((1600, 1600))
        return img
    except VisionUnavailable:
        raise
    except Exception as e:
        raise VisionUnavailable(f"не удалось открыть изображение: {e}")


def _get_caption_model():
    global _caption_model, _caption_proc, _caption_device
    with _lock:
        if _caption_model is not None:
            return _caption_model, _caption_proc, _caption_device
        torch = _torch()
        try:
            proc = _load_processor("BlipProcessor", CAPTION_REPO, CAPTION_CACHE)
            model = _load_pretrained("BlipForConditionalGeneration", CAPTION_REPO, CAPTION_CACHE)
        except VisionUnavailable:
            raise
        except Exception as e:
            raise VisionUnavailable(
                f"не удалось загрузить модель описания фото ({type(e).__name__}: {str(e)[:160]})"
            )
        dev = _pick_device(torch, 1200)
        model = model.to(dev).eval()
        if dev.type == "cuda":
            model = model.half()
        _caption_model, _caption_proc, _caption_device = model, proc, dev
        return _caption_model, _caption_proc, _caption_device


def _get_vqa_model():
    global _vqa_model, _vqa_proc, _vqa_device
    with _lock:
        if _vqa_model is not None:
            return _vqa_model, _vqa_proc, _vqa_device
        torch = _torch()
        try:
            proc = _load_processor("ViltProcessor", VQA_REPO, VQA_CACHE)
            model = _load_pretrained("ViltForQuestionAnswering", VQA_REPO, VQA_CACHE)
        except VisionUnavailable:
            raise
        except Exception as e:
            raise VisionUnavailable(
                f"не удалось загрузить модель вопросов по фото ({type(e).__name__}: {str(e)[:160]})"
            )
        dev = _pick_device(torch, 900)
        model = model.to(dev).eval()
        _vqa_model, _vqa_proc, _vqa_device = model, proc, dev
        return _vqa_model, _vqa_proc, _vqa_device


_PREFIX_RE = None

# Частые односложные ответы ViLT: переводчик без контекста переводит «orange»
# как «апельсин», поэтому для русского берём готовые формулировки.
_VQA_RU = {
    "yes": "да", "no": "нет",
    "orange": "оранжевый", "red": "красный", "blue": "синий", "green": "зелёный",
    "yellow": "жёлтый", "black": "чёрный", "white": "белый", "brown": "коричневый",
    "pink": "розовый", "purple": "фиолетовый", "gray": "серый", "grey": "серый",
    "silver": "серебристый", "gold": "золотистый", "golden": "золотистый",
    "tan": "бежевый", "beige": "бежевый", "maroon": "бордовый", "dark": "тёмный",
    "light": "светлый", "blond": "светловолосый", "brunette": "брюнетка",
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "cat": "кот", "dog": "собака", "man": "мужчина", "woman": "женщина",
    "boy": "мальчик", "girl": "девочка", "child": "ребёнок", "person": "человек",
    "people": "люди", "window": "окно", "table": "стол", "desk": "стол",
    "chair": "стул", "couch": "диван", "sofa": "диван", "bed": "кровать",
    "bowl": "миска", "plate": "тарелка", "cup": "чашка", "glass": "стакан",
    "bottle": "бутылка", "fork": "вилка", "spoon": "ложка", "knife": "нож",
    "food": "еда", "soup": "суп", "pizza": "пицца", "cake": "торт",
    "fruit": "фрукт", "apple": "яблоко", "banana": "банан", "water": "вода",
    "sky": "небо", "grass": "трава", "tree": "дерево", "snow": "снег",
    "beach": "пляж", "ocean": "океан", "sea": "море", "river": "река",
    "room": "комната", "kitchen": "кухня", "bathroom": "ванная", "bedroom": "спальня",
    "street": "улица", "road": "дорога", "building": "здание", "house": "дом",
    "train": "поезд", "bus": "автобус", "car": "машина", "truck": "грузовик",
    "bicycle": "велосипед", "motorcycle": "мотоцикл", "airplane": "самолёт",
    "boat": "лодка", "shirt": "рубашка", "pants": "брюки", "jeans": "джинсы",
    "jacket": "куртка", "coat": "пальто", "hat": "шляпа", "shoes": "обувь",
    "dress": "платье", "skirt": "юбка", "sitting": "сидит", "standing": "стоит",
    "walking": "идёт", "eating": "ест", "drinking": "пьёт", "playing": "играет",
    "sleeping": "спит", "running": "бежит", "jumping": "прыгает", "smiling": "улыбается",
    "riding": "едет", "holding": "держит", "looking": "смотрит", "flying": "летит",
    "swimming": "плывёт", "lying": "лежит", "parked": "припаркован", "open": "открыт",
    "closed": "закрыт", "large": "большой", "big": "большой", "small": "маленький",
    "little": "маленький", "long": "длинный", "short": "короткий", "tall": "высокий",
    "wooden": "деревянный", "metal": "металлический", "plastic": "пластиковый",
    "brick": "кирпичный", "stone": "каменный", "leather": "кожаный", "paper": "бумажный",
    "concrete": "бетонный", "winter": "зима", "summer": "лето", "spring": "весна",
    "fall": "осень", "autumn": "осень", "day": "день", "night": "ночь",
    "morning": "утро", "evening": "вечер", "inside": "внутри", "outside": "снаружи",
}


def _translate_answer(ans_en, lang):
    lang = (lang or "en").split("-")[0].lower()
    if lang == "en":
        return ans_en
    if lang == "ru":
        key = re.sub(r"[^a-z0-9 ]", "", ans_en.lower()).strip()
        if key in _VQA_RU:
            return _VQA_RU[key]
    return _tr(ans_en, "en", lang) or ans_en


def _clean_caption(text):
    global _PREFIX_RE
    if _PREFIX_RE is None:
        _PREFIX_RE = re.compile(
            r"^\s*(?:a|an|the)\s+(?:detailed\s+|close-up\s+)?"
            r"(?:photo|photograph|picture|image|snapshot)\s+(?:of|showing|with)\s+",
            flags=re.I,
        )
    t = " ".join((text or "").split()).strip()
    for _ in range(3):
        nt = _PREFIX_RE.sub("", t).strip()
        if nt == t:
            break
        t = nt
    t = t.strip(" .;:,-")
    if t:
        t = t[0].upper() + t[1:]
    return t


def _tr(text, src, dst):
    """Перевод через net_skills; при неудаче вернуть исходный текст."""
    if not text or not dst or src == dst:
        return text
    try:
        import net_skills as net
        out = net.translate(text, src, dst)
        if out and out.strip():
            return out.strip()
    except Exception:
        pass
    return text


def describe_image(path, lang="ru"):
    """Краткое описание фото на языке lang (по умолчанию по-русски)."""
    img = _open_image(path)
    torch = _torch()
    model, proc, dev = _get_caption_model()
    # Условный промпт «a photo of» даёт более связные подписи, чем безусловный.
    caption_en = ""
    for cond in ("a photo of", None):
        try:
            if cond:
                inputs = proc(images=img, text=cond, return_tensors="pt")
            else:
                inputs = proc(images=img, return_tensors="pt")
            if dev.type == "cuda":
                inputs = {
                    k: (v.to(dev).half() if v.is_floating_point() else v.to(dev))
                    for k, v in inputs.items()
                }
            else:
                inputs = {k: (v.to(dev) if v.is_floating_point() else v.to(dev)) for k, v in inputs.items()}
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=42, num_beams=3)
            text = proc.decode(out[0], skip_special_tokens=True)
            caption_en = _clean_caption(text)
            if caption_en and len(caption_en) >= 4:
                break
        except Exception:
            caption_en = ""
        finally:
            if dev.type == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    if not caption_en:
        raise VisionUnavailable("не получилось описать фото")
    if lang and lang != "en":
        return _tr(caption_en, "en", lang)
    return caption_en


def answer_question(path, question, lang="ru"):
    """Ответить на вопрос по фото (ViLT VQA). Возвращает строку или None."""
    q = " ".join((question or "").split()).strip()
    if not q:
        return None
    img = _open_image(path)
    torch = _torch()
    model, proc, dev = _get_vqa_model()
    q_en = q
    if lang and lang != "en":
        q_en = _tr(q, lang, "en")
    # Если перевод не удался и вопрос не латиницей — VQA почти наверняка не поймёт.
    if not re_has_latin(q_en):
        q_en = _tr(q, "auto", "en")
        if not re_has_latin(q_en):
            return None
    try:
        inputs = proc(img, q_en, return_tensors="pt").to(dev)
        with torch.inference_mode():
            logits = model(**inputs).logits
        idx = int(logits[0].argmax(-1).item())
        ans_en = str(model.config.id2label[idx]).strip()
    except Exception:
        return None
    finally:
        if dev.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
    if not ans_en:
        return None
    return _translate_answer(ans_en, lang).strip()


def re_has_latin(text):
    import re
    return bool(re.search(r"[A-Za-z]", text or ""))


def status():
    """Краткая сводка для /learn, /help или отладки."""
    return {
        "caption_model": _caption_model is not None,
        "caption_downloaded": caption_available(),
        "vqa_model": _vqa_model is not None,
        "vqa_downloaded": vqa_available(),
        "caption_cache": CAPTION_CACHE,
        "vqa_cache": VQA_CACHE,
        "models_dir": MODELS_DIR,
        "images_dir": IMAGES_DIR,
    }
