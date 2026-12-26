# -*- coding: utf-8 -*-
"""Minio Big - сборка большого смешанного корпуса для модели ~88M.

Берёт:
  * синтетические диалоги из data/chat_corpus.txt (prepare_chat.py);
  * русскую классику (public domain) из data/real/ruslit_corpus*.jsonl;
  * живые диалоги из data/real/russian_dialogues*.jsonl (2 реплики);
  * многоходовые диалоги из data/real/russian_dialogues_2*.jsonl.gz;
  * бытовые вопросы-ответы yandex_q из data/ru_turbo_saiga.jsonl.zst.

Всё приводится к формату чата `> пользователь\\n< Минио\\n`, классика идёт
как обычный текст (без ролей).

Этапы:
  --stage 1 (по умолчанию) -> data/chat_corpus_big.txt   (перый прогон 12 ч)
  --stage 2                 -> data/chat_corpus_big2.txt  (продолжение 2-4 суток:
                               больше диалогов и классики, скачанных --stage2)

Запуск:
  python fetch_real_data.py            # первые 150 МБ
  python fetch_real_data.py --stage2   # ещё ~445 МБ для продолжения
  python prepare_chat.py
  python prepare_corpus_big.py --stage 1
  python prepare_corpus_big.py --stage 2
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, "data")
REAL = os.path.join(DATA, "real")
SYN = os.path.join(DATA, "chat_corpus.txt")
SAIGA = os.path.join(DATA, "ru_turbo_saiga.jsonl.zst")

SEED = 2027
MB = 1024 * 1024
STAGES = {
    1: dict(
        out="chat_corpus_big.txt",
        lit_files=["ruslit_corpus_head.jsonl"],
        dlg1_files=["russian_dialogues_head.jsonl"],
        dlg2_file="russian_dialogues_2_head.jsonl.gz",
        targets={"lit": 13 * MB, "dlg1": 6 * MB, "dlg2": 20 * MB, "saiga": 14 * MB},
        lit_cap=80_000,
    ),
    2: dict(
        out="chat_corpus_big2.txt",
        lit_files=["ruslit_corpus_head.jsonl", "ruslit_corpus_more.jsonl"],
        dlg1_files=["russian_dialogues_head.jsonl", "russian_dialogues_more.jsonl"],
        dlg2_file="russian_dialogues_2_155mb.jsonl.gz",
        targets={"lit": 30 * MB, "dlg1": 18 * MB, "dlg2": 120 * MB, "saiga": 14 * MB},
        lit_cap=120_000,
    ),
}
URL_RE = re.compile(r"https?://|www\.|\b[\w-]+\.(?:ru|com|org|net|su|io|me)\b|@[A-Za-z0-9_]{3,}")
# Мат и грубая брань в живых диалогах: для дружелюбного ассистента не нужны.
OBSCENE_RE = re.compile(
    r"(?iu)(?:"
    r"ху[йяеё]|хуил|хуес|пизд|(?<![а-яё])бля(?!х)|блят|"
    r"еба[тлн]|ебал|ебан|ебуч|ебет|ёб[а-яё]{0,3}|заеб|наеб|отъеб|уеб|въеб|"
    r"мудак|мудач|мудил|(?<![а-яё])манда(?!рин)|залуп|"
    r"гандон|гондон|долбо[её]б|дебил[ка]?|"
    r"сука|суки|суку|сучк|сукой|"
    r"шлюх|дроч|херн|хер(?:а|я|у|е|ы|ой)(?![а-яё])|"
    r"пидор|пидар|педик(?!юр)"
    r")"
)
SPACE_RE = re.compile(r"[ \t]+")
MULTINL_RE = re.compile(r"\n{3,}")


def clean(s):
    s = str(s or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    s = "\n".join(SPACE_RE.sub(" ", line).strip() for line in s.split("\n"))
    return MULTINL_RE.sub("\n\n", s).strip()


def clean_msg(s):
    """Однострочная реплика диалога."""
    s = clean(s).replace("\n", " ")
    s = SPACE_RE.sub(" ", s).strip()
    s = s.lstrip(">").strip()  # чтобы не ломать маркеры ролей в начале строки
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)
    return s


def cyr_ratio(s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё")
    return cyr / len(letters)


def ok_msg(s, lo, hi, min_cyr=0.55):
    if not (lo <= len(s) <= hi):
        return False
    if cyr_ratio(s) < min_cyr:
        return False
    if URL_RE.search(s):
        return False
    if OBSCENE_RE.search(s):
        return False
    return True


def split_chunks(text, min_len=1200, max_len=2200):
    """Режет длинный текст на куски по абзацам/предложениям."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_len, n)
        if end < n:
            cut = text.rfind("\n\n", start + min_len, end)
            if cut == -1:
                cut = text.rfind(" ", start + min_len, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if len(piece) >= 200:
            chunks.append(piece)
        start = max(end, start + 1)
    return chunks


def load_synthetic():
    if not os.path.exists(SYN):
        print("[warn] нет data/chat_corpus.txt — запустите prepare_chat.py")
        return []
    text = open(SYN, encoding="utf-8").read()
    return [("synthetic", text)]


def load_literature(files, target_chars, lit_cap, rng):
    works = []
    for name in files:
        path = os.path.join(REAL, name)
        if not os.path.exists(path):
            print("[warn] нет", path)
            continue
        n0 = len(works)
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                if o.get("type") != "prose":
                    continue  # стихи не нужны для чата
                t = clean(o.get("text") or "")
                if len(t) < 3000:
                    continue
                works.append((str(o.get("author") or "?"), t))
        print(f"   [lit] {name}: +{len(works) - n0} произведений")
    # перемешиваем и берём разные произведения; каждое ограничиваем lit_cap символов
    rng.shuffle(works)
    items, total = [], 0
    for author, t in works:
        if total >= target_chars:
            break
        # чистим строки с низкой долей кириллицы (иноязычные вставки, OCR-мусор)
        lines = []
        for line in t.split("\n"):
            if not line.strip():
                lines.append("")
                continue
            if len(line) >= 20 and cyr_ratio(line) < 0.55:
                continue
            lines.append(line)
        t = clean("\n".join(lines))
        if len(t) < 3000:
            continue
        t = t[:lit_cap]
        # не обрываем посреди слова/строки
        sp = t.rfind("\n")
        if sp > len(t) - 400:
            t = t[:sp]
        for p in split_chunks(t):
            if total >= target_chars:
                break
            items.append(("lit", p + "\n"))
            total += len(p) + 1
    print(f"[lit] {len(items)} фрагментов из {min(len(works), len(works))} произведений, {total:,} символов")
    return items


def load_dialogue_v1(files, target_chars, seen):
    items, total = [], 0
    for name in files:
        path = os.path.join(REAL, name)
        if not os.path.exists(path):
            print("[warn] нет", path)
            continue
        n0, c0 = len(items), total
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if total >= target_chars:
                    break
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                if o.get("relevance") != 1:
                    continue
                q = clean_msg(o.get("question"))
                a = clean_msg(o.get("answer"))
                if not ok_msg(q, 8, 300, 0.6) or not ok_msg(a, 6, 400, 0.6):
                    continue
                if q.lower() == a.lower() or q in seen:
                    continue
                seen.add(q)
                d = f"> {q}\n< {a}\n"
                items.append(("dlg1", d))
                total += len(d)
        print(f"   [dlg1] {name}: +{len(items) - n0} пар, +{total - c0:,} символов")
    print(f"[dlg1] {len(items)} пар, {total:,} символов")
    return items


def load_dialogue_v2(name, target_chars, seen):
    path = os.path.join(REAL, name)
    if not os.path.exists(path):
        print("[warn] нет", path)
        return []
    items, total = [], 0
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if total >= target_chars:
                    break
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                sample = o.get("sample") or []
                msgs = []
                for m in sample:
                    m = clean_msg(m)
                    if not ok_msg(m, 4, 300, 0.55):
                        break
                    msgs.append(m)
                if len(msgs) < 3:
                    continue
                if len(msgs) % 2:
                    msgs = msgs[:-1]
                dlen = sum(len(m) for m in msgs)
                if not (40 <= dlen <= 1200):
                    continue
                key = msgs[0]
                if key in seen:
                    continue
                seen.add(key)
                lines = []
                for i, m in enumerate(msgs):
                    lines.append(("> " if i % 2 == 0 else "< ") + m)
                d = "\n".join(lines) + "\n"
                items.append(("dlg2", d))
                total += len(d)
    except (EOFError, OSError) as e:
        # файл скачан частично (Range), конец gzip-потока обрезан — это нормально
        print(f"[dlg2] gzip-поток закончился на границе скачанного файла ({type(e).__name__})")
    print(f"[dlg2] {name}: {len(items)} диалогов, {total:,} символов")
    return items


def load_saiga_yandex(target_chars, seen):
    if not os.path.exists(SAIGA):
        print("[warn] нет", SAIGA)
        return []
    import zstandard as zstd
    items, total = [], 0
    dctx = zstd.ZstdDecompressor()
    with open(SAIGA, "rb") as fh, dctx.stream_reader(fh) as reader:
        buf = b""
        done = False
        while not done:
            chunk = reader.read(1 << 20)
            if not chunk:
                break
            buf += chunk
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                if total >= target_chars:
                    done = True
                    break
                if not line.strip():
                    continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                if o.get("source") != "yandex_q":
                    continue
                msgs = []
                for m in o.get("messages") or []:
                    m = clean_msg(m.get("content"))
                    if not ok_msg(m, 8, 500, 0.6):
                        break
                    msgs.append(m)
                if len(msgs) < 2:
                    continue
                if len(msgs) % 2:
                    msgs = msgs[:-1]
                dlen = sum(len(m) for m in msgs)
                if not (40 <= dlen <= 1500):
                    continue
                key = msgs[0]
                if key in seen:
                    continue
                seen.add(key)
                lines_out = []
                for i, m in enumerate(msgs):
                    lines_out.append(("> " if i % 2 == 0 else "< ") + m)
                d = "\n".join(lines_out) + "\n"
                items.append(("saiga", d))
                total += len(d)
    print(f"[saiga] {len(items)} диалогов yandex_q, {total:,} символов")
    return items


def main(argv=None):
    p = argparse.ArgumentParser(description="Minio Big corpus builder")
    p.add_argument("--stage", type=int, default=1, choices=[1, 2])
    args = p.parse_args(argv)
    cfg = STAGES[args.stage]
    t0 = time.time()
    print(f"=== stage {args.stage} -> {cfg['out']} ===", flush=True)
    rng = random.Random(SEED)
    parts = []
    parts.extend(load_synthetic())
    seen = set()
    parts.extend(load_literature(cfg["lit_files"], cfg["targets"]["lit"], cfg["lit_cap"], rng))
    parts.extend(load_dialogue_v1(cfg["dlg1_files"], cfg["targets"]["dlg1"], seen))
    parts.extend(load_dialogue_v2(cfg["dlg2_file"], cfg["targets"]["dlg2"], seen))
    parts.extend(load_saiga_yandex(cfg["targets"]["saiga"], seen))
    rng.shuffle(parts)
    stats = {}
    for src, text in parts:
        n, c = stats.get(src, (0, 0))
        stats[src] = (n + 1, c + len(text))
    corpus = "".join(text for _, text in parts)
    out_path = os.path.join(DATA, cfg["out"])
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(corpus)
    print(f"[mix] {len(parts):,} фрагментов -> {len(corpus):,} символов, {os.path.getsize(out_path) / MB:.1f} МБ", flush=True)
    for src, (n, c) in stats.items():
        print(f"   {src:10s} {n:7,d} фрагм. {c:12,d} симв. ({c / len(corpus) * 100:.1f}%)")
    print(f"[done] {out_path} за {time.time() - t0:.1f} с", flush=True)
    # оценка числа токенов нашим BPE
    try:
        from train_gpu import load_bpe
        tok = load_bpe(os.path.join(DATA, "chat_vocab_4096.json"))
        t1 = time.time()
        ids = tok.encode(corpus)
        print(f"[bpe] {len(ids):,} токенов ({len(corpus) / len(ids):.2f} симв./токен), кодирование {time.time() - t1:.1f} с", flush=True)
    except Exception as e:
        print("[bpe] оценка токенов не удалась:", e)


if __name__ == "__main__":
    main()
