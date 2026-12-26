# -*- coding: utf-8 -*-
"""Minio Big - загрузка частей открытых русскоязычных датасетов с Hugging Face.

Скачиваются только первые N МБ каждого файла (HTTP Range), чтобы не занимать
гигабайты диска.  Файлы кладутся в data/real/ и затем используются
prepare_corpus_big.py.  Запуск повторно безопасен: уже скачанные файлы с
ожидаемым размером пропускаются.

Источники (лицензии — на страницах датасетов):
  * RafaelUI/russian_literature — публичное достояние (авторы умерли >70 лет).
  * Den4ikAI/russian_dialogues (MIT) — короткие пары «вопрос-ответ» из Telegram.
  * Den4ikAI/russian_dialogues_2 (MIT) — многоходовые диалоги из Telegram (gzip).
"""
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "data", "real")
MB = 1024 * 1024

SOURCES = [
    # (имя файла, URL, начало байта, сколько байт скачать)
    ("ruslit_corpus_head.jsonl",
     "https://huggingface.co/datasets/RafaelUI/russian_literature/resolve/main/ruslit_corpus.jsonl",
     0, 70 * MB),
    ("russian_dialogues_head.jsonl",
     "https://huggingface.co/datasets/Den4ikAI/russian_dialogues/resolve/main/dataset.jsonl",
     0, 45 * MB),
    ("russian_dialogues_2_head.jsonl.gz",
     "https://huggingface.co/datasets/Den4ikAI/russian_dialogues_2/resolve/main/dataset.jsonl.gz",
     0, 35 * MB),
]

# Вторая порция — для продолжения обучения 88M после первых 12 часов.
SOURCES_STAGE2 = [
    ("ruslit_corpus_more.jsonl",
     "https://huggingface.co/datasets/RafaelUI/russian_literature/resolve/main/ruslit_corpus.jsonl",
     70 * MB, 140 * MB),
    ("russian_dialogues_more.jsonl",
     "https://huggingface.co/datasets/Den4ikAI/russian_dialogues/resolve/main/dataset.jsonl",
     45 * MB, 150 * MB),
    # gzip нельзя резать с середины, поэтому качаем цельный кусок с начала
    ("russian_dialogues_2_155mb.jsonl.gz",
     "https://huggingface.co/datasets/Den4ikAI/russian_dialogues_2/resolve/main/dataset.jsonl.gz",
     0, 155 * MB),
]


def fetch_part(url, dst, start, nbytes, timeout=120):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{start + nbytes - 1}",
        "User-Agent": "Mozilla/5.0 (MinioAI corpus fetcher)",
    })
    t0 = time.time()
    got = 0
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if got >= nbytes:
                break
    if got < 1024:
        os.remove(tmp)
        raise RuntimeError(f"слишком мало данных: {got} байт")
    os.replace(tmp, dst)
    print(f"[ok] {os.path.basename(dst)}: {got / MB:.1f} МБ за {time.time() - t0:.0f} с", flush=True)
    return got


def main(argv=None):
    stage2 = "--stage2" in (argv if argv is not None else sys.argv[1:])
    sources = SOURCES + (SOURCES_STAGE2 if stage2 else [])
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        try:
            manifest = json.load(open(manifest_path, encoding="utf-8"))
        except Exception:
            manifest = {}
    for name, url, start, nbytes in sources:
        dst = os.path.join(OUT_DIR, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 1024:
            print(f"[skip] {name}: уже есть ({os.path.getsize(dst) / MB:.1f} МБ)")
        else:
            try:
                fetch_part(url, dst, start, nbytes)
            except Exception as e:
                print(f"[fail] {name}: {e}", flush=True)
                continue
        manifest[name] = {"url": url, "start": start, "bytes": os.path.getsize(dst),
                          "requested_bytes": nbytes}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("[done] data/real")


if __name__ == "__main__":
    main()
