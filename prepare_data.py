# -*- coding: utf-8 -*-
"""Minio AI - corpus preparation (no third-party dependencies).

Downloads two public-domain corpora and writes a single clean text file:
  data/ru_pushkin.raw  -> lib.ru, koi8-r, HTML wrapper
  data/en_shakespeare.raw -> Tiny Shakespeare, UTF-8

Output: data/corpus.txt
"""
import html
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)

SOURCES = {
    "ru_pushkin.raw": "http://lib.ru/LITRA/PUSHKIN/p4.txt",
    "en_shakespeare.raw": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def fetch(name, url):
    path = os.path.join(DATA, name)
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        print(f"[skip] {name} already downloaded ({os.path.getsize(path)} bytes)")
        return path
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (MinioAI corpus builder)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = r.read()
    with open(path, "wb") as f:
        f.write(payload)
    print(f"[ok  ] {name}: {len(payload)} bytes")
    return path


def clean_lines(text, drop_patterns):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "")
    out = []
    for line in text.split("\n"):
        line = line.rstrip()
        if not line.strip():
            out.append("")
            continue
        if any(p.search(line) for p in drop_patterns):
            continue
        out.append(line)
    joined = "\n".join(out)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def strip_html(raw):
    # remove script/style just in case
    raw = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?is)<!--.*?-->", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", "\n", raw)
    return html.unescape(raw)


def build_pushkin(path):
    raw = open(path, "rb").read().decode("koi8-r", errors="replace")
    start = raw.lower().find("<pre>", 100)
    end = raw.lower().rfind("<pre><hr")
    if end < 0:
        end = len(raw)
    if start < 0:
        start = 0
    text = strip_html(raw[start:end])
    drops = [
        re.compile(r"^\s*(Lib\.ru|Last-modified|Copyright|\(c\)|http://|https://|www\.)", re.I),
        re.compile(r"^\s*(Fb2|Epub|Fine HTML|Printed version|txt\(Word|Lib\.ru html|go\b)", re.I),
        re.compile(r"^\s*-{5,}\s*$"),
        re.compile(r"^\s*[<>]{2,}\s*$"),
    ]
    return clean_lines(text, drops)


def build_shakespeare(path):
    text = open(path, "rb").read().decode("utf-8", errors="replace")
    drops = [re.compile(r"^\s*<<<", re.I)]
    return clean_lines(text, drops)


def main():
    ru = build_pushkin(fetch("ru_pushkin.raw", SOURCES["ru_pushkin.raw"]))
    en = build_shakespeare(fetch("en_shakespeare.raw", SOURCES["en_shakespeare.raw"]))

    # Keep a balanced bilingual corpus: all Russian (~440k chars) + English (~1.1M).
    corpus = (
        "\n\n===== РУССКИЙ ТЕКСТ (А. С. Пушкин) =====\n\n"
        + ru
        + "\n\n===== ENGLISH TEXT (William Shakespeare) =====\n\n"
        + en
        + "\n"
    )
    out = os.path.join(DATA, "corpus.txt")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(corpus)
    print(f"[done] {out}: {len(corpus):,} chars")
    print(f"       russian block: {len(ru):,} chars, english block: {len(en):,} chars")
    vocab = sorted(set(corpus))
    print(f"       unique characters (vocab): {len(vocab)}")
    print(f"       sample ru: {ru[:160]!r}")
    print(f"       sample en: {en[:160]!r}")


if __name__ == "__main__":
    main()
