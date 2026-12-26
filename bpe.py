# -*- coding: utf-8 -*-
"""
Minio AI - character-level BPE tokenizer (pure Python, no dependencies).

Unlike the plain char-level tokenizer, BPE merges frequent character pairs into
subword tokens (e.g. common Russian endings, whole short words, "> ", "\\n< ").
This makes the model's context span ~2-3x more text for the same block size
and drastically reduces "invented" spelling mistakes.

File format (vocab.json):
  {"type": "bpe", "chars": [...], "merges": [[a, b], ...]}
Token id 0..len(chars)-1 are single characters; each merge appends chars+a+b.
"""
import json
import re

import numpy as np

# Pre-tokenization: leading space sticks to a word, numbers grouped, punctuation separate.
_SPLIT_RE = re.compile(r" ?[A-Za-zА-Яа-яЁё]+| ?\d+| ?[^\sA-Za-zА-Яа-яЁё\d]|\s+")


def split_pieces(text):
    return _SPLIT_RE.findall(text)


class BPETokenizer:
    def __init__(self, chars, merges):
        self.chars = list(chars)
        self.merges = [tuple(m) for m in merges]
        self.itos = []
        self.stoi = {}
        for c in self.chars:
            self._add(c)
        for a, b in self.merges:
            self._add(a + b)
        # rank of each merge pair (lower = applied earlier)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache = {}

    def _add(self, tok):
        if tok not in self.stoi:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def __len__(self):
        return len(self.itos)

    # -- training -----------------------------------------------------------
    @classmethod
    def train(cls, text, vocab_size=1024, verbose=False):
        chars = sorted(set(text))
        # pieces with frequency
        freq = {}
        for p in split_pieces(text):
            if p:
                freq[p] = freq.get(p, 0) + 1
        # each unique piece as list of single-char tokens + weight
        words = [[list(p), n] for p, n in freq.items()]
        merges = []

        cur_vocab = set(chars)
        while len(cur_vocab) < vocab_size:
            counts = {}
            for tokens, w in words:
                if len(tokens) < 2:
                    continue
                for i in range(len(tokens) - 1):
                    pair = (tokens[i], tokens[i + 1])
                    counts[pair] = counts.get(pair, 0) + w
            if not counts:
                break
            # most frequent pair, deterministic tie-break
            best = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if counts[best] < 2:
                break
            a, b = best
            ab = a + b
            merges.append((a, b))
            cur_vocab.add(ab)
            # apply merge in all pieces
            new_words = []
            for tokens, w in words:
                if len(tokens) >= 2:
                    out = []
                    i = 0
                    n = len(tokens)
                    while i < n:
                        if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
                            out.append(ab)
                            i += 2
                        else:
                            out.append(tokens[i])
                            i += 1
                    tokens = out
                new_words.append([tokens, w])
            words = new_words
            if verbose and len(merges) % 100 == 0:
                print(f"  bpe merge {len(merges)}: vocab={len(cur_vocab)} pair={best!r} count={counts[best]}", flush=True)
        return cls(chars, merges)

    # -- encoding -----------------------------------------------------------
    def _encode_piece(self, piece):
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        tokens = list(piece)
        ranks = self.ranks
        while len(tokens) >= 2:
            best_i = -1
            best_r = None
            for i in range(len(tokens) - 1):
                r = ranks.get((tokens[i], tokens[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best_r = r
                    best_i = i
            if best_i < 0:
                break
            tokens[best_i:best_i + 2] = [tokens[best_i] + tokens[best_i + 1]]
        # map to ids; unknown single chars -> skip (should not happen for corpus text)
        ids = []
        stoi = self.stoi
        for t in tokens:
            i = stoi.get(t)
            if i is None:
                # fall back to individual chars that exist
                for ch in t:
                    j = stoi.get(ch)
                    if j is not None:
                        ids.append(j)
            else:
                ids.append(i)
        if len(self._cache) < 200000:
            self._cache[piece] = ids
        return ids

    def encode(self, text):
        ids = []
        for piece in split_pieces(text):
            ids.extend(self._encode_piece(piece))
        return np.array(ids, dtype=np.int32)

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    # -- persistence --------------------------------------------------------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "bpe", "chars": self.chars, "merges": [list(m) for m in self.merges]},
                      f, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return cls(obj["chars"], obj["merges"])
