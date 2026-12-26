# -*- coding: utf-8 -*-
"""
Minio AI - a small GPT-style language model implemented from scratch in pure NumPy.

No PyTorch, no TensorFlow, no JAX. Only NumPy + Python standard library.
Designed to train on the local CPU (Intel Xeon E3-1270 v3, 8 threads, 17 GB RAM).

Architecture: decoder-only Transformer (GPT), pre-LayerNorm, causal multi-head
self-attention, GELU MLP, learned token + positional embeddings, char-level vocab.

Usage:
  python minio.py train --max-steps 2000 --time-budget 900
  python minio.py sample --prompt "Александр" --tokens 400
  python minio.py info
"""

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from bpe import BPETokenizer  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "out")
CORPUS = os.path.join(DATA_DIR, "corpus.txt")

DTYPE = np.float32
LN_EPS = 1e-5


# ---------------------------------------------------------------------------
# Tokenizer (character level)
# ---------------------------------------------------------------------------
class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return cls(obj["chars"])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "char", "chars": self.chars}, f, ensure_ascii=False, indent=0)

    def encode(self, text):
        unk = self.stoi.get("\ufffd", 0)
        return np.array([self.stoi.get(c, unk) for c in text], dtype=np.int32)

    def decode(self, ids):
        return "".join(self.itos.get(int(i), "\ufffd") for i in ids)

    def __len__(self):
        return len(self.chars)


def load_tokenizer(path):
    """Load either a char-level or a BPE tokenizer from vocab.json."""
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if obj.get("type") == "bpe":
        return BPETokenizer(obj["chars"], obj["merges"])
    return CharTokenizer(obj["chars"])


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------
def softmax_last(x):
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


def layernorm_fwd(x, gamma, beta):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + LN_EPS)
    xhat = (x - mean) * rstd
    return xhat * gamma + beta, xhat, rstd


def layernorm_bwd(dy, xhat, rstd, gamma):
    dgamma = (dy * xhat).reshape(-1, dy.shape[-1]).sum(axis=0)
    dbeta = dy.reshape(-1, dy.shape[-1]).sum(axis=0)
    dxhat = dy * gamma
    dx = rstd * (
        dxhat
        - dxhat.mean(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_K = 0.044715


def gelu_fwd(x):
    u = _GELU_C * (x + _GELU_K * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_bwd(x):
    u = _GELU_C * (x + _GELU_K * x * x * x)
    t = np.tanh(u)
    du = _GELU_C * (1.0 + 3.0 * _GELU_K * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MinioGPT:
    def __init__(self, vocab_size, block=64, d_model=96, n_layer=2, n_head=4, seed=1337):
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.vocab_size = int(vocab_size)
        self.block = int(block)
        self.d_model = int(d_model)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.head_dim = self.d_model // self.n_head
        self.scale = DTYPE(1.0 / math.sqrt(self.head_dim))
        self.params = {}
        self.mask = np.triu(np.ones((block, block), dtype=bool), k=1)
        self._init_params(seed)

    # -- init ---------------------------------------------------------------
    def _init_params(self, seed):
        rng = np.random.default_rng(seed)
        V, D, B = self.vocab_size, self.d_model, self.block
        P = self.params

        def normal(shape, std=0.02):
            return (rng.standard_normal(shape) * std).astype(DTYPE)

        P["Wte"] = normal((V, D))
        P["Wpe"] = normal((B, D))
        proj_std = 0.02 / math.sqrt(2 * self.n_layer)
        for l in range(self.n_layer):
            P[f"ln1_g{l}"] = np.ones(D, dtype=DTYPE)
            P[f"ln1_b{l}"] = np.zeros(D, dtype=DTYPE)
            P[f"Wqkv{l}"] = normal((D, 3 * D))
            P[f"bqkv{l}"] = np.zeros(3 * D, dtype=DTYPE)
            P[f"Wo{l}"] = normal((D, D), proj_std)
            P[f"bo{l}"] = np.zeros(D, dtype=DTYPE)
            P[f"ln2_g{l}"] = np.ones(D, dtype=DTYPE)
            P[f"ln2_b{l}"] = np.zeros(D, dtype=DTYPE)
            P[f"W1{l}"] = normal((D, 4 * D))
            P[f"b1{l}"] = np.zeros(4 * D, dtype=DTYPE)
            P[f"W2{l}"] = normal((4 * D, D), proj_std)
            P[f"b2{l}"] = np.zeros(D, dtype=DTYPE)
        P["lnf_g"] = np.ones(D, dtype=DTYPE)
        P["lnf_b"] = np.zeros(D, dtype=DTYPE)
        P["Whead"] = normal((D, V))
        P["bhead"] = np.zeros(V, dtype=DTYPE)

    @property
    def num_params(self):
        return sum(int(v.size) for v in self.params.values())

    # -- persistence --------------------------------------------------------
    def save(self, path, tokenizer):
        cfg = {
            "vocab_size": self.vocab_size,
            "block": self.block,
            "d_model": self.d_model,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
        }
        np.savez_compressed(path, **self.params)
        with open(path + ".json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        tokenizer.save(os.path.join(os.path.dirname(path), "vocab.json"))

    @classmethod
    def load(cls, path):
        with open(path + ".json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
        model = cls(**cfg)
        with np.load(path, allow_pickle=False) as z:
            for k in model.params:
                model.params[k] = z[k].astype(DTYPE)
        return model

    # -- forward ------------------------------------------------------------
    def forward(self, idx):
        P = self.params
        B, T = idx.shape
        assert T <= self.block, f"sequence length {T} > block {self.block}"
        D, H, hd = self.d_model, self.n_head, self.head_dim

        h = P["Wte"][idx] + P["Wpe"][:T][None, :, :]
        caches = []

        for l in range(self.n_layer):
            ln1, xhat1, rstd1 = layernorm_fwd(h, P[f"ln1_g{l}"], P[f"ln1_b{l}"])
            qkv = ln1 @ P[f"Wqkv{l}"] + P[f"bqkv{l}"]

            q = qkv[..., :D].reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            k = qkv[..., D : 2 * D].reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            v = qkv[..., 2 * D :].reshape(B, T, H, hd).transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
            scores = np.where(self.mask[:T, :T][None, None, :, :], DTYPE(-1e9), scores)
            probs = softmax_last(scores)
            attn = probs @ v
            merged = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
            attn_out = merged @ P[f"Wo{l}"] + P[f"bo{l}"]
            h_mid = h + attn_out

            ln2, xhat2, rstd2 = layernorm_fwd(h_mid, P[f"ln2_g{l}"], P[f"ln2_b{l}"])
            pre = ln2 @ P[f"W1{l}"] + P[f"b1{l}"]
            act = gelu_fwd(pre)
            mlp_out = act @ P[f"W2{l}"] + P[f"b2{l}"]
            h = h_mid + mlp_out

            caches.append(
                {
                    "ln1": ln1,
                    "xhat1": xhat1,
                    "rstd1": rstd1,
                    "q": q,
                    "k": k,
                    "v": v,
                    "probs": probs,
                    "merged": merged,
                    "ln2": ln2,
                    "xhat2": xhat2,
                    "rstd2": rstd2,
                    "pre": pre,
                    "act": act,
                    "h_mid": h_mid,
                }
            )

        hf, xhatf, rstdf = layernorm_fwd(h, P["lnf_g"], P["lnf_b"])
        logits = hf @ P["Whead"] + P["bhead"]
        return logits, caches, {"xhat": xhatf, "rstd": rstdf, "h": hf}

    def _forward_logits(self, idx):
        logits, _, _ = self.forward(idx)
        return logits

    # -- loss + gradients ---------------------------------------------------
    def loss_and_grad(self, idx, targets):
        P = self.params
        B, T = idx.shape
        V, D, H, hd = self.vocab_size, self.d_model, self.n_head, self.head_dim

        logits, caches, final = self.forward(idx)
        flat = logits.reshape(-1, V)
        tgt = targets.reshape(-1)
        n = tgt.size

        m = flat.max(axis=1, keepdims=True)
        z = flat - m
        lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
        logp = z - lse
        loss = float(-logp[np.arange(n), tgt].mean())
        acc = float((logp.argmax(axis=1) == tgt).mean())

        dlogits = np.exp(logp)
        dlogits[np.arange(n), tgt] -= 1.0
        dlogits = (dlogits / n).astype(DTYPE)

        G = {k: np.zeros_like(v) for k, v in P.items()}

        G["Whead"] = final["h"].reshape(-1, D).T @ dlogits
        G["bhead"] = dlogits.sum(axis=0)
        dh = dlogits @ P["Whead"].T
        dh = dh.reshape(B, T, D)
        dh, G["lnf_g"], G["lnf_b"] = layernorm_bwd(dh, final["xhat"], final["rstd"], P["lnf_g"])

        for l in reversed(range(self.n_layer)):
            c = caches[l]

            # ---- MLP ----
            act = c["act"]
            G[f"W2{l}"] = act.reshape(-1, 4 * D).T @ dh.reshape(-1, D)
            G[f"b2{l}"] = dh.reshape(-1, D).sum(axis=0)
            dact = dh @ P[f"W2{l}"].T
            dpre = dact * gelu_bwd(c["pre"])
            G[f"W1{l}"] = c["ln2"].reshape(-1, D).T @ dpre.reshape(-1, 4 * D)
            G[f"b1{l}"] = dpre.reshape(-1, 4 * D).sum(axis=0)
            dln2 = dpre @ P[f"W1{l}"].T
            dln2, G[f"ln2_g{l}"], G[f"ln2_b{l}"] = layernorm_bwd(
                dln2, c["xhat2"], c["rstd2"], P[f"ln2_g{l}"]
            )
            dh_mid = dh + dln2

            # ---- attention ----
            G[f"Wo{l}"] = c["merged"].reshape(-1, D).T @ dh_mid.reshape(-1, D)
            G[f"bo{l}"] = dh_mid.reshape(-1, D).sum(axis=0)
            dmerged = dh_mid @ P[f"Wo{l}"].T
            dattn = dmerged.reshape(B, T, H, hd).transpose(0, 2, 1, 3)

            probs = c["probs"]
            dv = probs.transpose(0, 1, 3, 2) @ dattn
            dprobs = dattn @ c["v"].transpose(0, 1, 3, 2)
            dsoft = probs * (dprobs - (dprobs * probs).sum(axis=-1, keepdims=True))
            dscores = dsoft * self.scale
            dq = dscores @ c["k"]
            dk = dscores.transpose(0, 1, 3, 2) @ c["q"]

            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
            dqkv = np.concatenate([dq, dk, dv], axis=-1).reshape(-1, 3 * D)

            G[f"Wqkv{l}"] = c["ln1"].reshape(-1, D).T @ dqkv
            G[f"bqkv{l}"] = dqkv.sum(axis=0)
            dln1 = dqkv @ P[f"Wqkv{l}"].T
            dln1, G[f"ln1_g{l}"], G[f"ln1_b{l}"] = layernorm_bwd(
                dln1.reshape(B, T, D), c["xhat1"], c["rstd1"], P[f"ln1_g{l}"]
            )
            dh = dh_mid + dln1

        # embeddings
        np.add.at(G["Wte"], idx.reshape(-1), dh.reshape(-1, D))
        G["Wpe"][:T] = dh.sum(axis=0)
        return loss, acc, G

    # -- sampling -----------------------------------------------------------
    def generate(self, idx, max_new_tokens, temperature=0.85, top_k=40, seed=None):
        rng = np.random.default_rng(seed)
        idx = np.asarray(idx, dtype=np.int32)
        for _ in range(max_new_tokens):
            cond = idx[-self.block :]
            logits = self._forward_logits(cond[None, :])[0, -1].astype(np.float64)
            logits = logits / max(temperature, 1e-4)
            if top_k and top_k < len(logits):
                kth = np.partition(logits, -top_k)[-top_k]
                logits = np.where(logits < kth, -np.inf, logits)
            probs = softmax_last(logits)
            nxt = int(rng.choice(len(probs), p=probs))
            idx = np.append(idx, nxt)
        return idx


# ---------------------------------------------------------------------------
# Optimizer (AdamW) + training
# ---------------------------------------------------------------------------
class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads, lr):
        self.t += 1
        b1, b2 = self.b1, self.b2
        c1 = 1.0 - b1 ** self.t
        c2 = 1.0 - b2 ** self.t
        for k in params:
            g = grads[k]
            if g is None:
                continue
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mhat = self.m[k] / c1
            vhat = self.v[k] / c2
            update = lr * mhat / (np.sqrt(vhat) + self.eps)
            p = params[k]
            if p.ndim >= 2 and not k.startswith("ln") and k not in ("bhead",):
                update = update + lr * self.wd * p
            p -= update.astype(p.dtype)

    def save(self, path):
        arrs = {"t": np.array([self.t], dtype=np.int64)}
        for k in self.m:
            arrs["m__" + k] = self.m[k]
            arrs["v__" + k] = self.v[k]
        np.savez_compressed(path, **arrs)

    def load(self, path):
        with np.load(path, allow_pickle=False) as z:
            if "t" in z:
                self.t = int(z["t"][0])
            for k in self.m:
                mk, vk = "m__" + k, "v__" + k
                if mk in z and vk in z:
                    self.m[k] = z[mk].astype(DTYPE)
                    self.v[k] = z[vk].astype(DTYPE)


def lr_at(step, max_steps, base_lr, warmup=100, min_ratio=0.1):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    t = (step - warmup) / max(1, max_steps - warmup)
    t = min(1.0, max(0.0, t))
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def clip_grads(grads, max_norm=1.0):
    total = 0.0
    for g in grads.values():
        total += float(np.sum(g * g))
    norm = math.sqrt(total)
    if norm > max_norm:
        s = DTYPE(max_norm / (norm + 1e-9))
        for k in grads:
            grads[k] *= s
    return norm


def get_batch(data, batch_size, block, rng):
    ix = rng.integers(0, len(data) - block - 1, size=batch_size)
    x = np.stack([data[i : i + block] for i in ix])
    y = np.stack([data[i + 1 : i + block + 1] for i in ix])
    return x.astype(np.int32), y.astype(np.int32)


def evaluate(model, data, batch_size, block, iters, seed=1234):
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block, rng)
        logits = model._forward_logits(x)
        flat = logits.reshape(-1, model.vocab_size)
        tgt = y.reshape(-1)
        m = flat.max(axis=1, keepdims=True)
        z = flat - m
        lse = np.log(np.exp(z).sum(axis=1, keepdims=True))
        total += float(-(z - lse)[np.arange(tgt.size), tgt].mean())
    return total / iters


def cmd_train(args):
    corpus_path = getattr(args, "corpus", "") or CORPUS
    out_dir = getattr(args, "out_dir", "") or OUT_DIR
    if not os.path.exists(corpus_path):
        print(f"Corpus not found: {corpus_path}. Run: python prepare_data.py / prepare_chat.py")
        return 1
    text = open(corpus_path, "r", encoding="utf-8").read()
    os.makedirs(out_dir, exist_ok=True)
    model_path = args.model or os.path.join(out_dir, "minio.npz")
    best_path = os.path.join(out_dir, "minio_best.npz")
    state_path = os.path.join(out_dir, "trainer_state.json")
    adam_path = os.path.join(out_dir, "adamw_state.npz")
    log_path = os.path.join(out_dir, "train_log.json")

    start_step = 0
    best_val = float("inf")
    if args.resume:
        if not os.path.exists(model_path):
            print(f"Cannot resume: {model_path} not found")
            return 1
        model = MinioGPT.load(model_path)
        tokenizer = load_tokenizer(os.path.join(os.path.dirname(model_path), "vocab.json"))
        data = tokenizer.encode(text)
        split = int(len(data) * (1.0 - args.val_ratio))
        train_data, val_data = data[:split], data[split:]
        extra = int(args.max_steps)
        if os.path.exists(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    st = json.load(f)
                start_step = int(st.get("step", 0))
                best_val = float(st.get("best_val", float("inf")))
            except Exception as e:
                print(f"warning: cannot read {state_path}: {e}")
        total_steps = start_step + extra
        opt = AdamW(model.params, lr=args.lr)
        if os.path.exists(adam_path):
            try:
                opt.load(adam_path)
                print(f"resumed AdamW state from {adam_path} (t={opt.t})")
            except Exception as e:
                print(f"warning: cannot load AdamW state ({e}); starting optimizer fresh")
        warmup = 0
        print(f"RESUME from step {start_step}: +{extra} steps -> total {total_steps}")
    else:
        if args.tokenizer == "bpe":
            print(f"training BPE tokenizer (vocab_size={args.vocab_size}) ...", flush=True)
            t0 = time.time()
            tokenizer = BPETokenizer.train(text, vocab_size=args.vocab_size, verbose=True)
            print(f"BPE: {len(tokenizer)} tokens in {time.time() - t0:.1f}s", flush=True)
        else:
            tokenizer = CharTokenizer.from_text(text)
        data = tokenizer.encode(text)
        split = int(len(data) * (1.0 - args.val_ratio))
        train_data, val_data = data[:split], data[split:]
        model = MinioGPT(
            vocab_size=len(tokenizer),
            block=args.block,
            d_model=args.d_model,
            n_layer=args.layers,
            n_head=args.heads,
            seed=args.seed,
        )
        total_steps = int(args.max_steps)
        opt = AdamW(model.params, lr=args.lr)
        warmup = args.warmup

    print(f"corpus: {len(text):,} chars | vocab: {len(tokenizer)} | block: {model.block}")
    print(f"train: {len(train_data):,} | val: {len(val_data):,}")
    print(f"model: d={model.d_model} layers={model.n_layer} heads={model.n_head} params={model.num_params:,}")
    print(f"run: steps {start_step + 1}..{total_steps} | lr {args.lr} | batch {args.batch_size} | seed {args.seed}")
    print(f"device: CPU (NumPy {np.__version__}) | threads env OMP={os.environ.get('OMP_NUM_THREADS', '?')}")

    rng = np.random.default_rng(args.seed + 1 + start_step)
    log = []
    if args.resume and os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                log = json.load(f)
        except Exception:
            log = []
    t_start = time.time()
    running = None
    step = start_step

    try:
        for step in range(start_step + 1, total_steps + 1):
            if args.time_budget > 0 and (time.time() - t_start) > args.time_budget and step > start_step + 20:
                print(f"[time] budget {args.time_budget}s reached at step {step}; stopping")
                step -= 1
                break
            xb, yb = get_batch(train_data, args.batch_size, model.block, rng)
            t0 = time.time()
            loss, acc, grads = model.loss_and_grad(xb, yb)
            gnorm = clip_grads(grads, args.clip)
            lr = lr_at(step, total_steps, args.lr, warmup=warmup)
            opt.step(model.params, grads, lr)
            dt = time.time() - t0
            running = loss if running is None else 0.95 * running + 0.05 * loss

            if step == start_step + 1 or step % args.log_every == 0:
                print(
                    f"step {step:5d} | loss {loss:.4f} | smooth {running:.4f} | acc {acc*100:5.1f}% "
                    f"| lr {lr:.2e} | gnorm {gnorm:5.2f} | {dt*1000:6.1f} ms",
                    flush=True,
                )
            if step % args.eval_every == 0 or step == total_steps:
                tr = evaluate(model, train_data, args.batch_size, model.block, 4)
                va = evaluate(model, val_data, args.batch_size, model.block, 8)
                log.append({"step": step, "train": tr, "val": va, "loss": loss, "lr": lr})
                print(f"  eval step {step}: train {tr:.4f} | val {va:.4f}", flush=True)
                if va < best_val:
                    best_val = va
                    model.save(best_path, tokenizer)
                    print(f"  new best -> {best_path} (val {va:.4f})", flush=True)
                model.save(model_path, tokenizer)
                if args.snapshots:
                    snap_path = os.path.join(out_dir, f"minio_step{step:05d}.npz")
                    model.save(snap_path, tokenizer)
                opt.save(adam_path)
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump({"step": step, "best_val": best_val}, f, ensure_ascii=False, indent=2)
                print(f"  saved checkpoint -> {model_path} (best val {best_val:.4f})", flush=True)
    except KeyboardInterrupt:
        print("\n[interrupted] saving current weights...")
    finally:
        model.save(model_path, tokenizer)
        opt.save(adam_path)
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"step": step, "best_val": best_val}, f, ensure_ascii=False, indent=2)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, indent=2)
        elapsed = time.time() - t_start
        print(f"[done] stepped to {step} (ran {max(0, step - start_step)} steps in {elapsed:.1f}s) best_val={best_val:.4f}")
        print(f"[done] model: {model_path}")
    return 0


def cmd_sample(args):
    model_path = args.model or os.path.join(OUT_DIR, "minio.npz")
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}. Train first.")
        return 1
    model = MinioGPT.load(model_path)
    tokenizer = load_tokenizer(os.path.join(os.path.dirname(model_path), "vocab.json"))
    prompt = args.prompt
    ids = tokenizer.encode(prompt) if prompt else np.array([tokenizer.stoi.get("\n", 0)], dtype=np.int32)
    if len(ids) == 0:
        ids = np.array([0], dtype=np.int32)
    out = model.generate(
        ids,
        max_new_tokens=args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    text = tokenizer.decode(out)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\n[saved] {args.out}")
    return 0


def cmd_info(args):
    model_path = args.model or os.path.join(OUT_DIR, "minio.npz")
    if os.path.exists(model_path):
        model = MinioGPT.load(model_path)
        print("Minio AI")
        print(f"  vocab:     {model.vocab_size}")
        print(f"  block:     {model.block}")
        print(f"  d_model:   {model.d_model}")
        print(f"  layers:    {model.n_layer}")
        print(f"  heads:     {model.n_head}")
        print(f"  params:    {model.num_params:,}")
    else:
        print("No trained model yet. Run: python minio.py train")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Minio AI - pure NumPy GPT")
    sub = p.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="train the model")
    tr.add_argument("--max-steps", type=int, default=2000)
    tr.add_argument("--time-budget", type=int, default=0, help="seconds; 0 = no limit")
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--block", type=int, default=64)
    tr.add_argument("--d-model", type=int, default=96)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--heads", type=int, default=4)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--warmup", type=int, default=100)
    tr.add_argument("--clip", type=float, default=1.0)
    tr.add_argument("--val-ratio", type=float, default=0.03)
    tr.add_argument("--eval-every", type=int, default=250)
    tr.add_argument("--log-every", type=int, default=25)
    tr.add_argument("--seed", type=int, default=1337)
    tr.add_argument("--resume", action="store_true", help="continue training from out/minio.npz (+ trainer state if present); --max-steps is then the number of ADDITIONAL steps")
    tr.add_argument("--model", type=str, default="", help="checkpoint path (default out/minio.npz)")
    tr.add_argument("--corpus", type=str, default="", help="training corpus path (default data/corpus.txt)")
    tr.add_argument("--out-dir", type=str, default="", help="output directory for checkpoints/logs (default out/)")
    tr.add_argument("--tokenizer", type=str, default="char", choices=["char", "bpe"], help="tokenizer type")
    tr.add_argument("--vocab-size", type=int, default=1024, help="BPE vocabulary size (with --tokenizer bpe)")
    tr.add_argument("--snapshots", action="store_true", help="save a separate checkpoint at every eval step")
    tr.set_defaults(func=cmd_train)

    sp = sub.add_parser("sample", help="generate text")
    sp.add_argument("--prompt", type=str, default="")
    sp.add_argument("--tokens", type=int, default=400)
    sp.add_argument("--temperature", type=float, default=0.85)
    sp.add_argument("--top-k", type=int, default=40)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--model", type=str, default="")
    sp.add_argument("--out", type=str, default="")
    sp.set_defaults(func=cmd_sample)

    ip = sub.add_parser("info", help="show model info")
    ip.add_argument("--model", type=str, default="")
    ip.set_defaults(func=cmd_info)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
