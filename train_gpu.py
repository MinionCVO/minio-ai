# -*- coding: utf-8 -*-
"""Minio Big - GPU trainer (PyTorch) for a larger RoPE/SwiGLU chat model.

The original pure-NumPy engine (minio.py) stays in the project for small
char/BPE models.  This trainer is used for the big model: modern decoder-only
Transformer with RMSNorm, RoPE, SwiGLU, tied embeddings and optional AMP.
Checkpoints are .pt files; chat.py can load them directly (GPU if available).

Example:
  python train_gpu.py --corpus data/chat_corpus.txt --vocab-file data/chat_vocab_4096.json \
    --out-dir out_chat_big --block 256 --d-model 448 --layers 8 --heads 8 --d-ff 1216 \
    --batch-size 16 --max-steps 20000 --time-budget 10800 --amp fp16 --snapshots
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

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


def _rope_cache(head_dim, max_len, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos, sin


def _rotate_half(x):
    h = x.size(-1) // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, d_model, n_head, block, dropout):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        cos, sin = _rope_cache(self.head_dim, block)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        cos = self.rope_cos[:T].to(dtype=q.dtype)[None, None, :, :]
        sin = self.rope_sin[:T].to(dtype=q.dtype)[None, None, :, :]
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.gate_up(x).chunk(2, dim=-1)
        return self.drop(self.down(F.silu(a) * b))


class Block(nn.Module):
    def __init__(self, d_model, n_head, d_ff, block, dropout):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_head, block, dropout)
        self.n2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.resid_drop(self.attn(self.n1(x)))
        x = x + self.resid_drop(self.mlp(self.n2(x)))
        return x


class MinioTorchGPT(nn.Module):
    def __init__(self, vocab_size, block=256, d_model=448, n_layer=8, n_head=8,
                 d_ff=1216, dropout=0.05, tie_weights=True):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size, block=block, d_model=d_model, n_layer=n_layer,
            n_head=n_head, d_ff=d_ff, dropout=dropout, tie_weights=tie_weights,
            arch="minio-torch-rope-swiglu",
        )
        self.block = block
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            Block(d_model, n_head, d_ff, block, dropout) for _ in range(n_layer)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("o.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(self, idx, targets=None):
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x)
        x = self.norm_f(x)
        if targets is None:
            return self.lm_head(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# ---------------------------------------------------------------------------
# Data / helpers
# ---------------------------------------------------------------------------
def load_bpe(path):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return BPETokenizer(obj["chars"], obj["merges"])


def get_tokenizer(args):
    os.makedirs(args.out_dir, exist_ok=True)
    tok_path = os.path.join(args.out_dir, "vocab.json")
    if args.resume and os.path.exists(tok_path):
        print(f"tokenizer: loaded {tok_path}", flush=True)
        return load_bpe(tok_path)
    if args.vocab_file and os.path.exists(args.vocab_file):
        print(f"tokenizer: loaded {args.vocab_file}", flush=True)
        tok = load_bpe(args.vocab_file)
    else:
        text = open(args.corpus, "r", encoding="utf-8").read()
        print(f"training BPE tokenizer (vocab_size={args.vocab_size}) ...", flush=True)
        t0 = time.time()
        tok = BPETokenizer.train(text, vocab_size=args.vocab_size, verbose=True)
        print(f"BPE: {len(tok)} tokens in {time.time() - t0:.1f}s", flush=True)
    tok.save(tok_path)
    return tok


def get_batch(data, batch_size, block, device):
    ix = np.random.randint(0, len(data) - block - 1, size=batch_size)
    x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + block + 1] for i in ix]).astype(np.int64)
    return (torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True))


def lr_at(step, args):
    if step <= args.warmup:
        return args.lr * step / max(1, args.warmup)
    progress = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.min_lr + coeff * (args.lr - args.min_lr)


def make_ckpt(model, step, best_val, args, tok, with_opt=None):
    ck = {
        "arch": "minio-torch-rope-swiglu",
        "config": model.config,
        "model": model.state_dict(),
        "step": step,
        "best_val": best_val,
        "vocab_size": len(tok),
        "trainer": "train_gpu.py",
        "args": {k: v for k, v in vars(args).items() if k not in ("func",)},
    }
    if with_opt is not None:
        ck["optimizer"] = with_opt.state_dict()
    return ck


def save_ckpt(path, ck):
    tmp = path + ".tmp"
    torch.save(ck, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, eval_batches, autocast_ctx):
    model.eval()
    total, n = 0.0, 0
    for xb, yb in eval_batches:
        with autocast_ctx:
            _, loss = model(xb, yb)
        total += float(loss.item())
        n += 1
    model.train()
    return total / max(1, n)


def main(argv=None):
    p = argparse.ArgumentParser(description="Minio Big GPU trainer")
    p.add_argument("--corpus", default=os.path.join(HERE, "data", "chat_corpus.txt"))
    p.add_argument("--out-dir", default=os.path.join(HERE, "out_chat_big"))
    p.add_argument("--vocab-file", default="")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--d-model", type=int, default=448)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1216)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--tie-weights", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--time-budget", type=float, default=0.0, help="seconds; 0 = no limit")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--snapshot-every", type=int, default=500)
    p.add_argument("--snapshots", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--amp", default="fp16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reset-best", action="store_true",
                   help="при --resume начать поиск лучшего val заново (например, после смены корпуса)")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"device: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
              f"cuda {torch.version.cuda} | mem {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB", flush=True)
    else:
        print(f"device: CPU | torch {torch.__version__}", flush=True)

    tok = get_tokenizer(args)
    text = open(args.corpus, "r", encoding="utf-8").read()
    t0 = time.time()
    data = tok.encode(text).astype(np.int32)
    print(f"corpus: {len(text):,} chars -> {len(data):,} tokens ({len(text) / max(1, len(data)):.2f} chars/tok) "
          f"| encode {time.time() - t0:.1f}s | vocab {len(tok)}", flush=True)
    split = int(len(data) * (1.0 - args.val_ratio))
    train_data, val_data = data[:split], data[split:]
    print(f"train: {len(train_data):,} | val: {len(val_data):,}", flush=True)

    latest_path = os.path.join(args.out_dir, "minio.pt")
    best_path = os.path.join(args.out_dir, "minio_best.pt")
    start_step, best_val = 0, float("inf")
    ck0 = None
    if args.resume and os.path.exists(latest_path):
        ck0 = torch.load(latest_path, map_location="cpu", weights_only=False)
        mcfg = {k: ck0["config"][k] for k in (
            "vocab_size", "block", "d_model", "n_layer", "n_head", "d_ff", "dropout", "tie_weights")
            if k in ck0["config"]}
        model = MinioTorchGPT(**mcfg).to(device)
        model.load_state_dict(ck0["model"])
        start_step = int(ck0.get("step", 0))
        best_val = float(ck0.get("best_val", float("inf")))
        print(f"resume: step {start_step}, best_val {best_val:.4f}", flush=True)
        if args.reset_best:
            best_val = float("inf")
            print("reset-best: поиск лучшего val начинается заново (новая метрика/корпус)", flush=True)
    else:
        model = MinioTorchGPT(
            vocab_size=len(tok), block=args.block, d_model=args.d_model, n_layer=args.layers,
            n_head=args.heads, d_ff=args.d_ff, dropout=args.dropout, tie_weights=bool(args.tie_weights),
        ).to(device)

    n_all = model.num_params()
    n_emb = model.tok_emb.weight.numel()
    print(f"model: d={args.d_model} layers={args.layers} heads={args.heads} d_ff={args.d_ff} "
          f"block={args.block} dropout={args.dropout} | params {n_all:,} "
          f"(non-embedding {n_all - n_emb:,}) | fp32 size {n_all * 4 / 1024**2:.1f} MB", flush=True)
    if device.type == "cuda":
        print(f"gpu mem after model: allocated {torch.cuda.memory_allocated() / 1024**2:.0f} MB, "
              f"reserved {torch.cuda.memory_reserved() / 1024**2:.0f} MB", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=args.weight_decay, fused=(device.type == "cuda"))
    if ck0 is not None and "optimizer" in ck0:
        opt.load_state_dict(ck0["optimizer"])
        for st in opt.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)

    use_amp = args.amp != "fp32" and device.type == "cuda"
    amp_dtype = torch.float16 if args.amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and args.amp == "fp16"))
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp)

    # fixed validation batches for comparable evals
    rng = np.random.default_rng(args.seed + 12345)
    eval_batches = []
    for _ in range(args.eval_batches):
        ix = rng.integers(0, len(val_data) - args.block - 1, size=args.batch_size)
        x = np.stack([val_data[i:i + args.block] for i in ix]).astype(np.int64)
        y = np.stack([val_data[i + 1:i + args.block + 1] for i in ix]).astype(np.int64)
        eval_batches.append((torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)))

    cfg_save = dict(vars(args), device=str(device), params=n_all, non_embedding_params=n_all - n_emb)
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_save, f, ensure_ascii=False, indent=2)

    print(f"run: steps {start_step + 1}..{args.max_steps} | lr {args.lr} -> {args.min_lr} | "
          f"batch {args.batch_size} x block {args.block} = {args.batch_size * args.block:,} tok/step | "
          f"amp {args.amp} | seed {args.seed}", flush=True)
    t_start = time.time()
    step = start_step
    smooth = None
    tokens_seen = 0
    opt.zero_grad(set_to_none=True)
    model.train()

    while step < args.max_steps:
        if args.time_budget > 0 and (time.time() - t_start) > args.time_budget and step > start_step + 5:
            print(f"[time] budget {args.time_budget:.0f}s reached at step {step}; stopping", flush=True)
            break
        step += 1
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g["lr"] = lr
        xb, yb = get_batch(train_data, args.batch_size, args.block, device)
        ts = time.time()
        with autocast_ctx:
            logits, loss = model(xb, yb)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - ts
        tokens_seen += args.batch_size * args.block
        lv = float(loss.item())
        smooth = lv if smooth is None else 0.9 * smooth + 0.1 * lv
        with torch.no_grad():
            acc = float((logits.argmax(-1) == yb).float().mean().item())
        if step % args.log_every == 0 or step == start_step + 1:
            el = time.time() - t_start
            print(f"step {step:6d} | loss {lv:.4f} | smooth {smooth:.4f} | acc {acc * 100:5.1f}% | "
                  f"lr {lr:.2e} | gnorm {float(gn):.2f} | {dt * 1000:7.1f} ms | {args.batch_size * args.block / max(dt, 1e-6):,.0f} tok/s | "
                  f"elapsed {el / 60:.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.max_steps:
            va = evaluate(model, eval_batches, autocast_ctx)
            tr = float(loss.item())
            print(f"  eval step {step}: train {tr:.4f} | val {va:.4f}", flush=True)
            improved = va < best_val
            if improved:
                best_val = va
            ck = make_ckpt(model, step, best_val, args, tok)
            save_ckpt(latest_path, make_ckpt(model, step, best_val, args, tok, with_opt=opt))
            if improved:
                save_ckpt(best_path, ck)
                print(f"  new best -> {best_path} (val {va:.4f})", flush=True)
            if args.snapshots and step % args.snapshot_every == 0:
                snap = os.path.join(args.out_dir, f"minio_step{step:05d}.pt")
                save_ckpt(snap, ck)
            with open(os.path.join(args.out_dir, "trainer_state.json"), "w", encoding="utf-8") as f:
                json.dump({"step": step, "best_val": best_val, "tokens_seen": tokens_seen,
                           "elapsed": time.time() - t_start}, f, ensure_ascii=False, indent=2)
            model.train()

    # final save
    ck = make_ckpt(model, step, best_val, args, tok)
    save_ckpt(latest_path, make_ckpt(model, step, best_val, args, tok, with_opt=opt))
    if not os.path.exists(best_path) or best_val == float(ck.get("best_val", float("inf"))):
        pass
    if not os.path.exists(best_path):
        save_ckpt(best_path, ck)
    elapsed = time.time() - t_start
    print(f"[done] stepped to {step} (ran {step - start_step} steps in {elapsed:.1f}s, "
          f"{tokens_seen / 1e6:.2f}M tokens) best_val={best_val:.4f}", flush=True)
    print(f"[done] latest: {latest_path}", flush=True)
    print(f"[done] best:   {best_path}", flush=True)


if __name__ == "__main__":
    main()
