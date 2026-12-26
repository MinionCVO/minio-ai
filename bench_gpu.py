# -*- coding: utf-8 -*-
"""Minio Big - короткий замер кандидатов ~100M параметров на текущей видеокарте.

Не обучает модель, а делает несколько шагов train-режима (forward + backward +
AdamW) с AMP fp16 и печатает число параметров, скорость и пик памяти.  Помогает
понять, какие архитектуры вообще помещаются в 4 ГБ и сколько времени займёт
полный прогон, до запуска многодневного обучения.

Запуск:
  python bench_gpu.py
  python bench_gpu.py --block 256 --batch-size 4 --steps 5
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pylib"))
sys.path.insert(0, HERE)

import torch  # noqa: E402
from train_gpu import MinioTorchGPT  # noqa: E402


CANDIDATES = [
    # name, d_model, n_layer, n_head, d_ff
    ("88M  d768 L12 H12 ff2048", 768, 12, 12, 2048),
    ("93M  d768 L12 H12 ff2304", 768, 12, 12, 2304),
    ("101M d896 L10 H14 ff2432", 896, 10, 14, 2432),
    ("102M d768 L14 H12 ff2048", 768, 14, 12, 2048),
    ("116M d768 L16 H12 ff2048", 768, 16, 12, 2048),
]


def bench_one(name, d_model, n_layer, n_head, d_ff, block, batch_size, steps,
              vocab_size, amp, dropout=0.05):
    if not torch.cuda.is_available():
        print("CUDA недоступна — замер невозможен")
        return
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = MinioTorchGPT(vocab_size=vocab_size, block=block, d_model=d_model,
                          n_layer=n_layer, n_head=n_head, d_ff=d_ff,
                          dropout=dropout, tie_weights=True).to(dev)
    n_params = model.num_params()
    n_nonemb = model.num_params(non_embedding=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95),
                            weight_decay=0.1)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    use_amp = amp != "fp32"
    tokens_per_step = batch_size * block
    model.train()
    t0 = time.time()
    try:
        for step in range(steps + 2):
            x = torch.randint(0, vocab_size, (batch_size, block), device=dev)
            y = torch.randint(0, vocab_size, (batch_size, block), device=dev)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=dtype):
                    _, loss = model(x, y)
            else:
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step == 1:
                # прогрев CUDA-ядер закончен, начинаем отсчёт
                torch.cuda.synchronize()
                t0 = time.time()
        torch.cuda.synchronize()
        dt = time.time() - t0
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"{name} | block {block} bs {batch_size}: OOM "
                  f"(params {n_params/1e6:.1f}M) — не помещается")
            del model, opt
            torch.cuda.empty_cache()
            return
        raise
    ms = dt / steps * 1000.0
    tps = tokens_per_step / (dt / steps)
    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    peak_res = torch.cuda.max_memory_reserved() / 1024 ** 2
    print(f"{name} | params {n_params/1e6:.1f}M (non-emb {n_nonemb/1e6:.1f}M) | "
          f"block {block} bs {batch_size} | {ms:.0f} ms/step | {tps:,.0f} tok/s | "
          f"peak {peak_alloc:.0f}/{peak_res:.0f} MB", flush=True)
    del model, opt
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description="Minio Big GPU benchmark (~100M)")
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--amp", default="fp16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="зарезервировано; текущая модель не использует checkpointing")
    args = p.parse_args()
    print(f"device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'} | "
          f"torch {torch.__version__} | block {args.block} bs {args.batch_size} amp {args.amp}")
    for name, d, l, h, ff in CANDIDATES:
        bench_one(name, d, l, h, ff, args.block, args.batch_size, args.steps,
                  args.vocab_size, args.amp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
