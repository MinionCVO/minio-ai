# -*- coding: utf-8 -*-
"""Finite-difference gradient check for MinioGPT (float32, eps=1e-2)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pylib"))
import numpy as np  # noqa: E402
import minio  # noqa: E402

rng = np.random.default_rng(0)
V, B, T = 11, 2, 6
model = minio.MinioGPT(V, block=T, d_model=16, n_layer=2, n_head=2, seed=3)
x = rng.integers(0, V, size=(B, T)).astype(np.int32)
y = rng.integers(0, V, size=(B, T)).astype(np.int32)
loss0, _, G = model.loss_and_grad(x, y)
print("loss", loss0)


def check(name, idxs, eps=1e-2):
    p = model.params[name]
    worst = 0.0
    for idx in idxs:
        old = p[idx]
        p[idx] = old + eps
        lp, _, _ = model.loss_and_grad(x, y)
        p[idx] = old - eps
        lm, _, _ = model.loss_and_grad(x, y)
        p[idx] = old
        num = (lp - lm) / (2 * eps)
        ana = float(G[name][idx])
        denom = max(1e-4, abs(num) + abs(ana))
        rel = abs(num - ana) / denom
        worst = max(worst, rel)
        print(f"{name}{tuple(idx)}: analytic={ana:+.5f} numeric={num:+.5f} rel={rel:.3f}")
    return worst


r2 = np.random.default_rng(1)
targets = {
    "Wte": [tuple(v) for v in r2.integers(0, [V, 16], size=(4, 2))],
    "Wpe": [tuple(v) for v in r2.integers(0, [T, 16], size=(2, 2))],
    "Wqkv0": [tuple(v) for v in r2.integers(0, [16, 48], size=(3, 2))],
    "Wo1": [tuple(v) for v in r2.integers(0, [16, 16], size=(2, 2))],
    "W1_0": [],
}
targets["W1"] = None
# explicit names
names = ["Wte", "Wpe", "Wqkv0", "Wo1", "W1l0", "ln1_g0", "lnf_g", "Whead"]
worst = 0.0
for name in ["Wte", "Wpe", "Wqkv0", "Wo1", "ln1_g0", "lnf_g", "Whead"]:
    p = model.params[name]
    nd = p.ndim

    def rand_idx():
        if nd == 1:
            return (int(r2.integers(0, p.shape[0])),)
        return tuple(int(v) for v in r2.integers(0, p.shape))

    idxs = [rand_idx() for _ in range(3)]
    worst = max(worst, check(name, idxs))
# explicit MLP name is W1{l}? check init key
mlp_key = [k for k in model.params if k.startswith("W1")][0]
p = model.params[mlp_key]
idxs = [tuple(v) for v in r2.integers(0, p.shape, size=(3, 2))]
worst = max(worst, check(mlp_key, idxs))
print("WORST REL ERROR:", worst)
