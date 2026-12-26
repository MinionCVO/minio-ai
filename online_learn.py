# -*- coding: utf-8 -*-
"""
Minio AI — онлайн-дообучение 88M-модели (LoRA-адаптеры).

Идея: базовая модель `minio_chat.pt` остаётся нетронутой, а поверх её
линейных слоёв (qkv, o, gate_up, down) надеваются маленькие LoRA-матрицы
(rank=8, ~1,2 млн обучаемых параметров из 88 млн). Их можно быстро
дообучать на одной-двух репликах прямо во время чата (1–2 секунды на GPU)
и сохранять в `online_adapter.pt`; при следующем запуске адаптер
подхватывается автоматически.

Файлы (рядом с чекпоинтом):
  online_adapter.pt   — веса LoRA-адаптера (несколько МБ)
  online_data.jsonl   — накопленные примеры "запрос → ответ" (для истории)
"""
import json
import math
import os
import random
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_RANK = 8
LORA_ALPHA = 16.0
LORA_TARGETS = ("qkv", "o", "gate_up", "down")
ONLINE_LR = 4e-4
STEPS_PER_EXAMPLE = 4
REPLAY_PER_EXAMPLE = 2
MAX_RECORDS = 3000


class LoRALinear(nn.Module):
    """y = base(x) + scale * (x @ A^T @ B^T); база заморожена, учится только LoRA."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        in_f, out_f = base.in_features, base.out_features
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.rank, in_f, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        # x: (..., in_f) -> (..., rank) -> (..., out_f)
        delta = torch.matmul(torch.matmul(x, self.lora_A.t()), self.lora_B.t())
        return y + delta * self.scale


def inject_lora(model, rank=LORA_RANK, alpha=LORA_ALPHA, targets=LORA_TARGETS):
    """Заменить целевые nn.Linear на LoRALinear; вернуть список (parent, attr, orig)."""
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name == t or name.endswith("." + t) for t in targets):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = LoRALinear(module, rank, alpha)
        setattr(parent, attr, wrapped)
        replaced.append((parent, attr, module))
    return replaced


def _lora_params(model):
    return [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]


class OnlineLearner:
    """Лёгкое дообучение поверх загруженной PyTorch-модели."""

    def __init__(self, model, tokenizer, model_dir, device, rank=LORA_RANK,
                 alpha=LORA_ALPHA, lr=ONLINE_LR, enabled=True):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.enabled = bool(enabled)
        self.adapter_path = os.path.join(model_dir, "online_adapter.pt")
        self.data_path = os.path.join(model_dir, "online_data.jsonl")
        self.lock = threading.RLock()
        self.base_model = model
        self._active = False
        self._replaced = []
        self.updates = 0
        self.examples = 0
        self.last_loss = None
        # Число записей в журнале (без загрузки всего файла в память).
        self.examples = self._count_records()
        if self.enabled and os.path.exists(self.adapter_path):
            try:
                self.load()
            except Exception as e:  # повреждённый/несовместимый адаптер не должен ломать чат
                print(f"[онлайн-обучение] не удалось загрузить адаптер: {e}")
                self._unwrap()

    # -- служебное -----------------------------------------------------------
    def _count_records(self):
        if not os.path.exists(self.data_path):
            return 0
        n = 0
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        n += 1
        except OSError:
            return 0
        return n

    def _unwrap(self):
        for parent, attr, orig in reversed(self._replaced):
            setattr(parent, attr, orig)
        self._replaced = []
        self._active = False

    def _ensure_lora(self):
        if self._active:
            return
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._replaced = inject_lora(self.model, self.rank, self.alpha)
        for p in _lora_params(self.model):
            p.requires_grad_(True)
        self._active = True

    @property
    def trainable_params(self):
        if not self._active:
            return 0
        return sum(p.numel() for p in _lora_params(self.model))

    def load(self):
        with self.lock:
            state = torch.load(self.adapter_path, map_location="cpu", weights_only=False)
            if int(state.get("rank", self.rank)) != self.rank:
                raise ValueError(f"rank адаптера {state.get('rank')} != {self.rank}")
            self._ensure_lora()
            lora_state = state.get("lora", state)
            own = self.model.state_dict()
            loaded = 0
            for k, v in lora_state.items():
                if k in own and own[k].shape == v.shape:
                    own[k] = v.to(device=own[k].device, dtype=own[k].dtype)
                    loaded += 1
            self.model.load_state_dict(own, strict=True)
            self.updates = int(state.get("updates", 0)) if isinstance(state, dict) else 0
            self.last_loss = state.get("last_loss") if isinstance(state, dict) else None

    def save(self):
        with self.lock:
            if not self._active:
                return
            lora = {k: v.detach().float().cpu() for k, v in self.model.state_dict().items()
                    if "lora_" in k}
            payload = {
                "lora": lora,
                "rank": self.rank,
                "alpha": self.alpha,
                "updates": self.updates,
                "examples": self.examples,
                "last_loss": self.last_loss,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            os.makedirs(os.path.dirname(self.adapter_path), exist_ok=True)
            tmp = self.adapter_path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, self.adapter_path)

    def reset(self):
        """Забыть всё онлайн-выученное: обнулить LoRA и очистить журнал."""
        with self.lock:
            if self._active:
                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        if "lora_B" in n:
                            p.zero_()
            self.updates = 0
            self.examples = 0
            self.last_loss = None
            for p in (self.adapter_path, self.data_path):
                try:
                    os.remove(p)
                except OSError:
                    pass
            return True

    # -- данные --------------------------------------------------------------
    def _append_record(self, record):
        self.examples += 1
        try:
            os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
            with open(self.data_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if self.examples > MAX_RECORDS + 500:
                self._trim_log()
        except OSError:
            pass

    def _trim_log(self):
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            lines = lines[-MAX_RECORDS:]
            with open(self.data_path, "w", encoding="utf-8") as f:
                f.writelines(lines)
            self.examples = len(lines)
        except OSError:
            pass

    def _recent_pairs(self, n, exclude_prompt=""):
        if n <= 0 or not os.path.exists(self.data_path):
            return []
        try:
            with open(self.data_path, "r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
        except OSError:
            return []
        out = []
        pool = lines[-max(n * 6, 30):]
        random.shuffle(pool)
        for ln in pool:
            try:
                rec = json.loads(ln)
            except ValueError:
                continue
            p, r = (rec.get("prompt") or "").strip(), (rec.get("reply") or "").strip()
            if not p or not r or p == exclude_prompt:
                continue
            out.append((p, r))
            if len(out) >= n:
                break
        return out

    def _encode_pair(self, prompt, reply):
        """Вернуть (ids, labels): loss только по токенам ответа (после '< ')."""
        block = int(getattr(self.model, "block", 512))
        prompt = " ".join((prompt or "").split()).strip()
        reply = " ".join((reply or "").split()).strip()
        if not reply:
            return None
        prefix = self.tok.encode(f"> {prompt}\n<").tolist()
        body = self.tok.encode(" " + reply + "\n").tolist()
        # Оставляем место под ответ, даже если запрос длинный.
        max_prefix = max(8, block - min(len(body), block // 2) - 1)
        if len(prefix) > max_prefix:
            prefix = prefix[-max_prefix:]
        room = block - len(prefix)
        if room < 2:
            return None
        if len(body) > room:
            body = body[:room]
        ids = (prefix + body)[:block]
        labels = ([-100] * len(prefix) + body)[:block]
        if all(x == -100 for x in labels):
            return None
        return ids, labels

    # -- обучение ------------------------------------------------------------
    def learn(self, prompt, reply, mode="2:n", meta=None):
        """Дообучиться на одной паре (prompt → reply). Вернуть словарь со статистикой."""
        if not self.enabled:
            raise RuntimeError("онлайн-обучение отключено")
        prompt = " ".join((prompt or "").split()).strip()
        reply = " ".join((reply or "").split()).strip()
        if not prompt or not reply:
            raise ValueError("пустой пример для обучения")
        with self.lock:
            self._ensure_lora()
            self._append_record({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "mode": mode,
                "prompt": prompt,
                "reply": reply,
                "lang": (meta or {}).get("lang"),
            })
            pairs = [(prompt, reply)] + self._recent_pairs(REPLAY_PER_EXAMPLE, exclude_prompt=prompt)
            encoded = [self._encode_pair(p, r) for p, r in pairs]
            encoded = [e for e in encoded if e is not None]
            if not encoded:
                raise ValueError("не удалось закодировать пример")
            maxlen = max(len(e[0]) for e in encoded)
            pad_id = 0
            B = len(encoded)
            idx = torch.full((B, maxlen), pad_id, dtype=torch.long, device=self.device)
            lab = torch.full((B, maxlen), -100, dtype=torch.long, device=self.device)
            for i, (ids, labels) in enumerate(encoded):
                idx[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                lab[i, :len(labels)] = torch.tensor(labels, dtype=torch.long, device=self.device)

            params = _lora_params(self.model)
            param_ids = {id(p) for p in params}
            for p in self.model.parameters():
                p.requires_grad_(id(p) in param_ids)
            opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=0.0, betas=(0.9, 0.95))
            was_training = self.model.training
            self.model.train()
            losses = []
            t0 = time.time()
            use_amp = self.device.type == "cuda"
            for _ in range(STEPS_PER_EXAMPLE):
                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self.model(idx[:, :-1])
                        loss = F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            lab[:, 1:].reshape(-1),
                            ignore_index=-100,
                        )
                else:
                    logits = self.model(idx[:, :-1])
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        lab[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError("loss не конечен")
                losses.append(float(loss.detach().item()))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            if not was_training:
                self.model.eval()
            with torch.no_grad():
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        logits = self.model(idx[:, :-1])
                        final_loss = float(F.cross_entropy(
                            logits.float().reshape(-1, logits.size(-1)),
                            lab[:, 1:].reshape(-1), ignore_index=-100,
                        ).item())
                else:
                    logits = self.model(idx[:, :-1])
                    final_loss = float(F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)),
                        lab[:, 1:].reshape(-1), ignore_index=-100,
                    ).item())
            self.updates += STEPS_PER_EXAMPLE
            self.last_loss = final_loss
            self.save()
            # освобождаем ссылки на граф
            opt.zero_grad(set_to_none=True)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return {
                "loss_start": losses[0] if losses else None,
                "loss_end": final_loss,
                "steps": STEPS_PER_EXAMPLE,
                "seconds": round(time.time() - t0, 2),
                "updates": self.updates,
                "examples": self.examples,
                "trainable": self.trainable_params,
            }

    def status(self):
        with self.lock:
            return {
                "enabled": self.enabled,
                "active": self._active,
                "adapter": os.path.exists(self.adapter_path),
                "adapter_path": self.adapter_path,
                "examples": self.examples,
                "updates": self.updates,
                "last_loss": self.last_loss,
                "trainable": self.trainable_params,
            }
