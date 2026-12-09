"""Matched-compute training of attention variants.

Every variant gets the same training-FLOP budget (``--budget-pflops``); steps = budget / FLOPs-per-step, so a
cheaper variant takes more optimizer steps. Logged per eval: step, tokens, cumulative FLOPs, train/val loss,
tokens/s (wall-clock, synchronized) and memory.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .etl import load_split
from .model import GPT, count_params, make_config, train_flops_per_token


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def mem_bytes(device: str) -> int:
    if device == "mps":
        return int(torch.mps.current_allocated_memory())
    if device == "cuda":
        return int(torch.cuda.memory_allocated())
    return 0


def reset_peak(device: str):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif device == "mps":
        torch.mps.empty_cache()


@dataclass
class TrainConfig:
    variant: str = "mha"
    seed: int = 0
    data: str = "data/wiki"
    out: str = "runs"
    device: str = "auto"
    impl: str = "sdpa"
    batch: int = 32
    ctx: int = 256
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 8
    kv_heads: int = 2
    window: int = 64
    lr: float = 3e-3
    warmup: int = 50
    budget_pflops: float = 30.0  # training compute per run (1 PFLOP = 1e15)
    eval_every: int = 100
    eval_batches: int = 20
    max_steps: int | None = None
    compile: bool = False


class Batcher:
    def __init__(self, tokens: np.ndarray, batch: int, ctx: int, seed: int):
        self.t = torch.from_numpy(tokens.astype(np.int64))
        self.b, self.c = batch, ctx
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, device):
        ix = torch.randint(0, len(self.t) - self.c - 1, (self.b,), generator=self.g)
        x = torch.stack([self.t[i:i + self.c] for i in ix])
        y = torch.stack([self.t[i + 1:i + 1 + self.c] for i in ix])
        return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, val: np.ndarray, batch: int, ctx: int, n_batches: int, device: str) -> float:
    """Deterministic val loss over the same fixed windows for every variant/seed."""
    model.eval()
    t = torch.from_numpy(val.astype(np.int64))
    n = min(n_batches * batch, (len(t) - 1) // ctx)
    starts = torch.linspace(0, len(t) - ctx - 2, n).long()
    losses = []
    for i in range(0, n, batch):
        s = starts[i:i + batch]
        x = torch.stack([t[j:j + ctx] for j in s]).to(device)
        y = torch.stack([t[j + 1:j + 1 + ctx] for j in s]).to(device)
        _, loss = model(x, y)
        losses.append(loss.item() * len(s))
    model.train()
    return sum(losses) / n


def train(cfg: TrainConfig, log=print) -> dict:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    manifest = json.loads((Path(cfg.data) / "manifest.json").read_text())
    vocab = manifest["tokenizer"]["vocab_size"]
    train_tok, val_tok = load_split(Path(cfg.data), "train"), load_split(Path(cfg.data), "val")
    mcfg = make_config(cfg.variant, vocab_size=vocab, ctx=cfg.ctx, d_model=cfg.d_model, n_layer=cfg.n_layer,
                       n_head=cfg.n_head, kv_heads=cfg.kv_heads, window=cfg.window, impl=cfg.impl)
    model = GPT(mcfg).to(device)
    n_params = count_params(model)
    fpt = train_flops_per_token(mcfg, n_params)
    tokens_per_step = cfg.batch * cfg.ctx
    flops_per_step = fpt * tokens_per_step
    steps = int(cfg.budget_pflops * 1e15 // flops_per_step)
    if cfg.max_steps:
        steps = min(steps, cfg.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = lambda s: min(1.0, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps))))
    fwd = torch.compile(model) if cfg.compile else model
    batcher = Batcher(train_tok, cfg.batch, cfg.ctx, cfg.seed)
    name = f"{cfg.variant}-s{cfg.seed}"
    out = Path(cfg.out) / name
    out.mkdir(parents=True, exist_ok=True)
    hist = []
    reset_peak(device)
    peak = 0
    t_train = 0.0
    log(f"[{name}] device={device} params(non-emb)={n_params:,} flops/token={fpt:.3e} steps={steps}")
    for step in range(steps + 1):
        if step % cfg.eval_every == 0 or step == steps:
            vl = evaluate(model, val_tok, cfg.batch, cfg.ctx, cfg.eval_batches, device)
            rec = {"step": step, "tokens": step * tokens_per_step, "pflops": step * flops_per_step / 1e15,
                   "val_loss": vl, "train_seconds": t_train,
                   "tokens_per_s": ((step - 10) * tokens_per_step / t_train) if t_train else None}
            hist.append(rec)
            log(f"[{name}] step {step}/{steps} val {vl:.4f} tok/s {rec['tokens_per_s'] or 0:,.0f}")
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = cfg.lr * sched(step)
        x, y = batcher(device)
        sync(device)
        t0 = time.perf_counter()
        _, loss = fwd(x, y)
        peak = max(peak, mem_bytes(device))  # activations are live here: post-forward is the training peak
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sync(device)
        if step >= 10:  # skip warm-up / kernel compile steps for throughput
            t_train += time.perf_counter() - t0
    timed_tokens = (steps - 10) * tokens_per_step
    result = {
        "name": name, "variant": cfg.variant, "seed": cfg.seed, "device": device, "impl": mcfg.impl,
        "model": mcfg.to_dict(), "params_non_embedding": n_params, "flops_per_token": fpt,
        "steps": steps, "tokens": steps * tokens_per_step, "pflops": steps * flops_per_step / 1e15,
        "final_val_loss": hist[-1]["val_loss"], "tokens_per_s": timed_tokens / t_train if t_train else None,
        "peak_alloc_bytes_after_forward": peak, "history": hist, "train": cfg.__dict__,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    torch.save({"model": model.state_dict(), "config": mcfg.to_dict()}, out / "model.pt")
    return result
