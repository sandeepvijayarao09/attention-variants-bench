"""Kernel-path benchmark: forward+backward latency and memory of one attention layer stack per
(variant, impl, seq_len), plus analytic KV-cache size. Numbers are medians over ``reps`` timed iterations."""
from __future__ import annotations

import statistics
import time

import torch

from .model import GPT, kv_cache_bytes, make_config
from .train import mem_bytes, pick_device, sync

COMBOS = [("mha", "naive"), ("mha", "sdpa"), ("gqa", "naive"), ("gqa", "sdpa"),
          ("swa", "naive"), ("swa", "sdpa"), ("swa", "chunked")]


def bench_one(variant: str, impl: str, seq_len: int, device: str, batch: int = 8, reps: int = 10,
              compile: bool = False, window: int = 64, d_model: int = 256, n_layer: int = 4,
              vocab: int = 8192) -> dict:
    torch.manual_seed(0)
    cfg = make_config(variant, vocab_size=vocab, ctx=seq_len, d_model=d_model, n_layer=n_layer,
                      window=window, impl=impl)
    model = GPT(cfg).to(device)
    fn = torch.compile(model) if compile else model
    x = torch.randint(0, vocab, (batch, seq_len), device=device)
    rec = {"variant": variant, "impl": impl, "compile": compile, "seq_len": seq_len, "batch": batch,
           "kv_cache_bytes_fp16": kv_cache_bytes(cfg, seq_len)}
    try:
        times, mems = [], []
        for i in range(reps + 3):
            if device == "mps":
                torch.mps.empty_cache()
            base = mem_bytes(device)
            sync(device)
            t0 = time.perf_counter()
            _, loss = fn(x, x)
            mems.append(mem_bytes(device) - base)
            loss.backward()
            sync(device)
            if i >= 3:
                times.append(time.perf_counter() - t0)
            model.zero_grad(set_to_none=True)
            del loss
        rec.update(ms=statistics.median(times) * 1e3, ms_min=min(times) * 1e3, ms_max=max(times) * 1e3,
                   activation_bytes=int(statistics.median(mems)),
                   tokens_per_s=batch * seq_len / statistics.median(times), ok=True)
    except Exception as e:  # e.g. OOM or an unsupported compile backend: a negative result, not a crash
        rec.update(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    del model, fn
    return rec


def run_bench(seq_lens=(256, 512, 1024, 2048), device="auto", reps=10, compile_too=True, log=print):
    device = pick_device(device)
    out = []
    for T in seq_lens:
        for variant, impl in COMBOS:
            r = bench_one(variant, impl, T, device, reps=reps)
            r["device"] = device
            out.append(r)
            log(_fmt(r))
        if compile_too:
            for variant, impl in [("mha", "sdpa"), ("swa", "chunked")]:
                r = bench_one(variant, impl, T, device, reps=reps, compile=True)
                r["device"] = device
                out.append(r)
                log(_fmt(r))
    return out


def _fmt(r):
    tag = f"{r['variant']:>3}/{r['impl']:<7}{'+compile' if r['compile'] else '':<8} T={r['seq_len']:<5}"
    if not r["ok"]:
        return f"{tag} FAILED {r['error']}"
    return f"{tag} {r['ms']:8.1f} ms  act {r['activation_bytes'] / 2**20:8.1f} MiB  kv {r['kv_cache_bytes_fp16'] / 2**10:7.0f} KiB"
