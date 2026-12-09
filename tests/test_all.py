import json
import random

import numpy as np
import pytest
import torch

from attnbench.cli import report
from attnbench.etl import clean, dedupe, load_split, run_etl, split_of
from attnbench.model import (GPT, attn_chunked, attn_naive, attn_sdpa, causal_window_mask, count_params,
                             kv_cache_bytes, make_config, mean_attended, train_flops_per_token)
from attnbench.train import TrainConfig, train
from attnbench.viz import attention_for, load_model

torch.manual_seed(0)


def qkv(B=2, H=4, Hkv=4, T=37, hd=8):
    return torch.randn(B, H, T, hd), torch.randn(B, Hkv, T, hd), torch.randn(B, Hkv, T, hd)


# ------------------------------------------------------------------ attention kernels

@pytest.mark.parametrize("window", [None, 8, 16])
@pytest.mark.parametrize("hkv", [4, 2, 1])
def test_sdpa_matches_naive(window, hkv):
    q, k, v = qkv(Hkv=hkv)
    a, _ = attn_naive(q, k, v, window)
    b = attn_sdpa(q, k, v, window)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("T,w", [(37, 8), (64, 16), (5, 8), (16, 16)])
def test_chunked_matches_naive(T, w):
    q, k, v = qkv(T=T, Hkv=2)
    a, _ = attn_naive(q, k, v, w)
    b = attn_chunked(q, k, v, w)
    assert b.shape == a.shape
    assert torch.allclose(a, b, atol=1e-5)


def test_window_mask():
    m = causal_window_mask(6, 3)
    assert m[5].tolist() == [False, False, False, True, True, True]
    assert m[0].tolist() == [True] + [False] * 5
    assert causal_window_mask(4, None).sum() == 10


def test_attention_weights_rows_sum_to_one_and_respect_window():
    q, k, v = qkv(T=20)
    _, w = attn_naive(q, k, v, 5, return_weights=True)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
    assert w[..., 10, :6].abs().max() == 0 and w[..., 10, 11:].abs().max() == 0


# ------------------------------------------------------------------ model

def tiny(variant, impl="sdpa", **kw):
    return GPT(make_config(variant, vocab_size=64, ctx=32, d_model=32, n_layer=2, n_head=4, kv_heads=2,
                           window=8, impl=impl, **kw))


@pytest.mark.parametrize("variant", ["mha", "gqa", "swa"])
def test_causality(variant):
    m = tiny(variant).eval()
    x = torch.randint(0, 64, (1, 24))
    y = x.clone(); y[0, 15:] = (y[0, 15:] + 1) % 64
    with torch.no_grad():
        a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[0, :15], b[0, :15], atol=1e-5)
    assert not torch.allclose(a[0, 15:], b[0, 15:])


def test_sliding_window_receptive_field():
    # one layer, window 8: token 20 cannot see token 0 at all
    cfg = make_config("swa", vocab_size=64, ctx=32, d_model=32, n_layer=1, n_head=4, window=8)
    m = GPT(cfg).eval()
    x = torch.randint(0, 64, (1, 24)); y = x.clone(); y[0, 0] = (y[0, 0] + 1) % 64
    with torch.no_grad():
        a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[0, 8:], b[0, 8:], atol=1e-5)


@pytest.mark.parametrize("variant", ["mha", "gqa", "swa"])
def test_impls_agree_in_model(variant):
    m = tiny(variant).eval()
    x = torch.randint(0, 64, (2, 30))
    outs = []
    for impl in ("naive", "sdpa", "chunked"):
        m.set_impl(impl)
        with torch.no_grad():
            outs.append(m(x)[0])
    for o in outs[1:]:
        assert torch.allclose(outs[0], o, atol=1e-4)


def test_gqa_has_fewer_params_and_smaller_cache():
    mha, gqa = tiny("mha"), tiny("gqa")
    assert count_params(gqa) < count_params(mha)
    assert kv_cache_bytes(gqa.cfg, 1000) * 2 == kv_cache_bytes(mha.cfg, 1000)
    swa = tiny("swa")
    assert kv_cache_bytes(swa.cfg, 1000) == kv_cache_bytes(mha.cfg, 8)


def test_flop_accounting():
    assert mean_attended(4, None) == 2.5
    assert mean_attended(4, 2) == (1 + 2 + 2 + 2) / 4
    mha, swa = tiny("mha"), tiny("swa")
    assert train_flops_per_token(swa.cfg, count_params(swa)) < train_flops_per_token(mha.cfg, count_params(mha))


def test_return_weights_shape():
    m = tiny("gqa").eval()
    _, _, w = m(torch.randint(0, 64, (1, 10)), return_weights=True)
    assert w.shape == (1, 2, 4, 10, 10)


# ------------------------------------------------------------------ ETL

def test_clean_cuts_reference_sections_and_debris():
    t = "Intro  text\u00a0here.\n\n\n\n| 1 | 2 | 3 |\nBody para.\n\nReferences\nfoo 1999\n"
    c = clean(t)
    assert "References" not in c and "foo" not in c and "| 1" not in c
    assert c == "Intro text here.\n\nBody para."


def _words(rng, n):
    return " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta", "iota",
                                "kappa", "lambda", "mu"]) + str(rng.randint(0, 50)) for _ in range(n))


def test_dedupe_exact_and_near():
    rng = random.Random(0)
    a = _words(rng, 300)
    b = _words(rng, 300)
    near = a.replace(a.split()[5], "CHANGED", 1)
    docs = [{"id": 1, "text": a}, {"id": 2, "text": b}, {"id": 3, "text": a.upper()}, {"id": 4, "text": near}]
    kept, st = dedupe(docs)
    assert [d["id"] for d in kept] == [1, 2]
    assert st == {"exact_duplicates": 1, "near_duplicates": 1}


def test_split_is_deterministic():
    assert [split_of(i) for i in range(500)] == [split_of(i) for i in range(500)]
    assert 0 < sum(split_of(i) == "val" for i in range(2000)) < 120


def corpus(tmp_path, n=120):
    rng = random.Random(1)
    raw = tmp_path / "raw.jsonl"
    with raw.open("w") as f:
        for i in range(n):
            f.write(json.dumps({"id": str(i), "title": f"T{i}", "text": _words(rng, 200)}) + "\n")
        f.write(json.dumps({"id": "dup", "title": "d", "text": json.loads(raw.read_text().splitlines()[0])["text"]}) + "\n")
    return raw


def test_etl_end_to_end_and_reproducible(tmp_path):
    raw = corpus(tmp_path)
    m1 = run_etl(raw, tmp_path / "a", vocab_size=300, shard_tokens=5000, min_chars=100, val_pct=10)
    m2 = run_etl(raw, tmp_path / "b", vocab_size=300, shard_tokens=5000, min_chars=100, val_pct=10)
    assert m1["stats"]["exact_duplicates"] == 1
    assert [s["sha256"] for s in m1["shards"]["train"]] == [s["sha256"] for s in m2["shards"]["train"]]
    assert len(m1["shards"]["train"]) > 1
    tr = load_split(tmp_path / "a", "train")
    assert tr.size == m1["stats"]["tokens_train"] and tr.max() < 300
    assert (tr == m1["tokenizer"]["eot_id"]).sum() == m1["stats"]["docs_train"]


# ------------------------------------------------------------------ train + viz + report

def test_train_smoke_matched_compute(tmp_path):
    raw = corpus(tmp_path)
    run_etl(raw, tmp_path / "d", vocab_size=300, shard_tokens=5000, min_chars=100, val_pct=10)
    res = {}
    for v in ("mha", "gqa", "swa"):
        cfg = TrainConfig(variant=v, data=str(tmp_path / "d"), out=str(tmp_path / "runs"), device="cpu",
                          batch=4, ctx=32, d_model=32, n_layer=2, n_head=4, kv_heads=2, window=8,
                          budget_pflops=0.0003, eval_every=10, eval_batches=2, warmup=5)
        res[v] = train(cfg, log=lambda *_: None)
    for r in res.values():
        assert r["history"][-1]["val_loss"] < r["history"][0]["val_loss"]
        assert abs(r["pflops"] - 0.0003) / 0.0003 < 0.05  # matched compute within one step
    assert res["swa"]["steps"] >= res["mha"]["steps"] and res["gqa"]["steps"] >= res["mha"]["steps"]
    s = report(tmp_path / "runs", None, tmp_path / "res")["training"]
    assert set(s) == {"mha", "gqa", "swa"} and s["mha"]["throughput_x_vs_mha"] == 1.0
    from attnbench.etl import load_tokenizer
    m = load_model(tmp_path / "runs" / "swa-s0" / "model.pt")
    out = attention_for(m, load_tokenizer(tmp_path / "d" / "tokenizer.json"), "alpha3 beta4 gamma5 delta6")
    A = np.array(out["attn"])
    assert A.shape[:2] == (2, 4) and np.allclose(A.sum(-1), 1, atol=0.01)
