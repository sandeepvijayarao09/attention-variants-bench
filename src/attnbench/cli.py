"""attnbench CLI: fetch | etl | train | sweep | bench | report | export-viz | serve | demo"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROMPTS = [
    "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is",
    "In 1905, Albert Einstein published four papers that changed physics, including the theory of",
    "The river flows north through the valley before it joins the larger river near the town of",
]


def _ci95(xs):
    if len(xs) < 2:
        return 0.0
    return 1.96 * statistics.stdev(xs) / len(xs) ** 0.5


def report(runs_dir: Path, bench_file: Path | None, out_dir: Path) -> dict:
    results = [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*/result.json"))]
    by = {}
    for r in results:
        by.setdefault(r["variant"], []).append(r)
    summary = {}
    for v, rs in sorted(by.items()):
        vl = [r["final_val_loss"] for r in rs]
        tps = [r["tokens_per_s"] for r in rs]
        mem = [r["peak_alloc_bytes_after_forward"] for r in rs]
        summary[v] = {
            "seeds": [r["seed"] for r in rs], "n": len(rs), "params_non_embedding": rs[0]["params_non_embedding"],
            "flops_per_token": rs[0]["flops_per_token"], "steps": rs[0]["steps"], "tokens": rs[0]["tokens"],
            "pflops": rs[0]["pflops"], "device": rs[0]["device"],
            "val_loss_mean": statistics.mean(vl), "val_loss_std": statistics.stdev(vl) if len(vl) > 1 else 0.0,
            "val_loss_ci95": _ci95(vl), "tokens_per_s_mean": statistics.mean(tps), "tokens_per_s_ci95": _ci95(tps),
            "train_mem_mib_mean": statistics.mean(mem) / 2**20,
            "curve": [{"pflops": h["pflops"], "val_loss_mean": statistics.mean(r["history"][i]["val_loss"] for r in rs)}
                      for i, h in enumerate(rs[0]["history"]) if all(len(r["history"]) > i for r in rs)],
        }
    base = summary.get("mha")
    if base:
        for v, s in summary.items():
            s["throughput_x_vs_mha"] = s["tokens_per_s_mean"] / base["tokens_per_s_mean"]
            s["train_mem_pct_vs_mha"] = (100 * (s["train_mem_mib_mean"] / base["train_mem_mib_mean"] - 1)
                                         if base["train_mem_mib_mean"] else None)  # CPU: not measured
            s["val_loss_delta_vs_mha"] = s["val_loss_mean"] - base["val_loss_mean"]
    out = {"training": summary}
    if bench_file and Path(bench_file).exists():
        out["bench"] = json.loads(Path(bench_file).read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2))
    lines = ["| variant | seeds | non-emb params | steps | tokens | val loss (mean ± 95% CI) | tokens/s (mean ± 95% CI) | x vs MHA | train mem after fwd (MiB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v, s in summary.items():
        lines.append(f"| {v} | {s['n']} | {s['params_non_embedding']:,} | {s['steps']} | {s['tokens']:,} | "
                     f"{s['val_loss_mean']:.4f} ± {s['val_loss_ci95']:.4f} | {s['tokens_per_s_mean']:,.0f} ± {s['tokens_per_s_ci95']:,.0f} | "
                     f"{s.get('throughput_x_vs_mha', 1):.3f} | {s['train_mem_mib_mean']:.0f} |")
    (out_dir / "training_table.md").write_text("\n".join(lines) + "\n")
    if "bench" in out:
        bl = ["| variant | impl | compile | T | fwd+bwd ms (median) | activation MiB | KV cache KiB (fp16, 1 seq) |",
              "|---|---|---|---:|---:|---:|---:|"]
        for r in out["bench"]:
            if r["ok"]:
                bl.append(f"| {r['variant']} | {r['impl']} | {'yes' if r['compile'] else 'no'} | {r['seq_len']} | {r['ms']:.1f} | "
                          f"{r['activation_bytes'] / 2**20:.0f} | {r['kv_cache_bytes_fp16'] / 2**10:.0f} |")
            else:
                bl.append(f"| {r['variant']} | {r['impl']} | {'yes' if r['compile'] else 'no'} | {r['seq_len']} | failed: {r['error'][:60]} | | |")
        (out_dir / "bench_table.md").write_text("\n".join(bl) + "\n")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="attnbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--n", type=int, default=20000); f.add_argument("--out", default="data/raw/wiki.jsonl")
    e = sub.add_parser("etl"); e.add_argument("--raw", default="data/raw/wiki.jsonl"); e.add_argument("--out", default="data/wiki")
    e.add_argument("--vocab", type=int, default=8192); e.add_argument("--shard-tokens", type=int, default=1_000_000)
    for name in ("train", "sweep"):
        t = sub.add_parser(name)
        t.add_argument("--data", default="data/wiki"); t.add_argument("--out", default="runs")
        t.add_argument("--device", default="auto"); t.add_argument("--impl", default="sdpa")
        t.add_argument("--budget-pflops", type=float, default=30.0); t.add_argument("--batch", type=int, default=32)
        t.add_argument("--ctx", type=int, default=256); t.add_argument("--window", type=int, default=64)
        t.add_argument("--max-steps", type=int, default=None); t.add_argument("--eval-every", type=int, default=100)
        if name == "train":
            t.add_argument("--variant", default="mha"); t.add_argument("--seed", type=int, default=0)
        else:
            t.add_argument("--variants", default="mha,gqa,swa"); t.add_argument("--seeds", default="0,1,2")
    b = sub.add_parser("bench"); b.add_argument("--out", default="results/bench.json"); b.add_argument("--device", default="auto")
    b.add_argument("--seq-lens", default="256,512,1024,2048"); b.add_argument("--reps", type=int, default=10)
    b.add_argument("--no-compile", action="store_true")
    r = sub.add_parser("report"); r.add_argument("--runs", default="runs"); r.add_argument("--bench", default="results/bench.json")
    r.add_argument("--out", default="results")
    x = sub.add_parser("export-viz"); x.add_argument("--runs", default="runs"); x.add_argument("--seed", type=int, default=0)
    x.add_argument("--data", default="data/wiki"); x.add_argument("--out", default="docs/viz/samples.json")
    s = sub.add_parser("serve"); s.add_argument("--runs", default="runs"); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--data", default="data/wiki"); s.add_argument("--port", type=int, default=8765)
    d = sub.add_parser("demo"); d.add_argument("--n", type=int, default=400); d.add_argument("--dir", default="data/demo")
    a = p.parse_args(argv)

    if a.cmd == "fetch":
        from .etl import fetch_wikipedia
        print(fetch_wikipedia(a.n, Path(a.out)))
    elif a.cmd == "etl":
        from .etl import run_etl
        m = run_etl(Path(a.raw), Path(a.out), vocab_size=a.vocab, shard_tokens=a.shard_tokens)
        print(json.dumps(m["stats"], indent=2))
    elif a.cmd in ("train", "sweep"):
        from .train import TrainConfig, train
        variants = [a.variant] if a.cmd == "train" else a.variants.split(",")
        seeds = [a.seed] if a.cmd == "train" else [int(s) for s in a.seeds.split(",")]
        for sd in seeds:
            for v in variants:
                cfg = TrainConfig(variant=v, seed=sd, data=a.data, out=a.out, device=a.device, impl=a.impl,
                                  budget_pflops=a.budget_pflops, batch=a.batch, ctx=a.ctx, window=a.window,
                                  max_steps=a.max_steps, eval_every=a.eval_every)
                res = train(cfg)
                print(f"{res['name']}: val {res['final_val_loss']:.4f} tok/s {res['tokens_per_s']:,.0f}", flush=True)
    elif a.cmd == "bench":
        from .bench import run_bench
        res = run_bench([int(t) for t in a.seq_lens.split(",")], device=a.device, reps=a.reps, compile_too=not a.no_compile)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
    elif a.cmd == "report":
        out = report(Path(a.runs), Path(a.bench), Path(a.out))
        print((Path(a.out) / "training_table.md").read_text())
    elif a.cmd in ("export-viz", "serve"):
        from .viz import export_samples, serve
        ck = {v: Path(a.runs) / f"{v}-s{a.seed}" / "model.pt" for v in ("mha", "gqa", "swa")}
        ck = {k: v for k, v in ck.items() if v.exists()}
        if not ck:
            sys.exit(f"no checkpoints under {a.runs}/<variant>-s{a.seed}/model.pt; run `attnbench sweep` first")
        tokp = Path(a.data) / "tokenizer.json"
        if a.cmd == "export-viz":
            print(export_samples(ck, tokp, PROMPTS, Path(a.out)))
        else:
            serve(ck, tokp, port=a.port)
    elif a.cmd == "demo":
        return demo(a.n, Path(a.dir))


def demo(n: int, d: Path):
    """Tiny end-to-end run: fetch n articles -> ETL -> train 3 variants briefly -> report -> viz export."""
    from .etl import fetch_wikipedia, run_etl
    from .train import TrainConfig, train
    from .viz import export_samples

    raw = d / "raw.jsonl"
    if not raw.exists():
        fetch_wikipedia(n, raw)
    m = run_etl(raw, d / "shards", vocab_size=2048, shard_tokens=200_000)
    print("ETL:", json.dumps(m["stats"]))
    for v in ("mha", "gqa", "swa"):
        r = train(TrainConfig(variant=v, data=str(d / "shards"), out=str(d / "runs"), budget_pflops=0.01,
                              batch=16, ctx=128, window=32, eval_every=50, eval_batches=5))
        print(f"{v}: steps {r['steps']} val {r['final_val_loss']:.3f} tok/s {r['tokens_per_s']:,.0f}")
    report(d / "runs", None, d / "results")
    ck = {v: d / "runs" / f"{v}-s0" / "model.pt" for v in ("mha", "gqa", "swa")}
    print("viz:", export_samples(ck, d / "shards" / "tokenizer.json", PROMPTS[:1], d / "samples.json"))
    print((d / "results" / "training_table.md").read_text())


if __name__ == "__main__":
    main()
