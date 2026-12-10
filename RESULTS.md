# Results

All numbers below were measured on one Apple M5 Pro (24 GB unified memory, PyTorch 2.15 on the MPS backend) on
2026-12-08. Raw data: `results/summary.json`, `results/bench.json`, `results/runs/*.json`,
`results/etl_manifest.json`. Nothing here is extrapolated; anything not measured is marked TBD.

## 1. ETL (spec: "ETL steps, dataset stats and shard format")

Source: first 20,000 articles of `wikimedia/wikipedia` `20231101.en` (HF streaming, fixed order). 33.0 s end to end.

| stage | count |
|---|---:|
| articles in | 20,000 (134.1M chars) |
| dropped: shorter than 500 chars after cleaning | 2,475 |
| dropped: exact duplicates | 0 |
| dropped: near duplicates (MinHash-LSH, Jaccard >= 0.8) | 23 |
| kept | 17,502 (123.9M chars) |
| train / val articles | 17,134 / 368 |
| train / val tokens (8,192-token byte-level BPE) | 33,100,422 / 771,724 |
| shards | 34 train + 1 val, flat uint16, ~1M tokens each, sha256 in the manifest |
| chars per token | 3.66 |

The 23 near-duplicates are all templated stubs: 20 "... (Open/Fijian Communal Constituency, Fiji)" articles and
3 "List of places in Arizona (O / S / W–Z)" pages. Re-running ETL on the same raw file produces byte-identical
shards (tested in `tests/test_all.py::test_etl_end_to_end_and_reproducible`).

## 2. Matched-compute training (spec: "throughput, memory and loss-vs-compute with error bars over seeds")

Same model in all three runs: 4 layers, d_model 256, 8 query heads, context 256, batch 32. Only attention differs:
MHA (8 KV heads), GQA (2 KV heads) and SWA (window 64, chunked kernel). Each run gets 0.60 PFLOP of training
compute; 3 seeds per variant. ± is a 95% CI (1.96·sd/√3).

| variant | non-emb params | steps | tokens | val loss | tokens/s | throughput vs MHA | memory after forward (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MHA | 3,148,032 | 2216 | 18.2M | 4.372 ± 0.047 | 73,912 ± 1,734 | 1.00x | 1448 |
| GQA (8q/2kv) | 2,754,816 | 2386 | 19.5M | 4.429 ± 0.009 | 71,794 ± 3,684 | 0.97x | 1442 |
| SWA (w=64) | 3,148,032 | 2277 | 18.7M | 4.387 ± 0.042 | 74,998 ± 5,031 | 1.01x | 1384 |

Validation loss against cumulative compute (mean over 3 seeds):

| PFLOP | ~0.1 | ~0.2 | ~0.3 | ~0.4 | ~0.5 | 0.6 |
|---|---:|---:|---:|---:|---:|---:|
| MHA | 5.556 | 5.036 | 4.724 | 4.490 | 4.380 | 4.372 |
| GQA | 5.517 | 5.039 | 4.762 | 4.570 | 4.455 | 4.429 |
| SWA | 5.541 | 5.021 | 4.716 | 4.505 | 4.401 | 4.387 |

What this shows, at this scale:
* **SWA vs MHA at T=256:** losses overlap within the CI (+0.015). Throughput is 1.01x, within noise. With a
  64-token window over a 256-token context the attention share of compute is small, so there is little to save.
* **GQA:** +0.057 loss vs MHA (just outside MHA's CI) even though it took 8% more steps, and **no training
  throughput gain** (0.97x): at d=256 the smaller K/V projection is cheap, and `repeat_interleave` costs time.
  GQA's real win is inference: 4x smaller KV cache (section 3).
* Memory "after forward" includes weights and AdamW state and is sampled (MPS has no peak counter); differences
  are within a few percent.
* Seed 2 runs were 4-10% slower than seeds 0-1 for every variant (other processes were running on the machine),
  which is why the throughput CIs are wide. The controlled kernel benchmark below is the better speed comparison.

## 3. Kernel-path optimisation (spec: "kernel or compile optimisation results")

4-layer model forward + backward, batch 8, median of 10 timed iterations after 3 warm-ups, random tokens.
"Activation" = allocated-memory increase measured right after the forward pass.

| T | MHA sdpa ms | SWA masked sdpa ms | **SWA chunked ms** | speedup vs MHA | MHA act MiB | SWA chunked act MiB | memory saved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 40.3 | 47.5 | 39.0 | 1.03x | 278 | 262 | 6% |
| 512 | 91.5 | 89.9 | 85.5 | 1.07x | 684 | 524 | 23% |
| 1024 | 214.3 | 187.0 | 113.8 | 1.88x | 1880 | 1048 | 44% |
| 2048 | 647.9 | 648.1 | 234.2 | **2.77x** | 5809 | 2100 | **64%** |

KV cache per sequence (fp16, analytic) at T=2048: MHA 8,192 KiB, GQA 2,048 KiB (4x smaller), SWA 256 KiB (fixed
at the window, 32x smaller).

`torch.compile` (inductor, MPS backend): MHA sdpa 647.9 -> 465.3 ms at T=2048 (1.39x) and 278 -> 196 MiB
activations at T=256.

Full table for every (variant, kernel, T) in `results/bench_table.md`.

## 4. Negative results (spec: "negative results reported alongside wins")

1. **A masked dense kernel gives SWA no speed-up.** Passing the band mask to `scaled_dot_product_attention` was
   *slower* than full causal MHA at T=256 (47.5 vs 40.3 ms) and equal at T=2048 (648.1 vs 647.9 ms). Only the
   block-chunked kernel turns the FLOP saving into wall-clock time.
2. **MPS SDPA does not save memory.** `sdpa` and `naive` allocate the same activations at every length (e.g.
   5809 vs 5825 MiB at T=2048), so on this backend there is no fused, flash-style kernel to rely on.
3. **GQA did not speed up training** at this width (0.97x) and lost 0.057 val loss at matched compute.
4. **`torch.compile` fails on the chunked SWA kernel for T >= 512** on MPS
   (`InductorError: NotImplementedError: _print_PythonMod not implemented for MetalExprPrinter`). It works at
   T=256 (37.5 ms, 180 MiB). The benchmark records the failure instead of crashing.
5. **No Triton**: Triton has no Apple-silicon backend, so the "optimised kernel" is a PyTorch-level block
   decomposition, not a hand-written kernel.

## 5. Visualizer (spec: "link and screenshots")

`docs/viz/index.html` (D3.js). Two modes: `attnbench serve` runs the three trained checkpoints on any prompt the
user types; the static GitHub Pages build loads precomputed attention for 3 sample prompts
(`docs/viz/samples.json`, 1.2 MB). Screenshots: `docs/img/viz_static_mha.png`, `docs/img/viz_static_swa.png`,
`docs/img/viz_live_gqa.png` (live mode on a 51-token prompt; the query " in" puts 33.2% of its attention on
itself and 31.2% on " born").

## 6. Tests and demo

* `pytest`: 34 passed (kernel equivalence naive / sdpa / chunked, causality, window receptive field, FLOP and
  KV-cache accounting, ETL cleaning, exact + near dedupe, reproducible shards, matched-compute training smoke,
  report, visualizer export, README/RESULTS headline numbers vs committed results).
* `attnbench demo`: 400 articles -> ETL -> 3 variants at 0.01 PFLOP -> report -> visualizer JSON, 28 s on MPS.

## TBD

* Anything at real scale (>100M params, long context in training, multi-GPU) — needs hardware this Mac lacks.
* CUDA numbers (FlashAttention / fused GQA kernels would change sections 3-4), and a Triton SWA kernel.
* More than 3 seeds; longer training (the MHA–GQA gap may close or widen).
