# attention-variants-bench

Standard multi-head attention (MHA), grouped-query attention (GQA) and sliding-window attention (SWA) inside the
same from-scratch transformer, trained **at matched compute** on a Wikipedia subset produced by a reproducible ETL
pipeline. Includes a block-chunked SWA kernel, a kernel/compile benchmark, and an interactive D3 visualizer of
attention between tokens.

Everything runs on a laptop (measured on an Apple M5 Pro, MPS). Small scale; see [RESULTS.md](RESULTS.md) for every
number and the negative results.

**Live visualizer:** https://sandeepvijayarao09.github.io/attention-variants-bench/viz/

![visualizer](docs/img/viz_static_swa.png)

## Headline numbers (measured, 3 seeds, 95% CI)

| | MHA | GQA (8q / 2kv) | SWA (w=64, chunked) |
|---|---:|---:|---:|
| val loss @ 0.60 PFLOP, T=256 | 4.372 ± 0.047 | 4.429 ± 0.009 | 4.387 ± 0.042 |
| training tokens/s, T=256 | 73.9k | 71.8k (0.97x) | 75.0k (1.01x) |
| fwd+bwd ms, T=2048 (batch 8) | 647.9 | 669.3 | **234.2 (2.77x faster)** |
| activation memory, T=2048 | 5809 MiB | 5809 MiB | **2100 MiB (-64%)** |
| KV cache / sequence, T=2048, fp16 | 8192 KiB | 2048 KiB (4x smaller) | 256 KiB (32x smaller) |

At the training context (256) SWA matches MHA's loss within noise but saves little time; its advantage appears at
long context and only with the chunked kernel. GQA lost 0.057 loss and gave no training speed-up at this width; its
win is the 4x smaller KV cache.

## Pipeline

```
attnbench fetch   # first N articles of wikimedia/wikipedia 20231101.en  -> data/raw/wiki.jsonl
attnbench etl     # clean -> exact + MinHash near-dup removal -> hashed split -> 8k BPE -> uint16 shards + manifest
attnbench sweep   # MHA / GQA / SWA x seeds, same FLOP budget each        -> runs/<variant>-s<seed>/
attnbench bench   # (variant x kernel x seq_len) latency + memory, torch.compile -> results/bench.json
attnbench report  # mean ± 95% CI tables                                  -> results/*.md, summary.json
attnbench export-viz / serve   # static sample JSON for Pages / live server for any prompt
attnbench demo    # tiny end-to-end run of all of the above (~30 s)
```

### ETL and shard format
1. **Extract:** HF `datasets` streaming of `wikimedia/wikipedia`, first N articles in fixed order.
2. **Clean:** NFKC, cut trailing *References / See also / External links / Notes...* sections, drop
   table/list debris lines (<50% letters), collapse whitespace, drop articles under 500 chars.
3. **Deduplicate:** exact (sha1 of normalised text), then near-duplicate with MinHash (64 permutations, 5-word
   shingles) + LSH (16 bands x 4 rows), candidates verified by exact Jaccard >= 0.8.
4. **Split:** `md5(article_id) % 100 < 2` -> validation (stable as the corpus grows).
5. **Tokenize:** byte-level BPE, 8,192 vocab, trained on the train split only, `<|eot|>` between documents.
6. **Load:** `train_NNNN.bin` / `val_NNNN.bin` = flat little-endian uint16 ids (~1M tokens/shard, memmap-able);
   `manifest.json` holds all parameters, filter stats, per-shard sha256 and the tokenizer hash.

20k articles -> 17,502 kept (2,475 too short, 23 near-duplicate templated stubs) -> 33.1M train / 0.77M val tokens
in 34 + 1 shards, 33.0 s. Re-running is byte-identical.

### Model and variants
Pre-norm decoder (RMSNorm, RoPE, GELU MLP, tied embeddings), 4 layers, d_model 256, 8 heads, ctx 256 —
3.15M non-embedding parameters. `src/attnbench/model.py` has three kernel paths, tested equal to 1e-4:
`naive` (explicit scores, returns weights for the visualizer), `sdpa`, and `chunked` (SWA: query blocks of w attend
to a 2w key slice, O(T·2w) instead of O(T²)).

### Matched compute
FLOPs/token = 6·N + 6·L·2·d·(mean keys attended) + 6·d·V. Every run gets 0.60 PFLOP; steps = budget / FLOPs per
step, so cheaper variants take more steps (GQA 2386, SWA 2277, MHA 2216). Same fixed validation windows for
every run. Details: [docs/design.md](docs/design.md), ADRs in [docs/adr/](docs/adr/).

## Visualizer
`docs/viz/index.html` (D3.js): pick model / layer / head (or mean of heads), click a token to highlight what it
attends to, and inspect the full query x key heatmap.

* Any prompt: `attnbench serve --port 8791` then open http://127.0.0.1:8791/ (runs the trained checkpoints).
* Static: GitHub Pages serves `docs/` with 3 precomputed prompts.

| MHA, layer 1 | GQA, live prompt |
|---|---|
| ![](docs/img/viz_static_mha.png) | ![](docs/img/viz_live_gqa.png) |

## Quick start
```bash
uv sync --extra dev
.venv/bin/python -m pytest -q          # 30 tests
.venv/bin/attnbench demo               # ~30 s end-to-end smoke run
# full experiment (~40 min training + ~5 min bench on an M-series Mac)
.venv/bin/attnbench fetch --n 20000 && .venv/bin/attnbench etl
.venv/bin/attnbench sweep --impl chunked --budget-pflops 0.6 --eval-every 200
.venv/bin/attnbench bench && .venv/bin/attnbench report && .venv/bin/attnbench export-viz
```

## Negative results
Masked dense SDPA gives SWA no speed-up; MPS SDPA saves no memory over the naive kernel; GQA did not train faster;
`torch.compile` fails on the chunked kernel for T >= 512 on MPS; no Triton on Apple silicon. Details in
[RESULTS.md](RESULTS.md#4-negative-results-spec-negative-results-reported-alongside-wins).

## Layout
```
src/attnbench/  etl.py  model.py  train.py  bench.py  viz.py  cli.py
tests/          test_all.py
docs/           design.md  adr/  viz/ (index.html, samples.json)  img/
results/        summary.json  training_table.md  bench.json  bench_table.md  etl_manifest.json  runs/
```

MIT licensed.
