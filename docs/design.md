# Design: attention variants at matched compute

## Goal
Answer one question honestly at laptop scale: *for the same training compute, what do grouped-query attention
(GQA) and sliding-window attention (SWA) buy over standard multi-head attention (MHA) in throughput, memory and
validation loss?* — and make the attention patterns inspectable token by token.

## Pipeline

```
wikimedia/wikipedia 20231101.en (first N articles, HF streaming, fixed order)
  └─ fetch  -> data/raw/*.jsonl                       (id, title, text)
  └─ clean  -> NFKC, cut "References / See also / External links / Notes ..." tails,
               drop table/list debris lines (<50% letters), squash whitespace, drop docs < 500 chars
  └─ dedupe -> exact: sha1(lower, non-word-collapsed text)
               near : MinHash (64 perms, 5-word shingles) + LSH (16 bands x 4 rows), candidate pairs
                      verified with exact Jaccard >= 0.8; first occurrence wins
  └─ split  -> md5(article id) % 100 < 2 -> val (stable when the corpus grows)
  └─ BPE    -> byte-level BPE, 8192 vocab, trained on the train split only, <|eot|> special token
  └─ shards -> data/wiki/{train,val}_NNNN.bin: flat little-endian uint16 ids, docs separated by <|eot|>,
               ~1M tokens per shard; manifest.json records params, stats, per-shard sha256, tokenizer sha256
```

uint16 is enough for vocab <= 65 535 and halves disk/RAM vs int32; flat files can be `np.memmap`-ed. The manifest
makes runs reproducible: re-running ETL on the same raw file yields byte-identical shards (tested).

## Model
Decoder-only, pre-norm (RMSNorm), RoPE, GELU MLP (4x), tied embeddings. Default 4 layers, d_model 256, 8 query
heads (head_dim 32), context 256. Only the attention block differs:

| variant | query heads | KV heads | mask |
|---|---:|---:|---|
| mha | 8 | 8 | causal |
| gqa | 8 | 2 | causal |
| swa | 8 | 8 | causal, last 64 tokens |

Kernel paths: `naive` (explicit T x T scores; used for the visualizer because it returns weights), `sdpa`
(`F.scaled_dot_product_attention`), and `chunked` for SWA (query blocks of size w attend to the previous+current
key block, O(T*2w) scores instead of O(T^2)). All three are unit-tested to agree to 1e-4.

## Matched compute
FLOPs/token = 6·N_non-emb + 6·L·2·d_attn·mean_attended(T, w) + 6·d·V (tied head). `mean_attended` counts only
keys a query may see, i.e. an idealised kernel that skips masked work. Each run gets the same FLOP budget, so
`steps = budget / (FLOPs/token · batch · ctx)`: cheaper variants take more steps. Validation loss is computed on
the same fixed, evenly spaced windows of the val split for every run. 3 seeds per variant; error bars are
95% normal-approx CIs (1.96·sd/√n).

## Measurement
* **Throughput**: wall-clock tokens/s over training steps 10..end with device synchronisation before and after
  each step (excludes eval and the first 10 warm-up steps).
* **Memory (training)**: `torch.mps.current_allocated_memory()` right after the forward pass (activations live),
  max over steps. Includes weights + AdamW state, so differences are diluted.
* **Kernel benchmark**: separate script, random tokens, forward+backward latency (median of 10 after 3
  warm-ups) and activation memory delta, at T = 256..2048 for each (variant, impl), plus `torch.compile`.
* **KV-cache size**: analytic, fp16, one sequence: 2·L·n_kv·head_dim·min(T, w)·2 bytes.

## Limits
Tiny models (3.1M non-embedding params) trained for ~18M tokens on one Apple-silicon GPU; conclusions about
loss do not transfer to scale. MPS has no peak-memory counter, so memory is sampled. See RESULTS.md.
