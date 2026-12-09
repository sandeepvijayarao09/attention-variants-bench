# ADR 002: Train our own 8k BPE and store uint16 shards with a manifest

**Status:** accepted

**Context.** A GPT-2 50k vocabulary would put ~13M parameters in the embedding of a 3M-parameter model and
dominate compute. We also need runs to be reproducible from a raw dump.

**Decision.** Byte-level BPE with 8192 merges trained on the train split only (no val leakage). Tokens are written
as flat little-endian uint16 shards (~1M tokens each) with a JSON manifest holding every ETL parameter, filter
statistics and sha256 of each shard and the tokenizer.

**Consequences.** Shards are memmap-able and verifiable; re-running ETL is tested to be byte-identical. The vocab
ceiling is 65 535 ids, which is fine here.
