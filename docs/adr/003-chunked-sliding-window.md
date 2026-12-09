# ADR 003: Block-chunked sliding-window kernel instead of a masked dense kernel

**Status:** accepted

**Context.** Passing a band mask to `scaled_dot_product_attention` still computes the full T x T score matrix, so
SWA costs the same as full attention. Writing a Triton kernel is not possible on Apple silicon (no Triton
backend for MPS).

**Decision.** Implement SWA by splitting queries into blocks of w tokens; each block attends to a 2w key slice
(previous + current block) with a fixed (w x 2w) band mask, batched as one SDPA call. Scores drop from T^2 to
2wT. `torch.compile` is benchmarked on top where the backend allows it.

**Consequences.** Memory and time become linear in T for SWA. At short context (T=256, w=64) the saving is small
and block bookkeeping can cost more than it saves; the benchmark reports both regimes. Unit tests check the
chunked path against the naive reference for lengths that are and are not multiples of w.
