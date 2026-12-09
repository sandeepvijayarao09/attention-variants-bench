# ADR 001: Match training FLOPs, not steps or tokens

**Status:** accepted

**Context.** GQA has fewer parameters (smaller K/V projections) and SWA does less attention work. Comparing at
equal steps would hide that a cheaper variant could train longer for the same cost.

**Decision.** Every run receives the same FLOP budget; steps are derived from an analytic FLOPs/token that counts
only unmasked attention work (an idealised kernel). Loss is reported against cumulative FLOPs.

**Consequences.** The comparison favours SWA to the extent its kernel really skips masked work. We therefore also
benchmark wall-clock speed per kernel path, so readers can see whether the FLOP saving is realised (on MPS at
T=256 it largely is not; see RESULTS.md).
