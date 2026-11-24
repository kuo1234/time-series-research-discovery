# Round 5 protocol amendment A3 — exact view-coverage histogram

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), committed at `205c3bc`.
**Reason:** correct the coverage-histogram shorthand in Phase 0 and make the expected per-band count exact.

For a 720-point series with nine 240-point windows starting at `0,60,…,480`, the exact view multiplicities over the twelve 60-point bands are:

`[1, 2, 3, 4, 4, 4, 4, 4, 4, 3, 2, 1]`.

The four-view common-support interval remains `[180,540)` (360 timestamps). The earlier shorthand `1/2/3/4/3/2/1` named only the rise/fall envelope and omitted the five-band four-view plateau; use the explicit twelve-band vector above for Phase 0.

No other protocol item changes. No quality metric has been computed.
