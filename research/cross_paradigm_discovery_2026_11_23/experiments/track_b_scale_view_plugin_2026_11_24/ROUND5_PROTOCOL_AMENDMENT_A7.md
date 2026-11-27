# Round 5 protocol amendment A7 — random-support endpoint alignment

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), with [A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), [A2](ROUND5_PROTOCOL_AMENDMENT_A2.md), [A3](ROUND5_PROTOCOL_AMENDMENT_A3.md), [A4](ROUND5_PROTOCOL_AMENDMENT_A4.md), [A5](ROUND5_PROTOCOL_AMENDMENT_A5.md), and [A6](ROUND5_PROTOCOL_AMENDMENT_A6.md).

For the A2 cross-time random-support formula, pair target and donor views by their ordinal positions in the exact ordered view signature. For each target pair at positions `i < j`, use the donor view at position `j` in the first cross-pair term and the donor view at position `i` in the second. Matching signatures guarantee that corresponding positions have the same phase slot and local patch phase; their numeric view IDs may differ. Do not require numeric view-ID equality. Continue to record target/donor view IDs and their intersection as required by A4.

This defines the endpoint correspondence in the already-frozen A2 statistic without changing the donor strata, derangement, pair function, or decision margins. No Phase 0 or quality metric had been run when this interpretation was sealed.
