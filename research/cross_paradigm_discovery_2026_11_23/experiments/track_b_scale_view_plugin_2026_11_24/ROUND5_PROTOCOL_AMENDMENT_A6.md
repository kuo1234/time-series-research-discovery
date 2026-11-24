# Round 5 protocol amendment A6 — paired random-support derangement

**Amendment status:** sealed before Phase 0 and before any Round 5 quality metric.
**Base protocol:** [ROUND5_PROTOCOL.md](ROUND5_PROTOCOL.md), with [A1](ROUND5_PROTOCOL_AMENDMENT_A1.md), [A2](ROUND5_PROTOCOL_AMENDMENT_A2.md), [A3](ROUND5_PROTOCOL_AMENDMENT_A3.md), [A4](ROUND5_PROTOCOL_AMENDMENT_A4.md), and [A5](ROUND5_PROTOCOL_AMENDMENT_A5.md).

Use one exact-signature timestamp derangement `π(t)` per independent base seed and reuse that same mapping for every paired condition variant generated from that base seed. Derive it deterministically from the fixed random-view seed `202612059001` and the base seed, without condition names or labels. Keep the A2 donor strata, non-self derangement, random-support formula, and all decision margins unchanged. Record the mapping, offsets, and shared view IDs with each condition record so the shared assignment is auditable.

This pairs the random-support control across each base waveform's anomaly and benign variants while retaining fresh independent mappings across base seeds. No Phase 0 or quality metric had been run when this assignment rule was sealed.
