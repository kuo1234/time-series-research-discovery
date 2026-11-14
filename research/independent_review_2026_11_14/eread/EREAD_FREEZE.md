# E-READ candidate freeze (committed before HOLD labels are opened)

Date: 2026-11-14. Inputs: DEV split only (249 series, 245 labelled). DEV CSV sha256
`fdfe2221cf793983b32298306bc9e569f12f262274b9278fafa19c98d005388a`; DEV DUAL CSV sha256
`385a8d3cf08a365c40ff1e6a8b203548bbe17d4672fae7251b9c9c997727788b`.

## Frozen by the sealed rule (EREAD_PROTOCOL.md §6)

* `CAND_LOCAL` = **`B6|OEWK|P|TOP25|MEAN`** — argmax DEV TARGET VUS-PR over the 160-arm grid
  (0.4925 vs incumbent `FINAL|OEWK|LMP|TOP25|MEAN` 0.3620).
* DEV gate: Δ TARGET = **+0.1305** [0.1021, 0.1529] ≥ +0.03 → passed; HOLD may be opened once.
* Two-view arm = **`DUAL_MAX`** (DEV ALL11 VUS-PR 0.5636 vs `DUAL_MEAN` 0.5494).
* HOLD one-factor reversions fixed by rule: `FINAL|OEWK|P|TOP25|MEAN` (feature reverted) and `B6|OEWK|LMP|TOP25|MEAN`
  (scale reverted).

## DEV numbers (VUS-PR; paired Δ vs incumbent, 95 % bootstrap CI)

| Arm | TARGET (A3+A4) | GUARD (9 benchmarks) | ALL11 |
|---|---|---|---|
| ORIG (original ViT4TS) | 0.2974 | 0.4860 | 0.4517 |
| FIXED | 0.3458 | 0.4983 | 0.4706 |
| OEWK (incumbent) | 0.3620 | 0.5923 | 0.5504 |
| CAND_LOCAL | 0.4925, Δ +0.1305 [0.102, 0.153] | 0.5179, Δ −0.0744 [−0.125, −0.024] | 0.5133, Δ −0.0372 [−0.079, 0.005] |
| DUAL_MAX | 0.4449, Δ +0.0829 [0.070, 0.096] | 0.5900, Δ −0.0023 [−0.017, 0.013] | 0.5636, Δ +0.0132 [0.001, 0.026] |
| DUAL_MEAN | 0.4490, Δ +0.0870 [0.076, 0.099] | 0.5717, Δ −0.0206 [−0.042, −0.000] | 0.5494, Δ −0.0011 [−0.019, 0.016] |
| DIFF | 0.7887 | 0.2508 | 0.3486 |
| CHRONOS | 0.8051 | 0.3295 | 0.4159 |

DEV reversions of CAND_LOCAL on TARGET: feature (B6→FINAL) +0.0706 [0.043, 0.093]; scale (P→LMP) +0.0736 [0.046, 0.098].
Point AP (secondary) on DEV TARGET: CAND_LOCAL 0.1251 vs incumbent 0.1004, Δ +0.0248 [−0.0005, 0.0451];
DUAL_MAX Δ +0.0134 [0.007, 0.020]; ALL11 AP: DUAL_MAX Δ −0.0054 [−0.016, 0.005].

## DEV ledger read-out (descriptive)

* Readout operators with FINAL tokens + OEWK: MAX rows −0.009, MIN stitch −0.003, both −0.016 on TARGET (and −0.03 to
  −0.14 on GUARD). Only dropping L/M pooling helps TARGET (+0.060; GUARD −0.034). H-READOUT (row/stitch) is not supported.
* Last-block mixing at production readout: PENULT −0.004, ID1 −0.004, ID3 −0.020 on TARGET. H-LASTMIX is not supported.
* Depth at production readout: B9 −0.000, B6 +0.057, B3 +0.044, ID12 +0.064 on TARGET; GUARD −0.003, −0.047, −0.209, −0.230.
* B6 − B6RAW (E-LAYER LN confound, M0, production readout): TARGET +0.010 [−0.002, 0.020]; GUARD −0.007 [−0.014, 0.001].
* The best grid arm closes 30.6 % of the incumbent→DIFF gap on TARGET.
* No grid arm beats the incumbent on DEV ALL11 (incumbent 0.5504 is rank 1 of 160).

Full tables: `results/dev/DEV_table_VUS.csv`, `results/dev/DEV_table_AP.csv`, `results/dev/DEV_stats.json`,
`results/dev/DEV_with_DUAL_stats.json`. Scoring gates and timings: `results/run/`.
