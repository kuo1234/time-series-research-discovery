# E-LAYER — mid-layer token readout for ViT4TS (pre-registration v1)

Status at sealing: nothing run.

Owner decisions (2026-11-03):
- Two stages: Stage A is an exploratory run on read data; Stage B confirms on unread data, and only if Stage A shows a signal.
- Seal and run first; the Reviewer then reviews design and results together. This is an owner decision, not a Reviewer PASS.

Basis: E-CTX-0 (PR #53; Reviewer review 5754763953) accepted E1 = CONTEXT_EFFECT_OBSERVED and found no harm on patch-level FAR. It also flagged block-6 tokens as a candidate mechanism. On synthetic data they were about 10× more local and more sensitive at the edited column. That observation is post-hoc and does not show any real-data improvement.

## 1. Mechanism (one change; known-method adaptation)
The upstream ViT4TS pipeline (VLM4TS 0be0fc5, FIXED harmonic `isin(idx)`) is kept unchanged:
- w240/s60 line images;
- L/M token pooling (48/32 px);
- M0 median-reference memory over all windows;
- harmonic fusion;
- stitching (step 60 px, 0.25 row quantile);
- `align_anomaly_vector`.

**Only the token source changes.** The arms are:

| Arm | Tokens | Role |
|---|---|---|
| A0 | upstream final patch tokens (`encode_image`) | baseline; per-series parity gate vs saved E-CONFIRM/E-ALIGN FIXED (max abs. diff ≤ 1e-6) |
| **B6** | raw residual stream after `resblocks[5]` (patch tokens) | **primary** |
| B9 | raw residual stream after `resblocks[8]` | secondary |
| LMIX | mean of per-series z-normalised stitched scores of A0, B6, B9 | descriptive only |

Prior art (adaptation, not a new operator): intermediate and multi-layer patch features are standard in image AD. PatchCore uses mid-level features, and APRIL-GAN and AnomalyCLIP use multi-stage ViT features. The ViT4TS paper uses the penultimate/final map.

## 2. Stage A — exploratory, read data (labels already read in earlier studies)
- Sets (E-CONFIRM `ec_sets.py` definitions):
  - A3 = Yahoo A3, 100 series, point anomalies;
  - NABDEV = NAB artificialWithAnomaly + realAdExchange, 11 series, contextual guardrail.
- Metric: VUS-PR on the raw aligned score, computed as in E-CONFIRM: TSB-AD `generate_curve(..., win, 'opt', 250)[7]`, `win = find_length_rank(value, rank=1)`. AP (point labels) is also reported.
- Parity: VUS(A0) must equal the committed `VUS|FIXED|raw` in `e_confirm/results/ec_per_series.csv` for every series. That CSV is rounded to 5 decimals, so the tolerance is |Δ| ≤ 5e-6. Any failure means `RUN_INVALID`.
- Primary contrast: ΔVUS = VUS(B6) − VUS(A0) on A3. The statistic is the mean over series, with a paired bootstrap over series (10,000 resamples, seed 20261103, percentile 95 % CI).
- Guardrail: mean ΔVUS(B6 − A0) on NABDEV (11 series; descriptive CI).
- Stage A labels:
  - `STAGE_A_SIGNAL(arm)` iff the A3 CI lower bound is > 0 **and** the NABDEV mean ΔVUS is ≥ −0.02. This rule is evaluated for B6 and B9.
  - `STAGE_A_HARM(arm)` iff the A3 CI upper bound is < 0.
  - Otherwise `STAGE_A_NO_SIGNAL(arm)`.
- Descriptive comparators, using the same VUS definition and the committed values: DIFF (|first difference|), MP, SubPCA, POLY, CHRONOS, ORIG. LMIX is also reported. No verdict is drawn from these.
- Arm carried to Stage B:
  - B6 if `STAGE_A_SIGNAL(B6)`;
  - otherwise B9 if `STAGE_A_SIGNAL(B9)`, labelled "selected on Stage A";
  - otherwise there is no Stage B, and E-LAYER stops with the Stage A result.

## 3. Stage B — confirmation on unread data (runs only if Stage A carries an arm)
- **B0 data audit (CPU, before any label is read).**
  - Candidates:
    1. NAB `realKnownCause` (7) and `artificialNoAnomaly` (5) from numenta/NAB at a pinned commit;
    2. TSB-AD-U non-eval families with ≥ 5 files: Stock (12), NAB (5), SMD (5) from the zip already on kuo.
  - A file is eligible only if all of the following hold:
    - its name appears in no local repo or experiment manifest;
    - its value-sequence SHA-256 matches no read series (content check against every series in the data ledger, including the E-CONFIRM, E-EXPAND, E-ENC and MM P0 sets);
    - it is not a TSB-AD Tuning file.
  - Duplicates across sources are kept once.
  - The eligible list is frozen and committed before rendering. If fewer than 10 eligible series have at least one labelled anomaly, the result is `STAGE_B_DATA_INSUFFICIENT`, and the doc is amended before anything else.
- Rendering: upstream `preprocess.py` (whole-series detrend + MinMax, w240/s60) in a fresh checkout copy, as in MM-1 and E-CONFIRM.
- Metric and contrast: ΔVUS(carried arm − A0), mean over eligible series with labelled anomalies, paired bootstrap as in Stage A.
  - `STAGE_B_CONFIRMED` iff the CI lower bound is > 0.
  - `STAGE_B_HARM` iff the CI upper bound is < 0.
  - Otherwise `STAGE_B_INCONCLUSIVE`.
- Anomaly-free series (artificialNoAnomaly): descriptive only, as the number of points above each arm's series-wise 99th percentile. This is reported as a false-alarm readout, not a verdict.
- DIFF and MP baselines on Stage B use the E-CONFIRM `ec_baselines.py` definitions (descriptive).

## 4. Caps and gates
- Stage A: ≤ 3,500 image forwards (A3 2,500 + NABDEV about 500), ≤ 30 min, ≤ 16 GB VRAM, one-shot claim file `elayer_A.claim`.
- Stage B: ≤ 3,000 forwards, its own claim file.
- Fail-fast: the A0 parity gate is checked on every series before its B6/B9 scores are written. VUS parity is checked before any contrast.

## 5. Claim boundary
- Stage A is exploratory: these series have been read many times and were used for method selection.
- A Stage B confirmation would support only this claim: "replacing the final ViT4TS tokens by the block-k residual tokens improves VUS-PR on the tested unread series". It would not support SOTA claims, would not cover event-level F1, and would not imply anything about Stage 2.
- Known-method adaptation; the novelty type is an application finding.
