# Stage 6 analysis contract (S6-A4 implementation)

This file records the fixed estimator choices in `s6_analysis.py`,
`s6_scoring.py`, `s6_w1c_scoring.py`, `s6_w3_scoring.py`,
`s6_probe_backbones.py`, and the W1/W1c/W3 entry points. It implements S6-A2
together with the superseding W3 and cross-backbone clarifications in S6-A3.
It records the implementation contract, including the S6-A4 rendering rules.
The plan remains frozen; scoring authorization is separately recorded in the
S6 W1 execution report.

## W1 calibration and scores

- Methods calibrate independently. For each method and each of all 40 W1
  groups, score the clean A-arm reference windows in fixed slots
  `[0, 2, 3, 4, 6, 15, 16, 18, 19, 20, 21]`. Each anchor query uses the other
  clean reference windows at least 240 points away, with `k=min(3,c)`.
- The anchor score is the mean of the P-only readout over query points
  `[105,135)`. Compute that group's linear-interpolated 75th-minus-25th
  percentile IQR and scaled MAD (`1.4826 × median absolute deviation`).
- For method `M`, `epsilon_M` is the linear-interpolated 10th percentile of
  its 40 A-anchor IQRs. The analysis records each group IQR/MAD, its
  denominator, low-IQR indicator, and leave-one-group-out epsilon.
- Main W1a scores use k3 and `[105,135)`; W1b scores use k3 and `[108,132)`.
  `z=(score−A_score)/max(IQR_A,epsilon_M)`. W1b contrasts subtract a common
  anchor-mean baseline before dividing by the same fixed denominator; that
  baseline cancels algebraically in each balanced contrast.
- Each W1a result records `sigma_seg`, the 1,740-point clean-segment
  population standard deviation used to build interventions, and
  `sigma_window`, the 240-point query-window standard deviation as a diagnostic
  only.
- The Q1 spike's fixed-renderer clipping is measured per source group and
  target against the same clean-fitted `ylim=[0,1]`. It is reported but never
  excludes a group. `Δ_Q` is additionally summarized on the untruncated
  group subset as descriptive sensitivity; the primary W1a estimand and route
  still use all frozen groups.
- W1b's primary subset requires ACF applicability, the original seam-quality
  contract, and each of the four unmasked balanced 2×2 cells having at most
  50% of points outside the fixed renderer's `[0,1]` y-limits. Masked-cell
  clipping is reported diagnostically but is not an additional gate. All
  applicable W1b groups remain in the sensitivity analysis.
- Equal deletion is a descriptive x30 sensitivity: report `DELETE_x30 −
  A_x30` with the 17/22-window banks (thus 6/7 nearest references), and never
  use it in routing. R1 and DF are scored only for T-weak; their same-slot
  additive perturbations share amplitude/location, and differ in shape.
- CLEAR fits PCW from its own clean tokens. Every intervention reuses the
  saved clean-fitted state, and the state SHA-256 is checked across arms.
  DENOISE operates on PCW-transformed tokens and excludes all patches from
  the query patch's own reference window when computing its kNN outlier score.

## Inference and routing

- The resampling unit is the source group. Use 10,000 paired group bootstrap
  replicates with seed `20261216`; component CIs are two-sided percentile 95%
  intervals. Directional p-values use the corresponding bootstrap tail with
  a plus-one correction. Two-sided descriptive tests use twice the smaller
  bootstrap tail, capped at one.
- Component direction and effect threshold are fixed at `0.25` in absolute
  z units. Q uses `q1: T-normal ΔQ>0`, `q2: C_ctx>0`, and
  `q3: C_ctx−C_ctx_mask>0`. R uses `r1: T-weak ΔR<0` and
  `r2: DF−R1>0`. Each path's intersection p is the maximum component p;
  Holm is applied to the two path p-values (Q and R).
- Q routes to full W2-Q only when all three components pass, the Holm-adjusted
  path passes, and W1b is not sample-insufficient. If q1 passes but q2/q3 do
  not, it routes to a narrow anti-halo pilot; q2 passing while q3 fails is
  explicitly reported as W1b not supporting context-specific evidence.
  Otherwise W2-Q is not entered. W2-R is entered only when its full
  Holm-adjusted intersection passes.
- Report raw score differences, MAD-scale sensitivity, leave-one-group-out
  mean ranges, all component CIs/p-values, W1b joint seam/render-quality subset and all-
  applicable sensitivity estimates, local-detector C_local contrasts and
  fixed-direction AUCs. No result-dependent contrast selection is performed.

## W1c and W3

- `prepare_w1c_materials.py` freezes the 24 W1 MULTI source sequences, every
  labeled event, stride-60 covering views plus terminal views, centered query
  starts, and seed-`20261215` replacement assignments before scoring.
  Baseline reference pools contain up to 22 nearest non-overlapping windows;
  five nearest references are replaced. LEFT uses its own prior-only pool and
  independently frozen prior-only replacement assignments. Fewer than three
  left references uses `k=min(3,c)`; zero is explicitly not applicable.
- W1c operation (i) records the same event-center score in every covering
  view, grouped by whether another event is present. Operation (ii) is
  descriptive only and holds each method/event's reference count fixed.
  W1c requires a configured official HYDRA repository before scoring and
  attempts the official call; import/runtime failures after that attempt are
  recorded as infeasible. Missing or invalid repository configuration aborts
  before scoring.
- W3 metrics use each whole selected W3_EXTRA sequence. Sequences without both
  positive and negative labels are excluded and counted. The paired bootstrap
  unit is the source group; the three fixed primary comparisons are CLIP−DINO,
  CLIP−within-group-mean random ViT, and CLIP−raw, under both S6-A3 contracts.
  Candidate budgets are fixed at 0.5, 1, 2, 5, and 10 percent with greedy NMS
  at 120 points; 1 percent is primary. DINOv2 and CLEAR are sensitivity arms,
  not members of those three primary comparisons.
- W3 uses W240 views at stride 60, including the terminal view. Both contracts
  use the same R=400 pool (all views when fewer than 400; otherwise rounded
  evenly spaced indices) and legal references satisfy `abs(start difference)
  >=240`. Every visual representation fits its own PCW state from this pool.
- S6-A3 zero-shot contract 1 uses visual patch tokens with PCW-k3 and the Stage
  4 P-only readout, changing only the token source. Raw has no 1D encoder: each
  W240 view becomes a 1×15 grid of 24-value tokens (16 per-column z-values,
  amplitude, mean slope, mean absolute second difference, zero-crossing count,
  and the first four non-DC FFT magnitudes). Raw uses the same PCW-k3 and legal
  reference rule; each of its 15 column scores is repeated over 16 time points,
  then overlapping views are averaged.
- LEFT-k3 and DENOISE-k3 are W3 sensitivities in the common zero-shot
  contract, using CLIP tokens and the same PCW-k3 statistic. LEFT windows with
  no legal prior reference currently receive zero window scores; their count
  is reported and this can depress the sequence's leading-edge score.
- S6-A3 native contract 2 uses representation-specific PCW-x30 plus P-only
  readout for each visual backbone. Its raw arm is STUMPY's z-normalized
  univariate Matrix Profile with `m=64`; subsequence scores are overlap-averaged
  over their 64-point support. HYDRA is called with official constructor
  defaults (only its required `win_size=30` argument is supplied; 30 is the
  frozen W1c/W3 event-window scale), or a failed official call is recorded as
  infeasible. Missing/invalid HYDRA configuration aborts before scoring.
- W3 outputs are descriptive; the 1% candidate-budget recall is the primary
  candidate-retrieval summary, while other budgets/metrics are sensitivity
  summaries without multiplicity adjustment. Random-ViT seed scores are
  averaged within group before metric calculation (an ensemble-like
  operationalization, not a mean of seed-specific metrics). VUS-PR uses the
  fixed Stage-4 `sw=100`; the longest-sequence runtime is not yet measured.
- `run_s6_w3.py --host kuo|lab` keeps a complete W3 comparison on one host and
  refuses to mix feature-bank output directories across hosts. The current
  execution choice is **kuo**: lab's current SSH environment has no
  `nvidia-smi`/visible CUDA device, while Kuo has the required CUDA encoder.
  Kuo uses the shared slot0–5 lock, requires `free -g` available memory of at
  least 20 GiB, and applies the existing 0.08 per-process GPU fraction.
  Chunked float16 memmaps and a synthetic 650k-point peak-RSS profile are
  retained. No W3 feature banks are being split across machines.
- `run_s6_w1_cross_backbones.py` scores W1a/W1b on CLIP, DINOv1, two separately
  seeded random ViTs, and raw 1×15×24 tokens using PCW-k3/P-only and each
  representation's own `epsilon_M` fitted from all 40 clean W1 groups. It
  reports group-level ΔQ, ΔR, I, C_ctx, and C_ctx_mask descriptively and never
  enters W1 routing. It also reports A4 Q1 clipping and W1b joint
  seam/render-quality counts. Its real-data entry point is restricted to kuo.

## Execution gate

S6-A4 pre-run rendering audit, R1 end-to-end CUDA test, W1c manifest freeze,
and W3 timing preflight must pass before their respective scoring stages.
Sonnet's third pre-run audit returned `READY_TO_RUN`; the owner separately
authorized W1/W1c/W3-mini scoring on 2026-12-10. The frozen plan and estimator
rules are not altered by that authorization.
