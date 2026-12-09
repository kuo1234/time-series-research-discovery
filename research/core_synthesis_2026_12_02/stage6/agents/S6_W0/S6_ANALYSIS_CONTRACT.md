# Stage 6 analysis contract (S6-A2 implementation)

This file records the fixed estimator choices in `s6_analysis.py`,
`s6_scoring.py`, `s6_w1c_scoring.py`, `s6_w3_scoring.py`, and the W1/W1c/W3
entry points. It is an implementation contract for independent pre-run review,
not authorization to score study materials.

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
  mean ranges, all component CIs/p-values, W1b quality-subset and all-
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
  HYDRA is called by `run_s6_w1c.py` when its official repository is supplied;
  import/runtime failures and an unconfigured repository are recorded.
- W3 metrics are computed on full selected sequences. Sequences without both
  positive and negative labels are excluded and counted. The paired bootstrap
  unit is the source group; the three fixed primary comparisons are CLIP−DINO,
  CLIP−within-group-mean random ViT, and CLIP−raw, under both named contracts.
  Candidate budgets are fixed at 0.5, 1, 2, 5, and 10 percent with greedy NMS
  at 120 points; 1 percent is primary. DINOv2 and A1 descriptive arms do not
  enter those three primary comparisons.
- W3 score construction never reads labels. Its common-support visual head fits
  per-position feature mean/scale from all views in the sequence, reduces
  standardized patch residuals with the Stage 4 P-only readout, and is
  explicitly transductive. The native visual pipeline fits PCW from the fixed
  evenly spaced pool of at most 400 views; raw-native features use the same
  pool for feature scaling. Labels enter only eligibility checks and outcome
  metrics. These label-free normalization/head choices are implementation
  operationalizations that Sonnet should review against §4 before execution.
- `run_s6_w3.py` renders and encodes whole W3_EXTRA sequences in batches,
  stores per-group feature banks as float16 memmaps, then produces both score
  contracts, candidate metrics, paired group comparisons, and the official
  HYDRA sensitivity call when configured. It is an unexecuted entry point.
  It currently covers the 30 W3_EXTRA primary comparison groups; scoring the
  W1a/W1b controlled probes across W3 backbones is not implemented in this
  runner and must be resolved in review against §4's broader material scope.

## Execution gate

Only synthetic tests and static checks were run during implementation. The
W1, W1c, W3, and updated W0 real-data entry points remain unexecuted until
independent Sonnet review returns `READY_TO_RUN`.
