# E-HYB — label-free fusion of unchanged ViT4TS with a raw-value detector (pre-registration v1)

Status at sealing: nothing run.
- Owner decisions (2026-11-03): the owner chose E-HYB. As with E-LAYER, the study is sealed and run first, and the
  Reviewer reviews design and results together. This is an owner decision, not a Reviewer PASS.
- Known-method combination (score ensembling / model selection); the novelty type is an engineering increment.
- Reviewer bar (PR #37 scope rules): an R6 hybrid must beat a non-visual fusion and a simple dataset-type router
  before any claim that vision adds value.

## 1. Detectors and fusions (all per series, label-free, time domain)
- Detectors:
  - A0 = unchanged ViT4TS FIXED w240 score, aligned to time with upstream `align_anomaly_vector`;
  - DIFF = |first difference| of MinMax-scaled values;
  - POLY = TSB-AD POLY with the Optimal HP dict.
  The DIFF and POLY definitions are as in `ec_baselines.py`.
- r(v) = `rankdata(v, 'average') / T`.
- Candidates:

| Id | Score |
|---|---|
| H_mean | (r(A0) + r(DIFF)) / 2 |
| H_max | max(r(A0), r(DIFF)) |
| G_θ, θ ∈ {2, 3, 5, 10} | κ = max(DIFF) / p99(DIFF); use H_max if κ > θ, else A0 (a spike-gated switch) |

- Matched non-visual counterparts (POLY in place of A0): NV_mean, NV_max, NVG_θ.
- Dataset-type router (Reviewer comparator): for each Stage A group, the single detector in {A0, DIFF, POLY} with the
  highest group-mean VUS. On Stage B (SMD), the router uses the choice made for the Stage A group `ELB_SMD`.

## 2. Stage A — selection on read data (CPU only; 0 encodes)
- Groups, all read before:
  - A3 (100), A4 (100), NABDEV (11) and NABU (34), using the E-CONFIRM sets and saved scores;
  - ELB44 = the 44 labelled E-LAYER Stage B series, reported as ELB_SMD (40) and ELB_OTHER (4: NAB-KC 2, Stock 2).
    Their A0 scores come from `elayer_B/score`; DIFF and POLY are computed on CPU.
- Metric: VUS-PR as in E-CONFIRM / E-LAYER; AP is also reported.
- **Selection rule.**
  - Candidate set: {H_mean, H_max, G_2, G_3, G_5, G_10}.
  - A candidate is *admissible* if its group-mean ΔVUS vs A0 is ≥ −0.02 in **every** group (A3, A4, NABDEV, NABU,
    ELB_SMD, ELB_OTHER).
  - H* = the admissible candidate with the largest unweighted mean of group-mean ΔVUS.
  - If none is admissible, H* = the candidate with the best worst-group mean, labelled `NO_NONINFERIOR_CANDIDATE`.
  - NV* = the matched non-visual counterpart of H*.
- Stage A reports every candidate, and per group A0, DIFF, POLY, MP, the router, H* and NV*, with series-bootstrap
  CIs. These are exploratory.

## 3. Stage B — confirmation on unread SMD channels
- Data: the B0 v3 `NOT_SELECTED_QUOTA` SMD channels (720; OmniAnomaly@7fb0e0a; never content-tested or scored).
  - Same sha256 order and the same content test.
  - The read universe is extended with all 46 E-LAYER Stage B series.
  - Quotas: ≤ 2 eligible per machine, ≤ 50 in total.
  - Rendering uses upstream `preprocess.py` with no labels in the render dir.
  - Scoring uses the sealed E-LAYER Stage B scorer (A0 is the only arm used here), with its own claim file.
- Unit: machine cluster (channels of one machine share anomaly segments); cluster bootstrap with 10,000 resamples,
  seed 20261103.
- Pre-registered labels:
  - **P1 `NONINFERIOR_TO_VIT4TS`** iff the CI lower bound of mean ΔVUS(H* − A0) is > −0.02. `SUPERIOR_TO_VIT4TS` is
    added iff that lower bound is > 0.
  - **P2 `VISION_ADDS_OVER_NONVISUAL`** iff the CI lower bound of mean ΔVUS(H* − NV*) is > 0.
  - Router: because the router uses A0 on SMD whenever Stage A picks A0 for ELB_SMD, P1 doubles as the
    router comparison. This is reported explicitly.
- Caps: ≤ 30,000 forwards; the scorer's sealed 1,800 s wall cap applies.

## 4. Claim boundary
- Superiority on point-anomaly data (A3/A4) is exploratory evidence only, because those data are read.
- Stage B can confirm non-inferiority to ViT4TS and that vision adds value over non-visual fusion on unread
  contextual (SMD) data.
- A combined claim would read: "a label-free spike-gated fusion keeps ViT4TS performance on unread SMD while
  (exploratory) recovering the large raw-value advantage on Yahoo point anomalies".
- Scope: VUS-PR at w240; not event-level F1.
