# E-CAUSE freeze — DEV record, predictions for CONFIRM, the single candidate

Written after DEV (seeds 8101–8110, 30 bases; job `58eef3ad`, sealed code of commit `92a1b3c`) and **before any CONFIRM seed
(8201–8210) is generated**. Everything below is a prediction that CONFIRM can contradict.

## 0. Deviations and failures since the seal

* The first push of the seal commit failed (connection closed while uploading a blob; no branch was created). The same
  tree was pushed afterwards as `92a1b3c`; DEV was submitted only after that commit existed.
* `cf_addendum.py` (SHA-256 `a4de2762e40b5a9ca96a776efd0f29ed99b420ada84355fdffb99e5848fd647a`) was written **after** the seal and after DEV was read. It reads the metric CSV only
  and reuses the sealed bootstrap. It adds (1) the paired dual-view attribution contrast that protocol §6 defines but the
  sealed `cf_stats.py` did not compute, (2) a triangulation of span / density / context from existing arms,
  (3) candidate − incumbent contrasts, (4) whether the incumbent adds anything to a numeric control. No sealed file changed.
* The remote `DEV_stats.json` was recomputed locally from `cf_metrics_DEV.csv`: 11,826 values, maximum difference 0.
* Code gates on DEV: GF = GP = GB6 = 0.0, GH = 2.2e-16; render gates A = B = 0 differing pixels; 141,002 images encoded.

## 1. Fixture-validity gates (DEV, R_PT, AP) — both pass

* GV1 DIFF − incumbent: +0.3514 [+0.3099, +0.3945] (required ≥ +0.20, CI lower > 0).
* GV2 tile − window at one view: +0.2622 [+0.2360, +0.2882] (required CI lower > 0).

## 2. Primary decomposition (DEV, R_PT = SPK1_HI + SPK4_HI, AP, FINAL tokens, OEWK, V4)

Levels: A_LMP 0.164, A_P 0.190, C_P 0.065, U_P 0.513, B_P 0.487; TOTAL +0.3229 [+0.2960, +0.3499].

| Step | Factor | Δ AP [95 % CI] | Share | Bases gain/harm | Label | Group |
|---|---|---|---|---|---|---|
| S_scale | (e) scale readout | +0.0260 [+0.0194, +0.0326] | +0.08 | 26/4 | NEGLIGIBLE | refuted |
| S_ctx | (a) shorter time window | -0.1256 [-0.1442, -0.1076] | -0.39 | 1/29 | ADVERSE | refuted |
| S_span | (c) patch effective time span | +0.4478 [+0.4187, +0.4758] | +1.39 | 30/0 | PRIMARY_CAUSE | supported |
| S_dens | (b) pixel density | -0.0254 [-0.0457, -0.0052] | -0.08 | 14/16 | ADVERSE | refuted |

Triangulation from other arms (addendum; same units and bootstrap):

| Contrast | Δ AP [95 % CI] |
|---|---|
| `span__U_P_minus_C_P__ctx60_same_pixels` | +0.4478 [+0.4187, +0.4758] |
| `span__D_P_minus_A_P__ctx240_density_and_PE_also_change` | +0.2724 [+0.2483, +0.2970] |
| `span__B_P_minus_B_H4__token_pooling` | +0.2773 [+0.2517, +0.3036] |
| `span__U_P_minus_U_H4__token_pooling` | +0.3009 [+0.2757, +0.3251] |
| `density__B_P_minus_U_P__span4` | -0.0254 [-0.0457, -0.0052] |
| `density__B_H4_minus_U_H4__pooled_span16` | -0.0018 [-0.0158, +0.0122] |
| `context__C_P_minus_A_P__1pxpt_blank_canvas` | -0.1256 [-0.1442, -0.1076] |
| `context__B_P_minus_D_P__4pxpt_tiled_PE` | +0.0245 [-0.0032, +0.0496] |
| `context_plus_span__U_P_minus_A_P` | +0.3222 [+0.3007, +0.3431] |
| `scale__A_P_minus_A_LMP` | +0.0260 [+0.0194, +0.0326] |
| `scale__B_P_minus_B_LMP` | +0.0520 [+0.0409, +0.0629] |
| `views__A_LMP_V4_minus_V1` | +0.0835 [+0.0686, +0.0979] |
| `views__B_P_V4_minus_V1` | +0.1033 [+0.0742, +0.1312] |

Dual-view attribution: ZMEAN[tile B\|P\|V1] − ZMEAN[extra standard view A2\|LMP\|V4] = +0.1636 [+0.1423, +0.1850];
magnified view instead of tile: +0.1741 [+0.1537, +0.1943]; tile − magnified: -0.0106 [-0.0253, +0.0043].

## 3. Predictions for CONFIRM (R_PT, AP)

| # | Prediction | Contradicted on CONFIRM if |
|---|---|---|
| P1 | (c) patch time span is the cause: S_span label in group *supported* | S_span is MINOR, NEGLIGIBLE or ADVERSE |
| P2 | (b) pixel density is not a cause: S_dens in group *refuted* | S_dens is CONTRIBUTOR or PRIMARY_CAUSE |
| P3 | (a) a shorter window is not a cause: S_ctx in group *refuted*, and the 4 px/pt estimate B\|P − D\|P has share < 0.20 | S_ctx is CONTRIBUTOR/PRIMARY_CAUSE, or B\|P − D\|P ≥ 0.20 × TOTAL with CI lower > 0 |
| P4 | (e) scale readout is not a main cause: S_scale share < 0.20 | S_scale is CONTRIBUTOR or PRIMARY_CAUSE |
| P5 | (d) "it is just one more view" is refuted: ZMEAN[B\|P\|V1] − ZMEAN[A2\|LMP\|V4] CI lower > 0; and GV2 (one view each) CI lower > 0 | either CI includes 0 |
| P6 | Both fixture gates pass | either fails (then no causal label is assigned) |

S_scale sits at the NEGLIGIBLE/MINOR boundary on DEV (share +0.08); a MINOR label on CONFIRM does not contradict P4.

## 4. The single candidate

**`B|B6|OEWK|P|V4`** — 60-point tiles at 4 points per patch token, block-6 tokens, patch-scale readout only, four covers per
point, OEWK (k3) against the anomaly-free reference bank. It combines the span effect measured here with the depth view of
PR #77; it is chosen on DEV as the best single ViT arm in R_PT, R_PT_LO and R_SHAPE4.

DEV, AP:

| Regime | Incumbent | Candidate | Candidate − incumbent [95 % CI] |
|---|---|---|---|
| R_PT | 0.164 | 0.605 | +0.4407 [+0.4182, +0.4635] |
| R_PT_LO | 0.060 | 0.315 | +0.2546 [+0.2150, +0.2955] |
| R_SHAPE4 | 0.105 | 0.354 | +0.2490 [+0.2006, +0.2984] |
| R_MID | 0.428 | 0.478 | +0.0505 [+0.0281, +0.0726] |
| R_LONG | 0.645 | 0.547 | -0.0982 [-0.1194, -0.0794] |

DEV, AP, against the best numeric control of each class (chosen on the same data):

| Class / regime | Best numeric | its AP | Candidate AP | Candidate − best numeric [95 % CI] | Verdict |
|---|---|---|---|---|---|
| SPK1_HI | NK4R | 0.724 | 0.504 | -0.2194 [-0.2914, -0.1393] | replaced / not separable |
| SPK4_HI | NK4R | 0.721 | 0.706 | -0.0150 [-0.0656, +0.0446] | replaced / not separable |
| SPK1_LO | NK4R | 0.391 | 0.297 | -0.0935 [-0.1559, -0.0347] | replaced / not separable |
| SPK4_LO | NK4R | 0.297 | 0.332 | +0.0349 [-0.0165, +0.0824] | replaced / not separable |
| STK4 | NK4Z | 0.899 | 0.295 | -0.6034 [-0.6710, -0.5327] | replaced / not separable |
| REV4 | NK4R | 0.277 | 0.414 | +0.1362 [+0.1068, +0.1683] | NOT_REPLACED |
| SPK16_LO | NK16R | 0.552 | 0.163 | -0.3883 [-0.4250, -0.3465] | replaced / not separable |
| SPK16_HI | NK16R | 0.719 | 0.523 | -0.1964 [-0.2396, -0.1571] | replaced / not separable |
| STK16 | NK4Z | 0.996 | 0.842 | -0.1541 [-0.1694, -0.1390] | replaced / not separable |
| REV16 | NK16Z | 0.532 | 0.385 | -0.1478 [-0.1861, -0.1095] | replaced / not separable |
| SPK64_LO | NK60R | 0.750 | 0.323 | -0.4266 [-0.4393, -0.4144] | replaced / not separable |
| SPK64_HI | NK60R | 0.765 | 0.476 | -0.2889 [-0.3102, -0.2689] | replaced / not separable |
| STK64 | NK4Z | 1.000 | 0.920 | -0.0798 [-0.0904, -0.0689] | replaced / not separable |
| REV64 | NK60R | 0.646 | 0.467 | -0.1795 [-0.2006, -0.1585] | replaced / not separable |
| R_PT | NK4R | 0.722 | 0.605 | -0.1172 [-0.1752, -0.0501] | replaced / not separable |
| R_PT_LO | NK4R | 0.344 | 0.315 | -0.0293 [-0.0723, +0.0104] | replaced / not separable |
| R_SHAPE4 | NK4Z | 0.481 | 0.354 | -0.1266 [-0.1818, -0.0686] | replaced / not separable |
| R_MID | NK16R | 0.580 | 0.478 | -0.1017 [-0.1214, -0.0822] | replaced / not separable |
| R_LONG | NK60R | 0.709 | 0.547 | -0.1625 [-0.1751, -0.1503] | replaced / not separable |

CONFIRM criteria (protocol §8), fixed now:

* (i) candidate − incumbent on **R_PT**, AP: CI lower > 0.
* (ii) NOT_REPLACED in the **pre-declared class REV4** (4-point time-reversed segment), AP: candidate − best numeric control
  of REV4 on CONFIRM, CI lower > 0. REV4 is the only class where this held on DEV (1 of 14); under EVT and APT
  it did not hold on DEV, and that is reported, not hidden.
* Predicted failures, stated in advance: the candidate is replaced by a numeric control in every other class and in every
  regime mean; it loses to the incumbent on R_LONG.

**Novelty label, fixed now, independent of CONFIRM numbers: `NOVELTY_INSUFFICIENT`.** The candidate is a tiling of the series
into short images plus a choice of encoder depth. Tiling/slicing for small anomalies exists in image anomaly detection
(SAHI, tiled ensembles) and matching the analysis span to the event length exists in numeric time-series work
(MERLIN, MADRID, pan matrix profile); see `audits/PRIOR_ART_DENSITY_TILING.md`. What is offered as a contribution is the
controlled attribution, not the arm.

## 5. CONFIRM execution

Same sealed files; set `CONFIRM` (seeds 8201–8210): `cf_render.py` → `cf_score.py` → `cf_baselines.py` → `cf_chronos.py` →
`cf_metrics.py` → `cf_stats.py --candidate "B|B6|OEWK|P|V4"` → `cf_addendum.py --candidate "B|B6|OEWK|P|V4"`. Run once. No arm, regime,
metric or threshold changes after this commit.
