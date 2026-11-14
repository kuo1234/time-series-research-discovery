# E-READ — where is local anomaly information lost? Sealed protocol (pre-run record)

Date: 2026-11-14. Author: independent review agent (owner brief "Independent Adversarial Research Review — ViT4TS / OEWK / G2").
Review baseline: `ef9785b` (Draft PR #76). This file, the three `eread_*.py` scripts and the SHA-256 list below are committed
**before** any label is opened by this pipeline. Nothing here reuses or touches the reserved G2 seeds 7201–7220.

## 1. Question and competing hypotheses

Owner question: *does frozen CLIP already contain useful local anomaly information that is weakened or lost at the final
token aggregation / readout stage?* Four hypotheses are separated:

| ID | Hypothesis | Predicts |
|---|---|---|
| H-READOUT | Final tokens carry the information; the readout operators (3-scale mean, top-25 % row mean, overlap mean) lose it | FINAL tokens + alternative readout gain strongly in the point regime |
| H-LASTMIX | The last block(s)' spatial attention mixing loses it (dense-CLIP "last-block surgery" premise) | ID1 / PENULT ≫ FINAL at matched readout |
| H-DEPTH | Mixing accumulated over depth loses it; shallow tokens keep it | B3 / ID12 ≫ FINAL; monotone in depth |
| H-RENDER | At 1 px per point the information is not in the image-level features at any depth | no CLIP arm approaches the numeric DIFF baseline in the point regime |

## 2. Data, exposure status, split

* PAPER11 benchmark set, unchanged: 492 series / 24,057 windows (w240/s60), manifest `p11_series_manifest.csv`
  (sha in §9), cached production line images on kuo. **All of it is previously exposed** (labels were read in earlier rounds):
  every result is *exploratory*; nothing here is a source-disjoint confirmation.
* Label-free split, fixed here: within each benchmark, series are ranked by `sha256(series_name)`; even rank → DEV, odd
  rank → HOLD (`eread_split.csv`: DEV 249 / HOLD 243 series). HOLD labels are not opened by this pipeline until the
  candidate freeze of §6 is committed.
* Regimes, defined from prior records (trace audit, not from this experiment): **TARGET** = Yahoo A3 + A4 (the two benchmarks
  where numeric DIFF beats every CLIP arm on ≥ 94 % of series). **GUARD** = the other nine (A1, A2, MSL, SMAP, five NAB groups).
  Regime means are equal-weight means of benchmark means.

## 3. Arms (factorial; one hooked forward per window)

Token variants, all from the same residual stream, all L2-normalised inside the sealed matching code:

| Feature | Definition | Purpose |
|---|---|---|
| FINAL | production tokens `ln_post(x12)[:,1:]` (what the released upstream code actually uses) | incumbent |
| PENULT | `ln_post(x11)` | the layer the upstream *paper* describes; removes the last block entirely |
| B9, B6, B3 | `ln_post(x9)`, `ln_post(x6)`, `ln_post(x3)` | depth, with the normalisation parity E-LAYER lacked |
| B6RAW | `x6` without `ln_post` | reproduces the E-LAYER contract → quantifies its LN confound |
| ID1, ID3, ID6, ID12 | last K blocks re-run from `x_{12-K}` with identity attention (token attends only to itself; `out_proj(v_proj(ln_1 x))`, residual and MLP kept), then `ln_post` | removes spatial mixing of the last K blocks while keeping their per-token transform; ID12 = no attention anywhere |

Memory: M0 (= FIXED, median reference) and OEWK (cosine, k3, |i−j|>3) — sealed `mm_score` functions, unchanged.
Readout 2×2×2: scale {LMP (production), P (patch scale only)} × row {TOP25 (production: mean of the top 60 of 240 pixel
rows per column), MAX} × stitch {MEAN (production overlap mean), MIN (overlap minimum = sub-patch phase intersection)}.
10 × 2 × 8 = 160 grid arms + ORIG (original ViT4TS with the upstream `isin(idx+1)` indexing). Baselines from saved
PAPER11 vectors: DIFF, CHRONOS, MP. Incumbent = `FINAL|OEWK|LMP|TOP25|MEAN`.

Required comparisons of the brief are all inside this set: original ViT4TS (ORIG), FIXED, OEWK, shallow/deep controls
(B3/B6/B9/PENULT), a simple numeric method (DIFF), and the mechanism-excluding ablations (one-factor reversions, §6).

## 4. Technical gates (label-free; TECH_STOP on failure)

GA `ln_post(x12)` == production tokens (≤1e-4); GB manual last block == hooked `x12` (≤1e-3); GC identity path ==
`nn.MultiheadAttention` with a diagonal-only mask (≤1e-3); GD torch readout == sealed `ms.fuse` (≤1e-9);
GE on every series: FINAL|M0 == saved FIXED, FINAL|OEWK == saved P11-MA `AP_k3_ovl`, ORIG == saved ORIG (≤1e-5).
Evaluator parity (after labels, per split): VUS and AP of FIXED / OEWK / ORIG / DIFF == PAPER11-MA per-series values (≤1e-6).

## 5. Metrics and statistics

Primary VUS-PR (TSB-AD `generate_curve`, sealed PAPER11 formula); secondary point AP. Paired contrasts: mean per-series
difference per benchmark, equal-weight across benchmarks of a regime, stratified series bootstrap (10,000 resamples,
seed 20261114), 95 % percentile CI. Implemented in `eread_stats.py`.

## 6. Candidate rule, ablations, decision gates

1. **DEV only.** `CAND_LOCAL` = argmax of DEV TARGET VUS-PR over the 160 grid arms (ties → fewest deviations from
   production). No other selection is allowed. The full DEV table is published whatever the outcome.
2. **DEV gate.** If `CAND_LOCAL − incumbent` on DEV TARGET is < +0.03 VUS-PR → verdict `NO_CANDIDATE`; HOLD stays unopened.
3. **Freeze commit** naming `CAND_LOCAL`, then HOLD is evaluated once.
4. **Mechanism attribution on HOLD** (fixed by rule, not chosen): for every factor in which the candidate differs from
   production, the candidate with that single factor reverted. A factor is "necessary" if the reversion contrast CI excludes 0.
5. **Two-view arm (keeps deep context).** `DUAL_MAX` / `DUAL_MEAN` = max / mean of robust-z(`CAND_LOCAL`) and
   robust-z(incumbent), robust-z(v) = (v − median)/(1.4826·MAD + 1e-12) per series, label-free. The better of the two by
   DEV ALL11 VUS-PR is frozen together with `CAND_LOCAL`.
6. **HOLD gates.**
   * `LOCAL_GO_SCOPED`: TARGET Δ(CAND_LOCAL − incumbent) ≥ +0.03 with CI lower bound > 0, and CI lower bound > 0 against
     FIXED and ORIG. GUARD change and the gap to DIFF/CHRONOS are reported, not gated (the brief allows losses elsewhere).
   * `DUAL_GO_EXPLORATORY`: TARGET Δ(DUAL − incumbent) ≥ +0.03 with CI lower bound > 0, GUARD Δ CI lower bound ≥ −0.02,
     and ALL11 Δ CI lower bound > 0.
   * otherwise `NO_GO` for the respective arm.
7. Hypothesis read-out (descriptive ledger, DEV; repeated on HOLD only if HOLD is opened): readout-only effects with FINAL
   tokens, feature effects at production readout and at P|MAX|MEAN, ID dose–response, B6 − B6RAW, and the fraction of the
   incumbent→DIFF gap on TARGET closed by the best grid arm.

## 7. What a positive result would and would not mean

A HOLD pass is an *internal-holdout exploratory* result on previously exposed sources. It is not a novelty claim
(multi-layer patch memories and last-block attention surgery have image-AD precedents; see `AUDIT_D_PRIOR_ART_READOUT.md`)
and not a source-disjoint confirmation; a new source would need a separate owner decision.

## 8. Pre-seal, label-free observations (disclosed; they did not change the arm list or the code)

* Smoke on 5 series (180 windows): all gates pass (GA = GB = GC = 0.0 exactly — verified not to be a NaN artefact;
  GD 5.6e-17; GE ≤ 1.6e-7). Runner hash equals the sealed `eread_score.py` below.
* Single-edit locality probe (one A3 window, one 16×16 patch whitened): share of token cosine-distance mass that stays on
  the edited token — ID12 1.000, B3 0.868, B6 0.395, B9 0.260, FINAL 0.212, PENULT 0.210, ID1 0.185, ID3 0.161, ID6 0.139.
  One image, one edit: an expectation-setting observation, not evidence. It already suggests that H-LASTMIX is unlikely
  (removing the last blocks' mixing does not re-localise the response); the arms stay as coded so that the hypothesis is
  tested on detection metrics rather than dropped on a probe.

## 9. Sealed file hashes (SHA-256)

```
f32240d3e8212728de436dfb0389b46a01db330a947cd77dcc3d364dff426a77  eread_score.py
65faee744625991736bed41322b677c0abf5e35238320584f1b1f090b2c6bdc1  eread_metrics.py
a4b51c9674c9a968f28ed659259744b103da90b60ae723b748d62b38b9f7415a  eread_stats.py
33f37bf6280b3f1ca2c3f6300e159e875ef58a248bcc2602329d874e9ebbf351  mm_score.py
d7cdcbd00026003e189d8aa8f72ac5ab556be2809d9e8c3219038ba414a37425  mm_common.py
76b16c98e9410a945b9df779f1b2833fbbd08f5ad33b01ebea55cf5640caf108  p11_common.py
307c9be313936bbda5e3a264f3889bd3fe63c90ec39796e44a379f14a7b4ac50  p11_series_manifest.csv
6e70b90df88d85f6a5e287ec24ff31a08f34bab1b7526e78be2b6ce5ef2ee6bd  eread_split.csv
b614df04a9a033c3687bcada9a122f2891d66a12a1d4c1b094512170e4410777  ref_p11ma_per_series_arm.csv
```

Environment: kuo GB10, `~/vlm4ts_phase_r/venv` (Python 3.12.3, torch 2.13.0+cu130, open_clip 3.2.0), upstream VLM4TS
`0be0fc5`, ViT-B-16-plus-240 `laion400m_e31`. Run root `kuo:~/eread_20261114/`.
