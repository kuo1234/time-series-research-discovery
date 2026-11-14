# E-CAUSE — which factor produces the ViT4TS/OEWK point-anomaly gain? Sealed protocol (pre-run record)

Date: 2026-11-14. Owner priority: decide whether the point-anomaly improvement comes from (a) a shorter time window
(encoder context), (b) higher pixel density, (c) the patch's effective time span, (d) the number of views, or (e) the scale
readout. This file and the code hashes in §12 are committed before any DEV or CONFIRM seed is generated, rendered or scored.
Branch `research/ecause-factor-attribution-2026-11-14` (base `main`); not stacked on PR #76/#77. The reserved G2 seeds
7201–7220 and the PR #77 HOLD split are not used. No real-data label is opened by this experiment.

## 1. Why a new experiment is needed (from the independent audits of PR #77, `audits/AUDIT77_*.md`)

* PR #77 (E-READ) varied only encoder depth and scale readout at one window (240 points), one density (1 px/pt) and one view
  layout; it can speak to (e) only. Its target regime was defined on already-read labels and its gain is specific to the
  Yahoo A3/A4 generator (other point series: +0.001).
* PXD-1's "density" contrast (T60 tile vs W240) changes at least six things at once: context 240→60, density 1→4 px/pt, the
  P/M/L token spans 16/32/48→4/8/12 points, memory-unit length, the exclusion gap, and the forward path. With 16-px patches
  density and patch time span are perfectly collinear and have never been varied separately.

## 2. Fixture (fixed base waves, fixed events, fixed reference bank, fixed scored coverage)

* Bases: three synthetic families × seeds. MSEAS = three seasonalities (12/24/168) + white noise (Yahoo-A3-like);
  ARSM = smooth aperiodic AR(1) noise; QPER = quasi-periodic profile (period 48–96) with amplitude jitter + noise.
  One continuous clean series per base: 2,880 reference points + 2,400 test points. Values are mapped with the reference
  range to [0.2, 0.8]; every image uses the y-axis (0, 1). Generator: `cf_common.py`.
* Seeds: pilot 8001 (engineering only, §11); **DEV 8101–8110**; **CONFIRM 8201–8210, not generated until the freeze of §9**.
  30 bases per set.
* Events: 8 per test series at fixed starts (one per 240-point block, identical for all classes of a base), 14 classes:
  additive SPK{1,4,16,64}_{LO,HI} (single-point offset / Hann bump, height 0.10 or 0.25 of the reference range),
  STK{4,16,64} (stuck-at), REV{4,16,64} (time-reversed segment). Labels = the event interval.
* Reference bank: the anomaly-free reference segment, identical points for every arm. Memory rules are evaluated against
  this bank only (no transductive memory): FIXED = position-wise median reference; OEWK = 3rd-nearest reference image
  (k3; the temporal-overlap exclusion of production OEWK is moot because the bank is disjoint from the test segment);
  ORIG = FIXED with the upstream `isin(idx+1)` indexing.
* Scored coverage: the interior 1,920 test points, where every arm has exactly 4 (V4) or exactly 1 (V1) covering images.

## 3. Image configurations — one factor per step

| Config | Points per image (context) | Rendering | Points per P token | Notes |
|---|---|---|---|---|
| A | 240 | 1 px/pt | 16 | production geometry (pixel-identical to upstream `draw_image`) |
| C | 60 | 1 px/pt, drawn at its place in the 240-point frame, rest blank | 16 | **only the context is shortened** (pixel-identical to A inside the region when path simplification is off) |
| U | 60 | 1 px/pt canvas magnified ×4 along time (nearest neighbour) | 4 | **only the patch time span changes**: no pixel information is added |
| B | 60 | 4 px/pt (the PXD-1 tile) | 4 | **only rendering density changes** relative to U |
| A2 | 240 | 1 px/pt, windows offset by 30 points | 16 | extra standard views (view-count-matched control for two-view fusion) |
| AS | 240 | 1 px/pt, four views per point sharing one sub-patch phase | 16 | separates view count from sub-patch phase diversity |
| D | 240 | 4 px/pt on a 240×960 canvas, native positional grid repeated ×4 | 4 | secondary: context at 4 px/pt (positional-regime caveat) |

Other crossed factors: view count V ∈ {1, 4}; readout ∈ {P, LMP (upstream 3-scale), H2, H4 (time-only token pooling 1×2, 1×4)};
tokens FINAL (and B6 for A and B); memory FIXED / OEWK. Row reduction and stitching are the production ones
(bilinear, mean of the top 60 rows, overlap mean). Cost-control subsets are fixed in `cf_score.py: PLAN`.

Numeric controls on the same series and the same reference segment: DIFF; numeric subsequence kNN (3rd-nearest reference
subsequence, raw and z-normalised, m ∈ {4, 16, 60}); Chronos-Bolt one-step residual (context 256).

## 4. Metrics and statistics

AP = point average precision with exact labels (**primary**); EVT = event-level AUROC with ±8-point tolerance; APT = AP with
labels dilated by ±8. Unit of inference = base series, paired across arms; regime value = mean over the regime's classes
within a base; 95 % percentile bootstrap over bases stratified by family (10,000, seed 20261115). `cf_stats.py`.

Regimes: **R_PT = {SPK1_HI, SPK4_HI} (primary: point / very short, DIFF-visible)**; R_PT_LO = {SPK1_LO, SPK4_LO};
R_SHAPE4 = {STK4, REV4}; R_MID = {SPK16_*, STK16, REV16}; R_LONG = {SPK64_*, STK64, REV64}.

## 5. Fixture-validity gates (R_PT, AP, DEV)

* GV1 (Yahoo-like ordering): DIFF − incumbent ≥ +0.20 with CI lower bound > 0, incumbent = `A|FINAL|OEWK|LMP|V4`.
* GV2 (the PXD-1 direction exists here): tile − window at one view, `B|FINAL|OEWK|LMP|V1` − `A|FINAL|OEWK|LMP|V1`, CI lower
  bound > 0.

If GV2 fails → `FIXTURE_NOT_REPRESENTATIVE`: tables are published, no causal label is assigned. If only GV1 fails the
decomposition is reported with that caveat.

## 6. Primary estimand: path decomposition of the tile gain (R_PT, AP, FINAL tokens, OEWK, V4)

`A|LMP → A|P → C|P → U|P → B|P`

| Step | Contrast | Factor (owner's list) |
|---|---|---|
| S_scale | A\|P − A\|LMP | (e) scale readout |
| S_ctx | C\|P − A\|P | (a) shorter time window |
| S_span | U\|P − C\|P | (c) patch effective time span |
| S_dens | B\|P − U\|P | (b) pixel density |
| TOTAL | B\|P − A\|LMP | |

Labels (fixed): share = step / TOTAL. `PRIMARY_CAUSE` share ≥ 0.50 and CI lower > 0; `CONTRIBUTOR` share ≥ 0.20 and CI
lower > 0; `MINOR` 0.10–0.20 and CI lower > 0; `NEGLIGIBLE` CI includes 0 or share < 0.10; `ADVERSE` CI upper < 0.
A hypothesis (a)/(b)/(c)/(e) is **supported** iff its step is PRIMARY_CAUSE or CONTRIBUTOR and **refuted** iff NEGLIGIBLE
or ADVERSE (MINOR = present but small).

(d) View count: V4 − V1 within A|P, C|P, U|P, B|P; same-phase views (AS V4 − A V1) and phase diversity (A V4 − AS V4).
For two-view fusion (ZMEAN with the incumbent): the "it is just one more view" explanation is **refuted** iff
ZMEAN[B|P|V1] − ZMEAN[A2|LMP|V4] has CI lower bound > 0, where A2 is an extra standard view.

Secondary (reported, not labelled): the span/density split by token pooling instead of magnification
(B|H4 − C|P and B|P − B|H4), context at 4 px/pt (B|P − D|P), the same decomposition for EVT and APT, for every regime,
for FIXED memory, for V1, and B6 − FINAL (does the PR #77 depth view act like a shorter context: A|B6|P vs C|FINAL|P).

## 7. Replaceability by simple baselines

For every class and regime: best numeric control (highest mean among DIFF, the six numeric kNN variants, Chronos — chosen
on the same data, which favours the numeric side) versus the fixed ViT arms incumbent, `B|FINAL|OEWK|P|V4`,
`ZMEAN[B|FINAL|OEWK|P|V1]` and the candidate of §8 if any. A ViT arm is `NOT_REPLACED` in a class iff its paired
difference to the best numeric control has CI lower bound > 0.

## 8. Method candidate (at most one) and novelty rule

After DEV, at most one candidate may be named in the freeze commit, with its claimed regime. On CONFIRM it must
(i) beat the incumbent in its claimed regime (CI lower > 0), and (ii) be NOT_REPLACED in at least one pre-declared class of
that regime. Novelty is judged against `audits/PRIOR_ART_DENSITY_TILING.md`: a candidate that is a second rendered view
fused with the standard view, a tiling/slicing ensemble, or a multi-length ensemble is labelled
`NOVELTY_INSUFFICIENT` whatever its numbers. If no candidate meets (i)–(ii) on DEV, none is named.

## 9. DEV → freeze → CONFIRM

DEV (seeds 8101–8110) is exploratory. The freeze commit records the DEV step labels as predictions and the candidate (or
none). CONFIRM (seeds 8201–8210) is then generated and scored **once**; a label is `REPLICATED` iff it stays in the same
group (supported / refuted / minor) on CONFIRM.

## 10. Limits stated in advance

Synthetic bases and injected events; a reference-only memory contract (production is transductive); config C leaves three
quarters of the canvas blank; config U changes stroke appearance (magnified strokes) as well as the patch span; config D
changes the positional regime. A result here explains mechanism on this fixture; it is not a real-data performance claim,
and nothing in this experiment selects or tunes a model on real labels.

## 11. Pre-seal record (pilot seed 8001 only; label-dependent numbers were seen for the pilot)

* Smoke attempt 1 stopped at a render gate written by this agent (it required config C to be pixel-identical to A under the
  default matplotlib path simplification). Measured: 0 differing pixels with simplification off; with it on, mean absolute
  difference over ink < 1 grey level (max 22/255). The gate was redefined accordingly; nothing had been scored.
* Smoke v1 (configs A, A2, C, B, D-interp) and smoke v2 (final code) ran end to end on 3 pilot bases: GF = GP = GB6 = 0.0,
  GH = 2.2e-16; 121 ViT arms per class; about 48 s per base. Pilot R_PT AP levels (3 bases, no CI): A|LMP 0.205, A|P 0.253,
  C|P 0.107, U|P 0.540, B|P 0.611; DIFF − incumbent +0.212.
* Design changes made after the first smoke was launched and before its numbers were read: configs U and AS were added and
  D switched from the interpolated to the repeated positional grid, following the independent audit of PR #77
  (`AUDIT77_B_STATS_CONFOUNDS.md`, design requirements). The primary path uses U (magnification); the token-pooling split
  (H4) is secondary. No change was made after the pilot numbers were read.

## 12. Sealed file hashes (SHA-256)

```
c216aea3d64bf318e29bd0780967ff145038ed6e2fac74b78cf31893f9047bfe  cf_common.py
c5e923caf5db7e89be16630d7fae6f64e5b48bdb188a579f656521c37055eb96  cf_render.py
dfa55bd081f9671cc274c880d60367d41f936ec1c84e1e0a0c79297cd290166e  cf_score.py
c3fb8e485fd514c2ebb37006650a2f3d7b35ce6ff8dfac081417a115d1862d11  cf_baselines.py
dfebf3aa933830fa5196dd02ea9e2751c94b5b88fa7513fa3a8765e6ba9c21c8  cf_chronos.py
ee489cee759c47faf2e08c4c42b28f64eb50d48dca6f56e06a381671732ffac3  cf_metrics.py
86d185f8faf13fac51e370041114d1f3247c5d6df069f27bd3faa71b640bcb77  cf_stats.py
33f37bf6280b3f1ca2c3f6300e159e875ef58a248bcc2602329d874e9ebbf351  mm_score.py
d7cdcbd00026003e189d8aa8f72ac5ab556be2809d9e8c3219038ba414a37425  mm_common.py
```

Environment: kuo GB10, `~/vlm4ts_phase_r/venv` (torch 2.13.0+cu130, open_clip 3.2.0, matplotlib 3.10.7), Chronos in
`~/vlm4ts_phase_r/venv_chronos` (chronos-bolt-base). Run root `kuo:~/ecause_20261114/`.
