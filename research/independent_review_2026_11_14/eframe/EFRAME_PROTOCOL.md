# E-FRAME — does the axis frame of the production render cost detection accuracy? Sealed protocol (pre-run record)

Date: 2026-11-14. Second minimal experiment of the independent review of PR #76 (baseline `ef9785b`). Committed before
any label is opened for the re-rendered variants. Reserved G2 seeds 7201–7220 are not touched.

## 1. Observation that motivates it (label-free, verified on kuo with the production renderer)

The upstream `draw_image` removes ticks but leaves the matplotlib axes spines. In every 240×240 window image:

* the frame puts constant ink into the border patches (flat 0.5 window: 2,142 non-white pixels of which only 720 are the
  data line);
* per-series min–max scaling maps the series minimum and maximum to y = 0 and y = 1, i.e. **onto the frame**: a flat 0.0
  or 1.0 window is pixel-identical in ink count to an empty frame (1,431 px); the most extreme points of a series — often
  the anomalies — are drawn on top of the frame line.

## 2. Change under test (one line each, nothing else)

| Variant | Change | Probe |
|---|---|---|
| NOFRAME | spines hidden | on an A3 window: 1,407 pixels change, **0** of them in the interior [2:238]×[2:238] |
| NOFRAME_PAD | spines hidden and y-limits (−0.03, 1.03) | flat 0.0 / 1.0 lines become fully visible 3-px lines (rows 232–234 / 6–8) |

NOFRAME alone leaves a line at y = 0 half-clipped by the image edge (1-px row); NOFRAME_PAD removes that.

## 3. Pipeline, data, split

Same 492 PAPER11 series, same w240/s60 windows, same sealed E-READ functions (`extract`, `scale_scores`, `readouts`),
same DEV/HOLD split (`eread_split.csv`). All data previously exposed → exploratory. Scored features: FINAL and B6; memory
M0 and OEWK; full readout grid; ORIG. The pipeline arms are **not re-selected**: only the render changes.

Label-free gates: R0 the unmodified code path reproduces the cached production image of window 0 of every series
(≤1e-6); R1 frame-ink check on synthetic flat windows; GA/GB/GC as in E-READ. Evaluator parity: DIFF only (new images).

## 4. Estimand and decision rule

Primary contrast: the incumbent pipeline `FINAL|OEWK|LMP|TOP25|MEAN` on re-rendered images minus the same pipeline on
production images, paired per series; equal-weight regime means; stratified bootstrap (10,000; seed 20261114).

1. DEV: V* = the variant with the higher DEV ALL11 VUS-PR of the incumbent pipeline.
2. DEV gate: Δ ALL11 (V* − production) has a 95 % CI lower bound > 0. Otherwise `FRAME_NO_GO`; HOLD is not opened for
   E-FRAME and both variants' DEV tables are published.
3. Freeze commit, then HOLD once. `FRAME_GO_EXPLORATORY` iff HOLD Δ ALL11 CI lower bound > 0 **and** neither TARGET nor
   GUARD has a CI upper bound < 0. The effect is called material only if the HOLD ALL11 point estimate is ≥ +0.01.
4. Reported, not gated: the same contrast for FIXED, ORIG, the frozen local view `B6|OEWK|P|TOP25|MEAN`, and the
   two-view `DUAL_MAX` (re-rendered vs production, and re-rendered DUAL_MAX vs the production incumbent); point AP.

## 5. Scope of any claim

A pass would be an internal-holdout exploratory result for a rendering fix of the same kind as the FIXED indexing
correction; not a method novelty claim and not a source-disjoint confirmation.

## 6. Pre-seal record

* Smoke attempt 1 stopped on a wrong R1 check written by this agent (it counted the data line crossing the left/right
  frame columns as frame ink); no image or score was produced. The check was corrected (frame rows only); attempt 2 passed:
  R0 = 0.0 on 6 series, GA = GB = GC = 0.0, 33 arms per series. Attempt-1 directory kept on kuo as
  `~/eframe_20261114/smoke_attempt1_gate_bug`.

## 7. Sealed file hashes (SHA-256)

```
71d00bac4dfd535849690350458ddffa1b89d91b5369edda3434f38a545a875d  efr_render.py
3a42a54223ff3e6aac4db188373d82dd5340ef034360200d804aa104c7927eaf  efr_score.py
c752289f6781c5e2376cda0e83db7249355b03f2d5515491d09b1bc58da8cf90  efr_metrics.py
308509ebec53f6b550eda923b5647946b13b328dafcbe1398c745a6f74a51ab7  efr_stats.py
f32240d3e8212728de436dfb0389b46a01db330a947cd77dcc3d364dff426a77  eread_score.py
a4b51c9674c9a968f28ed659259744b103da90b60ae723b748d62b38b9f7415a  eread_stats.py
33f37bf6280b3f1ca2c3f6300e159e875ef58a248bcc2602329d874e9ebbf351  mm_score.py
d7cdcbd00026003e189d8aa8f72ac5ab556be2809d9e8c3219038ba414a37425  mm_common.py
76b16c98e9410a945b9df779f1b2833fbbd08f5ad33b01ebea55cf5640caf108  p11_common.py
307c9be313936bbda5e3a264f3889bd3fe63c90ec39796e44a379f14a7b4ac50  p11_series_manifest.csv
```

Run root `kuo:~/eframe_20261114/`. Environment as in `EREAD_PROTOCOL.md`.
