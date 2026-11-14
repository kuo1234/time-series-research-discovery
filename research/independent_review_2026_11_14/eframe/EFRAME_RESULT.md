# E-FRAME result — FRAME_NO_GO (DEV gate not passed; HOLD not opened)

Date: 2026-11-14. Protocol `EFRAME_PROTOCOL.md` (seal commit `ba74b0b`). Inputs: DEV split only (245 labelled series).

## Run record

* Render: 492 series, 24,057 windows × 2 variants in 29.8 s (18 processes). Gate R0 (unmodified code path vs cached
  production image, every series): max |d| = 0.0. Mean non-white pixel fraction: NOFRAME 0.0880, NOFRAME_PAD 0.0839.
* Score: 601.0 s (NOFRAME) and 596.7 s (NOFRAME_PAD) on GB10; GA = GB = GC = 0.0; 33 arms per series.
* DEV CSV sha256: NOFRAME `daa90b0dcb59493ac19a20ece02bfffa9ac7454bf70359dcfc6884b383fa87db`,
  NOFRAME_PAD `c7ff1a2cd1aafe77c19be8abf272667f3279d3f208f420bb07fe88f83821d1da`.

## Primary contrast (incumbent pipeline, re-rendered − production; VUS-PR; 95 % bootstrap CI)

| Variant | TARGET (A3+A4) | GUARD (9) | ALL11 | ALL11 abs (variant / production) |
|---|---|---|---|---|
| NOFRAME (selected: higher DEV ALL11) | −0.0035 [−0.009, +0.002] | +0.0092 [−0.005, +0.025] | **+0.0069 [−0.005, +0.020]** | 0.5573 / 0.5504 |
| NOFRAME_PAD | +0.0031 [−0.006, +0.012] | −0.0033 [−0.025, +0.016] | −0.0022 [−0.020, +0.014] | 0.5482 / 0.5504 |

**DEV gate** (Δ ALL11 CI lower bound > 0): not passed → `FRAME_NO_GO`. HOLD was not opened for E-FRAME.

## Reported, not gated (DEV only; no claim)

| Contrast (NOFRAME − production) | TARGET | GUARD | ALL11 |
|---|---|---|---|
| FIXED, VUS-PR | −0.0026 [−0.021, +0.010] | +0.0076 [−0.002, +0.017] | +0.0057 [−0.003, +0.014] |
| ORIG, VUS-PR | +0.0035 [−0.003, +0.010] | +0.0116 [+0.002, +0.022] | +0.0101 [+0.002, +0.019] |
| Local view `B6\|OEWK\|P`, VUS-PR | −0.0011 [−0.011, +0.009] | +0.0099 [−0.000, +0.022] | +0.0079 [−0.001, +0.018] |
| DUAL_MAX vs production DUAL_MAX, VUS-PR | +0.0023 [−0.005, +0.010] | +0.0129 [−0.002, +0.029] | +0.0110 [−0.001, +0.024] |
| Incumbent, point AP | +0.0052 [−0.003, +0.014] | +0.0156 [+0.001, +0.032] | +0.0137 [+0.002, +0.027] |
| DUAL_MAX vs production DUAL_MAX, point AP | +0.0102 [+0.002, +0.019] | +0.0222 [+0.007, +0.039] | +0.0200 [+0.007, +0.034] |

Reading. Removing the axis frame changes the registered primary metric by less than 0.01 with a CI that includes zero;
adding a 3 % y-margin does not help. Several secondary contrasts are small and positive (point AP in particular), but
they were not the registered primary and were looked at on DEV only; they do not justify a claim or a HOLD evaluation.
The frame is therefore **not** a material source of information loss for this detector. The observed occlusion of
series extremes by the frame line (protocol §1) is real at the pixel level and inconsequential at the metric level.

Per-benchmark Δ VUS-PR of the incumbent under NOFRAME (DEV): A3 −0.010, A4 +0.003, A1 −0.014, A2 −0.005, MSL +0.035,
SMAP +0.005, NAB_Art +0.066 (n = 3), NAB_AdEx −0.024 (n = 3), NAB_AWS +0.015, NAB_Traffic −0.016, NAB_Tweets +0.021.

Files: `results/dev/` (per-series CSVs, `EFR_DEV_stats.json`), `results/run/` (render and score gates). Re-rendered
images and score vectors stay on kuo under `~/eframe_20261114/` (8.4 GB of uint8 images; not committed).
