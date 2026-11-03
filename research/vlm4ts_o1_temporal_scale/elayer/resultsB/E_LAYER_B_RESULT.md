# E-LAYER Stage B — result: **`STAGE_B_HARM`** (unread data; amendment A2; owner-authorised, joint review pending)

kuo jobs: B0 v3 audit `4024a876`; render `541aa560` (upstream `preprocess.py`, no `anomalies.csv` in the render dir);
one-shot scoring and metrics `085ac299` (claim `elayer_B.claim`). Sealed scripts: `SHA256SUMS_B` (`6567792`) and
`SHA256SUMS_B0v3` (`4929442`), both `sha256sum -c` OK.

| Gate / resource | Result |
|---|---|
| A3 TS2/TS4: A0 vs FIXED / PONLY vs saved PONLY | 5.6e-8, 8.6e-8 / 1.5e-7, 1.3e-7 (≤ 1e-6) ✓ |
| Window count per series = audit | ✓ (no WINDOW_MISMATCH) |
| Forwards / wall / peak VRAM | 17,364 (cap 25,000) / 286.8 s / 4.36 GB |

Data (B0 v3):
- 46 eligible series: SMD 40 (23 machines), NAB realKnownCause 2, TSB-AD-U Stock 2, NAB artificialNoAnomaly 2.
- 44 of them have labelled anomalies.
- Content dedup removed 39 candidates; 720 SMD candidates were `NOT_SELECTED_QUOTA`.

## Pre-registered primary contrast (44 labelled series; paired bootstrap, 10,000 resamples)
| Contrast | Mean ΔVUS-PR | 95 % CI | > 0 | Label |
|---|---|---|---|---|
| **B6 − A0** | **−0.0501** | **[−0.0889, −0.0124]** | 11/44 | **`STAGE_B_HARM`** |
| B9 − A0 (descriptive) | −0.0089 | [−0.0299, +0.0122] | 16/44 | — |
| PONLY − A0 (descriptive) | −0.0158 | [−0.0349, +0.0019] | 17/44 | — |
| LMIX − A0 (descriptive) | −0.0085 | [−0.0288, +0.0118] | 17/44 | — |

## Descriptive mean VUS-PR
| Source (n) | A0 | B6 | B9 | PONLY | LMIX | DIFF | MP |
|---|---|---|---|---|---|---|---|
| all labelled (44) | **0.435** | 0.385 | 0.426 | 0.419 | 0.427 | 0.199 | 0.124 |
| SMD (40) | **0.426** | 0.374 | 0.418 | 0.410 | 0.419 | 0.165 | 0.090 |
| NAB realKnownCause (2) | **0.253** | 0.202 | 0.233 | 0.221 | 0.228 | 0.112 | 0.086 |
| TSB-AD-U Stock (2) | 0.801 | 0.785 | 0.785 | 0.807 | 0.789 | **0.968** | 0.839 |

Anomaly-free series (2), median p99/median of the aligned score: A0 1.50, B6 1.76, B9 1.55, PONLY 1.41, MP 1.05,
DIFF 5.56. LMIX is degenerate: its z-normalised median is close to 0, so the ratio is not interpretable. All of
this is descriptive.

## Reading
1. **The Stage A signal did not replicate; it reversed.** On read A3, B6 was +0.030 [+0.002, +0.051]; on unread
   data it is −0.050 [−0.089, −0.012], negative in every source. B6 must not be adopted as an improvement.
2. Pooled, the original final-layer tokens (A0) are the best ViT4TS arm on the unread set. No token-source or
   readout variant tested (B6, B9, PONLY, LMIX) beats A0 here.
3. Descriptive and not a pre-registered claim: on these SMD channels the unchanged ViT4TS (0.426) is far above
   |diff| (0.165) and MP (0.090). On read A3 the order was the opposite (|diff| 0.903). This is consistent with the
   earlier utility map, in which vision helps on contextual/regime-type series and raw-value methods win on point
   spikes.
4. Scope: SMD makes up 40 of the 44 labelled series, so the result is dominated by one source. It is a w240
   VUS-PR result, not event-level F1.
