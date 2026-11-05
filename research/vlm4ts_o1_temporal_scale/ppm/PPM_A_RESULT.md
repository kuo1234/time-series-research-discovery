# PPM Stage A — result: `PPM_NONINFERIOR_ALL_GROUPS_VISION_ONLY` (read data; exploratory; pre-run 1181160)

kuo job `fede9916`. Runner sha256 f28cf279… matches `run/SHA256SUMS_PRERUN`.
- Encodes: 26,539. Wall time: 6,580 s.
- Parity gate: A0_M0 vs stored A0/FIXED, max |d| = 4.8e-6; 0 of 288 series fail.
- Groups (labelled series only): A3 100, A4 100, NABDEV 11, NABU 33, ELB_SMD 40, ELB_OTHER 4.
- No ACF period found, so PPM fell back to APk3_ovl as pre-registered: ELB_SMD 19/40, NABU 18/33, ELB_OTHER 4/4, NABDEV 1/11.

## Group-mean dVUS-PR vs A0_M0 (E-HYB rule: admissible if >= -0.02 in every group)
| Arm | A3 | A4 | NABDEV | NABU | ELB_SMD | ELB_OTHER | worst |
|---|---|---|---|---|---|---|---|
| **C1 A0_PPM** | +0.040 | +0.044 | +0.248 | +0.054 | +0.075 | +0.063 | **+0.040** |
| A0_APk3_ovl (MM) | +0.016 | +0.019 | +0.204 | +0.074 | +0.078 | +0.063 | +0.016 |
| A0_RANDk3_ovl | +0.011 | +0.021 | +0.092 | +0.038 | +0.070 | +0.063 | +0.011 |
| A0_PHWINk3_ovl | +0.019 | +0.021 | +0.103 | +0.034 | +0.074 | +0.063 | +0.019 |
| B7_PPM (descriptive) | +0.075 | +0.073 | +0.204 | −0.008 | +0.073 | +0.029 | −0.008 |
| **C2 A0_PPM\|HMAX** | +0.384 | +0.371 | +0.064 | **−0.071** | **−0.037** | +0.035 | −0.071 |
| A0_M0\|HMAX (E-HYB H_max) | +0.376 | +0.349 | −0.072 | −0.106 | −0.076 | −0.002 | −0.106 |
| A0_APk3_ovl\|HMAX | +0.377 | +0.354 | +0.046 | −0.059 | −0.035 | +0.035 | −0.059 |
| NV_max (DIFF, POLY) | +0.301 | +0.315 | −0.003 | −0.076 | −0.098 | +0.043 | −0.098 |
| DIFF | +0.462 | +0.421 | −0.185 | −0.242 | −0.261 | +0.013 | −0.261 |

A0 VUS by group: A3 0.440, A4 0.268, NABDEV 0.336, NABU 0.393, ELB_SMD 0.426, ELB_OTHER 0.527.
Admissible primary: C1 only. Admissible among all arms: every memory arm (A0_M0, APk3_ovl, PPM, RAND, PHWIN, B7_PPM).
No H_max arm is admissible.

## Key paired contrasts (95 % bootstrap; ELB_SMD uses machine clusters)
| Contrast | A3 | A4 | NABDEV | NABU | ELB_SMD |
|---|---|---|---|---|---|
| C1 − A0 | +0.040 [0.030, 0.052] | +0.044 [0.028, 0.063] | +0.248 [0.090, 0.419] | +0.054 [0.013, 0.095] | +0.075 [0.014, 0.120] |
| C1 − APk3_ovl (phase increment) | +0.024 [0.016, 0.033] | +0.025 [0.015, 0.038] | +0.044 [−0.020, 0.126] | **−0.020 [−0.038, −0.007]** | −0.003 [−0.012, 0.010] |
| C1 − RAND | +0.029 [0.021, 0.039] | +0.023 [0.015, 0.033] | +0.155 [0.020, 0.309] | +0.015 [−0.006, 0.045] | +0.006 [−0.003, 0.017] |
| C1 − PHWIN | +0.022 [0.015, 0.029] | +0.024 [0.014, 0.036] | +0.145 [0.033, 0.264] | +0.020 [−0.009, 0.063] | +0.001 [−0.002, 0.006] |
| C2 − E-HYB H_max | +0.008 [−0.001, 0.019] | +0.022 [0.005, 0.040] | +0.136 [0.052, 0.235] | +0.035 [0.013, 0.059] | +0.039 [0.006, 0.062] |

ELB_OTHER C1 − A0: +0.063 [0.004, 0.168], 4/0. All its phase contrasts are exactly 0, because P was not found in any of its series.

## Reading (descriptive; read data; not a confirmation)
1. The memory change (C1) beats unchanged ViT4TS in all six groups, and every CI excludes 0. Most of the gain is the
   known MM overlap-excluded window kNN, which is also admissible (worst +0.016).
2. The patch-phase increment over APk3_ovl is group-dependent:
   - Positive on Yahoo A3 and A4 (+0.024 / +0.025).
   - Not distinguishable on NABDEV, SMD and OTHER. SMD and OTHER are largely fallback series.
   - Negative on NABU (−0.020), which matches MM's earlier short-period NABU finding for PCWK.
   - It still beats the random and window-level controls on A3, A4 and NABDEV.
3. The point-vs-contextual wall stands for fusion. PPM moves H_max up in 4 of 5 groups vs the E-HYB H_max, but C2 is
   still below A0 on NABU (−0.071) and ELB_SMD (−0.037).
4. The oracle dataset router is DIFF for A3/A4, POLY for NABDEV/NABU/OTHER and A0 for SMD. That is the same as E-HYB.

## Limits
- All six groups are read data, and the candidates were chosen on A3 and NABDEV.
- NABDEV n=11 and ELB_OTHER n=4.
- The period estimator returns no period for about half of NABU/SMD, so the phase effect is untested there.
- Source-disjoint confirmation still needs new data and a Reviewer/owner decision.
