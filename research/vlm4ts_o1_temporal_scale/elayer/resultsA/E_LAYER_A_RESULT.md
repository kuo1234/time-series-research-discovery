# E-LAYER Stage A — result (EXPLORATORY, read data; owner-authorised run, joint review pending)

Seal `7646e95` (`run/SHA256SUMS` checked); kuo jobs: smoke `20b2c593` + `6efd0211` (4 windows, shapes only),
main `8f44ec03` (claim `elayer_A.claim`).

| Gate / resource | Result |
|---|---|
| A0 stitched vs saved FIXED, every series (111) | max abs. diff 1.5e-7 (≤ 1e-6) ✓ |
| VUS(A0) vs committed `VUS|FIXED|raw` (5-decimal CSV) | max abs. diff 4.8e-6 (≤ 5e-6) ✓ |
| Forwards / wall / peak VRAM | 3,000 (cap 3,500) / 39.3 s / 1.39 GB |

## Pre-registered contrasts (ΔVUS-PR vs A0; paired bootstrap over series, 10,000 resamples)
| Contrast | A3 (n=100) | NABDEV (n=11) | Label |
|---|---|---|---|
| **B6 − A0** | **+0.0297 [+0.0017, +0.0511]**, 82/100 > 0 | −0.0189 [−0.0695, +0.0288], 4/11 > 0 | **`STAGE_A_SIGNAL(B6)`** (guardrail ≥ −0.02 met narrowly) |
| B9 − A0 | −0.0093 [−0.0233, +0.0021], 42/100 | +0.0260 [−0.0005, +0.0535], 6/11 | `STAGE_A_NO_SIGNAL(B9)` |
| LMIX − A0 (descriptive) | +0.0156 [−0.0010, +0.0275] | +0.0131 [−0.0119, +0.0392] | — |

Carried to Stage B: **B6** (pre-registered primary).

## Descriptive mean VUS-PR (same definition; baselines from committed E-CONFIRM values)
| Set | A0 (=FIXED) | B6 | B9 | LMIX | PONLY | ORIG | DIFF | MP | POLY | CHRONOS |
|---|---|---|---|---|---|---|---|---|---|---|
| A3 | 0.440 | 0.470 | 0.431 | 0.456 | **0.495** | 0.376 | **0.903** | 0.476 | 0.290 | 0.881 |
| NAB Art | 0.304 | 0.302 | 0.317 | 0.316 | — | — | 0.136 | **0.720** | — | — |
| NAB AdEx | 0.375 | 0.335 | **0.415** | 0.389 | — | — | 0.169 | 0.151 | — | — |
| NABDEV | 0.336 | 0.317 | 0.362 | 0.349 | 0.270 | 0.336 | 0.151 | 0.462 | 0.430 | 0.166 |

## Reading (exploratory; these series were read many times)
1. B6 gives a small, consistent A3 gain (82/100 series). It still sits far below |first difference| (0.903) and
   roughly level with MP (0.476) on point anomalies.
2. **A simpler matched alternative already does more on A3.** PONLY (final tokens, P scale only, no L/M pooling)
   reaches 0.495, but it costs NABDEV (0.270 vs 0.336). B6 keeps NABDEV close to A0 (−0.019). The two
   trade-offs differ, so B6 is not dominated on both sets. It is, however, not the best ViT4TS variant on A3.
3. The depth effect crosses over. B6 helps point anomalies (A3) and B9 helps contextual ones (AdEx +0.04). This
   matches the E-CTX observation that locality grows at shallower depth (descriptive; not tested).
4. Stage B tests B6 on unread data. A0 and PONLY will be reported side by side there, so that the improvement claim
   can be judged against the simpler alternative.

---

## 勘誤 E-b（2026-11-04，附加；原文未改）

第 3 點「與 E-CTX 觀察到的『較淺層較局部』一致」需縮小解讀：B6／B9 是沒有經過 `ln_post` 的殘差流，A0 有經過 `ln_post`，所以深度效應與讀出正規化效應混在一起。所有數字與 `STAGE_A_SIGNAL(B6)` 判定不變。見 `../ERRATA_2026-11-04_Ea_Eb.md` 與 `research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
