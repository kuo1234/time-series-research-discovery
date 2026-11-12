# PPM TELCO confirmatory run — result: `PPM_INCREMENT_NOT_SUPPORTED` (pre-run 27a4668; single run)

- **Runs**:
  - Stage 1, kuo job c9d4b27c, run with no labels on the host: 12 KPIs × 438 windows = 5,256 encodes (cap 6,000), 1,758 s.
  - Stage 2, kuo job 5858b1f3: the first and only read of `TELCO_labels_test.csv`. Row and timestamp checks passed. The
    label file was deleted from the job directory after scoring.
- **Population**: all 12 KPIs have test events, 147 events in total (1–35 per KPI). No technical failure, no amendment.
- **Data**: TELCO (IEEE DataPort, CC BY 4.0), official test split 2021-05-01..07-31. Only per-series metrics are
  committed. Raw values and labels are not.

## Pre-registered decisions (VUS-PR; paired over 12 KPIs; bootstrap 95 % CI; exact sign-flip p)
| Contrast | mean | 95 % CI | pos/neg | sign-flip p | Label |
|---|---|---|---|---|---|
| **A0_PPM − A0_APk3_ovl (primary)** | −0.0164 | [−0.0599, 0.0204] | 8/4 | 0.48 | **`PPM_INCREMENT_NOT_SUPPORTED`** |
| A0_PPM − RAW_PPM | +0.2116 | [0.1419, 0.2876] | 12/0 | 0.0005 | `VISION_ADDS_BEYOND_RAW_PHASE` |
| A0_PPM − A0_RANDk3_ovl | +0.0148 | [−0.0197, 0.0460] | 8/4 | 0.41 | `PHASE_SPECIFIC_INCONCLUSIVE_POS` |
| A0_PPM − A0_M0 | +0.2710 | [0.1930, 0.3456] | 12/0 | 0.0005 | `PPM_BEATS_UPSTREAM` |

## Descriptive
Mean VUS-PR:

| Arm | VUS-PR |
|---|---|
| A0_APk3_ovl | 0.621 |
| A0_PHWINk3_ovl | 0.614 |
| A0_PPM | 0.605 |
| A0_RANDk3_ovl | 0.590 |
| RAW_APk3_ovl | 0.417 |
| RAW_PPM | 0.393 |
| A0_M0 (upstream) | 0.334 |
| MatrixProfile | 0.207 |
| DIFF | 0.134 |
| POLY | 0.122 |

Other contrasts:
- A0_APk3_ovl − A0_M0: +0.2874 [0.2159, 0.3581], 12/0.
- A0_APk3_ovl − RAW_APk3_ovl: +0.2043 [0.1111, 0.3120], 11/1.
- RAW_PPM − RAW_APk3_ovl: −0.0237 [−0.0619, 0.0139].
- AP (secondary metric): PPM − APk3_ovl is −0.0618 [−0.1747, 0.0155], and APk3_ovl − A0 is +0.2813 [0.1517, 0.4258].

Post hoc (cannot change any label):
- The median per-KPI primary difference is +0.013, but the mean is pulled down by three KPIs: TS11 −0.183, TS3 −0.131 and
  TS5 −0.075.
- TS11 is the one KPI where the frozen estimator returned P=285 instead of 288. Without it the mean is −0.001.
- This repeats the Stage A pattern. The phase restriction carries a risk of large per-series losses when the reference set
  becomes mismatched or sparse, and it does not deliver a reliable average gain over plain overlap-excluded kNN.

## Reading
1. **Patch-phase increment: not confirmed externally.** On a never-read, strongly periodic family (P=288 for 11/12 KPIs),
   which is the regime PPM was expected to suit, PPM is not better than APk3_ovl. The Stage A A3/A4 increment
   (+0.024/+0.025) stays a Yahoo-family observation. **The PPM method claim should be dropped or narrowed to
   "no reliable increment over window-kNN".**
2. **Overlap-excluded window-kNN memory over ViT tokens (APk3_ovl): strong, external, positive.** It gives +0.287 VUS-PR
   over unchanged ViT4TS on 12/12 KPIs. APk3_ovl was a pre-registered comparator, not the primary candidate, so this is a
   secondary but strong result. Together with MM-2/MM-3 and PPM Stage A, it points to the memory rule as the robust lever.
3. **ViT features beat the same memory on raw values** (+0.20 to +0.21, 11–12/12). On TELCO the frozen CLIP encoder adds
   information beyond numerical periodicity. This answers the Reviewer's raw-vs-ViT question for this family.
4. **Conventional baselines** (MP, DIFF, POLY) are far below every ViT kNN arm here (0.12–0.21 vs 0.59–0.62).
5. **Scope**: one operator, 12 KPIs, series-level. This is TELCO-family transfer, not broad generalisation.
