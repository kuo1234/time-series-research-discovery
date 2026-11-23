# G2 exposed real-source eligibility scan

**Disposition: one label-blind, reference/calibration-clean exploratory source is available with the expanded reference bank.** This is source eligibility evidence only; no G2 detector scores or test-label results are reported here.

## Frozen scan rule

Applied the pre-score rule in [eligibility_addendum.md](eligibility_addendum.md): require a 7,200-sample reference, a 240-sample guard, 720 calibration samples, a second 240-sample guard, and up to 1,440 chronological test samples. The first source is selected lexicographically among the already exposed annotated CSVs that are sufficiently long and have zero known annotations in reference and calibration. Test annotations were not used to select the source. The scan checked CSVs under the existing remote `kuo` exposed trees for NAB realAdExchange, Yahoo A4, MSL/SMAP, WSD, TELCO and previously exposed TSB-AD families. It used row counts, timestamps and annotation intervals only.

## Selected source

| Field | Value |
|---|---|
| Dataset/family | NASA MSL (previously exposed; exploratory only) |
| Series | `MSL_P-10` |
| Raw CSV | `/home/p76141495/vlm4ts_phase_r/e_expand/VLM4TS/data/raw/MSL_P-10.csv` |
| Annotation CSV | `/home/p76141495/vlm4ts_phase_r/e_expand/VLM4TS/data/raw/anomalies.csv` |
| Source length | 10,408 rows |
| Selected split rule | Expanded fixed lengths, `ref_blocks=60` |
| Reference | `[0, 7200)`; 117 starts at stride 60; 0 annotated samples |
| Guard 1 | `[7200, 7440)` |
| Calibration | `[7440, 8160)`; 9 starts at stride 60; 0 annotated samples |
| Guard 2 | `[8160, 8400)` |
| Test coverage | `[8400, 9840)`; 21 starts at stride 60 |
| Remaining source tail | `[9840, 10408)` is not scored |
| Annotation status | One epoch-second interval in the supplied annotation row; none intersects reference/calibration |
| Eligibility | `ELIGIBLE_EXPLORATORY`; clean known-label check for ref/cal only |

The source is previously exposed MSL, so it cannot be treated as independent confirmation. The annotation-free reference/calibration check does not establish that every unlabeled sample is normal. The test split is retained as the frozen chronological coverage; its annotation content was not consulted during source selection. No AP/AUROC status is asserted here.

## Scan counts and exclusions

The bounded scan found 275 sufficiently long, timestamped, annotated CSV candidates across the listed exposed trees: 155 had no annotation overlap in either reference or calibration; 73 overlapped reference only; 21 overlapped calibration only; and 26 overlapped both. The first eligible filename in lexical order was `MSL_P-10`. The remaining 155 are not promoted as a multi-source cohort; dataset families and acquisition clusters are not independent units by row count.

The original 2,160-sample NAB design remains ineligible on its sealed 33-window bank for the fixed random comparator (7/8), as stated in the addendum. The five previously exposed NAB realAdExchange files are only 1,538–1,643 rows, so none can supply the expanded 7,200 reference. This scan does not alter their original split or use an annotation-adjusted alternative.

## Loader use

The loader API is `real("MSL", "MSL_P-10", "/home/p76141495/vlm4ts_phase_r/e_expand/VLM4TS/data/raw", ref_blocks=60)`. It returns raw 1-D values, mapped labels, half-open `ref`/`cal`/`test` bounds, and JSON-safe source/split/annotation metadata. Consumers must stop if metadata reports `INELIGIBLE`; the loader does not repair splits or select around annotations.

On 2026-11-14, the committed scan script was run again against the six exposed trees. It reproduced all 275 candidates, 155 eligible full splits and 120 exclusions, with MSL_P-10 first. The source inventory, annotation and input hashes, and split rules are in [inventory.json](results/source_scan_reproduction/inventory.json). The selected CSV hash matches the G2 run manifest. The later scoring run is reported in [RESULT.md](RESULT.md).
