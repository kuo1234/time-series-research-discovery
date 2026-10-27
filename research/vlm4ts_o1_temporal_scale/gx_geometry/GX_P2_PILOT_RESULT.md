# GX P2 real label-free pilot — completed

2026-10-27. **Engineering: PASS. Research: REFRAME / GX_UNIDENTIFIABLE / PAD_OOD_RISK.**

Owner directly replied **「授權 pilot 並可以修正與重試」** to the single eligibility/pilot request. This overrides the prior no-new-attempt rule for technical repairs; it does not alter subjects, geometry, M12, thresholds, normalization, no-GT/no-download restrictions or H5's terminal result. Scope-specific owner attestation is recorded separately from independent global dataset-rights adjudication. TS2/TS4 share one Yahoo assessment; NAB/Orion is the second. Historical pending rights record remains in an archive; no old receipt/seal was rewritten.

The implementation allowed at most3 separately claimed attempts for this delivery, each with the original caps and immutable paid ledger. **Only attempt01 ran; it completed successfully, so no repair, retry or additional model run was used.** Authorization and execution source were committed/pushed before launch at **`4736165a067e1068ef645416561e62fccb17c873`**. Analysis added afterward reads the saved scores only.

## Actual execution

| Item | Observed result |
|---|---|
| Host / Python | kuo; existing Phase R venv, Linux/aarch64 Python3.12.3 |
| Model | original hash-pinned CLIP_AD ViT-B-16-plus-240, laion400m_e31, width896/patch16; existing pinned checkpoint only |
| Runtime | target distribution profile MATCH; Torch2.13.0+cu130 / CUDA build13.0; actual CPU RGB/ToTensor admission repeated before claim |
| Image attempts / real forwards | **198 / 198**, all COMPLETE |
| Logical query/M12 pairs | **144**, all COMPLETE |
| Native scoring calls | **288**, separately charged SOURCE/ADAPTER calls, all COMPLETE |
| Native and projected parity | **144/144 PASS; maximum absolute difference0**, epsilon1e-6 unchanged |
| Deadline | every paid callback checked shared900s; required outer GNU TERM900/KILL10 used; terminal COMPLETE, ledger stopped=false |
| Observed file timing | CPU-admission receipt→terminal **77.712s**; excludes earlier pre-claim checks and is not an exact end-to-end timer |
| Inputs | exact existing3 signal-only CSV hashes, whole-series normalized digests and fixed checkpoint bytes checked by sealed admission code |
| Restrictions | **0 GT/image/token-cache reads, training, new downloads or extra seeds/windows**; no input arrays/weights/embeddings exported |

The original consumed claim remains on kuo, byte-for-byte intact; its archived copy SHA256 is `66459ce28ee9f4d586e1387591859f701f43ee93d3fe2e3367374e3becd4b717`. The received six-file artifact archive SHA256 is `0332fccca16f52f7f68238d52ae86244aefe0aa5c220e598f0e750b06c7b8469`. Individual remote/local hashes match. The grant, claim, ledger, CPU/static transform receipts, completed partial-pair snapshot, result and transfer receipt are preserved under `runtime_adapter/evidence/PILOT_ATTEMPT01/`.

## Score and rank findings

Primary query-geometry comparisons hold the M12 rendering fixed and change FULL→PAD or FULL→PARTIAL for each of4 queries and3 reference regimes: **24 paired comparisons per series**. Mean absolute pointwise differences use the **actual intersection of supported source times**, not zero-filled or unaligned canvases. Normalize each comparison by that series' predeclared canonical FULL-query/FULL-M12 **four native query medians' IQR**; the table reports the median of those24 normalized differences.

| Exploratory series | Canonical native IQR | Median paired difference / IQR | Minimum native-query Spearman vs canonical | Minimum top2 Jaccard |
|---|---:|---:|---:|---:|
| A3 TS2 | 0.00527712 | **8.6922** | 0.0 | 0.3333 |
| A3 TS4 | 0.00378939 | **10.5893** | -0.8 | 0.0 |
| NAB art_daily_flatmiddle | 0.07334181 | **0.4435** | 0.8 | 1.0 |

Native-query rank uses the same4 source-window IDs per series across the nine G/M cells, average-tie Spearman and Kendall tau-b; top2 ties break by fixed query ID. These are descriptive ranks, not detection AP/AUC. All three canonical IQRs were nonzero; the smaller Yahoo IQRs amplify normalized values, so raw score-unit differences are also retained. The across72-comparison normalized median7.5458 is supplementary and is not an independent sample size. **None of the3 series meets the frozen ≤0.05-IQR plus unchanged-rank/top2 NO_MECHANISM rule.**

![Native score matrix](GX_P2_PILOT_NATIVE_SCORE_MATRIX.png)

This figure averages native whole-window median scores over the4 queries per series. It is a whole-canvas native diagnostic, distinct from the primary common-time score differences. Each panel has its own color scale. Crossed query/reference rendering changes scores substantially; changing both arms along the matched diagonal behaves differently from holding a mismatched memory fixed. The full3×3 crossing is retained, and48 G/M difference-of-differences plus6 context interactions are computed. None is a universal causal allocation.

## Coverage, controls and interpretation

- **Observed time coverage:** FULL25/28; PAD_CENTER28/28; PARTIAL28/28; PAD_LEFT28/28; PAD_RIGHT**4/28**; COMPOSITE24028/28. Thus FULL-vs-PAD/PARTIAL comparisons use25 common times, while RIGHT comparisons can use only4. These are source harmonic-support limitations; no missing point was converted to a normal score.
- **Position negative control:** every position-versus-geometry comparison intersects center, displaced PAD and alternative geometry on exactly the same source-time support. In **5/24 constructed comparisons**, position MAD is at least geometry MAD; these are not24 independent replicates. The24 records retain counts25/28/4, raw differences and ratios. Position/reference sensitivity and RIGHT's limited support constrain interpretation.
- **Context:** the full2×2 query-context×reference-context subset is analyzed separately, with28 common times and2 queries per series. Its seam intervention changes actual surrounding content; it is **not** a natural full-context baseline. No geometry effect is attributed uniquely to context.
- **Reversal:**6 FULL-only controls compare original and reversed queries on25 common times. Their existence does not identify shape×geometry interaction. With2 queries per series, secondary rank/CKA is NOT_ESTIMABLE; no patches are pooled as independent samples.
- **Reference interaction and matched rendering:** joint/matched changes, query changes at fixed reference, and reference changes at fixed query are kept separate. The reference bank's12 source windows remain fixed across renderings and were never chosen from labels or scores.

Read-only analysis produces **210 paired contrasts,54 interactions,27 four-query rank records**, canonical descriptive median/p95 exceedance counts and **999-draw seed35 whole-series bootstrap** summaries. Bootstrap units are the3 exploratory series, not pixels, tokens, overlapping windows or constructed contrasts. No significance/generalization claim follows from these coarse descriptive intervals. Full results are in `PILOT_ATTEMPT01/paired_analysis.json`; source `runtime_adapter/analyze_pilot.py` refuses incomplete/non-real matrices.

**Assessment:** the fixed model exhibits rendering/reference score sensitivity, with absolute-position and domain-mismatch risks. This supports **REFRAME toward geometry/reference sensitivity**, not an anomaly-detector improvement claim or a unique shape%/rendering% split. `GX_UNIDENTIFIABLE` concerns that causal attribution, not the now-verified engineering parity. No GT was used to assess quality; detection quality remains **NOT_ASSESSED**. ROI feature correspondence was not admitted and full token features were not exported, so ROI drift is NOT_COMPARABLE and full-canvas feature CKA is NOT_ASSESSED; no extra forward was run to fill these diagnostics.

## Verification and disposition

**122 local GX tests passed,1 skipped** (local actual Torch unavailable; actual host CPU and real model parity are separate successful evidence). Algebraic postprocessing tests verify shared-time intersection, missingness, tied/undefined ranks, complete matrix identity, additive-interaction zeros, whole-series denominators and deterministic reproduction. Re-running analysis on the sealed result reproduces its bytes without model calls. Source P0 arithmetic, harmonic idx+1, epsilon, fixed matrix, all H4/H5/provenance receipts and prior seals remain unchanged. A new result seal binds this delivery to the already-pushed execution SHA and raw receipts.

PR36 remains **Draft**, Issue35 **open**. H5 **H5_NO_INCREMENT** remains terminal. The successful pilot is closed; the authorized repair allowance was unused and is not justification for a new seed/matrix/detection experiment.

Data acknowledgement: Yahoo Research A3Benchmark TS2/TS4, under the pinned noncommercial research/attribution/restricted-access terms; NAB `art_daily_flatmiddle` through the existing Orion-derived signal-only input with its preserved provenance and owner-specific permission. No original dataset is redistributed in these artifacts; saved numeric payloads are authorized derived model scores only.
