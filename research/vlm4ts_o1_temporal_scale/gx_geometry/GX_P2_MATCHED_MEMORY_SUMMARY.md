# GX P2 matched / mismatched reference summary

Source: the completed pilot at `4736165a067e1068ef645416561e62fccb17c873`, sealed in result delivery `006824fe9aec860c27848a521ab37a5ebd231ac1`. This is read-only tabulation of `PILOT_ATTEMPT01/result.json` and `paired_analysis.json`; no model, private GT, token/embedding access or new runtime package.

**Pilot CLOSED / STOP. Engineering PASS; rendering/reference sensitivity confirmed in these3 exploratory series; PAD-as-improvement unsupported; detection quality NOT_ASSESSED; REFRAME.** The unused technical-repair allowance is not permission to rerun the successful pilot. PR36 remains Draft, Issue35 open for review trace; H5_NO_INCREMENT remains terminal.

## Quantities and denominator

- **Native mean**: mean across the4 fixed queries of each original whole-canvas native window-median score, after source fusion/nan_to_num/bilinear/top25% and before GX support masking. These are score units, not AP, accuracy, relative error or detection quality. This matches the existing native matrix figure.
- **Common-time MAD**: for each of those4 queries, mean absolute pointwise score difference from canonical FULL-query/FULL-M12 on the actual intersection of original-time supports; the table reports the median of the4 query MADs. No missing point is filled.
- **Support Q/common**: observed source-time counts per query in the displayed arm / shared times with canonical FULL/FULL. FULL has25/28; PAD and PARTIAL have28/28, so every primary3×3 contrast below has25/28 common times. Reference rendering does not change this query-support count.
- **Rank / top2**: native four-query Spearman with average ties / top2 Jaccard against canonical FULL/FULL; top2 ties use ascending fixed query ID. Rank is a native score diagnostic, not the rank of the common-time MAD. Matching rows change both query and reference rendering; off-diagonal rows expose rendering mismatch.

## A3Benchmark-TS2

| Query | M12 | Native mean | Common-time MAD | Spearman | Top2 Jaccard | Support Q/common |
|---|---|---:|---:|---:|---:|---:|
| FULL | FULL (matched) | 0.04961 | 0.00000 | 1.0 | 1.0000 | 25/25 |
| FULL | PAD (mismatched) | 0.17422 | 0.12407 | 0.8 | 1.0000 | 25/25 |
| FULL | PARTIAL (mismatched) | 0.09004 | 0.04172 | 0.8 | 1.0000 | 25/25 |
| PAD | FULL (mismatched) | 0.13277 | 0.14146 | 0.0 | 0.3333 | 28/25 |
| PAD | PAD (matched) | 0.02217 | 0.00678 | 0.8 | 0.3333 | 28/25 |
| PAD | PARTIAL (mismatched) | 0.08674 | 0.08603 | 0.4 | 0.3333 | 28/25 |
| PARTIAL | FULL (mismatched) | 0.08404 | 0.04149 | 0.2 | 0.3333 | 28/25 |
| PARTIAL | PAD (mismatched) | 0.10586 | 0.08332 | 1.0 | 1.0000 | 28/25 |
| PARTIAL | PARTIAL (matched) | 0.04475 | 0.00575 | 0.4 | 0.3333 | 28/25 |

## A3Benchmark-TS4

| Query | M12 | Native mean | Common-time MAD | Spearman | Top2 Jaccard | Support Q/common |
|---|---|---:|---:|---:|---:|---:|
| FULL | FULL (matched) | 0.06212 | 0.00000 | 1.0 | 1.0000 | 25/25 |
| FULL | PAD (mismatched) | 0.16313 | 0.09887 | 0.0 | 0.3333 | 25/25 |
| FULL | PARTIAL (mismatched) | 0.08653 | 0.02210 | 0.6 | 1.0000 | 25/25 |
| PAD | FULL (mismatched) | 0.11690 | 0.11304 | -0.8 | 0.3333 | 28/25 |
| PAD | PAD (matched) | 0.03492 | 0.01142 | 0.0 | 0.3333 | 28/25 |
| PAD | PARTIAL (mismatched) | 0.08142 | 0.07154 | -0.6 | 0.0000 | 28/25 |
| PARTIAL | FULL (mismatched) | 0.08450 | 0.02908 | 0.4 | 0.3333 | 28/25 |
| PARTIAL | PAD (mismatched) | 0.10250 | 0.06754 | -0.4 | 0.3333 | 28/25 |
| PARTIAL | PARTIAL (matched) | 0.05715 | 0.00634 | 0.0 | 0.3333 | 28/25 |

## art_daily_flatmiddle

| Query | M12 | Native mean | Common-time MAD | Spearman | Top2 Jaccard | Support Q/common |
|---|---|---:|---:|---:|---:|---:|
| FULL | FULL (matched) | 0.10834 | 0.00000 | 1.0 | 1.0000 | 25/25 |
| FULL | PAD (mismatched) | 0.13171 | 0.02464 | 1.0 | 1.0000 | 25/25 |
| FULL | PARTIAL (mismatched) | 0.12240 | 0.01543 | 1.0 | 1.0000 | 25/25 |
| PAD | FULL (mismatched) | 0.10032 | 0.08422 | 0.8 | 1.0000 | 28/25 |
| PAD | PAD (matched) | 0.06594 | 0.03389 | 0.8 | 1.0000 | 28/25 |
| PAD | PARTIAL (mismatched) | 0.08491 | 0.06700 | 0.8 | 1.0000 | 28/25 |
| PARTIAL | FULL (mismatched) | 0.12393 | 0.04391 | 1.0 | 1.0000 | 28/25 |
| PARTIAL | PAD (mismatched) | 0.11580 | 0.03498 | 1.0 | 1.0000 | 28/25 |
| PARTIAL | PARTIAL (matched) | 0.10437 | 0.02382 | 1.0 | 1.0000 | 28/25 |

## Decision-relevant matched / mismatched comparison

All entries are median4-query **raw common-time MAD**, from FULL/FULL to the named arm; every comparison uses25 shared original times. They are not accuracy improvements.

| Unit | PAD/FULL | PAD/PAD matched | PARTIAL/FULL | PARTIAL/PARTIAL matched |
|---|---:|---:|---:|---:|
| A3Benchmark-TS2 | 0.14146 | 0.00678 | 0.04149 | 0.00575 |
| A3Benchmark-TS4 | 0.11304 | 0.01142 | 0.02908 | 0.00634 |
| art_daily_flatmiddle | 0.08422 | 0.03389 | 0.04391 | 0.02382 |

Applying the same renderer to query and M12 brings the score scale closer to canonical FULL/FULL in these comparisons. This supports query/reference consistency as a major conditional score driver, not PAD as a detector improvement or evidence that stretching is intrinsically defective. PAD/PAD native Spearman remains0.8/0.0/0.8 for TS2/TS4/NAB, with Yahoo top2 Jaccard1/3: matched score scale does not guarantee preserved ordering.

The earlier normalized query-only MAD medians8.69/10.59/0.44 use canonical IQRs0.00527712/0.00378939/0.07334181 from only4 native query medians per series. The small Yahoo denominators enlarge that normalized scale; the raw-score table above must accompany it. Neither normalized values nor this table identifies a causal percentage.

## Qualifications and research disposition

- Nseries=3, Nqueries=4 per series. The210 contrasts and54 interactions are repeated constructed comparisons, not264 independent samples. The999-draw whole-series bootstrap is descriptive only.
- Secondary coverage differs: PAD_LEFT28/28, PAD_RIGHT4/28, COMPOSITE24028/28. A RIGHT comparison cannot be presented as a full28-point effect; the existing position-versus-geometry analysis explicitly intersects support. Position sometimes rivals geometry (5/24 constructed comparisons), and context contains artificial seams.
- FULL-only reversal cannot identify shape×geometry interaction. No GT/AP/F1/false-positive assessment was performed. ROI feature correspondence was not admitted and feature CKA remains NOT_ASSESSED; no extra GPU run is justified to fill optional diagnostics.
- Thesis framing: reliability and query/reference consistency of rendered reference memory are a hypothesis, not a validated method. Same-renderer M12 alone is a straightforward domain-consistency control. A future method would first need a distinct falsifiable mechanism, adjacent prior-work checks and a smallest counterexample on existing outputs; no new experiment or literature-research round is started by this summary.

Review source: [independent GX P2 review](https://github.com/kuo1234/time-series-research-discovery/issues/35#issuecomment-6436404866). Existing [pilot result](GX_P2_PILOT_RESULT.md), raw receipts and seals remain byte-for-byte unchanged. Data acknowledgement and owner-specific usage restrictions remain as recorded in that result; no source series is redistributed here.
