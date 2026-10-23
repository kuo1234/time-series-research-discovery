# Route A: source audit and bounded CPU review

**Review date:** 2026-10-24  
**Scope:** Issue 16 Phase 0 only: literature/code audit, artifact audit, and synthetic CPU contract tests. No model, encoder, or actual-case feature evaluation was performed here. No tuning, training, data download, or GPU work was performed.

## Gate

**`A_DATA_AND_NOVELTY_RESEARCHABLE`, narrowly.** The next question can be studied as an alarm-calibrated test of whether a single frozen visual encoding preserves *paired normal co-occurrence evidence* under a fixed compute budget. Temporal/patch alignment itself is established prior art. The proposal must not claim novelty for retaining 14 columns, matching same-position patches, or nearest-normal-patch scoring in isolation. A defensible contribution remains unproven and depends on showing a paired-reference gain over the marginal, shuffled, numeric, global-pool, and two-encode controls at a predeclared normal-alarm budget. If those controls explain the result, stop with `A_NOVELTY_OVERLAP_STOP`.

The HAI candidate is independent of the SWaT cases, but readiness is conditional. The official HAI repository lists HAI 22.04 train1 as 26 hours and test2 as 23 hours with 17 attacks. Per the owner's separate header-only audit, the candidate files are pinned locally (`train1.csv`, 53,190,281 bytes, SHA-256 prefix `633836…`; `test2.csv`, 46,616,720 bytes, prefix `b2ba5…`), totaling 99,807,001 bytes; the labels/attack summary were not used for scoring. The repository says 22.04 row-wise process labels were removed and replaced by version-specific attack targets. The proposed `P1_FT03` / `P1_PIT01` pair therefore needs a technical-manual and attack-scenario crosswalk before any relation interpretation. General attack labels do not establish pair-specific or causal ground truth. Validate timestamp cadence, continuity, missing values, and attack-summary timing against the pinned files before a run. The HAI README's license statements conflict (CC BY-SA 4.0 in the repository license section; CC BY 4.0 in its metadata block); resolve which applies to the dataset before redistribution.

## What the previous eight cases show

The archived attempt-2 artifact is development evidence only. The event IDs below are the frozen J-joint versus I-full gains/losses from `experiments/swat_p2_attempt2/results/metrics.json`; score deltas are positive-case score minus its matched normal score. A positive delta means the attack case ranked above its matched normal in that arm. Every one of these eight attack cases was **below the stored calibration threshold** for all three visual scoring arms, including joint, despite the four relative ranking gains.

| Event ID | Pair | Half | Event duration (s) | Old IoU / eligible | J-joint vs I-full | I-full delta | J-joint delta | I-half delta |
|---:|---|---|---:|---|---|---:|---:|---:|
| 32 | P23 / N23 | later | 401 | 0.559 / yes | gain | -0.000775 | +0.000838 | +0.001113 |
| 26 | P18 / N18 | later | 444 | 0.505 / yes | gain | -0.006308 | +0.025993 | +0.021939 |
| 21 | P13 / N13 | later | 35,900 | 0.006 / no | gain | -0.002121 | +0.030698 | +0.022123 |
| 25 | P17 / N17 | later | 601 | 0.373 / yes | gain | -0.000688 | +0.005806 | +0.005913 |
| 17 | P11 / N11 | early | 697 | 0.321 / yes | loss | +0.000960 | -0.002537 | -0.004575 |
| 20 | P12 / N12 | early | 1,445 | 0.155 / yes | loss | +0.002749 | -0.001888 | -0.000760 |
| 8 | P06 / N06 | early | 721 | 0.311 / yes | loss | +0.003179 | -0.019237 | -0.013604 |
| 30 | P21 / N21 | later | 469 | 0.478 / yes | loss | +0.014162 | -0.017418 | -0.009815 |

All four relative gains occur in the later half; three of four losses are in the earlier half. That is a small, selected, balanced case-control pattern, not evidence of a distribution shift. Event 21 is a 35,900-second event for which the pilot sampled a middle window; it cannot support onset or delay claims. The old-IoU eligibility flag describes the prior case-selection rule, not current event validity. Do not retune on these eight IDs or use the SWaT cohort for confirmation.

The stored thresholds used 20 normal calibration windows per arm. The visual arms I-full, I-half, J-joint, and J-independent each had 0/24 attack cases above their own stored 99th-percentile threshold and 2/24 normal cases above it. Thus the case ranking results do not demonstrate alarm-capable separation, and a 1% false-alarm rate is not established by 20 calibration windows. The balanced 24/24 case-control cohort cannot estimate deployment precision, prevalence, or false alarms per hour.

The quality and cost outcomes stay separate: J-joint had 4 gains and 4 losses against I-full under the frozen matched-case ranking rule; the recorded 0.5242 s versus 1.6976 s arm times are one fixed-order timing observation, not a stable latency estimate. The stored terminal remains `P2_RECOVERY_STOP_UNPROMISING`; this review proposes no rerun or reinterpretation of it.

## Method definition to test, not a novelty claim

For the frozen 224-pixel, vertically stacked two-panel layout and a CLS-free 14×14 ViT token grid, A1 averages each panel's seven token rows independently at each of 14 horizontal columns, then L2-normalizes the descriptors. The descriptor axis is an image-column index. It is **not** a verified mapping to a raw timestamp or an exact 224-point temporal partition.

For query descriptors `q[p,c]` and normal reference descriptors `r[k,p,c]`, with panel `p ∈ {0,1}`, column `c ∈ [0,13]`, and normal reference `k`:

```text
A1 shared-pair score = mean_c min_k mean_p (1 - cosine(q[p,c], r[k,p,c]))
Independent control   = mean_(p,c) min_k (1 - cosine(q[p,c], r[k,p,c]))
Shape-only control    = mean_(p,c) min_(k,j) (1 - cosine(q[p,c], r[k,p,j]))
```

The shared score requires both panels at a column to match the same normal reference row; independent matching allows different normal rows per panel; shape-only matching discards column position. The control that independently matches references at each column remains a marginal control, not a relation score. The implementation and synthetic tests in this review make these contracts explicit. They do not establish that real encoder features preserve the needed information.

Required comparisons are the archived global-pool concept as an offline reference only (do not rerun the SWaT cohort), shared paired score, independent-reference score, unpositioned marginal score, one-panel column permutation, patch-only same-column NN, a simple frozen numeric lag-residual/correlation-change or ARX baseline, and the I-half two-encode information control. Use identical windows and fit/calibration/test supports. No hyperparameter, lag, pair, or threshold selection may inspect the test attack outcomes.

## Prior-art overlap and remaining distinction

| Work | Verified method overlap | Distinction / implication for this proposal |
|---|---|---|
| [ViT4TS / VLM4TS, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39319), full paper [PDF](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280) | ViT4TS makes multi-scale patch features, cross-matches patches against references, maps scores back to time, combines scales, and thresholds a score sequence. Its main method uses a median reference for memory efficiency. It already demonstrates visual patch anomaly scoring beyond global pooled descriptors. | A1's mean pooled columns discard vertical detail and use a paired two-panel normal reference. The comparison must include the original ViT4TS scorer/source protocol where applicable, not present the archived global-pool surrogate as the literature baseline. A1 is not a new patch-alignment principle. |
| [VETime v2, arXiv 2602.16681, revised 2026-10-13](https://arxiv.org/abs/2602.16681), [official code](https://github.com/yyyangcoder/VETime) | Direct overlap: traceable image conversion plus Patch-level Temporal Alignment maps frozen-vision features back to the 1D timeline, then uses learned visual/temporal contrastive fusion. The paper explicitly motivates recovering fine time alignment from coarse visual encoding. | VETime adds a temporal encoder, trainable fusion, and contrastive learning. A1's possible gap is a no-training, one-image-encode, paired-normal alarm score and its cost-controlled mechanism test. This is a narrower experimental setting, not a claim that temporal alignment is new. |
| [P-ALIGN, Scientific Reports, published 2026-03-11](https://www.nature.com/articles/s41598-026-43236-x) | Patching, normal prototypes, spatio-temporal alignment, dynamic relational attention, and contrastive fusion are all present. | Its learned encoder/prototypes and relational model differ from frozen visual descriptors plus paired nearest-normal matching. That architectural distinction alone is not sufficient novelty. No official source-code URL was identified in the paper page inspected. |
| [PaAno, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5991785875cf5eee9c29e2ed7d26d1c0-Abstract-Conference.html), [full paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/5991785875cf5eee9c29e2ed7d26d1c0-Paper-Conference.pdf) | Normal-only temporal patch training, memory-bank nearest-neighbor scoring, and patch-level temporal context overlap with A1's normal-reference scoring and patch granularity. | PaAno learns a 1D CNN embedding and uses temporal patches; A1 would retain a frozen vision encoder and test cross-panel paired co-occurrence under a single-encode budget. PaAno makes a numeric memory baseline mandatory. |
| [CATCH, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2b25c39788e5cf11d3541de433ebf4c0-Abstract-Conference.html), [full paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/2b25c39788e5cf11d3541de433ebf4c0-Paper-Conference.pdf) | Frequency patching and learned, patch-specific channel correlation/masked attention directly cover fine-grained channel-relation anomaly detection. | CATCH is a trained frequency-domain reconstruction method, unlike frozen-image paired normal matching. It raises the bar for claiming relation-aware anomaly scoring generally; A1 must show the constrained no-training/single-encode setting matters empirically. |

### Official source inventory checked

As checked on 2026-10-24, the following public upstream refs and file paths were available. These mutable-branch snapshots identify source locations; the method descriptions above are based on the linked papers. Code-level behavior not inspected in this Phase 0 is not claimed.

| Upstream | inspected ref | Relevant paths |
|---|---|---|
| [ZLHe0/VLM4TS](https://github.com/ZLHe0/VLM4TS) | `8ab8c16414eb2c1a861dfc3e76f458180035a879` | `src/models/vit4ts.py`, `src/models/clip_vision.py`, `src/preprocessing/vision_ts_dataset.py` |
| [yyyangcoder/VETime](https://github.com/yyyangcoder/VETime) | `7b81a7efbae4760eafc438ffe32fa19df8de7465` | `model/VTS_module.py`, `model/VETime.py`, `dataset/pre_image.py` |
| [jinnnju/PaAno](https://github.com/jinnnju/PaAno) | `d4c67116190efa4592dc6a8a157ced0def68b6af` | `model.py`, `train.py`, `main.py` |
| [decisionintelligence/CATCH](https://github.com/decisionintelligence/CATCH) | `3647c69be5eb56649b072596cf89098e689e20c3` | `model.py`, `main.py`, `train.py` |

The VLM4TS ref matches the already recorded project pin. VETime labels its repository NeurIPS 2026 and the arXiv v2 is dated 2026-10-13; its source snapshot was not independently pinned in the paper. P-ALIGN's publisher page was readable for its abstract and method overview, but its linked article page did not expose full text to this audit; no official code link was found there. Broader novelty search was not performed, so `NOVELTY_UNVERIFIED` remains the correct label.

## Independent evaluation proposal and cost ledger

Use the owner's pinned HAI 22.04 train1/test2 files, with no SWaT cases. Freeze the pair only after reading the official technical manual and the relevant attack target/scenario descriptions. The pair may be used to test an operational association; do not call it causal ground truth. Do not inspect test scores or test attack labels during pair, renderer, score, reference, or threshold selection.

Proposed single split, in chronological normal train1 order:

| Use | Normal windows | Rule |
|---|---:|---|
| Fit/reference bank | first 64 | Disjoint 224-point windows; take a fixed 32-row uniform subset for reference scoring. No labels. |
| Scorer-development diagnostic | next 32 | Normal-only pipeline/index diagnostics; no hyperparameter or pair selection. |
| Calibration | next 300 | Non-overlapping normal units; freeze the empirical rank threshold at the 286th order statistic (nominal 5% upper-tail budget), and report the finite-sample/exchangeability limits. This is not a guarantee of 5% operational FAR under serial dependence or drift. |
| Test | complete chronological test2 | Full-window, stride-56 coverage; retain continuity/gap masks. Report event-level recall, event-unit ranking, false alarms/hour on normal intervals, and detection delay only when attack start/end times have reliable alignment. Include intervals/window support and block/event-level uncertainty; no point adjustment or test-tuned F1. |

This consumes 396 unique normal windows for fit, diagnostic, and calibration; the 32 reference rows are a subset, not extra windows. With one A1 image encoding per pair-window, the minimum visual count before test is 396 image-equivalents plus two fixed warmups; test adds one image-equivalent per stride-56 window. I-half adds one extra encoding per window for that arm. Report actual row count, stride window count, encoder forwards, render/pool/reference/NN wall times, memory, and device before comparing costs. A0/global and A1 must share the same source, input image, checkpoint, transform, reference IDs, calibration IDs, and test windows. No wall-clock estimate is defensible before the pinned runtime and number of test rows are recorded.

The primary stopping conditions are:

1. No improvement in event recall/ranking at the frozen 5% normal-window budget over both the global and simple numeric baselines, or no stable paired-reference increment over independent/shuffled controls: stop the relation claim.
2. A1 requires the second encoding or exceeds the matched two-encode control's cost without a predeclared alarm benefit: stop the compression-cost claim.
3. The HAI pair mapping, attack target/timing crosswalk, continuity, calibration sample independence, or license cannot be established: `A_DATA_OR_ALARM_PROTOCOL_BLOCKED`.
4. Any claimed gain appears only in generic patch position scoring, or is explained by same-column marginal discrepancy, numeric residuals, or standard patch-memory scoring: `A_NOVELTY_OVERLAP_STOP`.

No GPU/CLIP/ViT forward, training, actual-feature audit, or data download is authorized by this review. A future feature run needs a separate bounded authorization after source/manual and protocol checks.

## CPU synthetic contract tests

`tools/route_a_columns.py` implements the exact grid-to-column geometry and three reference scores above using NumPy. `tests/test_route_a_columns.py` exercises panel/column indexing, malformed token arrays, shared versus independent reference behavior, within-panel column permutation, the shape-only invariant, and finite/nonzero descriptor checks. These tests use synthetic vectors only and say nothing about real CLIP feature quality, alarm calibration, pair semantics, or actual SWaT/HAI performance.

Command: `PYTHONPATH=. uv run --with numpy --with pytest pytest -q tests/test_route_a_columns.py`  
Result: **7 passed**.

## References

- He, Alnegheimish, Reimherr. *Harnessing Vision-Language Models for Time Series Anomaly Detection*. AAAI 2026. https://doi.org/10.1609/aaai.v40i26.39319
- Yang et al. *VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection*. arXiv:2602.16681v2, 2026-10-13. https://arxiv.org/abs/2602.16681
- Yang et al. *Prototypical contrastive learning with patch-based spatio-temporal alignment for multivariate time series anomaly detection*. Scientific Reports 16, 13165 (2026-03-11). https://doi.org/10.1038/s41598-026-43236-x
- Park, Kang. *PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection*. ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/file/5991785875cf5eee9c29e2ed7d26d1c0-Paper-Conference.pdf
- Wu et al. *CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching*. ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/file/2b25c39788e5cf11d3541de433ebf4c0-Paper-Conference.pdf
- HAI official dataset repository and HAI 22.04 technical manual: https://github.com/icsdataset/hai and https://github.com/icsdataset/hai/blob/master/hai_dataset_technical_details.pdf
