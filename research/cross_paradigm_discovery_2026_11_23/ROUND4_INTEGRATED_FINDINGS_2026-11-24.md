# Issue #89 — round 4 integrated findings

**Date:** 2026-11-24
**Shared branch:** `research/cross-paradigm-discovery-2026-11-23` → Draft PR #90
**State:** `EXPLORATORY_EVIDENCE_RECORDED / NO_METHOD_CANDIDATE_READY`

This note integrates the three work tracks, the ViT4TS prior-art audit, and the selected deep reads from the user's local paper shelf. It distinguishes observed evidence from proposed combinations. No benchmark labels or result arrays were opened in Tracks A or C. Track B used only deterministic synthetic waveforms and a frozen encoder; its six-window comparisons are descriptive, not inferential.

## Decisions by track

| Track | Finding | Decision and boundary |
|---|---|---|
| **A — source gate** | `CONFIRM_SOURCE_UNAVAILABLE` | No unexposed source with a complete evaluator contract passed. A4/NABU remain read under the existing protocol; PSM exposure, lineage, and evaluator details remain unknown; CESNET-TimeSeries24 lacks released anomaly ground truth for this pilot. No data were downloaded, and no labels, scores, or 2×2 results were inspected or produced. Keep the alignment × offline smoother pilot design-only. See [source-gate memo](experiments/track_a_label_blind_source_gate_2026_11_24.md). |
| **B — ViT4TS correspondence** | `ORDERED_MATCHING_SCOPED_NO_GO` | V1 was inconclusive due to stimulus aliasing. The post-hoc V2 correction removed the alias but did not clear the paired gain, benign-control no-harm, or transport-capacity gates. OT/monotone-path was correctly not run. This rejects only the tested lag-band increment under this synthetic setup; it does not reject every temporal-order signal. See the [prior-art audit](reviews/track_b_prior_art_audit_2026_11_24.md) and [V2 result](experiments/track_b_ordered_matching_2026_11_24/v2/V2_RESULT.md). |
| **C — training rationale** | `TRAINING_NOT_JUSTIFIED` | PR #82 tested frozen-feature supervised readout probes; it did not train CLIP, adapters, or LoRA. Current evidence does not identify a weight-specific bottleneck. This is not evidence that training is useless. See [training decision memo](reviews/track_c_clip_training_decision_2026_11_24.md). |

## What the ViT4TS audit changes

The pinned `few_shot` implementation is a coordinate-wise median memory followed by universal nearest-neighbor matching over all P-grid tokens. It permits many query tokens to select the same reference token and discards a monotone temporal path. `row_wise=True` fixes the vertical image row but still searches every time column. The paper's reference constructions and the pinned implementation must not be conflated. Track B therefore held per-window reference windows and cross-window lower-median aggregation fixed when comparing universal and lag-centred bands; memory representation remained a separate factor.

The ViT4TS paper motivates unrestricted cross-patch matching partly by benign seasonal and trend variation, so a position constraint must demonstrate an increment without increasing phase/period false alarms. Track B's V2 result did not meet that bar. Its reference-token collision share was only 0.0185 against a prewritten 0.10 capacity threshold; a transport-capacity intervention was therefore not warranted. See the [official ViT4TS paper](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280), [pinned implementation](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py), and the full [Track B result artifacts](experiments/track_b_ordered_matching_2026_11_24/README.md).

## Proposed combinations to investigate

These are hypotheses derived from the paper mechanisms and ViT4TS's actual scoring pipeline. None is a novelty or performance claim. The local [deep-read synthesis](literature/DEEP_READ_SYNTHESIS.md), [ViT4TS integration scout](literature/deep_read_broad_integration_scout.md), and [reading log](literature/local_library_reading_log.csv) contain sources and depth limits.

### 1. Calibrated cross-scale residual with overlap-view support — best next design hypothesis

ViT4TS already produces P/M/L maps and obtains up to four overlapping render views per timestamp, then fuses scores with a fixed arithmetic mean and averages overlaps. Treat these as nested measurements of the same event rather than independent scores:

1. Calibrate P, M, and L scores separately using a disjoint normal calibration block, preserving each scale's local ranking.
2. Define a fine-scale excess channel, for example `E_P(t) = max(0, q_P(t) - max(q_M(t), q_L(t)))`, so a narrow point-like response is not diluted by smooth coarse maps.
3. Estimate cross-view support from the same timestamp's overlapping windows. Use it to distinguish a repeatable local detail from a one-render edge/phase artifact; do not multiply scores by a view count.
4. Compare the existing LMP average, calibrated P-only, calibrated LMP, fine-scale excess, and excess gated by overlap support at one frozen normal false-alarm operating point.

**Why this combination is interesting:** multi-scale feature fusion is already in ViT4TS, while overlap stitching is also already present. The untested interaction is whether calibrated disagreement across scales, confirmed across distinct render phases, recovers fine anomalies while suppressing view-specific artifacts. This adapts nested measurements and repeatability ideas to a concrete ViT4TS map readout without changing the encoder.

**Risks and stop rule:** score calibration can create threshold gains without better anomaly ranking; adjacent views are correlated; point events can occur in only one view; and pixel occupancy/renderer changes can mimic scale disagreement. Stop if the gain disappears under event-level localization or matched P-only/LMP controls, or if the threshold must be tuned on anomaly labels. Requires an eligible source with point/event labels and a frozen renderer. It is a design proposal only; no such data currently pass Track A.

### 2. Separate appearance novelty from order inconsistency — retain as a research question, not the current matcher

The feature-set and action-alignment papers suggest separating local motif familiarity from sequence arrangement. In ViT4TS terms, keep the current universal patch novelty map as an appearance channel, then derive a separately calibrated temporal-transition or reference-index-order residual. A global phase offset should be factored out before measuring order inconsistency.

V2 found that simply restricting universal NN to a lag-centred ±1-column band did not improve the reordered-motif event scores (recall 1.00, non-event FPR 0.397, IoU 0.280 in both arms) and increased benign alert fractions at the shared threshold. This makes a hard correspondence constraint a poor next step. If revisited, test an additive diagnostic channel based on the *sequence of unrestricted match indices* while leaving the original local score intact; require it to reduce false positives at equal recall on a new, predeclared stimulus family. Do not run OT or a monotone path until evidence shows a real many-to-one capacity or order-path failure.

TA2N's two-stage action alignment supplies a mechanism analogy, not TSAD evidence. SetFeat supports matching feature sets in few-shot image recognition, but not time-series anomaly gains. These limits are recorded in the [Track B paper audit](reviews/track_b_prior_art_audit_2026_11_24.md).

### 3. Reference disagreement as an uncertainty channel

For the same ViT4TS query, score against each clean normal reference window before cross-window aggregation. Separate the lower-median local distance from the dispersion and rank stability across reference windows. A high distance with stable reference support suggests a consistent local novelty; an isolated high distance that changes sharply with one exemplar may indicate memory contamination or an unstable prototype. Test this as a score reliability diagnostic before using it to reweight alerts.

The diagnostic must be compared with the pinned coordinate-median memory at equal reference budget, random equal-size banks, and leave-one-window-out stability. It must preserve chronological source splits and exclude the query window from its references. Generic support reliability and set matching are prior art; only a measured ViT4TS-specific improvement could justify continuing.

## Reading and provenance boundary

- The local shelf contains 959 indexed assets. This round deep-read two selected PDFs, TA2N and SetFeat, and integrated them with primary ViT4TS/code reads and existing notes. The remaining library was not comprehensively read; archives were not extracted.
- TA2N is a two-stage action-alignment network for few-shot action recognition. Its sequence-alignment concept motivates phase-aware decomposition, but its task and labels do not establish TSAD validity.
- SetFeat matches feature sets for few-shot image classification. Its unordered-set mechanism motivates separating local appearance from temporal order; it does not validate temporal correspondence for ViT4TS.
- The reading log records the exact PDF paths and review depth. Do not describe the 959-item shelf as fully reviewed.

## Next decision gate

1. Keep Track A's pilot design-only until a clean source, access/exposure history, label semantics, channel rule, and evaluator contract are documented.
2. Do not restart training. Reopen only if a frozen-weight failure survives renderer, patch span, layer/readout, memory, matching, and numerical controls, and evidence localizes a failure that weight updates could address.
3. Do not continue V2 into OT/path. The next literature-derived candidate to design is the cross-scale residual × overlap-view support interaction; first obtain an eligible source and preregister a small event-level comparison with calibration-only thresholds.
4. Keep `METHOD_CANDIDATE_READY: none`. No benchmark improvement or method novelty has been established in this round.
