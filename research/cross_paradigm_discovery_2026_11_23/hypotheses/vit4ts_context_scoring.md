# ViT4TS context-conditioned reference eligibility

**Date:** 2026-11-24  
**Scope:** a component-level ViT4TS adaptation, under the corrected Issue #89 objective. This note does not revise the historical first-round card [`causal_continuous_time.md`](causal_continuous_time.md).  
**Status:** `ADAPTATION_HYPOTHESIS_NOT_READY` — context conditioning is an established method family; this ViT4TS-specific increment has not been tested.

## Decision in one paragraph

There is a plausible, narrow ViT4TS failure mode: one global reference rule can mix distinct normal operating states, while a query may be abnormal only relative to its surrounding context. A cheap candidate is to condition OEWK's reference-window eligibility on a small **query-complement** context descriptor, leaving the CLIP representation and per-reference patch-distance calculation unchanged. This is a predictive context proxy, not a causal method. Current data show no logged operating-mode/intervention covariates, and the nearest tested context variants do not add reliably over OEWK. Treat the idea as an exploratory falsification question, not a selected improvement or causal claim.

## Existing failure evidence and boundaries

- **Baseline definitions must stay separate.** `ORIG` is released ViT4TS behavior; `FIXED` is the alignment-repaired ViT4TS with its median-reference memory (`M0`); `OEWK` is the same fixed pipeline with individual-window matching, `k=3`, and `|i-j|>3`. The paper-11 audit reports `ORIG→FIXED` as a code repair (+0.0235 VUS-PR) and `FIXED→OEWK` as a separate memory change (+0.0681); do not combine them into one gain. [PAPER11 synthesis, §§0–2](../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md#L9-L45)
- **OEWK is a useful but heterogeneous baseline.** The within-UCR sequence-disjoint result was +0.2901 VUS-PR over M0 (73/82 series better), but OEWK only narrowly beat Matrix Profile at the reported confidence level and the source mapping was not source-disjoint. WSD was inconclusive (+0.0203); UCR favored `k=1` over `k=3`. See [P3 result](../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P3_RESULT.md#L8-L40).
- **A nearby context method has already failed as an incremental change.** MM-2 phase-conditioned reference grouping (PCWK/PH) did not reliably add over overlap-excluded kNN: the reviewer reconciliation reports PCWK−AP_k3_ovl on NABU VUS −0.0051 (CI excludes zero), while NABDEV's positive contrast was uncertain. The scope of that result is phase grouping and its tested populations; it does not falsify every signal-derived context descriptor. [MM-R reconciliation](../../vlm4ts_o1_temporal_scale/mm/mmr/MMR_RECONCILIATION.md#L9-L20)
- **External periodic KPI evidence also rejects phase gating as a general increment.** PPM was tested on 12 TELCO KPIs (5-minute grid, 438 windows each; period estimate 288 on 11/12; 147 total labeled events). PPM−OEWK was −0.0164 VUS-PR, 95% CI [−0.0599, +0.0204], 8/4; phase-memory did beat M0 but not OEWK. The data show periodicity and anomaly labels, not operational-mode or causal-driver labels. Raw series and labels are not committed in this repository. [TELCO PPM result](../../vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_RESULT.md#L1-L59) · [pre-run data contract](../../vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_PRERUN.md#L12-L25)
- **Other stopped routes do not cover this exact change.** G2's masked-context B3 scorer failed its synthetic pilot and exposed MSL control; it changed token readout/masking, not reference-window eligibility. Do not revive that scorer under a new name. The earlier CfC/LNN NO_GO is also unrelated to this test.
- **NAB needs special caution.** The Issue #88 handoff reports 34/55 events with exact NAB rule length, 48/55 meeting its length-plus-interior rule, 20/23 labeled series all-clean, and seven excluded-event causes unverified. Its one exposed ±8 core is not event-center ground truth. Any NAB result here must keep the original label evaluation and the Issue #88 qualification together; it cannot define the target event family by itself. [Issue #89 #88 evidence handoff](https://github.com/kuo1234/time-series-research-discovery/issues/89#issuecomment-7104674789)

## Data and context actually available

The evaluated ViT4TS inputs in this line are overwhelmingly **univariate series plus benchmark/source IDs and anomaly labels**. The inspected artifacts expose timestamps or regular sample positions, source/family names, and labels; they do not provide independently logged intervention variables, operating-mode labels, or an identified causal graph. Specific limits:

- UCR P3 stores aggregate/per-series metrics and opaque IDs; the source-file mapping and raw score payloads are outside the repo. It is a single-discord style benchmark with one labeled anomalous interval per sequence, not a labeled operating-regime dataset.
- The TELCO test split has exact regular timestamps, KPI IDs, and binary anomaly labels, but no event-type or intervention metadata in the inspected contract. Its phase-conditioned memory arm has already been tested and did not improve over OEWK.
- The NASA inputs used by the ViT4TS runs are target-channel `timestamp,value` series; other sensor channels/causal parents are not part of the scored per-channel record.
- Yahoo/NAB family labels describe source/benchmark provenance, not the local operating context of each query. Source-ID routing is not evidence of context understanding; the E-HYB review found source/dataset identity to be the only effective router in its tested setup.

Thus a causal treatment-effect or mechanism-invariance claim is unsupported by current metadata. A feature computed from signal history can still be used as a **predictive context descriptor**, but it may encode the anomaly itself, time, scale, or source. Report it as such. Do not call it a cause, intervention, or causal mechanism.

## Candidate change, if a suitable context event family is admitted

**Failure hypothesis:** a query patch can be locally similar to normal patches from other operating states, making an all-reference `k=3` distance too permissive; conversely, unrelated normal-state references can inflate score. A context-conditioned eligibility rule may reduce this mismatch for long contextual events while leaving point-spike behavior unchanged. Existing OEWK already repairs the M0 median prototype, so the remaining expected benefit must be **incremental to OEWK**, not just better than M0.

**Before (`OEWK`):** for each query window `i` and patch column `c`, compare its visual patch feature against candidate positions in every reference window `j` with `|i-j|>3`; take the per-reference minimum distance and then the 3rd order statistic across all eligible reference windows. The existing renderer, encoder, L/M/P fusion, stitching, and alignment stay fixed.

**After (`CTX-OEWK`, proposed only):** for a query at column `c`, map the column back to its exact sample interval `I_c` using the renderer's source-time mapping. Compute a fixed three-number context descriptor `(median, IQR, robust slope)` from the normalized raw samples in that window **outside `I_c`**. Compute the same descriptor for every reference window outside its corresponding `I_c`. From the already OEWK-eligible windows `|i-j|>3`, retain the closest half by standardized L1 context distance (minimum three references; if fewer than six are available, fall back to ordinary OEWK). Then use the unchanged CLIP per-reference distances and the unchanged 3rd order statistic. No phase estimation, labels, learned graph, learned gate, fitted threshold, or training is introduced. This defines a fixed, reversible adaptation; it is not yet supported as beneficial.

For reproducibility, standardize each descriptor coordinate by the median and `1.4826 × MAD` among the already eligible reference windows (use scale 1 when MAD is zero); rank by standardized L1 distance and retain `max(3, ceil(n/2))`, unless `n < 6`, when the ordinary OEWK set is used. Ties break by stable window index. This rule is frozen before labels. It requires the renderer-to-source-time patch mapping; if that mapping cannot be recovered exactly, stop rather than approximate the complement.

The leave-column-out descriptor reduces direct self-inclusion but does not guarantee a normal context: a long event can alter most of the remaining window and then retrieve references from its own abnormal state. This is a central falsifier, not a detail to tune away. Because the proposed complement includes samples on both sides of the query patch, the test is retrospective/offline; it makes no online-causal or real-time availability claim.

## Smallest paired comparison

The intended event family is **operating-regime contextual anomalies**: events whose interpretation depends on a benign operating state that changes expected normal behavior. No current dataset in the inspected repo has annotations that identify this family. TELCO periodic KPI anomalies (12 KPIs, one operator, 147 binary-labeled events) can only serve as a broad falsification set, not as a causal dataset or a confirmed contextual family. Its single source precludes source-level generality; any paired inference is at most KPI-level. It has already been exposed by PPM, so any positive result is `EXPLORATORY` and needs a new source for confirmation. Current metadata do not distinguish which events are context-dependent; if a context-specific family cannot be independently identified, do not describe the aggregate as contextual anomalies.

Run all arms on the same KPI windows, labels, renderer, CLIP checkpoint, metric implementation, and split; pair by KPI and bootstrap at the KPI level (not overlapping windows/events). Keep the causal-EWMA and raw score streams separate. Use VUS-PR as the matched primary metric already used for TELCO; report raw AP and fixed-threshold event hits/false alarms as secondary diagnostics. Do not use `F1-max` as the primary decision.

| Arm | Purpose |
|---|---|
| `ORIG` | Original released pipeline; compatibility check only. |
| `FIXED/M0` | Corrected alignment and median reference; baseline for repair-separated reporting. |
| `OEWK` | Primary incumbent: `k=3`, `|i-j|>3`, all eligible windows. |
| `CTX-OEWK` | Proposed context-complement eligibility; only intended change from OEWK. |
| `RAND-half-OEWK` | Uniform half of the eligible references, same cardinality and k; tests whether fewer references alone explain a change. Freeze RNG seeds before labels. |
| `CTX-only` | Third-nearest distance in the three-number raw context descriptor, without CLIP; tests whether the context feature is just a simple numerical detector. |

Required paired contrasts are `CTX-OEWK−OEWK` (increment), `CTX-OEWK−RAND-half-OEWK` (context-specificity), `CTX-OEWK−FIXED/M0` (total ViT4TS improvement), and `FIXED/M0−ORIG` (code repair, reported separately). Include per-KPI differences and the previously tested `PPM−OEWK` result as prior evidence, not a pooled fourth arm. A positive result over M0 alone is insufficient.

**Event-family extension for a confirmatory claim:** require an independently sourced dataset with event-type or operating-state annotations that distinguish contextual/mechanism-break events from point-visible events. No such source is verified in the current repository. Do not relabel source identity, daily phase, or event length as an operating mode. NAB-only analysis must retain the Issue #88 label-width limitations.

## Cost and access gate

- No training; one frozen CLIP feature extraction per rendered window if token maps are not cached, then the existing OEWK scorer plus a low-dimensional context-distance pass. Additional context work is `O(N²)` comparisons over three descriptor values per series and `O(N)` descriptor memory; the visual retrieval remains the dominant existing cost.
- The previous TELCO run encoded 5,256 windows in 1,758 seconds (about 29 minutes) on its authorized host. Use this only as a runtime reference, not a new-run estimate. New scoring would require the owner to re-provide TELCO raw values/labels; committed artifacts contain summary metrics, not all required inputs or token features. No fresh run is authorized or performed by this note.
- The proposed card should stop at a read-only availability check if the raw series, label contract, and necessary feature caches cannot be accessed. No label re-read, GPU/CLIP run, or source collection is part of this research pass.

## Stop rule and prior-art status

**Stop before model work** if no query-time context source is available beyond dataset ID/labels, if the target events cannot be assigned to a predeclared contextual family, or if raw/token inputs are unavailable. If a paired pilot is later approved, stop the context branch if `CTX-OEWK` fails to beat both OEWK and the cardinality-matched random gate on paired KPI-cluster VUS-PR, if `CTX-only` matches it, if event recall materially drops, or if gains are confined to one KPI/source or arise only against `ORIG`/M0. Do not tune the descriptor or retained fraction on the same labels after a miss.

Generic context-conditioned TSAD is **`PRIOR_ART_SUBSUMED`**. [Context-aware Domain Adaptation for TSAD](https://arxiv.org/abs/2304.07453) (arXiv v1, 2023) jointly samples context for cross-domain anomaly detection. [Anlu](https://arxiv.org/abs/2610.06180) (arXiv v1, 2026-10-05) directly conditions TSAD predictions on reference records that express operating-regime rules, using counterfactual supervision and gated adapters. [ViT4TS/VLM4TS](https://arxiv.org/abs/2506.06836) (arXiv v2; accepted AAAI 2026) already explicitly uses visual context and cross-window references; MuSc and Matrix Profile/MMPAD already cover instance-reference aggregation and exclusion. Therefore this proposal is at most a **known-principle ViT4TS integration**. Under corrected Issue #89 scope that can still be useful if a scoped, paired improvement is verified, but neither novelty nor causal validity is supported now.

[ARES: Locally Adaptive Reconstruction-based Anomaly Scoring](https://arxiv.org/abs/2206.07604) (Goodge et al., ECML PKDD 2022; arXiv:2206.07604 v1, 2022-06-15) is another adjacent collision: it retrofits local-context adaptive scoring over reconstruction error in latent space. It is not the same operation as conditioning ViT4TS reference-window eligibility on a raw signal descriptor, but it prevents a generic claim that post-hoc context-conditioned anomaly scoring is new. The exact ViT4TS integration remains an untested implementation question, not a novelty claim.

## Local evidence map and reading depth

| Repository path (relative to this card) | Depth used | Supports |
|---|---|---|
| `../../paper/PAPER11_THREE_TRACKS_SYNTHESIS.md` | Targeted read, §§0–2 (lines 9–45) | Separates alignment repair (`ORIG→FIXED`) from the memory change (`FIXED→OEWK`). |
| `../../vlm4ts_o1_temporal_scale/mm/p3_holdout_run/P3_RESULT.md` | Targeted read, result/scope (lines 8–40) | UCR/WSD OEWK comparison and source-disjoint limitation. |
| `../../vlm4ts_o1_temporal_scale/mm/mmr/MMR_RECONCILIATION.md` | Targeted read, summary and contrast table (lines 9–20, 76–80) | Phase grouping versus overlap-excluded kNN on NABU/NABDEV. |
| `../../vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_RESULT.md` | Targeted read, full 59-line result | PPM−OEWK result, TELCO population, metric, and data availability. |
| `../../vlm4ts_o1_temporal_scale/ppm/telco/PPM_TELCO_PRERUN.md` | Targeted read, data/method contract (lines 1–51) | Regular grid, binary-label contract, frozen arms, 5,256-window cost. |
| `../../vlm4ts_o1_temporal_scale/ehyb/README.md` | Targeted read, conclusion (line 14) | Dataset identity routing won; label-free regime identification remained unresolved. |
| `../../next_round_2026_11_13/g2/RESULT.md` | Targeted read, decision and result sections (lines 1–58) | G2 masked-context scorer failed its preregistered comparisons; distinct from reference eligibility. |
| `../literature/public_prior_art.md` | Targeted read, direct-collision table and novelty summary | Context/reference-conditioned TSAD and support matching prior art; index is selective, not exhaustive. |

**Disposition:** retain as a conditional, falsifiable component hypothesis; do not promote to a method candidate until context availability, event-family validity, and an incremental signal beyond OEWK and matched simple controls are established. No experiments were performed.
