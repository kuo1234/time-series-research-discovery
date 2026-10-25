# H4 CPU attempt2 result

**H4_EXPLORATORY_CPU_RUN_COMPLETE / H4_AVERAGING_HELPS / H4_LOW_NOVELTY. Method-benefit screen FAIL; no method PASS or deployment acceptance.**

2026-10-25 23:02:38–23:02:52 Asia/Taipei. After repair `eabdcc4`, the owner explicitly instructed “直接授權cpu pilot”. Attempt2 used independently reviewed and pushed seal commit `9212fc9c57f29c8c314e240e5250360b79f69846`. The result is committed separately. The original attempt1 technical failure at `06b158f` remains preserved in `f1d3b59` and [H4_CPU_RESULT.md](H4_CPU_RESULT.md).

## Execution and evidence

- kuo CPU-only, existing five A3 caches; four threads; CUDA hidden; outer GNU timeout TERM900s/KILL+10s. Exit0, elapsed13.33s, peak_memory_bytes=1841229824. No timeout occurred.
- Five of five source/cache hashes, geometry/memory, tensor/finite checks and score/parity preflights completed before labels. All25 MEAN stitch comparisons had identical masks and maximum absolute difference0. Only afterward were all five label records read. `labels_read=5`, `new_encodes=0`; no encoder construction/forward, GPU scoring, training, new data or model API call.
- Each allocation independently costs25 coarse +12 references +10 unique views =47 images (1.88x baseline25). Caches are not treated as free deployment encodes. A and B use their own fixed M12; B uses one common memory across its allocations. No cross-A/B causal contrast is made.
- Original claim hash remains `301a30aee487937c4b0f3977291daac0a8eb3b6414e8f2c7f5fceb98f403a8c6`. Attempt2 permanently consumed `h4_cpu_pilot_attempt2_once.claim`; `retry_allowed=false`. Neither claim was removed or reset; there was one attempt2 invocation.
- [Run manifest](results_cpu_pilot_attempt2/run_manifest.json), [no-label preflight](results_cpu_pilot_attempt2/no_label_preflight.json), [complete aggregate and per-series metrics](results_cpu_pilot_attempt2/h4_aggregate.json), [grant](results_cpu_pilot_attempt2/owner_authorization.json), [claim](results_cpu_pilot_attempt2/one_run_claim.json), empty stdout/stderr and exit0 are retained. [Transfer receipt](results_cpu_pilot_attempt2/TRANSFER_SHA256.json) verifies every downloaded byte against remote SHA-256.

Runtime: Python3.12.3, NumPy1.26.4, pandas2.3.3, sklearn1.7.2, Torch2.13.0. Source/cache/current-coarse hashes, source blobs, numeric thresholds, affine parameters, stage timings, selection indices and reference indices remain in the manifests. Historical coarse hash parity remains UNAVAILABLE_IN_H3_INVENTORY. No raw token arrays, scores, timestamps, labels, anomaly coordinates or images are committed.

## A: fixed P5 support and memory, merge mechanism

The primary metric is raw fine-only common-U AP before affine calibration. Every series has positives in U, so all five are evaluable. Shared OWNER-derived affine full-length results are conditional corroboration.

| Series | U /1680 | Positives in U | MEAN fine AP | OWNER fine AP | Difference | MEAN full raw AP | OWNER full raw AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| A3Benchmark-TS2 | 154 | 4 | 0.458333 | 0.359623 | 0.098710 | 0.154702 | 0.129732 |
| A3Benchmark-TS4 | 161 | 3 | 0.352814 | 0.424242 | -0.071429 | 0.189797 | 0.226219 |
| A3Benchmark-TS5 | 161 | 2 | 0.277778 | 0.266667 | 0.011111 | 0.277778 | 0.266667 |
| A3Benchmark-TS13 | 161 | 4 | 0.441667 | 0.325595 | 0.116071 | 0.212022 | 0.160588 |
| A3Benchmark-TS23 | 161 | 5 | 0.470022 | 0.347712 | 0.122309 | 0.198577 | 0.157599 |

Macro fine AP MEAN=0.400123 vs OWNER=0.344768, difference **+0.055355**;4/5 positive, TS4 negative. Leave-TS5-out signed mean=+0.066416 (3/4 positive). Thus the frozen ≥.02 / ≥4-of-5 / same-direction-without-TS5 screen classifies H4_AVERAGING_HELPS. This is an exploratory mechanism screen, not statistical confirmation. The conditional full raw AP difference is+0.018415.

| A arm | Fine-U raw AP macro | Full raw AP macro | EWMA full AP macro | EWMA α=.01 pooled TP/FP/FN | Pooled F1 | Event interval coverage macro |
|---|---:|---:|---:|---|---:|---:|
| COARSE | NOT_APPLICABLE | 0.084928 | 0.083592 | 10/1/38 | 0.338983 | 0.342778 |
| A_OWNER | 0.344768 | 0.188161 | 0.094108 | 15/7/33 | 0.428571 | 0.445556 |
| A_MEAN | 0.400123 | 0.206575 | 0.070300 | 13/10/35 | 0.366197 | 0.401111 |
| A_MAX | 0.458523 | 0.259509 | 0.070800 | 17/7/31 | 0.472222 | 0.492222 |
| A_MIN | 0.370263 | 0.206907 | 0.062040 | 8/8/40 | 0.250000 | 0.229444 |
| A_CENTER | 0.367784 | 0.187670 | 0.067395 | 15/8/33 | 0.422535 | 0.445556 |
| A_RANDOM_OWNER | 0.510154 | 0.287180 | 0.058257 | 15/7/33 | 0.428571 | 0.445556 |

COARSE has no fine-U comparison by design. A alerts use exactly the same per-series coarse-derived numerical threshold within raw/EWMA phase; α=.01 is primary. α=.1/.001, raw-phase alerts, precision/recall, predicted intervals and positive-time fractions are preserved in the complete JSON without oracle alpha selection.

**The MEAN method-benefit screen fails:** EWMA AP0.070300 vs OWNER0.094108 (−0.023809, exceeds the allowed0.02 loss); pooled event F10.366197 vs0.428571 (−0.062374); FP10 exceeds max(1.2×7,7+2)=9. Event interval coverage0.401111 vs0.445556 satisfies the0.05 tolerance, but does not rescue the other failures. CENTER continuation also fails: its raw AP does not improve over the required competitors and its OWNER alert safeguard fails. MAX and RANDOM_OWNER remain fixed diagnostic arms; their higher fine/raw AP does not authorize selecting a winner or changing the method.

## B: allocation and coverage opportunity cost

B is descriptive identity-fusion quality under a common B memory and MEAN operator. It is not an A/B paired causal comparison or formal efficacy gate. All allocations have47-image deployment cost.

| Series | P5 time points /1680 | S10 time points /1680 | Total events | P5 observed events | S10 observed events | S10→P5 fully lost events | Newly observed events | P5 full raw AP | S10 full raw AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A3Benchmark-TS2 | 154 | 280 | 16 | 4 | 8 | 4 | 0 | 0.185423 | 0.357185 |
| A3Benchmark-TS4 | 161 | 280 | 6 | 3 | 4 | 1 | 0 | 0.210840 | 0.166268 |
| A3Benchmark-TS5 | 161 | 280 | 2 | 2 | 2 | 0 | 0 | 0.267857 | 0.600000 |
| A3Benchmark-TS13 | 161 | 280 | 9 | 4 | 6 | 2 | 0 | 0.167322 | 0.221479 |
| A3Benchmark-TS23 | 161 | 280 | 15 | 5 | 8 | 3 | 0 | 0.153032 | 0.169071 |

Across5 series, P5 observes798/8400 time points (9.5%), S10 observes1400/8400 (16.6667%); the net reduction is602 time points; exact gross lost/gained support is reported below. P5 observes18/48 events, S10 observes28/48; P5 fully loses10 S10-observed events, gains0, with0 partial event losses. Thus10/28 (35.71%) of S10-observed events are lost, equal to10/48 (20.83%) of all events. These point events do not establish performance on long events.

| B allocation | Full raw AP macro | EWMA full AP macro | EWMA α=.01 TP/FP/FN | Pooled F1 | Interval coverage macro |
|---|---:|---:|---|---:|---:|
| B_P5 | 0.196895 | 0.065377 | 14/6/34 | 0.411765 | 0.455556 |
| B_S10 | 0.302801 | 0.074617 | 20/15/28 | 0.481928 | 0.573333 |
| B_UNIFORM10 | 0.083103 | 0.087130 | 15/27/33 | 0.333333 | 0.436111 |
| B_RANDOM10 | 0.103274 | 0.084403 | 14/23/34 | 0.329412 | 0.442778 |

Exact pooled time-set counters: intersection=728, union=1470, S10→P5 dropped=672, gained=70; gross lost support is distinct from the net1400−798=602 difference. Per-series masks/hashes and pixel multiplicity are preserved in no_label_preflight.json.

S10 has higher full raw AP in4/5 series and higher macro raw/EWMA AP and primary pooled F1 than P5, with more FP (15 vs6). This is a coverage/selection tradeoff rather than uniform metric dominance. It blocks calling the P5 allocation an O1 method success; B identity-fusion quality remains descriptive.

## TS5 separate and excluded

TS5 has2 events, both observed by P5 and S10. Its fine-U AP difference is+0.011111; full B raw AP P50.267857 vs S100.600000. Its small denominator is preserved, not used to redefine the gate.

| Arm | Leave-TS5-out raw AP macro | EWMA AP macro | EWMA α=.01 TP/FP/FN | Pooled F1 | Interval coverage macro |
|---|---:|---:|---|---:|---:|
| A_MEAN | 0.188775 | 0.063321 | 11/5/35 | 0.354839 | 0.251389 |
| A_OWNER | 0.168534 | 0.101202 | 13/3/33 | 0.419355 | 0.306944 |
| B_P5 | 0.179154 | 0.063039 | 12/4/34 | 0.387097 | 0.319444 |
| B_S10 | 0.228501 | 0.070003 | 18/8/28 | 0.500000 | 0.466667 |

Full JSON includes all other arms and all fixed alphas/phases for the46-event leave-TS5-out denominator. All-five pooled alerts use48 true events across8400 points; four-series alerts use46 events across6720 points. AP is macro over series; pooled event F1 is computed from summed counts. Event interval coverage is macro across series, distinct from pooled positive-point coverage. Orion public-entry counts are non-one-to-one and cannot certify temporal localization.

## Decision and limits

**H4_MECHANISM_OBSERVED_LOW_NOVELTY; METHOD_SCREEN_FAIL / NO_O1_METHOD_SUCCESS.** The sealed primary diagnostic finds averaging helps fine-U ranking relative to OWNER on this repeatedly explored n5, while full-length postprocessing/alert safeguards fail and P5 incurs clear opportunity loss. Existing MEAN/CENTER/OWNER effects do not establish a new method. No new variant, parameter search, extra run or winner selection follows from this result.

NAB Art and AdEx guardrails individually NOT_ASSESSED; A4 and heldout/new-method confirm NOT_ASSESSED. No statistical confirmation or deployment acceptance. Historical H3/S1/S2/FC STOPs remain. PR21 stays Draft and Issue20 stays open. Both permanent claims and both attempts are preserved.

## Result verification

Root checked complete downloaded artifact hashes against remote SHA-256, the original claim hash unchanged, exit0 and all-five completion. An independent read-only reviewer checked the report against saved outputs, recomputed macro AP and pooled TP/FP/FN/F1 from per-series summaries for all fixed phases/alphas, inspected all25 parity checks and shared same-phase numerical thresholds, and found no material issue or raw-private-output disclosure. This review did not rerun scoring, inspect private inputs or independently verify remote preservation. Preparation tests and the amended-seal review remain documented separately; no post-result experiment or runtime patch was performed.
