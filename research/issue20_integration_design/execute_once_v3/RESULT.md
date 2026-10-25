# P07 authorized single confirm result (2026-10-26)

**SCIENTIFIC_EXECUTION_COMPLETE / POINT_MECHANISM_STOP / METHOD_NOT_ACCEPTED / ALL_CONTROL_SAFETY=false**.

The fixed prominence-limited fusion failed its registered spike retention, interval gain, utility and normal-point safety requirements on these held-out artificial realizations. Execution completed without engineering error; this is a scientific STOP, not a timeout or missing-data result. No tuning, fallback, seed replacement, retraining, second confirm or Stage B execution followed.

## Authority and execution

[Review 5644201057](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5644201057) authorized exactly one execute-once continuation from original normal receipt path. Source HEAD f3272d4, evidence HEAD252887f, V3 thirteen source pins/runtime/protocol/model unchanged. The existing normal-only approval and bundle were not rewritten. The original adjacent O_EXCL claim now records this attempt and remains consumed.

24/24 confirm episodes, seeds350000..350023; ten families each, 240 query-family score sets. Six primary and three auxiliary methods use the same labels/common880 mask/calibration. All24 score/label NPZs were sealed and hash-verified before metrics. 1,440 primary +720 auxiliary metric records; shared10,000 stratified paired-bootstrap draws of24 episodes for all ten primary contrasts. Approximate adjusted99.5% intervals are retained, not generalization proof.

| Timing | Seconds |
|---|---:|
| Normal launcher | 80.073978 |
| Execute launcher | 171.774478 |
| Cumulative | 251.848456 |
| Unspent600s budget | 348.151544 |

Four threads; execute hard cap519s after conservative integer truncation of remaining519.926s. Unspent budget gives no further execution authority. No individual forward-call timing was recorded by the frozen runner.

## Spike retention and interval macro

| Method | Spike AP | Spike top1% localization | Spike event recall | Five-interval macro AP |
|---|---:|---:|---:|---:|
| candidate | 0.059740 | 0.041667 | 0.166667 | 0.555550 |
| mean | 0.094619 | 0.125000 | 0.250000 | 0.568143 |
| max | 0.094055 | 0.125000 | 0.250000 | 0.568037 |
| hardgate | 0.052712 | 0.041667 | 0.083333 | 0.551271 |
| fusion_only | 0.091523 | 0.125000 | 0.250000 | 0.572008 |
| local_only | 0.377626 | 0.416667 | 0.458333 | 0.120158 |

Candidate S lost0.317886 spike AP and0.375 top1 localization relative to L; both adjusted intervals lie below their NI margins. Its interval macro improvement over hardgate is only0.004279 (<required0.02), and it trails max and mean.

## All ten registered contrasts

| Contrast | Mean delta | Adjusted99.5% CI | Margin / mean minimum | Decision |
|---|---:|---|---|---|
| point_ap_candidate_minus_local | -0.317886 | [-0.508429, -0.119970] | -0.020000 / NA | FAIL |
| point_top1_candidate_minus_local | -0.375000 | [-0.583333, -0.166667] | -0.050000 / NA | FAIL |
| interval_macro_candidate_minus_max | -0.012487 | [-0.016263, -0.008764] | 0.000000 / 0.020000 | FAIL |
| interval_macro_candidate_minus_mean | -0.012593 | [-0.016054, -0.009147] | 0.000000 / 0.020000 | FAIL |
| interval_macro_candidate_minus_hardgate | 0.004279 | [-0.001582, 0.009822] | 0.000000 / 0.020000 | FAIL |
| level_candidate_minus_fusion_only | -0.014283 | [-0.021064, -0.007463] | -0.020000 / NA | INCONCLUSIVE |
| inversion_candidate_minus_fusion_only | -0.022931 | [-0.036476, -0.009247] | -0.020000 / NA | INCONCLUSIVE |
| frequency_candidate_minus_fusion_only | -0.025427 | [-0.038062, -0.012304] | -0.020000 / NA | INCONCLUSIVE |
| repeated_candidate_minus_fusion_only | -0.011991 | [-0.020979, -0.003072] | -0.020000 / NA | INCONCLUSIVE |
| omission_candidate_minus_fusion_only | -0.007656 | [-0.018264, 0.003109] | -0.020000 / NA | PASS |

Four interval-family S-F NI decisions remain INCONCLUSIVE; omission alone passes NI. Inversion/frequency mean deltas also fall below-.02. They are not reclassified as successful NI from their means or nominal95% intervals. The definite spike/must-beat/utility/safety failures preserve overall STOP precedence.

## Per-family AP, recall and normal-point FPR

| Family | S AP | F AP | S-F AP | S event recall | S normal-point FPR |
|---|---:|---:|---:|---:|---:|
| point | 0.059740 | 0.091523 | -0.031783 | 0.166667 | 0.024128 |
| level | 0.482139 | 0.496422 | -0.014283 | 0.750000 | 0.028625 |
| inversion | 0.613806 | 0.636737 | -0.022931 | 0.958333 | 0.052294 |
| frequency | 0.621537 | 0.646964 | -0.025427 | 0.875000 | 0.037521 |
| repeated | 0.509741 | 0.521731 | -0.011991 | 0.750000 | 0.053623 |
| omission | 0.550528 | 0.558183 | -0.007656 | 0.875000 | 0.028938 |

The anomaly-family normal-point FPR gate fails for inversion, frequency and repeated (>0.03). Point event recall S0.166667 is lower than L0.458333, failing utility. Other interval event recalls exceed0.50, but cannot rescue the failed gate.

## Every normal control

| Control | S alarm fraction / FPR | <=0.03 |
|---|---:|---|
| clean | 0.019413 | True |
| regime | 0.014441 | True |
| unseen_regime | 0.266951 | False |
| drift | 0.414915 | False |

Clean/regime pass, while unseen_regime and drift fail separately. ALL_CONTROL_SAFETY=false; METHOD_NOT_ACCEPTED. No deployment-safety, real-benchmark or cross-domain claim follows.

## Engineering auxiliary controls

These are recorded controls, not substitutes for the three identical-input must-beats. Full per-family nine metrics for all primary and auxiliary methods are in summary.json and metrics.json; per-episode event precision, distances, ranks, midranks and ties remain in metrics.json. NA in aggregate precision/distance means at least one episode lacked a defined value; it is not zero.

| Auxiliary | Spike AP | Spike top1 | Spike event recall | Interval macro AP | Unseen FPR | Drift FPR |
|---|---:|---:|---:|---:|---:|---:|
| legacy_local_hgb | 0.176054 | 0.250000 | 0.291667 | 0.091630 | 0.011222 | 0.006818 |
| legacy_local_global_hgb | 0.012080 | 0.000000 | 0.041667 | 0.425586 | 0.259233 | 0.330634 |
| legacy_continuous_max | 0.198867 | 0.333333 | 0.416667 | 0.492912 | 0.461316 | 0.464536 |

## Identity and evidence

| Artifact | SHA256 |
|---|---|
| source_seal | `279dcd61ed2cfc0328a2a4ec578a863d8d6d853ea348f6aae77aa1ab709f02ff` |
| protocol | `bbcb0c278b6f13e174a3a28c124930a0d8fa9d97e2870754f590cd04ff3f417d` |
| normal_receipt | `4756abf00667c9c28d9b99a7de7bb53ec58756de4c36cc239d262ec5119394b0` |
| normal_parent_receipt | `61a2bc04039a93b861a601026c14196bc7b241a6576349be99a9357a6da39d1d` |
| scores_manifest | `e20c93ed3811dc43bf7dbaaaed29903a2bd5b73d7dafa952d38e4b22a21bdfcd` |
| metrics | `aaed40b35e2ee6d64655f59c75ed06407e7534247f580afcce9aca5e6e51fbd9` |
| bootstrap_indices | `6c2802787d8a1454c4f8c3a39bd14be536b4d3a59db3ef556ae7e0d72f1305fc` |
| execute_parent_receipt | `acae3fab2542312c6d3b196679d1e14e25694854952f84d7c1cdb233d1a0a9b3` |
| approval | `a33d6a12932cab33fbb21c464e48dd9cf4f52e0a169ef32e5411311465fb0ccb` |
| single_use_claim | `514c5c18b5eed78f7893665cafb830b94e25db6dbc1c4e58e0b6bba7fab2ed86` |
| model | `68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483` |

Shared bootstrap raw-index hash: `1faaebca461206532108be17d0d030102b9051a57d46457a95bffe45d8bcc87e`. All13 source hashes remain bound in [original source seal](../P07_IMPLEMENTATION_SOURCE_MANIFEST.json). Each episode NPZ hash is in [scores manifest](run/scores_manifest.json); all reported artifacts are bound in [artifact manifest](artifact_manifest.json). Original normal bundle hashes remain unchanged; its new single-use claim is separately bound above.

[Summary](summary.json), [metrics](run/metrics.json), [verification](verification.json), [launcher](run/execution_receipt.json), [approval](approval.json), [journal](run/phase_journal.jsonl). Verification reread sealed bytes/schema/finite binary arrays/bootstrap strata/shared identity; it did not rerun inference or tune anything.

Both authorized scientific stages are complete and consumed. This fixed P07 mechanism is stopped. PR27 stays Draft, Issue26 open, historical P0.6 TRANSFER_FAIL/REFRAME and all prior negative evidence unchanged. Further research requires a new separately reviewed plan; no new mechanism is proposed or tested here.
