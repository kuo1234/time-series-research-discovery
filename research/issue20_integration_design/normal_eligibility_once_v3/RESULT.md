# P07 single normal-eligibility result (2026-10-26)

Status: **NORMAL_ELIGIBILITY_COMPLETE / CONFIRM_NOT_AUTHORIZED**.

Authority: [review 5644118130](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5644118130). Executed exactly once on trusted local Windows runner at frozen HEAD f3272d44936d228b361d9eddfb2d98e82390c8b8, unchanged V3 source/runtime and model. No training or query stage was run.

12 validation + 24 confirm **normal calibration** episodes eligible; no rejected episode or rejection reason. These are normal reference/scale/alarm streams, not confirm anomaly queries. Four threads; launcher wall time 80.073978s, remaining cumulative 600s budget 519.926022s. This remaining budget does not authorize any further execution.

| Phase / branch | MAD range | r_min rejection bound range | Scale-cal maximum tie fraction range | Alarm-cal maximum tie fraction range |
|---|---:|---:|---:|---:|
| validation/local | 0.051917989 .. 0.45534495 | 0.00029402053 .. 0.0022983729 | 0.017045455 .. 0.27727273 | 0.0125 .. 0.2875 |
| validation/fusion | 0.00013744325 .. 0.00023891475 | 4.0720296e-06 .. 1.4470999e-05 | 0.010227273 .. 0.034090909 | 0.0090909091 .. 0.040909091 |
| confirm/local | 0.035690111 .. 0.4427865 | 0.00018680638 .. 0.0019110235 | 0.0056818182 .. 0.32159091 | 0.0125 .. 0.31022727 |
| confirm/fusion | 0.00013641684 .. 0.00025571416 | 4.0493753e-06 .. 2.4159883e-05 | 0.010227273 .. 0.063636364 | 0.0056818182 .. 0.0375 |

L=local raw channel; F=frozen full HGB head. Every fitted scale 1.4826*MAD exceeded its own bound max(1e-6,1e-3*(q95-q05)); no fallback, clipping, threshold change, seed replacement or retry. Normal streams have no anomaly-family split. Full per-episode scales/ties/thresholds/specs and stream/cache hashes remain in the raw normal receipt.

`query_calls=0`; no metrics.json, scores_manifest.json, query NPZ or execute_once_claim.json exists. All 36 cache hashes and per-row context/threshold/backend-metadata hashes verified. Model was loaded and scored only for authorized normal calibration. No anomaly labels, AP, FPR or CI were computed.

| Identity | SHA256 |
|---|---|
| model_sha256 | `68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483` |
| protocol_sha256 | `bbcb0c278b6f13e174a3a28c124930a0d8fa9d97e2870754f590cd04ff3f417d` |
| source_seal_sha256 | `279dcd61ed2cfc0328a2a4ec578a863d8d6d853ea348f6aae77aa1ab709f02ff` |
| normal_receipt_sha256 | `4756abf00667c9c28d9b99a7de7bb53ec58756de4c36cc239d262ec5119394b0` |

Raw [receipt](run/normal_eligibility_receipt.json), [launcher receipt](run/execution_receipt.json), [approval](approval.json), [summary](summary.json) and [byte manifest](artifact_manifest.json) are retained. The approval permits only normal-eligibility and is consumed by this single attempt.

Recording limitation: the frozen runner logs per-episode checks, per-cache identity and total wall time, but does not store individual forward-call durations. No timing reconstruction is presented as measured call duration; no instrumentation change or repeat run was made.

This outcome establishes normal numerical eligibility only, not method GO or anomaly-detection effectiveness. Further execute-once needs separate authorization within the remaining cumulative budget. Historical P0.6 TRANSFER_FAIL/REFRAME and safety failures are unchanged; Stage B remains stopped, PR27 Draft and Issue26 open.
