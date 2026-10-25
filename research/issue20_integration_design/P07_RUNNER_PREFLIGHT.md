# P0.7 runner implementation and preflight handoff

2026-10-25. Responds to [review5643224096](https://github.com/kuo1234/time-series-research-discovery/pull/27#pullrequestreview-5643224096): **IMPLEMENTATION_GO / SCIENTIFIC_EXECUTION_NOT_YET_AUTHORIZED**. This delivery is executable state-machine/statistics code, pure fixture/mock tests and a prepare-only receipt. It is not another method-design iteration, not a scientific run and not permission to run one.

The accepted P07_MAD_REJECT_V2 formulas, distributions, seeds, masks, margins and stop rules in [the protocol](P07_EXECUTION_PROTOCOL.md) are unchanged. Its historical statements that no runner existed describe the reviewed draft snapshot; this implementation now supplies that runner. The old draft manifest remains a historical source identity. [P07_IMPLEMENTATION_SOURCE_MANIFEST.json](P07_IMPLEMENTATION_SOURCE_MANIFEST.json) identifies the new implementation/runtime; it is **not scientific authorization**.

## Delivered code and stages

- [run_p07.py](run_p07.py): empty-directory launcher, bounded parent subprocess and internal-worker watchdog; <=60 seconds for prepare/mock, authorized total scientific budget<=600seconds and <=4threads if later activated. Completion, method ineligibility, malformed outputs and timeout retain distinct states/partial evidence.
- [p07_pipeline.py](p07_pipeline.py): authorization/source/runtime guards; atomic normal caches/context/threshold receipts; validation12 precedes confirm24; every normal check precedes every query; all episode arrays/labels sealed before metrics. Source hashes include every required runtime dependency.
- [p07_backend.py](p07_backend.py): mock backend uses handmade arrays and fake900000/910000 IDs only. Future frozen backend verifies original model bytes before unpickle, retains P06 seven-feature mean/std + signed-log scoring, then applies the separate accepted outer MAD contract. No fit/retrain or bank updates.
- [p07_statistics.py](p07_statistics.py): six primary operators, ten contrasts, shared10,000 stratified paired-bootstrap draws, adjusted99.5% intervals, NI/inconclusive/stop precedence and independent four-control safety. Auxiliary legacy-local-HGB/local+global-HGB/continuous-max controls are recorded separately, not substituted for identical-input must-beats.

Prepare-only checks code/runtime/model **bytes**, plus pure descriptor counts and IDs. It does not unpickle or predict. `normal-eligibility` is explicitly a **scientific forward** stage: it would generate normal reference/calibration arrays, score them with F and assess scale/alarm eligibility. That stage was not executed in this implementation turn. `execute-once` additionally requires a complete verified24-confirm normal receipt, exact caches/contexts/thresholds/source/model/runtime and a separately supplied approval record.

## State and atomicity contract

1. Source/runtime/model mismatch or missing approval is blocked before real backend construction. A source identity file alone cannot authorize forward passes. No valid scientific approval file is created or submitted here.
2. During normal qualification, all completed calibration checks are journaled. Validation failure leaves confirm untouched. After validation succeeds, all24 confirm normal checks are assessed within budget; any scale ineligibility means whole confirmation NOT_GO, with zero query calls and no metrics. There is no scaler fallback, clipped score or episode omission.
3. Query is reachable only after every normal cache/receipt is verified. Numerical/schema/backend errors preserve already completed episode NPZs and a structured failure receipt; no partial AP aggregation. Every score and binary label array is float64/880 or uint8/880 as appropriate, and all9 methods share that mask.
4. All24 score/label files and their hashes form a manifest before metrics. A second full-file/hash/schema pass precedes aggregation. One identical bootstrap index matrix is saved and reused across all10 primary contrasts. Missing/incomplete inputs cannot accidentally GO.
5. Normal and execute stages share the authorized total time budget; execute cannot take another fresh600 seconds after spending the normal budget. The normal source receipt, launcher time and execution receipt are retained. No cost feasibility claim follows from mock speed; real eligibility/inference might time out or find no applicable scale.

Scientific activation records are human-maintained workflow guards, not cryptographic proof of human identity. Directly importing internal Python functions is not a sandbox. The official CLI enforces source/runtime/approval/cost checks and a worker watchdog; current approval scope still forbids invoking its scientific modes.

## Implemented statistical checks

Twenty-four paired episodes must be two per each of12 strata. Tests use fake episode IDs and hand-assigned numbers, not confirm observations. Point AP NI margin-.02 and top1 hit NI margin-.05 are distinct; upper==margin with lower below is INCONCLUSIVE. The three gain contrasts require mean>=.02 and lowerCI>0, not merely NI. All five interval-family S-F NI checks must pass. Control means are checked by family, never averaged across control types; normal-point FPR gates apply to each anomaly family, not to its total alarm fraction containing true positives.

Definite safety/utility/mean/NI failures take precedence over unresolved contrasts; otherwise unresolved proof yields P07_INCONCLUSIVE. A finite zero-delta CI cannot pass an interval gain rule. Discrete/ceiling/degenerate CIs are audited and are not generalization proof. ALL_CONTROL_SAFETY remains independent: narrower mechanism GO with an unsupported-control failure cannot mean complete method/safety acceptance. Per-label stable rank/midrank/ties, point precision, one-to-one alarm-segment precision, event coverage and nearest-alarm distances are retained.

## Only permitted verification commands used now

With fresh output directories and the exact implementation identity file:

```powershell
C:/Python314/python.exe -m pytest tests/test_issue20_p07_statistics.py tests/test_issue20_p07_runner.py tests/test_issue20_p07_contracts.py -q
C:/Python314/python.exe research/issue20_integration_design/run_p07.py --stage prepare-only --model 'C:/trusted/original/heads.pkl' --source-seal research/issue20_integration_design/P07_IMPLEMENTATION_SOURCE_MANIFEST.json --out 'C:/tmp/p07-prepare-empty'
C:/Python314/python.exe research/issue20_integration_design/run_p07.py --stage mock-preflight --out 'C:/tmp/p07-mock-empty'
C:/Python314/python.exe research/issue20_integration_design/run_p07.py --stage mock-preflight --mock-bad-scale --out 'C:/tmp/p07-bad-validation-empty'
C:/Python314/python.exe research/issue20_integration_design/run_p07.py --stage mock-preflight --mock-confirm-bad-scale --out 'C:/tmp/p07-bad-confirm-empty'
```

Original artifact acquisition/hash procedure remains in [REVIEW_RESPONSE.md](REVIEW_RESPONSE.md); hashes are not substituted with a newly fitted model. Published receipt summaries omit bulky mock caches; temporary raw mock arrays are inspectable locally and marked MOCK_ONLY. Published prepare-only receipt verifies only the byte/model identity and environment, **not the actual model's normal eligibility**.

Do not invoke `normal-eligibility` or `execute-once` based on IMPLEMENTATION_GO. They require a separate reviewed approval record binding allowed stages, model/protocol/source identity and cost, and execution additionally binds the normal receipt. A future reviewer should accept the runner/preflight first, then explicitly decide whether to authorize the one bounded scientific attempt. No new training/LoRA/TCN/GPU/VLM/normal-memory experiment is included.

## Workload/cost caveat

At the accepted upper bound:36 normal episodes (12validation+24confirm) ×2 calibration streams plus24confirm ×10 queries = **312 original seven-feature/raw-score calls**; six primary operators and three auxiliary score controls share the same inputs. This is an algorithmic call count, not an empirical real-model speed benchmark. All real-model forwards in that count remain unexecuted here. The600-second limit is a stop cap, not an achieved runtime; no automatic cap expansion is allowed.

## Verification receipts

Final implementation commit: `901873f` (original runner implementation `537ab5e`). [Current V2 prepare-only receipt](preflight/p07_runner/v2/prepare_only/prepare_receipt.json), [mock summary](preflight/p07_runner/v2/mock_preflight_summary.json), and [independent verification](preflight/p07_runner/v2/independent_verification.json).

| Verification | Recorded outcome |
|---|---|
| Root pure fixture/mock suite | **59 passed in15.10seconds** |
| Independent source/fixture review | Prior58tests passed; final same-receipt claim test1passed; no remaining blocking source/preflight finding |
| Model-byte prepare | PREPARED_ONLY,2.454seconds, model_unpickled=false, prediction_called=false |
| Eligible mock | MOCK_ONLY,36normal checks then24fake queries,9arms,1,440primary+720aux metric records;8.447seconds |
| Bad validation mock | SCALE_NOT_ELIGIBLE within MOCK_ONLY;12checks,0queries,no metrics;2.770seconds |
| Bad confirm-calibration mock | SCALE_NOT_ELIGIBLE within MOCK_ONLY;36checks,0queries,no metrics;3.098seconds |
| Source/runtime receipt verification | All13files SHA-match; prepare/mock source identity SHA matches; Python/numpy/scipy/sklearn pins match |

Receipts directly under `preflight/p07_runner/prepare_only` and the top-level mock summary refer to superseded source identity at537ab5e. They are retained as earlier software-only preflight history; **V2** is the final handoff after the execute-once claim was added. Neither run touched scientific model outputs or new validation/confirm data.

The normal receipt is claimed with an O_EXCL file before backend/query access. The claim survives a query error/timeout; using the same receipt with a fresh output directory is refused. This is path-adjacent, so deliberately copying the receipt/cache bundle can create a separate claim location; it is not anti-tamper or cryptographic execution control. No valid scientific authorization was generated in this turn.

The generator's public fixture-only function remains unchanged. The future reviewed backend's private generator-core call is an explicit activation point reachable through the official scientific CLI only after approval/source and all-normal receipt checks. The code is not a sandbox against importing internal functions. Scientific execution still needs the reviewer's separate decision.

These checks establish implementation behavior only, never P07 efficacy. Actual real-model normal-eligibility and600-second feasibility remain **NOT_EXECUTED**. Historical P0.6/P0.5 and stopped Stage B remain unchanged; PR stays Draft, Issue26 open.


## Review 5643522721: V3 integrity patches (2026-10-26)

Status: RUNNER_PREFLIGHT_CONDITIONAL_PASS / NORMAL_ELIGIBILITY_NEXT / CONFIRM_NOT_AUTHORIZED.

- Reconstruct the full 880-bit label mask from validated global half-open event spans and compare every bit over [72,952). Family, coordinate, overlap, count and length checks precede metrics. A one-position shift with the same event count is rejected with TECH_INCOMPLETE and no metrics.
- Check all 12 validation and 24 confirm generator specifications against the frozen phase/seed plan before backend construction or query. Reject unknown phases and non-36-row receipts. Period/severity tampering is tested independently for each phase after rewriting the receipt and its authorization hash.
- Targeted runner suite: **24 passed in 18.76s**. Independent final source review: no blocking findings. Historical V2 59-test result is retained; this round did not repeat the full suite or CLI mock runs.
- [V3 prepare receipt](preflight/p07_runner/v3/prepare_only/prepare_receipt.json): PREPARED_ONLY in 2.830s; all 13 source hashes match; model_unpickled=false, prediction_called=false, scientific_execution=false. V3 supersedes the V2 source identity for future handoff; earlier receipts remain historical evidence. Implementation commit: 1542e3d.

These are integrity checks, not an observed generator defect or efficacy result. Protocol, generator, statistics, frozen model and previous verdicts remain unchanged. Engineering work for this review is complete. A separate approval record is still required for the proposed single normal-eligibility-only run (cumulative <=600s, <=4 threads). This review is not an approval file; no real forward, validation query, confirm, training or GPU run occurred. PR remains Draft; Issue26 remains open.


## Review 5644118130: authorized normal-only result

Single run at frozen f3272d4: **NORMAL_ELIGIBILITY_COMPLETE**, 12+24 normal episodes eligible, query_calls=0, no metrics. Wall80.073978s, cumulative budget remaining519.926022s, four threads. See [raw evidence and result](normal_eligibility_once_v3/RESULT.md), including scales/ties/hashes and the missing per-call timing limitation. Stopped immediately after normal calibration; CONFIRM_NOT_AUTHORIZED. No method efficacy claim or historical verdict change.


## Review 5644201057: single confirm complete / STOP

Authorized execute-once completed24/24 episodes: SCIENTIFIC_EXECUTION_COMPLETE / **POINT_MECHANISM_STOP / METHOD_NOT_ACCEPTED / ALL_CONTROL_SAFETY=false**. 240family sets,1440primary+720aux records, shared10,000 paired stratified draws. Execute171.774478s; normal+execute251.848456s. Spike AP/top1NI, all three interval must-beats, utility and normal-pointFPR gate fail; unseen/drift controls fail. [Full report and sealed evidence](execute_once_v3/RESULT.md). No engineering errors, retry, tuning or Stage B. Single-use claim retained; no further execution authorized.
