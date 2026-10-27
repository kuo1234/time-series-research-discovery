# H5 Recovery CPU Pilot — terminal H5_NO_INCREMENT

2026-10-26. Owner instruction:「直接進入一次正式的 Recovery CPU Pilot」. Exactly one newly authorized cached-CPU recovery attempt ran on `kuo` (`spark-3994`), immutable pushed commit `8df7f11be90bd0b418b4448c313d2be10e663b98`. Protocol SHA256 `886bbf4864bb507836d4bac2d9e37d506273cf1318b411355cee742e780aa43e`; recovery seal SHA256 `ea2e462fa9877866a814967ed80f6583d65d46a28db4e04f79534fe04e44418e`.

**Decision: H5_NO_INCREMENT; STOP this authorization.** Exit4 is the protocol domain-stop exit, not a technical failure. The batch produced one B verification action but zero pair-VERIFIED components. Three fine-added intervals existed, so the missing verified component was the failing global increment condition. AP/F1/FP, quality comparisons, causal benefit and novelty remain `NOT_ASSESSED`.

## Execution and numerical recovery

Started UTC `2026-10-26T03:17:04.916461+00:00` (Taipei11:17:04). Elapsed233.052s, peak memory1,838,305,280bytes. Four CPU threads, `CUDA_VISIBLE_DEVICES=""`, outer GNU timeout TERM900s/KILL+10s. No timeout or retry. Fixed A3 TS2/4/5/13/23 only; labels_read0, label_series_accessed=[], new_encodes0. NAB/A4/confirmation remain `NOT_ASSESSED`.

All five source/geometry/M12 checks, cache checks, scoring/policy preflights and 23-arm bundle validations passed. Each series completed80 paid scorer invocations; all400 parity records passed all seven source map/vector/time barriers, maximum recorded absolute delta0.0. Unique view counts are per-series execution unions across policies, not a replacement for paid-query accounting.

All400 records report raw finite counts224/225 for both large and mid,225/225 for patch, with exact expected finite support and dtype. Diagnostic valid-column counts were216/240 for large/mid and240/240 for patch; common projected diagnostic support was25 or26 time points per invocation. Only aggregate counts/digests are saved. These are newly observed recovery aggregates; they do not retrospectively establish coordinates or values in the original failed view58.

## Fixed global prelabel gate

| A3 series | B verify actions | B anchor J components | B pair-VERIFIED components | B fine-added intervals | Unique executed views | Per-series prelabel status |
|---|---:|---:|---:|---:|---:|---|
| TS2 | 0 | 8 | 0 | 1 | 43 | H5_NO_ACTION_FOR_SERIES |
| TS4 | 1 | 19 | 0 | 1 | 44 | PASS |
| TS5 | 0 | 27 | 0 | 0 | 42 | H5_NO_ACTION_FOR_SERIES |
| TS13 | 0 | 29 | 0 | 0 | 40 | H5_NO_ACTION_FOR_SERIES |
| TS23 | 0 | 25 | 0 | 1 | 41 | H5_NO_ACTION_FOR_SERIES |
| Total | 1 | 108 | 0 | 3 | 210 | H5_NO_INCREMENT |

TS4 B chose a verification in round9 and a new anchor in round10; its one verification action did not produce a pair-VERIFIED component. Other four series had no B verification action. TS4 per-series PASS means its action/comparability checks passed; it is not global mechanism or quality success. Each series checked23 arms,138 alert masks and22 coverage masks; this is prelabel structural validation, not quality evaluation. q-only admission was0 in every B result.

The saved no-label preflight and terminal summary record the exact fixed gate. The run stopped before label-module import and post-barrier evaluation. There is no `h5_aggregate.json`; no empty quality result was fabricated. Fine-added intervals are prelabel alert differences, not evidence of true positives or improved detection. The same five A3 remain exploratory; this is not independent confirmation. Do not rename the result H5_NO_ACTION for the whole batch, H5_TECH_BLOCKED, or a measured AP/F1 gain/loss.

## Permanent claims and complete evidence

Recovery grant ID `owner-chat-2026-10-26-h5-recovery-8df7f11-single-cpu-pilot` uses `o1-h5-numerics-recovery-authorization-v1`. New permanent claim `/home/p76141495/vlm4ts_phase_r/h5_cpu_numerics_recovery_once.claim` remains consumed with `H5_NO_INCREMENT`, retry_allowed=false; snapshot SHA256 `da6b0fead43670c62d5c4a4befa23720da74779606d10776c7c3405337e9df6d`.

[Saved recovery artifacts](results_cpu_recovery/TRANSFER_SHA256.json): complete run_manifest, byte-identical terminal_stop, no_label_preflight, independent owner grant, permanent claim snapshot, stdout/stderr (empty), exit4. All eight downloaded files match remote SHA256 byte-for-byte. No raw tokens, branch maps, labels or per-point score arrays were exported; fixed query/reference indices and permitted numeric summaries remain in the sealed runner metadata.

Original H5 claim SHA256 remains `414b09032a796c7a16988c181e08ae98ddc612c838ccb0deace0738c8649d701`; H4 attempt1 `301a30aee487937c4b0f3977291daac0a8eb3b6414e8f2c7f5fceb98f403a8c6` and attempt2 `72af074c8d15d13050155b5eda97cfde4e42ec7a177cf550f14a37044781d6f0` were verified unchanged remotely after execution. Original H5 failure remains preserved separately under `results_cpu_kill`; source/protocol/seals unchanged. No source repair, threshold change, additional probe, private scoring retry or label access followed the stop. PR21 stays Draft and Issue20 open.

Independent read-only result review: no material findings. Reviewer verified all eight local artifact hashes/byte counts against the transfer receipt, all400×7 parity checks, per-series/global counts, grant/source bindings, three source seals and unchanged original failure artifacts. Remote claim preservation was assessed from the saved receipt; no second SSH/scoring/label access was performed by the reviewer.
