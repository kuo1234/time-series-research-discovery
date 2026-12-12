# HEADROOM information-state ledger

## Freeze point for HEADROOM-A1

- Amendment commit: `a00ed6d40a77c81e6843e4d4336e5bc187a92f15`
- Commit time: 2026-12-11 13:12:26 +08:00.
- The preregistration amendment states the principal had not seen any HEADROOM numbers.
- This ledger records the execution agent's pre-amendment information and files; it does not imply that the principal saw them.

## Outputs already produced before the amendment

| Output | Location | Produced / state at freeze |
|---|---|---|
| Four initial synthetic regression tests | `stage6/agents/S6_HEADROOM/test_headroom.py` | Passed locally and on lab2 before full scoring. The lab2 test receipt below is timestamped 2026-12-11 13:01:35 +08:00. |
| Three-sequence H0 smoke score files | `~/geo_pilot/headroom_smoke/scores/` | File mtimes 2026-12-11 12:56:57–12:57:01 +08:00. They contain only `H0_x30` and `H0_k3`; no H-R/H-Q/H-RQ scores. |
| Smoke evaluation and H0/GEO G0 parity receipt | `~/geo_pilot/headroom_smoke/metrics/`, `~/geo_pilot/headroom_smoke/headroom_preflight.json` | Metrics 12:57:13–12:57:15; preflight receipt 12:57:21 +08:00; 3/3 smoke parity passed. |
| Synthetic test receipt | `~/geo_pilot/headroom_smoke/unit_tests.log` | File mtime 2026-12-11 13:01:35 +08:00; 4 tests passed at that time. |
| H0-only full parity run | `~/geo_pilot/headroom_h0parity/` | Started about 12:57:38 +08:00. At the amendment commit it had 131/511 completed; the latest pre-commit row was timestamped 13:12:23 +08:00. This is a resumable H0-only intermediate output, not a four-arm analysis. |
| Earlier local report-format fixture | In-memory synthetic data; no report artifact | A first assertion expected a different title token and failed; the assertion was corrected, then report generation passed. No HEADROOM measurements were produced. |

At the A1 freeze point, **no four-arm full run, official full evaluation, full VUS-PR parity result, statistical contrast, event bridge, sham, or HEADROOM report/JSON existed**. The H-RQ implementation already used H-R scores as its H-Q base (including anomalous points and normal points without clean views); no `H-RQ(H0-fallback)` score artifact existed. H0-only outputs remain in their original directory and are not overwritten.

## A1 work after the freeze point

| Output / action | Location | Produced / state |
|---|---|---|
| H0-only full scoring finished | `~/geo_pilot/headroom_h0parity/` | 511/511 at 2026-12-11 13:42:42 +08:00; 0 traceback; RTX A6000, torch 2.13.0. This preserved pre-A1 directory contains no H-R/H-Q/H-RQ scores. |
| H0-only official metric evaluation | `~/geo_pilot/headroom_h0parity/metrics/` | 511/511 completed at 2026-12-11 13:52 +08:00; 0 traceback. Sklearn emitted its expected undefined-precision warning on series with no predicted samples. |
| Full H0/GEO G0 parity preflight (no `--only`) | `~/geo_pilot/headroom_h0parity/headroom_preflight.json` | PASS at 2026-12-11 13:54 +08:00; all 511 series, both x30/k3 point-score arrays exact, and all x30 VUS-PR exact. |
| A1 implementation and synthetic regression suite | `stage6/agents/S6_HEADROOM/` | After the A1 freeze; local `py_compile` passed and 11/11 tests passed by 2026-12-11 13:51 +08:00. The tests include the overlapping-event H-RQ production call path, H-R-sham N/A count, H-Q-sham retention, per-group support aggregation, and a shared-selector event bridge fixture. |
| Pre-A1 runner source snapshot | `~/geo_pilot/headroom_h0parity/source_snapshot_pre_a1/` | Before syncing A1, the seven original H0-pass runner/test files were copied with metadata; no score or metric files were altered. |
| lab2 A1 test environment correction | `stage6/agents/S6_W0/s6_analysis.py` | The initial post-sync pytest collection failed because the lab2 research checkout lacked this shared W2-Q selector module. The failed log is preserved at `~/geo_pilot/headroom_a1_smoke/unit_tests_initial_import_error.log`; the local shared module was synced without modifying S6_GEO or its selector. No A1 score was produced before correction. |
| lab2 A1 synthetic regression suite | `~/geo_pilot/headroom_a1_smoke/unit_tests.log` | `py_compile` passed and 11/11 tests passed at 2026-12-11 13:57 +08:00. |
| Independent A1 three-sequence smoke | `~/geo_pilot/headroom_a1_smoke/` | 3/3 scored and officially evaluated at 2026-12-11 13:58 +08:00; H0/GEO G0 x30/k3 point scores and x30 VUS-PR all exactly equal, preflight PASS. |
| A1 full scoring | `~/geo_pilot/headroom_a1_full/` | Started after both gates passed, at about 2026-12-11 13:59 +08:00; full pool, no `--only`. The local SSH command wrapper hit its 120-second limit, but the remote runner continued without restart. Completed at 2026-12-11 14:54:47 +08:00 with 511/511, 0 traceback, RTX A6000 / torch 2.13.0, peak RSS 5.11 GiB. |
| A1 full official evaluation | `~/geo_pilot/headroom_a1_full/metrics/` | 511/511 completed; `eval_stdout.log` summary reports 511 evaluated in 3308.55 seconds. All 12 arm/readout VUS-PR entries are finite across all series. |
| A1 full H0/GEO G0 parity preflight (no `--only`) | `~/geo_pilot/headroom_a1_full/headroom_preflight.json` | PASS, 511 series; all H0/G0 x30 and k3 point-score arrays exact and all x30 VUS-PR exact. Receipt mtime 2026-12-11 15:50:48 +08:00. |
| A1 full output completeness audit | `~/geo_pilot/headroom_a1_full/` | At 2026-12-11 16:35 +08:00: 511/511 unique DONE run-log rows, score files and metrics; all 12 score arrays per series have expected length and finite values; all sham/reference/Q receipts present. The audit passed with no missing or extra files. |
| A1 analysis first attempt | `~/geo_pilot/headroom_a1_full/analysis_stdout.log` | At 16:38, full calculations and parity check completed and five result CSVs were written, but strict JSON serialization stopped on NaNs in event `first_hit_rank` / candidate-start fields. These are expected N/A values for missed events, which pandas had materialized as NaN. All partial CSVs, parity receipt, and error log were copied unchanged to `partial_analysis_before_jsonfix_20261211/`. Added explicit JSON-null conversion and a regression assertion; local `py_compile` and 11/11 tests pass. This was an analysis serialization issue, not a scoring/data-selection error. |
| A1 JSON-null regression suite | `~/geo_pilot/headroom_a1_smoke/unit_tests_after_jsonfix.log` | lab2 `py_compile` passed and 11/11 tests passed at 2026-12-11 16:46 +08:00, including an assertion that an unhit event's first-hit rank serializes as `null`. |
| A1 JSON-null analysis retry | `~/geo_pilot/headroom_a1_full/` | Completed at 16:47 with strict JSON output and full report/CSV set. Review found pandas' numeric rank/start fields serialized as integral floats (e.g. `1.0`), although values were correct. The entire successful retry output was preserved at `successful_analysis_before_integer_rank_fix_20261211/`; serializer now emits integer rank/start values and a regression assertion checks this. |
| A1 integer-rank regression suite | `~/geo_pilot/headroom_a1_smoke/unit_tests_final.log` | lab2 `py_compile` passed and 11/11 tests passed at 2026-12-11 16:53 +08:00; includes both JSON-null-on-miss and integer rank-on-hit assertions. |
| Final A1 analysis and report | `~/geo_pilot/headroom_a1_full/S6_HEADROOM_REPORT.md`, `S6_HEADROOM_REPORT.json` | Completed 2026-12-11 16:54:24 +08:00 for 511 series / 381 groups. Strict JSON parse passed; 62,548 event/readout rows have null ranks on misses and integer ranks/starts on hits; candidate receipts=4,088; group/series support CSV rows=381/511. Final report and JSON pass the A1 terminology, section, parity, support, and no-gain-ratio checks. |
| A1 CI-aware grading regression and refreshed report receipt | `~/geo_pilot/headroom_a1_smoke/unit_tests_ci_aware_grading.log` | Added a report-level regression: H-R (<.02 point estimate but CI upper ≥.02) must be explicitly “evidence insufficient”; a negative H-Q estimate must say it removed useful information, not that headroom is zero. lab2 `py_compile` passed and 12/12 tests passed at 2026-12-11 17:03:58 +08:00. The report/JSON test receipt is refreshed to this final suite; scores and statistics are unchanged. |

The first synthetic event-candidate fixture used a background score gradient that outranked its event and therefore did not hit; it was corrected to an isolated event, then promoted to a regression fixture. A later helper refactor raised a `NameError` in the synthetic grid path because a removed local variable was still referenced; this was fixed before any A1 scoring. The first lab2 test collection also exposed the missing shared selector dependency described above; after syncing it, lab2 `py_compile` and the full 11-test suite passed. Neither issue was a P5 scoring/data-selection error. The A1 full analysis uses the separate directory `~/geo_pilot/headroom_a1_full/`; all later timestamps and parity results will be appended here.
