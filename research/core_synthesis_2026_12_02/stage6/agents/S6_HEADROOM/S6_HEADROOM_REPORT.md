# S6_HEADROOM_REPORT：標籤知情的可修補性診斷

**狀態：A1 全量計分與分析完成。** 這是使用標籤的描述性診斷，不是部署方法或因果分解；A1 前已產生的輸出及資訊狀態如下，細節見 `INFO_STATE_LEDGER.md`。

## 摘要

- 資料：511 條／381 組；H0 x30 組等權 VUS-PR = **+0.6062**。
- H0/GEO G0 全量逐序列 VUS-PR 精確相同：**511/511**；x30 點分數逐點相同：511/511。
- H0/GEO G0 preflight：**PASS**（511 條）。合成回歸測試：12 passed in 2.11s。
- 三個分級只依全體 x30 VUS-PR 點估計套用 .02／.05 界線；不作因果歸因或部署推論。

## A1 前資訊狀態與既有輸出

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

## 方法

- 零樣本、不訓練；P5 511 條／381 組；H0 為 PCW_x30 / `lab.readout` / 官方 `evaluate_one`。
- H-R 移除 H0 局部合法參考中與標註異常重疊的參考；少於 3 個剩餘參考時回退 H0。這同時改變參考數、參考分布與正常支援，既有 PCW 幾何不變，異常仍可能影響位置均值與 covariance。
- H-Q 只以完全不含異常點的覆蓋視窗拼接正常點；無 clean view 時維持 H0，異常點維持 H0。此操作不保證消除 halo，也不保證逐點降低分數。
- H-RQ 先套用 H-R，再用 H-R 視窗讀出拼接；正常點無 clean view 和異常點均維持 H-R。重疊合成 fixture 已逐點驗證。
- H-R-sham 對非異常重疊參考隨機移除相同數量；H-Q-sham 在 H-Q 改寫點隨機移除相同數量的覆蓋視窗且至少保留一個。root seed=20261211；H-R-sham 不適用 query 另行計數。
- 四個主臂的事件橋接呼叫 W2-Q 共用 `fixed_candidate_budget`：240 點視窗、60 stride、120 點 NMS、1% 候選預算；未另寫候選/NMS selector。

## x30 VUS-PR 指定操作差值

| 對比 | 分層 | 組數 | 操作臂 | H0 | 差 | 組級 bootstrap 95% CI |
|---|---|---:|---:|---:|---:|---:|
| H-R − H0 | ALL | 381 | +0.6255 | +0.6062 | +0.0193 | [+0.0091, +0.0296] |
| H-R − H0 | UCR | 29 | +0.6010 | +0.6012 | -0.0002 | [-0.0030, +0.0023] |
| H-R − H0 | MULTI | 313 | +0.6134 | +0.5955 | +0.0179 | [+0.0067, +0.0291] |
| H-R − H0 | NONUCR | 41 | +0.7421 | +0.6991 | +0.0430 | [+0.0024, +0.0943] |
| H-Q − H0 | ALL | 381 | +0.6052 | +0.6062 | -0.0010 | [-0.0051, +0.0020] |
| H-Q − H0 | UCR | 29 | +0.6031 | +0.6012 | +0.0019 | [-0.0083, +0.0141] |
| H-Q − H0 | MULTI | 313 | +0.5941 | +0.5955 | -0.0014 | [-0.0062, +0.0019] |
| H-Q − H0 | NONUCR | 41 | +0.7002 | +0.6991 | +0.0011 | [-0.0028, +0.0047] |
| H-RQ − H0 | ALL | 381 | +0.6267 | +0.6062 | +0.0206 | [+0.0100, +0.0311] |
| H-RQ − H0 | UCR | 29 | +0.6040 | +0.6012 | +0.0028 | [-0.0079, +0.0153] |
| H-RQ − H0 | MULTI | 313 | +0.6147 | +0.5955 | +0.0192 | [+0.0075, +0.0305] |
| H-RQ − H0 | NONUCR | 41 | +0.7420 | +0.6991 | +0.0430 | [+0.0020, +0.0946] |
| 交互作用 | ALL | 381 | — | — | +0.0022 | [-0.0008, +0.0063] |
| 交互作用 | UCR | 29 | — | — | +0.0011 | [-0.0003, +0.0027] |
| 交互作用 | MULTI | 313 | — | — | +0.0027 | [-0.0009, +0.0076] |
| 交互作用 | NONUCR | 41 | — | — | -0.0011 | [-0.0024, +0.0000] |

### §4 全體點估計分級與解讀

| 指定操作 | 點估計 | 依 A1 的解讀 |
|---|---:|---|
| headroom_R | +0.0193 | < .02：點估計小，但 95% CI 上界 ≥ .02，依 A1 判為「證據不足」；不能據此說機制不重要。 |
| headroom_Q | -0.0010 | < .02：點估計小且為負，表示這項指定操作移除了有用資訊；不表示可修補性為零。 |
| headroom_RQ | +0.0206 | .02–.05：有潛在的改善空間；是否值得投入，取決於 CI、適用支援、sham 與自然錯誤組成；不代表已有可部署的增量。 |

## 次要指標與分層

完整 x30/k3 × ALL/UCR/MULTI/NONUCR 各臂水準與組級差值在 JSON；`coverage_long` 是 GEO 相容的長事件點覆蓋，不是下方 NMS 事件召回。

| 指標 | 讀出 | 分層 | H0 | H-R | H-Q | H-RQ |
|---|---|---|---:|---:|---:|---:|
| VUS-PR | x30 | ALL | +0.6062 | +0.6255 | +0.6052 | +0.6267 |
| VUS-PR | x30 | UCR | +0.6012 | +0.6010 | +0.6031 | +0.6040 |
| VUS-PR | x30 | MULTI | +0.5955 | +0.6134 | +0.5941 | +0.6147 |
| VUS-PR | x30 | NONUCR | +0.6991 | +0.7421 | +0.7002 | +0.7420 |
| VUS-PR | k3 | ALL | +0.5401 | +0.5987 | +0.5403 | +0.6008 |
| VUS-PR | k3 | UCR | +0.6783 | +0.6745 | +0.6792 | +0.6749 |
| VUS-PR | k3 | MULTI | +0.5136 | +0.5791 | +0.5141 | +0.5820 |
| VUS-PR | k3 | NONUCR | +0.6547 | +0.7012 | +0.6539 | +0.6991 |
| AP | x30 | ALL | +0.3747 | +0.4042 | +0.3762 | +0.4070 |
| AP | x30 | UCR | +0.6209 | +0.6215 | +0.6251 | +0.6261 |
| AP | x30 | MULTI | +0.3150 | +0.3455 | +0.3162 | +0.3481 |
| AP | x30 | NONUCR | +0.6778 | +0.7190 | +0.6813 | +0.7216 |
| AP | k3 | ALL | +0.3156 | +0.3966 | +0.3177 | +0.3994 |
| AP | k3 | UCR | +0.7225 | +0.7202 | +0.7261 | +0.7225 |
| AP | k3 | MULTI | +0.2427 | +0.3345 | +0.2450 | +0.3378 |
| AP | k3 | NONUCR | +0.6069 | +0.6605 | +0.6088 | +0.6609 |
| recall1pct | x30 | ALL | +0.4741 | +0.5183 | +0.4714 | +0.5159 |
| recall1pct | x30 | UCR | +0.9104 | +0.9161 | +0.9104 | +0.9161 |
| recall1pct | x30 | MULTI | +0.3777 | +0.4291 | +0.3744 | +0.4262 |
| recall1pct | x30 | NONUCR | +0.9146 | +0.9268 | +0.9146 | +0.9268 |
| recall1pct | k3 | ALL | +0.4247 | +0.5079 | +0.4234 | +0.5082 |
| recall1pct | k3 | UCR | +0.9276 | +0.9305 | +0.9276 | +0.9305 |
| recall1pct | k3 | MULTI | +0.3189 | +0.4197 | +0.3178 | +0.4200 |
| recall1pct | k3 | NONUCR | +0.8902 | +0.8902 | +0.8902 | +0.8902 |
| coverage_long | x30 | ALL | +0.3309 | +0.3369 | +0.3318 | +0.3377 |
| coverage_long | x30 | UCR | +0.6278 | +0.6272 | +0.6301 | +0.6303 |
| coverage_long | x30 | MULTI | +0.2428 | +0.2520 | +0.2431 | +0.2520 |
| coverage_long | x30 | NONUCR | +0.2385 | +0.2434 | +0.2393 | +0.2439 |
| coverage_long | k3 | ALL | +0.3280 | +0.3447 | +0.3300 | +0.3463 |
| coverage_long | k3 | UCR | +0.6895 | +0.6887 | +0.6942 | +0.6921 |
| coverage_long | k3 | MULTI | +0.2289 | +0.2519 | +0.2299 | +0.2518 |
| coverage_long | k3 | NONUCR | +0.1960 | +0.2142 | +0.1991 | +0.2178 |

| VUS-PR 分層軸 | 類別 | 組數 | H-R−H0 | H-Q−H0 | H-RQ−H0 | 交互作用 |
|---|---|---:|---:|---:|---:|---:|
| event_count_bin | 1 | 53 | +0.0213 | +0.0020 | +0.0228 | -0.0004 |
| event_count_bin | 2-5 | 152 | +0.0302 | -0.0026 | +0.0334 | +0.0059 |
| event_count_bin | >5 | 180 | +0.0093 | -0.0003 | +0.0089 | -0.0002 |
| event_length_bin | long | 229 | +0.0471 | +0.0025 | +0.0509 | +0.0013 |
| event_length_bin | middle | 0 | — | — | — | — |
| event_length_bin | short | 154 | -0.0222 | -0.0060 | -0.0247 | +0.0036 |

事件長度三分位切點：q1=1.0、q2=1.0 點。

## Sham 對比（描述性）

| 差值 | 分層 | 組數 | 差 | 組級 bootstrap 95% CI |
|---|---|---:|---:|---:|
| H-Q_minus_H-Q-sham_k3 | ALL | 381 | +0.0372 | [+0.0311, +0.0437] |
| H-Q_minus_H-Q-sham_k3 | UCR | 29 | +0.0279 | [+0.0094, +0.0508] |
| H-Q_minus_H-Q-sham_k3 | MULTI | 313 | +0.0368 | [+0.0300, +0.0440] |
| H-Q_minus_H-Q-sham_k3 | NONUCR | 41 | +0.0507 | [+0.0288, +0.0769] |
| H-Q_minus_H-Q-sham_x30 | ALL | 381 | +0.0307 | [+0.0253, +0.0363] |
| H-Q_minus_H-Q-sham_x30 | UCR | 29 | +0.0236 | [+0.0055, +0.0463] |
| H-Q_minus_H-Q-sham_x30 | MULTI | 313 | +0.0298 | [+0.0242, +0.0356] |
| H-Q_minus_H-Q-sham_x30 | NONUCR | 41 | +0.0445 | [+0.0241, +0.0698] |
| H-R_minus_H-R-sham_k3 | ALL | 381 | +0.0907 | [+0.0658, +0.1158] |
| H-R_minus_H-R-sham_k3 | UCR | 29 | +0.0013 | [-0.0027, +0.0065] |
| H-R_minus_H-R-sham_k3 | MULTI | 313 | +0.0982 | [+0.0701, +0.1271] |
| H-R_minus_H-R-sham_k3 | NONUCR | 41 | +0.0916 | [+0.0214, +0.1738] |
| H-R_minus_H-R-sham_x30 | ALL | 381 | +0.0475 | [+0.0328, +0.0628] |
| H-R_minus_H-R-sham_x30 | UCR | 29 | -0.0002 | [-0.0037, +0.0028] |
| H-R_minus_H-R-sham_x30 | MULTI | 313 | +0.0498 | [+0.0337, +0.0671] |
| H-R_minus_H-R-sham_x30 | NONUCR | 41 | +0.0606 | [+0.0109, +0.1238] |

## 支援量：全體與各層

每組每臂的 n 與計數完整列於 JSON `support.by_group` 及 `S6_HEADROOM_A1_SUPPORT_BY_GROUP.csv`。

| 分層 | 臂 | 組 n | 序列 n | Query / 指定分母 | 摘要支援量 |
|---|---|---:|---:|---:|---|
| ALL | H0 | 381 | 511 | 101998 | 事件=31274；正常點=6054902 |
| ALL | H-R | 381 | 511 | 101998 | 原合法參考=30861822 (均/query 302.57)；移除=3193483 (均/query 31.31)；剩餘=27668339 (均/query 271.26)；x30 聚合數=8786924 (均/query 86.15)；回退=7136 (7.00%)；受影響事件/正常點=31226/6052189 |
| ALL | H-RQ reference base | 381 | 511 | 101998 | 原合法參考=30861822 (均/query 302.57)；移除=3193483 (均/query 31.31)；剩餘=27668339 (均/query 271.26)；x30 聚合數=8786924 (均/query 86.15)；回退=7136 (7.00%)；受影響事件/正常點=31226/6052189 |
| ALL | H-R-sham | 381 | 511 | 101998 | N/A=9098；可用=92900；回退=0 (0.00%) |
| ALL | H-Q x30 | 381 | 511 | 6054902 | 改寫=395952 (6.54%)；無 clean view=540867 (8.93%)；事件±240 改寫=395952/998140 (39.67%)；無 clean=540867 (54.19%) |
| ALL | H-RQ x30 | 381 | 511 | 6054902 | 改寫=395952 (6.54%)；無 clean view=540867 (8.93%)；事件±240 改寫=395952/998140 (39.67%)；無 clean=540867 (54.19%) |
| ALL | H-Q-sham x30 | 381 | 511 | 395952 | sham 改寫=395952 |
| UCR | H0 | 29 | 147 | 44279 | 事件=148；正常點=2663442 |
| UCR | H-R | 29 | 147 | 44279 | 原合法參考=14254617 (均/query 321.93)；移除=206443 (均/query 4.66)；剩餘=14048174 (均/query 317.26)；x30 聚合數=4229110 (均/query 95.51)；回退=0 (0.00%)；受影響事件/正常點=116/2661919 |
| UCR | H-RQ reference base | 29 | 147 | 44279 | 原合法參考=14254617 (均/query 321.93)；移除=206443 (均/query 4.66)；剩餘=14048174 (均/query 317.26)；x30 聚合數=4229110 (均/query 95.51)；回退=0 (0.00%)；受影響事件/正常點=116/2661919 |
| UCR | H-R-sham | 29 | 147 | 44279 | N/A=0；可用=44279；回退=0 (0.00%) |
| UCR | H-Q x30 | 29 | 147 | 2663442 | 改寫=53280 (2.00%)；無 clean view=7927 (0.30%)；事件±240 改寫=53280/71040 (75.00%)；無 clean=7927 (11.16%) |
| UCR | H-RQ x30 | 29 | 147 | 2663442 | 改寫=53280 (2.00%)；無 clean view=7927 (0.30%)；事件±240 改寫=53280/71040 (75.00%)；無 clean=7927 (11.16%) |
| UCR | H-Q-sham x30 | 29 | 147 | 53280 | sham 改寫=53280 |
| MULTI | H0 | 313 | 323 | 51529 | 事件=31068；正常點=3023815 |
| MULTI | H-R | 313 | 323 | 51529 | 原合法參考=15070289 (均/query 292.46)；移除=2930116 (均/query 56.86)；剩餘=12140173 (均/query 235.60)；x30 聚合數=4111379 (均/query 79.79)；回退=7133 (13.84%)；受影響事件/正常點=31065/3023548 |
| MULTI | H-RQ reference base | 313 | 323 | 51529 | 原合法參考=15070289 (均/query 292.46)；移除=2930116 (均/query 56.86)；剩餘=12140173 (均/query 235.60)；x30 聚合數=4111379 (均/query 79.79)；回退=7133 (13.84%)；受影響事件/正常點=31065/3023548 |
| MULTI | H-R-sham | 313 | 323 | 51529 | N/A=9091；可用=42438；回退=0 (0.00%) |
| MULTI | H-Q x30 | 313 | 323 | 3023815 | 改寫=325752 (10.77%)；無 clean view=529482 (17.51%)；事件±240 改寫=325752/903778 (36.04%)；無 clean=529482 (58.59%) |
| MULTI | H-RQ x30 | 313 | 323 | 3023815 | 改寫=325752 (10.77%)；無 clean view=529482 (17.51%)；事件±240 改寫=325752/903778 (36.04%)；無 clean=529482 (58.59%) |
| MULTI | H-Q-sham x30 | 313 | 323 | 325752 | sham 改寫=325752 |
| NONUCR | H0 | 41 | 41 | 6190 | 事件=58；正常點=367645 |
| NONUCR | H-R | 41 | 41 | 6190 | 原合法參考=1536916 (均/query 248.29)；移除=56924 (均/query 9.20)；剩餘=1479992 (均/query 239.09)；x30 聚合數=446435 (均/query 72.12)；回退=3 (0.05%)；受影響事件/正常點=45/366722 |
| NONUCR | H-RQ reference base | 41 | 41 | 6190 | 原合法參考=1536916 (均/query 248.29)；移除=56924 (均/query 9.20)；剩餘=1479992 (均/query 239.09)；x30 聚合數=446435 (均/query 72.12)；回退=3 (0.05%)；受影響事件/正常點=45/366722 |
| NONUCR | H-R-sham | 41 | 41 | 6190 | N/A=7；可用=6183；回退=0 (0.00%) |
| NONUCR | H-Q x30 | 41 | 41 | 367645 | 改寫=16920 (4.60%)；無 clean view=3458 (0.94%)；事件±240 改寫=16920/23322 (72.55%)；無 clean=3458 (14.83%) |
| NONUCR | H-RQ x30 | 41 | 41 | 367645 | 改寫=16920 (4.60%)；無 clean view=3458 (0.94%)；事件±240 改寫=16920/23322 (72.55%)；無 clean=3458 (14.83%) |
| NONUCR | H-Q-sham x30 | 41 | 41 | 16920 | sham 改寫=16920 |

## 事件級橋接：固定 1% 候選預算與 NMS

首個命中 rank 是 NMS 後選中候選的序位；事件內 coverage 是所選候選覆蓋點的聯集比例。重複候選消耗量以候選交集長度總和減去聯集點數計。逐事件 rank、命中/漏失、coverage、重複候選與錯誤族均列於 `S6_HEADROOM_A1_EVENTS.csv`。
組等權摘要先算序列內事件率／事件數，再在組內平均，最後組等權；逐事件明細保留原始 n。

| 讀出 | 臂 | 組等權命中率 | 救回：組等權事件數／比率 | 新漏失：組等權事件數／比率 |
|---|---|---:|---:|---:|
| x30 | H0 | +0.4825 | — / — | — / — |
| x30 | H-R | +0.4911 | +0.4915 / +0.0991 | +0.3782 / +0.1248 |
| x30 | H-Q | +0.4535 | +0.2145 / +0.0639 | +0.2844 / +0.1098 |
| x30 | H-RQ | +0.4591 | +0.5032 / +0.1107 | +0.4905 / +0.1844 |
| k3 | H0 | +0.4534 | — / — | — / — |
| k3 | H-R | +0.4666 | +0.8296 / +0.1427 | +0.5670 / +0.2173 |
| k3 | H-Q | +0.4324 | +0.2226 / +0.0598 | +0.2320 / +0.1152 |
| k3 | H-RQ | +0.4392 | +0.7685 / +0.1364 | +0.5914 / +0.2565 |

### H0 漏失的五個互斥錯誤族

| 讀出 | 錯誤族 | 事件數 | 組等權事件數／族內比率 |
|---|---|---:|---:|
| x30 | Q_can_rescue | 49 | +0.1504 / +0.0480 |
| x30 | R_can_rescue | 158 | +0.4915 / +0.0991 |
| x30 | budget_or_NMS_failure | 242 | +0.6537 / +0.1523 |
| x30 | no_local_separable_signal | 28630 | +90.9875 / +0.6862 |
| x30 | only_RQ_can_rescue | 23 | +0.0716 / +0.0143 |
| k3 | Q_can_rescue | 51 | +0.1408 / +0.0458 |
| k3 | R_can_rescue | 270 | +0.8296 / +0.1427 |
| k3 | budget_or_NMS_failure | 281 | +0.8022 / +0.1343 |
| k3 | no_local_separable_signal | 28465 | +89.3302 / +0.6668 |
| k3 | only_RQ_can_rescue | 26 | +0.0823 / +0.0104 |

### H0 偽陽性正常點：事件 ±240 點內外

| 讀出 | 正常點 FP | 事件 ±240 內 n (%) | 事件 ±240 外 n (%) |
|---|---:|---:|---:|
| x30 | 35409 | 19361 (54.68%) | 16048 (45.32%) |
| k3 | 38244 | 21628 (56.55%) | 16616 (43.45%) |

### H0 漏失錯誤族分層

按序列事件數（1、2–5、>5）、全池事件長度三分位，以及事件所重疊 query 視窗在參考遮罩後、回退前的 H-R 平均剩餘參考數三分位分層；逐格事件 n 與組等權族內比率如下。

| 讀出 | 軸 | 類別 | 錯誤族 | 事件 n | 組等權比例 |
|---|---|---|---|---:|---:|
| x30 | event_count_bin | 1 | Q_can_rescue | 1 | +0.0077 |
| x30 | event_count_bin | 1 | R_can_rescue | 0 | +0.0000 |
| x30 | event_count_bin | 1 | budget_or_NMS_failure | 24 | +0.6256 |
| x30 | event_count_bin | 1 | no_local_separable_signal | 10 | +0.3667 |
| x30 | event_count_bin | 1 | only_RQ_can_rescue | 0 | +0.0000 |
| x30 | event_count_bin | 2-5 | Q_can_rescue | 14 | +0.0847 |
| x30 | event_count_bin | 2-5 | R_can_rescue | 21 | +0.1022 |
| x30 | event_count_bin | 2-5 | budget_or_NMS_failure | 32 | +0.1769 |
| x30 | event_count_bin | 2-5 | no_local_separable_signal | 148 | +0.6225 |
| x30 | event_count_bin | 2-5 | only_RQ_can_rescue | 3 | +0.0138 |
| x30 | event_count_bin | >5 | Q_can_rescue | 34 | +0.0261 |
| x30 | event_count_bin | >5 | R_can_rescue | 137 | +0.1060 |
| x30 | event_count_bin | >5 | budget_or_NMS_failure | 186 | +0.1007 |
| x30 | event_count_bin | >5 | no_local_separable_signal | 28472 | +0.7517 |
| x30 | event_count_bin | >5 | only_RQ_can_rescue | 20 | +0.0156 |
| x30 | event_length_tercile | long | Q_can_rescue | 29 | +0.0523 |
| x30 | event_length_tercile | long | R_can_rescue | 99 | +0.1212 |
| x30 | event_length_tercile | long | budget_or_NMS_failure | 175 | +0.2276 |
| x30 | event_length_tercile | long | no_local_separable_signal | 3465 | +0.5808 |
| x30 | event_length_tercile | long | only_RQ_can_rescue | 19 | +0.0181 |
| x30 | event_length_tercile | short | Q_can_rescue | 20 | +0.0307 |
| x30 | event_length_tercile | short | R_can_rescue | 59 | +0.0486 |
| x30 | event_length_tercile | short | budget_or_NMS_failure | 67 | +0.0293 |
| x30 | event_length_tercile | short | no_local_separable_signal | 25165 | +0.8855 |
| x30 | event_length_tercile | short | only_RQ_can_rescue | 4 | +0.0059 |
| x30 | hr_remaining_reference_tercile | high | Q_can_rescue | 49 | +0.0541 |
| x30 | hr_remaining_reference_tercile | high | R_can_rescue | 158 | +0.1117 |
| x30 | hr_remaining_reference_tercile | high | budget_or_NMS_failure | 177 | +0.1703 |
| x30 | hr_remaining_reference_tercile | high | no_local_separable_signal | 1120 | +0.6478 |
| x30 | hr_remaining_reference_tercile | high | only_RQ_can_rescue | 23 | +0.0161 |
| x30 | hr_remaining_reference_tercile | low | Q_can_rescue | 0 | +0.0000 |
| x30 | hr_remaining_reference_tercile | low | R_can_rescue | 0 | +0.0000 |
| x30 | hr_remaining_reference_tercile | low | budget_or_NMS_failure | 65 | +0.0195 |
| x30 | hr_remaining_reference_tercile | low | no_local_separable_signal | 27510 | +0.9805 |
| x30 | hr_remaining_reference_tercile | low | only_RQ_can_rescue | 0 | +0.0000 |
| k3 | event_count_bin | 1 | Q_can_rescue | 2 | +0.0556 |
| k3 | event_count_bin | 1 | R_can_rescue | 0 | +0.0000 |
| k3 | event_count_bin | 1 | budget_or_NMS_failure | 18 | +0.5972 |
| k3 | event_count_bin | 1 | no_local_separable_signal | 6 | +0.3472 |
| k3 | event_count_bin | 1 | only_RQ_can_rescue | 0 | +0.0000 |
| k3 | event_count_bin | 2-5 | Q_can_rescue | 13 | +0.0761 |
| k3 | event_count_bin | 2-5 | R_can_rescue | 34 | +0.1229 |
| k3 | event_count_bin | 2-5 | budget_or_NMS_failure | 42 | +0.2274 |
| k3 | event_count_bin | 2-5 | no_local_separable_signal | 150 | +0.5737 |
| k3 | event_count_bin | 2-5 | only_RQ_can_rescue | 0 | +0.0000 |
| k3 | event_count_bin | >5 | Q_can_rescue | 36 | +0.0237 |
| k3 | event_count_bin | >5 | R_can_rescue | 236 | +0.1676 |
| k3 | event_count_bin | >5 | budget_or_NMS_failure | 221 | +0.0372 |
| k3 | event_count_bin | >5 | no_local_separable_signal | 28309 | +0.7532 |
| k3 | event_count_bin | >5 | only_RQ_can_rescue | 26 | +0.0183 |
| k3 | event_length_tercile | long | Q_can_rescue | 26 | +0.0448 |
| k3 | event_length_tercile | long | R_can_rescue | 194 | +0.1798 |
| k3 | event_length_tercile | long | budget_or_NMS_failure | 148 | +0.1994 |
| k3 | event_length_tercile | long | no_local_separable_signal | 3439 | +0.5613 |
| k3 | event_length_tercile | long | only_RQ_can_rescue | 23 | +0.0147 |
| k3 | event_length_tercile | short | Q_can_rescue | 25 | +0.0354 |
| k3 | event_length_tercile | short | R_can_rescue | 76 | +0.0598 |
| k3 | event_length_tercile | short | budget_or_NMS_failure | 133 | +0.0341 |
| k3 | event_length_tercile | short | no_local_separable_signal | 25026 | +0.8684 |
| k3 | event_length_tercile | short | only_RQ_can_rescue | 3 | +0.0023 |
| k3 | hr_remaining_reference_tercile | high | Q_can_rescue | 51 | +0.0515 |
| k3 | hr_remaining_reference_tercile | high | R_can_rescue | 270 | +0.1605 |
| k3 | hr_remaining_reference_tercile | high | budget_or_NMS_failure | 128 | +0.1500 |
| k3 | hr_remaining_reference_tercile | high | no_local_separable_signal | 1133 | +0.6264 |
| k3 | hr_remaining_reference_tercile | high | only_RQ_can_rescue | 26 | +0.0117 |
| k3 | hr_remaining_reference_tercile | low | Q_can_rescue | 0 | +0.0000 |
| k3 | hr_remaining_reference_tercile | low | R_can_rescue | 0 | +0.0000 |
| k3 | hr_remaining_reference_tercile | low | budget_or_NMS_failure | 153 | +0.0082 |
| k3 | hr_remaining_reference_tercile | low | no_local_separable_signal | 27332 | +0.9918 |
| k3 | hr_remaining_reference_tercile | low | only_RQ_can_rescue | 0 | +0.0000 |

## GEO 絕對差值

- GEO x30 VUS-PR G1−G0：**-0.0461**。僅並列絕對差值，不計與 H-R 的比例；不並列 W2-Q。

## 執行紀錄與限制

- A1 全量重算 511 條；執行時間 2026-12-11T05:59:47Z 至 2026-12-11T06:54:45Z；裝置 NVIDIA RTX A6000 / torch 2.13.0+cu130。
- 前置 H0 parity pass 511 條；牆鐘 2504.180268317461 秒。
- A1 encode/grid GPU 秒數 502.9/680.9；含 parity pass 共 1005.7/1070.1；峰值 GPU/RSS 1.89/5.11 GiB。
- 組級 bootstrap：序列先在組內平均，組等權；10,000 次、seed=202712111101、percentile 95% CI；未作多重比較校正。
- H-R/Q/RQ 皆是標籤知情的特權操作；差值不等同機制因果分解或可部署改善。
- 未 commit／push。

完整結果：`S6_HEADROOM_REPORT.json`；逐序列、逐組支援量、逐事件橋接：`results/H_headroom_per_series.csv`、`results/S6_HEADROOM_A1_SUPPORT_BY_GROUP.csv`、`results/S6_HEADROOM_A1_EVENTS.csv`。
