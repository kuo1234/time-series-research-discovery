# S7-A4 評估端實作報告（實作者：Claude Sonnet 5.5；待 GPT luna 交叉審查）

寫於 2026-12-10。**只讀 `S7_P1`**：實作與測試期間 `S7_P1` 全部 27 個檔案的 SHA-256、mtime、檔案清單在前後完全相同（含 `__pycache__`；所有新程式都設 `sys.dont_write_bytecode`）。沒有同步任何東西到遠端、沒有在遠端執行、沒有讀取任何真實的候選指標、沒有 commit／push。

## 1. 檔案

| 檔案 | 用途 |
|---|---|
| `s7_a4_lock.py` | 評估鎖：`EvaluationLock`（預設關閉）、解鎖檔驗證、`GatedMetric`（唯一能呼叫官方指標的包裝）、append-only `Ledger`、`tree_sha256` |
| `s7_a4_eval.py` | 核心：store loader、主要候選白名單、指標預檢、共同失敗 mask、R→T→H 巢狀選擇、OOF、全池 final、H1 新准入、R×T7 交互作用表、Eva 343 表、敏感度、描述性機制指標、parity 檢查、輸出 |
| `run_s7_a4_eval.py` | CLI 入口（取代舊 `run_s7_phase1.py` 的評估路徑）：`--mode b0-only`（預設）、`--mode phase1`（需解鎖檔）、`--print-fingerprints` |
| `synth_store.py` | 合成 point-score store 建構器：用 `S7_P1` 真實寫入函式（`_write_point_score`、`append_expert_point_scores`），所以磁碟格式與真實 store 相同（48 個視覺臂＋H1/H2＋288 融合臂＝338；無 H2 時 193） |
| `test_s7_a4_synthetic.py` | 59 個合成測試（CPU、全隨機資料） |
| `S7_A4_AMENDMENT_DRAFT.md` | 規格不清之處的修正案草稿（未改 `PREREG_S7.md`） |

## 2. 測試結果

```
cd stage7/agents/S7_A4
PYTHONDONTWRITEBYTECODE=1 python3 -B -W error::ResourceWarning -m unittest test_s7_a4_synthetic
Ran 59 tests in 75s — OK
```
環境：Python 3.14.6、numpy 2.5.3、scipy 1.18.1、pandas 3.1.1（本機；沒有 stumpy，也不需要）。

要求的四項測試與對應：

| 要求 | 測試 | 做法 |
|---|---|---|
| (a) 改外折標籤只改評分 | `OuterFoldIsolationTests.test_changing_a_test_folds_labels_changes_scores_not_that_folds_selection` | 把折 4 全部序列的事件平移 → 該折 `selection_audit`（含各候選 Δ、CI、分層、bootstrap seed）**位元級相同**；OOF 的 B0／combo 分數改變；對照組：其他折的 audit 確實隨之改變（證明測試有檢出力） |
| (b) H1 閘門關閉 no-op | `H1GateOffTests`（6 個） | 閘門關閉序列：`store.expert()` 回 None；儲存的 `H1.npy` 確實等於 B0（陷阱成立）；融合結果 = 當前組合位元級相等，而「B0 當專家再融合」的反例確實不同；預檢不對該序列計算 `expert:H1`；loader 會拒絕把 B0 融進去的 store |
| (c) 白名單 vs 敏感度 | `PrimaryWhitelistTests`（7 個） | 338＝32 主要＋306 敏感度；選擇空間恰為 7 個元件；`sens_*`、`T7_k1/k5`、`w30/w70` 融合臂請求一律 `SelectionSpaceError`；選擇期間 spy `_read_arm`，只讀到主要臂；store 內放了強度 12 的「陷阱」敏感度臂，若可選必勝，結果仍是 R1a+T7+H1 |
| (d) NaN／空集合 fail-closed | `FailClosedTests`（11 個）等 | `classify_primary_result_strict` 對 NaN／缺分層／倒置 CI／None 全部報錯；空 cohort、空訓練分割、缺分層、空 OOF、NaN delta 都在判定前報錯；任一臂 NaN／官方錯誤／AP 非有限 → 該序列從所有臂排除並計數，超過 2% 在選擇前停止（測試證明 `nested_outer_evaluate_a4` 未被呼叫） |

另有：H1 准入政策 7 個、Eva 母體 5 個、交互作用 3 個、鎖與解鎖檔 9 個、parity 檔、`make_official_evaluator` 狀態對應、CLI 端到端（stub harness：`--print-fingerprints` → b0-only → 錯綁定解鎖檔被拒 → 正確解鎖檔 → 全部輸出與 ledger）。

**突變檢查**（不改檔，monkeypatch 後跑相關測試，五個都被抓到）：選擇偷用外折序列→(a)失敗；`expert_active` 恆為 True（把 B0 複本當專家）→(b)4/6 失敗；`classify` 換回舊版→(d)失敗；白名單混入 sensitivity→(c)失敗；Eva 表改為各臂自行略過缺值→反例測試失敗。

## 3. 新入口 vs 舊路徑

| 面向 | 舊（`S7_P1`） | 新（`S7_A4`） |
|---|---|---|
| 入口 | `run_s7_phase1.run()` 直接丟 `PermissionError`；`main()` 引用未匯入的 `default_s4_artifact_manifest_path`（NameError）；parity 檢查綁 token cache 的 `meta.json` | `run_s7_a4_eval.py`；三種模式；完全以 point-score store 為輸入 |
| 資料來源 | token cache／`score_cache/<key>/<tag>.npy`（tag 為 `B0__T70/1`，與 store 的 `__T7_k3` 命名不同，**舊 loader 讀不到新 store**）；`load_score_store` 只回傳 B0 | `PointScoreStore`：逐序列驗證 schema／hash／長度／H 可用性／閘門一致性；主要臂有限性掃描；儲存融合臂與重算融合逐位元比對 |
| 評估鎖 | 只有 `assert_official_metric_allowed`（B0＋`b0_parity`）；`official_metric_fn` 結構上不能評候選臂，解鎖後沒有可用路徑 | `EvaluationLock`＋`GatedMetric`：鎖定時只允許 B0、scope `b0_parity`、且輸入 SHA 必須等於 store 的 B0；解鎖需綁定檔（見 §4）；候選指標的原始評估器（`make_official_evaluator`，複製自 `official_metric_fn` 本體）只能經 `GatedMetric` 到達；每次呼叫寫 ledger |
| 共同失敗 mask | `fail_closed_common_cohort` 存在但**只在測試中被呼叫**；選擇路徑的 `_metric_vus` 遇失敗直接丟例外，不排除 | 先對 32 個主要臂×全部序列做指標預檢，再 `common_failure_mask`（VUS 與 AP、store 層失敗皆計；>2% 停止），**之後**才選擇 |
| 候選空間 | `score_fn(sid, 任意字串, bool)` 無白名單 | 所有取分入口都經 `visual_arm_key`／`_check_expert` 白名單；敏感度只能走 `sensitivity_score`（拒絕主要臂） |
| H1 閘門關閉 | 以 `None` 表示，但儲存的 H1 檔是 B0 複本，任何「讀檔當專家」的 loader 會誤融合 | `expert()` 依 `expert_availability` 回 None，絕不讀回 `H1.npy`；預檢對該序列別名到當前組合 |
| H1 准入 | gate-off 序列相關係數記 1.0 並入全體中位數 → 閘門關閉超過半數即必拒 | gap／Δ／分層守衛用全部訓練序列（關閉者差值 0）；Pearson 中位數只用 gate-open 序列；訓練折內 gate-open 來源組 <8 → `active_insufficient` |
| 分類 | `classify_primary_result(nan,nan,nan,{})`＝POSITIVE_SMALL | `classify_primary_result_strict`：任何 NaN／缺分層／倒置 CI → `FailClosedError`；其餘委派原函式 |
| Eva 表 | `build_official_eva_table` 各方法自行略過缺值（審查反例：.4 vs .6） | `build_common_eva_table`：先固定母體（檢查 343），任一臂缺值／NaN／非 ok → 全臂共同排除並計數；Eva 350 舊表另走同一函式但標 `comparable_to_eva343=False` 且不產生差值 |
| 外折 CI | 未標註 | `ci_label="conditional_exploratory_interval"` 與說明；另報成分與整個組合的五折選擇頻率 |
| R×T7 交互作用 | 無 | `interaction_table`：5 個 R 水準×T7，全體＋三層，J 與 bootstrap 區間；標 `descriptive_only` |
| 敏感度／機制 | 無（只存分數）／函式存在未接線 | `sensitivity_report`（scope `phase1_sensitivity`，與選擇完全分離）、`descriptive_mechanism`（halo、固定預算召回；同受鎖） |

最終組合仍使用 `FINAL_SELECTION_FOLD = 0`（seed 202712100702）；外折評估、內層 1,000 次／外層 10,000 次 bootstrap、seed 與預登記一致，直接重用 `S7_P1` 的 `accept_greedy_candidate`／`paired_group_bootstrap`／`make_outer_folds`。

## 4. 評估鎖與解鎖機制（需主模型確認的設計）

- 預設關閉。鎖定時唯一可算的指標：B0、`scope="b0_parity"`，且分數 SHA-256 必須等於 store 記錄的 B0 SHA。其他任何臂（含 `B0__T7_k3`、H 融合、`expert:*`）、任何 scope → `EvaluationLockError`（`PermissionError` 子類），**拒絕發生在計算之前**（測試以原始評估器的呼叫次數＝0 驗證）。
- `run_phase1` 的第一行就 `authorize`；`descriptive_mechanism`、`sensitivity_report` 也各自受鎖。
- 解鎖只接受**解鎖檔**（`--unlock-file`）。內容：`schema=s7-a4-eval-unlock-v1`、`scope=phase1_candidate_metrics`、`authorized_by ∈ {Owner, main_model}`（實作者或審查者字樣一律拒絕）、`authorization_note`、`issued_at`、可選 `expires_at_unix`，以及 `bound` 內五個必須與本次執行完全相同的 SHA：`s7_p1_tree_sha256`、`s7_a4_tree_sha256`、`store_fingerprint_sha256`、`parity_json_sha256`、`cohort_ids_sha256`。
- 解鎖檔不得放在 `S7_P1` 或 `S7_A4` 內（否則建立它就會改變它綁定的指紋）。程式永不自行產生解鎖檔。
- `--print-fingerprints` 輸出上述五個值（不計算任何指標），主模型據此簽發。解鎖驗證通過後寫入 ledger（`evaluation_unlock_verified`，含解鎖檔 SHA、授權者、綁定值）；之後每次官方指標呼叫另有一筆 `official_metric`（sid、arm、scope、分數 SHA、狀態）；拒絕則寫 `evaluation_denied`。
- 限制（誠實揭露）：這是流程護欄，不是密碼學保證——任何能執行 Python 的人仍可直接呼叫模組內的 `make_official_evaluator`。因此仍需審查者確認沒有別的呼叫路徑，且 Ledger 是本地 JSONL，需由主模型併入中央 ledger。

## 5. 發現的 `S7_P1` 既有問題（僅記錄，未改）

1. `s7_p1.py:1862` `classify_primary_result(nan,nan,nan,{})` → `POSITIVE_SMALL`；分層為 NaN 時同樣落入 POSITIVE_SMALL（已重現；R10 S7-3）。
2. `s7_p1.py:2237` `build_official_eva_table` 各方法各自略過缺值（反例已重現：B0 .4／Final .6，n_valid 2 與 1；R10 S7-2）；另外 §5 的 7 條基準方法若缺資料，行裡 `series_mean` 為 NaN 而非報錯。
3. `s7_p1.py:1627-1645` `_group_values` 靜默丟棄非有限值：`group_macro_mean({'a':1,'b':nan})` 回 1.0——整個組消失而不報錯。`paired_group_bootstrap`、`stratum_macro_mean` 同源。
4. `s7_p1.py:1726-1766` `accept_greedy_candidate`：若排在前面的候選 Δ 為 NaN，`max(key=delta)` 因 NaN 比較恆假而永遠選中它，結果「合格的次候選被擋住、該槽留空」（已重現：R1a 全 NaN、R2 Δ=.05 → selected=None）。
5. `s7_p1.py:1680-1723` `admission_diagnostics`：gate-off 序列相關記 1.0 並進全體中位數（R10 S7-4）；退化序列同樣記 1.0（我保留此慣例）。
6. `s7_p1.py:2277` `fail_closed_common_cohort` 只檢查 VUS（不檢查 AUC-PR），且全程式庫只有測試呼叫它；`nested_select` 的 `_metric_vus` 遇失敗直接丟例外，與 S7-A1 §5「共同排除並計數」不一致。
7. `s7_p1.py:2335` `official_metric_fn` 結構上無法評估候選臂（每次呼叫都重新 assert B0＋`b0_parity`），解鎖後沒有任何受支援的評估路徑；我複製了其本體（`make_official_evaluator`）並全部經 `GatedMetric`。建議審查時逐行比對兩者。
8. `run_s7_phase1.py:279` `default_s4_artifact_manifest_path` 未匯入（NameError，只是目前被 `run()` 的 PermissionError 遮住）；`:109` `_check_parity` 與 `:47-80` 的 `_score_tag`／`_load_score` 仍綁 token cache 與 `B0__T70/1` 命名，與 S7-A3 的 store（`R1a__T7_k3`）不相容；`:172-200` 的 `_existing_eva_baselines` 別名對應（例如 `AP_x30_ovl_PONLY`）我沒有機會對真實 S4 表驗證。
9. `s7_streaming_scores.load_score_store` 預設 `verify_all_scores=True`，每條序列 338 個檔全部重新雜湊；全量 589 條會很慢（本機合成 60 條就要 ~26 s）。我在 loader 保留此預設，測試用 `False`（另有一個測試用 `True` 驗證竄改偵測）。
10. `nested_outer_evaluate` 的 `single_component_oof` 把 H 單一元件融合在 B0 上，與選擇中「融合在當前組合」語義不同——這是預登記允許的描述性對比，但報告時要寫清楚。

## 6. 尚未驗證／風險

- **未接觸真實資料**：`build_cohort_metadata`、真實 `s4_metrics`（只用 stub）、真實 store 大小與雜湊成本、S4 per-series 表的實際方法名稱。CLI 的 `phase1` 分支只在合成資料與 stub harness 上端到端執行過。
- **算量**：預檢要對 589 條各算約 32 次官方 VUS-PR（H1 閘門關閉的序列少 11 次）；敏感度再約 +28 次/序列；目前**序列、單執行緒**，沒有平行化。若官方 VUS 在長序列上要數秒，總時數可能是數小時。
- `undefined_no_positive_events`（零事件序列）在候選臂同樣得到非 ok 狀態 → 被視為失敗並共同排除，計入 2%。若 589 中零事件序列多於約 11 條，整個執行會在選擇前停止。請先檢查 parity JSON 的 `both_undefined` 數量。
- 合成實驗中 H2 因設計為弱專家而未被准入，H2 被選入時的路徑只有單元層級（融合與 alias）覆蓋，沒有「選到 H2」的端到端案例。
