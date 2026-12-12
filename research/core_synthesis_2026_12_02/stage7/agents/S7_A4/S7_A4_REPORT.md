# S7-A4 評估端實作報告（實作者：Claude Sonnet 5.5；待 GPT luna 交叉審查）

寫於 2026-12-10。**只讀 `S7_P1`**：實作與測試期間 `S7_P1` 全部 27 個檔案的 SHA-256、mtime、檔案清單在前後完全相同（含 `__pycache__`；所有新程式都設 `sys.dont_write_bytecode`）。沒有同步任何東西到遠端、沒有在遠端執行、沒有讀取任何真實的候選指標、沒有 commit／push。

## 1. 檔案

| 檔案 | 用途 |
|---|---|
| `s7_a4_lock.py` | 評估鎖：`EvaluationLock`（預設關閉）、解鎖檔驗證、`GatedMetric`（唯一能呼叫官方指標的包裝）、append-only `Ledger`、`tree_sha256` |
| `s7_a4_eval.py` | 核心：store loader、主要候選白名單、指標預檢、共同失敗 mask、R→T→H 巢狀選擇、OOF、全池 final、H1 新准入、R×T7 交互作用表、Eva 343 表、敏感度、描述性機制指標、parity 檢查、輸出 |
| `run_s7_a4_eval.py` | CLI 入口（取代舊 `run_s7_phase1.py` 的評估路徑）：`--mode b0-only`（預設）、`--mode phase1`（需解鎖檔）、`--print-fingerprints` |
| `check_s4_aliases.py` | **S7-A5 新增**：開跑前 S4 方法別名核對腳本（只讀 id／method 欄、`METHOD_KEYS` 字面量、報告文字；輸出綁 S4 表 SHA 的核對紀錄） |
| `synth_store.py` | 合成 point-score store 建構器：用 `S7_P1` 真實寫入函式（`_write_point_score`、`append_expert_point_scores`），所以磁碟格式與真實 store 相同（48 個視覺臂＋H1/H2＋288 融合臂＝338；無 H2 時 193） |
| `test_s7_a4_synthetic.py` | 162 個合成測試（CPU、全隨機資料；59→72→88→97→118→162） |
| `S7_A4_AMENDMENT_DRAFT.md` | 規格不清之處的修正案草稿（未改 `PREREG_S7.md`） |

## 2. 測試結果

```
cd stage7/agents/S7_A4
PYTHONDONTWRITEBYTECODE=1 python3 -B -W error::ResourceWarning -m unittest test_s7_a4_synthetic
Ran 97 tests in 132s — OK（第二輪修正後；第一輪後 88 個、S7-A5 後 72 個、最初 59 個）
```
環境：Python 3.14.6、numpy 2.5.3、scipy 1.18.1、pandas 3.1.1（本機；沒有 stumpy，也不需要）。

要求的四項測試與對應：

| 要求 | 測試 | 做法 |
|---|---|---|
| (a) 改外折標籤只改評分 | `OuterFoldIsolationTests.test_changing_a_test_folds_labels_changes_scores_not_that_folds_selection` | 把折 4 全部序列的事件平移 → 該折 `selection_audit`（含各候選 Δ、CI、分層、bootstrap seed）**位元級相同**；OOF 的 B0／combo 分數改變；對照組：其他折的 audit 確實隨之改變（證明測試有檢出力） |
| (b) H1 閘門關閉 no-op | `H1GateOffTests`（6 個） | 閘門關閉序列：`store.expert()` 回 None；儲存的 `H1.npy` 確實等於 B0（陷阱成立）；融合結果 = 當前組合位元級相等，而「B0 當專家再融合」的反例確實不同；預檢不對該序列計算 `expert:H1`；loader 會拒絕把 B0 融進去的 store |
| (c) 白名單 vs 敏感度 | `PrimaryWhitelistTests`（7 個） | 338＝32 主要＋306 敏感度；選擇空間恰為 7 個元件；`sens_*`、`T7_k1/k5`、`w30/w70` 融合臂請求一律 `SelectionSpaceError`；選擇期間 spy `_read_arm`，只讀到主要臂；store 內放了強度 12 的「陷阱」敏感度臂，若可選必勝，結果仍是 R1a+T7+H1 |
| (d) NaN／空集合 fail-closed | `FailClosedTests`（11 個）等 | `classify_primary_result_strict` 對 NaN／缺分層／倒置 CI／None 全部報錯；空 cohort、空訓練分割、缺分層、空 OOF、NaN delta 都在判定前報錯；任一臂 NaN／官方錯誤／AP 非有限 → 該序列從所有臂排除並計數，超過 2% 在選擇前停止（測試證明 `nested_outer_evaluate_a4` 未被呼叫） |

另有：H1 准入政策 7 個、Eva 母體 5 個、交互作用 3 個、鎖與解鎖檔 9 個、parity 檔、官方評估器轉接（`make_gated_official_metric`）狀態對應、CLI 端到端（stub harness：`--print-fingerprints` → b0-only → 錯綁定解鎖檔被拒 → 正確解鎖檔 → 全部輸出與 ledger）。

**突變檢查**（不改檔，monkeypatch 後跑相關測試，五個都被抓到）：選擇偷用外折序列→(a)失敗；`expert_active` 恆為 True（把 B0 複本當專家）→(b)4/6 失敗；`classify` 換回舊版→(d)失敗；白名單混入 sensitivity→(c)失敗；Eva 表改為各臂自行略過缺值→反例測試失敗。

## 3. 新入口 vs 舊路徑

| 面向 | 舊（`S7_P1`） | 新（`S7_A4`） |
|---|---|---|
| 入口 | `run_s7_phase1.run()` 直接丟 `PermissionError`；`main()` 引用未匯入的 `default_s4_artifact_manifest_path`（NameError）；parity 檢查綁 token cache 的 `meta.json` | `run_s7_a4_eval.py`；三種模式；完全以 point-score store 為輸入 |
| 資料來源 | token cache／`score_cache/<key>/<tag>.npy`（tag 為 `B0__T70/1`，與 store 的 `__T7_k3` 命名不同，**舊 loader 讀不到新 store**）；`load_score_store` 只回傳 B0 | `PointScoreStore`：逐序列驗證 schema／hash／長度／H 可用性／閘門一致性；主要臂有限性掃描；儲存融合臂與重算融合逐位元比對 |
| 評估鎖 | 只有 `assert_official_metric_allowed`（B0＋`b0_parity`）；`official_metric_fn` 結構上不能評候選臂，解鎖後沒有可用路徑 | `EvaluationLock`＋`GatedMetric`：鎖定時只允許 B0、scope `b0_parity`、且輸入 SHA 必須等於 store 的 B0；解鎖需綁定檔（見 §4）；原始評估器（私有 `_make_official_evaluator`，本體複製自 `official_metric_fn`）不再公開，且需持有鎖簽發的單次 token（見 §8）；每次呼叫寫 ledger |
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
- 限制（誠實揭露）：這是流程護欄，不是密碼學保證——**（已於 §8 收緊，見該節的剩餘限制）**。且 Ledger 是本地 JSONL，需由主模型併入中央 ledger。

## 5. 發現的 `S7_P1` 既有問題（僅記錄，未改）

1. `s7_p1.py:1862` `classify_primary_result(nan,nan,nan,{})` → `POSITIVE_SMALL`；分層為 NaN 時同樣落入 POSITIVE_SMALL（已重現；R10 S7-3）。
2. `s7_p1.py:2237` `build_official_eva_table` 各方法各自略過缺值（反例已重現：B0 .4／Final .6，n_valid 2 與 1；R10 S7-2）；另外 §5 的 7 條基準方法若缺資料，行裡 `series_mean` 為 NaN 而非報錯。
3. `s7_p1.py:1627-1645` `_group_values` 靜默丟棄非有限值：`group_macro_mean({'a':1,'b':nan})` 回 1.0——整個組消失而不報錯。`paired_group_bootstrap`、`stratum_macro_mean` 同源。
4. `s7_p1.py:1726-1766` `accept_greedy_candidate`：若排在前面的候選 Δ 為 NaN，`max(key=delta)` 因 NaN 比較恆假而永遠選中它，結果「合格的次候選被擋住、該槽留空」（已重現：R1a 全 NaN、R2 Δ=.05 → selected=None）。
5. `s7_p1.py:1680-1723` `admission_diagnostics`：gate-off 序列相關記 1.0 並進全體中位數（R10 S7-4）；退化序列同樣記 1.0（我保留此慣例）。
6. `s7_p1.py:2277` `fail_closed_common_cohort` 只檢查 VUS（不檢查 AUC-PR），且全程式庫只有測試呼叫它；`nested_select` 的 `_metric_vus` 遇失敗直接丟例外，與 S7-A1 §5「共同排除並計數」不一致。
7. `s7_p1.py:2335` `official_metric_fn` 結構上無法評估候選臂（每次呼叫都重新 assert B0＋`b0_parity`），解鎖後沒有任何受支援的評估路徑；我複製了其本體（現為私有 `_make_official_evaluator`）並全部經 `GatedMetric`。建議審查時逐行比對兩者。
8. `run_s7_phase1.py:279` `default_s4_artifact_manifest_path` 未匯入（NameError，只是目前被 `run()` 的 PermissionError 遮住）；`:109` `_check_parity` 與 `:47-80` 的 `_score_tag`／`_load_score` 仍綁 token cache 與 `B0__T70/1` 命名，與 S7-A3 的 store（`R1a__T7_k3`）不相容；`:172-200` 的 `_existing_eva_baselines` 別名對應（例如 `AP_x30_ovl_PONLY`）我沒有機會對真實 S4 表驗證。
9. `s7_streaming_scores.load_score_store` 預設 `verify_all_scores=True`，每條序列 338 個檔全部重新雜湊；全量 589 條會很慢（本機合成 60 條就要 ~26 s）。我在 loader 保留此預設，測試用 `False`（另有一個測試用 `True` 驗證竄改偵測）。
10. `nested_outer_evaluate` 的 `single_component_oof` 把 H 單一元件融合在 B0 上，與選擇中「融合在當前組合」語義不同——這是預登記允許的描述性對比，但報告時要寫清楚。

## 6. 尚未驗證／風險

- **未接觸真實資料**：`build_cohort_metadata`、真實 `s4_metrics`（只用 stub）、真實 store 大小與雜湊成本、S4 per-series 表的實際方法名稱。CLI 的 `phase1` 分支只在合成資料與 stub harness 上端到端執行過。
- **算量**：預檢要對 589 條各算約 32 次官方 VUS-PR（H1 閘門關閉的序列少 11 次）；敏感度再約 +28 次/序列；目前**序列、單執行緒**，沒有平行化。若官方 VUS 在長序列上要數秒，總時數可能是數小時。
- `undefined_no_positive_events`（零事件序列）在候選臂同樣得到非 ok 狀態 → 被視為失敗並共同排除，計入 2%。若 589 中零事件序列多於約 11 條，整個執行會在選擇前停止。請先檢查 parity JSON 的 `both_undefined` 數量。
- 合成實驗中 H2 因設計為弱專家而未被准入，H2 被選入時的路徑只有單元層級（融合與 alias）覆蓋，沒有「選到 H2」的端到端案例。

## 7. 與修正案 S7-A5 的逐項對照（2026-12-10 改版）

`S7_P1` 仍未動（改版後再次核對：27 個檔案 SHA-256／mtime／清單與開工前相同）。

| S7-A5 | 要求 | 程式現況 | 結果 |
|---|---|---|---|
| 正式入口 | 以 `S7_A4/run_s7_a4_eval.py` 為準，舊路徑停用 | 如是；未動舊路徑 | 一致 |
| 1 共同有效集合 | 32 個主要臂聯集失敗、選擇前固定、敏感度臂不參與 | `compute_primary_metrics`＋`common_failure_mask` | 一致 |
| 1 失敗定義 | VUS-PR／AUC-PR 非有限或狀態非 ok | 同 | 一致 |
| 1 2% 上限 | 全域分母 589；Eva 表只計額外排除、分母 343、不重複計 | 全域 `pool_size=len(pool)`（**改版修正**：原本用移除後的 cohort 當分母）；Eva 表分母改為「移除零事件前的完整大小」（`n_population_before_zero_event_removal`） | **已修正**，有測試（`test_cap_denominator_is_the_pool...`、`test_eva_table_zero_event_accounting`） |
| 1 完整性錯誤 | 立即停止不遮罩 | `StoreIntegrityError`／原 `ValueError` | 一致 |
| 1 外折測試集為空 | 停止 | `FailClosedError` | 一致 |
| 1 **零事件序列** | 在任何臂的指標之前依標籤預先移除、單獨揭露、不計 2% | **新增** `zero_event_ids`＋`run_phase1` 開頭移除：`label_fn` 現為必要（缺少就停止）；ledger 事件 `zero_event_removal` 先於所有 `official_metric`；結果 `cohort.n_zero_event_removed`／`zero_event_removed_ids`／`n_eva_zero_event_removed`；Eva 表 `zero_event_removed_ids`；舊 Eva 350 歷史表同樣移除並揭露；store 載入的 2% 檢查在 phase1 改由 mask 負責（`enforce_cap=False`），避免零事件序列的 store 失敗被提前計入 | **已修正**，有測試（`ZeroEventTests`） |
| 2 H 准入（active 組、逐次 8 組、H2 全 active、退化相關 1.0、gate-off gap/Δ 為 0、措辭） | 見前版 §3；**新增** `wording.H_not_admitted`（「此准入政策下未被准入」）；每折 `admission` 逐折報告 | 一致 |
| 3 R×T7 | 共同有效母體、樣本內組等權、組級 bootstrap 10,000 次、**seed 202712100703**、條件性區間標示、含 R=none、空分層停止 | `INTERACTION_SEED=202712100703`（**改版修正**：原本借用外折 seed 202712100701），每列帶 `bootstrap_seed`；其餘不變 | **已修正**，有測試（`test_interaction_bootstrap_uses_its_own_seed`，同時確認外折摘要仍用 …701） |
| 4 外折報告 | 成分＋整組合頻率（final 不計）、分層 CI 描述性、單一元件用不經選擇母體、AP 組等權 Δ | 如前版 | 一致 |
| 5 敏感度 | `single`＋`on_final_combination`，不重新選擇 | 如前版 | 一致 |
| 6 Eva 表 | B0 為管線值、與 S4 差 >1e-6 停止；基準缺席則省略並列出；最終為 B0 照常輸出 | 如前版；**新增**測試 `test_final_combination_b0_still_produces_the_table_and_notes` | 一致 |
| 6 **方法別名核對** | 開跑前以 S4 表實際欄位與報告逐一核對並記錄 | **新增** `check_s4_aliases.py`；Phase 1 CLI 需要 `--alias-check-record`，且紀錄必須 `status=passed`、綁定目前 `--official-per-series` 的 SHA-256、別名表與目前程式相同，否則在解鎖前就拒絕（ledger 記 `s4_alias_check_verified`） | **已新增**，有測試（`AliasCheckTests`、CLI） |
| 7 解鎖 | 解鎖檔綁五個 SHA；簽發前提為 GPT luna 審查＋B0 parity 通過 | 五個 SHA 不變；B0 parity JSON 於所有模式皆檢查（`check_parity_against_store`）；審查前提屬主模型判斷 | 一致 |
| 8 其他 | 母體常數寫死、不符就停止 | 589／343／11 | 一致 |

### 別名核對的實際發現（本機有 S4 檔，已實跑；只讀 id／method 欄與方法定義文字，未讀任何指標值）
- `S4_BENCH_DEV_per_series_metrics.csv` 是**寬表**：欄位 `id, …, method, VUS-PR_status, VUS-PR, AUC-PR, …`；`method` 的實際取值為 `FIXED_LMP, FIXED_PONLY, RAW_k3, RAW_x30, PCW_k3, PCW_x30, MatrixProfile, Sub_PCA, discord_multiscale, NUM_knn1_m4`（600 個 id × 10，每組恰一列，id 集合與 `dev_series_v1.csv` 的 UCR+Eva 600 個完全相同）。
- `AP_x30_ovl_PONLY`／`AP_k3_ovl_PCW_PONLY` **不是表中的方法名，而是 S4 的內部分數鍵**：`analyze_dev_core.METHOD_KEYS` 把方法 `RAW_x30`→`score_AP_x30_ovl_PONLY`、`PCW_k3`→`score_AP_k3_ovl_PCW_PONLY`、`PCW_x30`→`score_AP_x30_ovl_PCW_PONLY`（`s4_vit4ts.py` 定義這些鍵）。所以舊 runner 的二元別名 `("RAW_x30","AP_x30_ovl_PONLY")` 的第二個名字永遠不會在表中命中；對應關係本身（RAW_x30＝PONLY 讀出、不含 PCW）正確。新程式只用精確的方法名（`ev.LEGACY_EVA_METHODS`），分數鍵關係寫成 `LEGACY_SCORE_KEY_CLAIMS` 由腳本核對。34 項檢查全部 PASS。
- 載入器改為讀 `VUS-PR_status`（`defined`→ok；其他如 `undefined_no_positive_events` 原樣帶入），讓未定義列以狀態而非 NaN 被辨識。
- 該表狀態欄顯示有 30 列 `undefined_no_positive_events`（＝3 條全零標籤序列 ×10 個方法；報告也寫 3 條 UCR）。這是 S4 基準的狀態，不是候選指標；因此預期零事件移除約 3 條（皆 UCR），遠低於先前擔心的 11 條，且依 S7-A5 不計 2%。
- **紀錄需在 kuo 上針對實際使用的 S4 表重新產生**（紀錄綁表 SHA）：
  `python3 check_s4_aliases.py --s4-table <S4表> --analyze <analyze_dev_core.py> --report <S4_BENCH_REPORT.md> --harness <s4_vit4ts.py> --manifest <dev manifest> --output <record.json>`；缺任一輸入時以退出碼 2 結束並提示在 kuo 執行。

### 與先前版本的行為差異摘要
1. 2% 分母：以原池 589 為準。2. 新增零事件預先移除（含 Eva 表、歷史 350 表、ledger）。3. R×T7 seed。4. Phase 1 需要別名核對紀錄。5. 舊 runner 的 `AP_*` 二元別名改為精確方法名並讀取 `VUS-PR_status`。

## 8. luna 交叉審查（`FIX_BEFORE_UNLOCK`）的修正（2026-12-10）

`S7_P1` 仍未動（27 個檔案 SHA／mtime／清單再次核對相同）。88 個測試通過；另對新測試做 3 組突變檢查（token 檢查移除→繞過測試失敗；parity 的 B0 SHA 比對移除→2/2 失敗；敏感度融合只驗主要臂→2/3 失敗），皆被抓到。

| luna 項目 | 修正 | 測試 |
|---|---|---|
| **§6.1 嚴重**：原始評估器可繞過解鎖檔 | `make_official_evaluator` 移除；原始評估器改為私有 `_make_official_evaluator(lock, …)`，**執行時必須出示 `EvaluationLock.issue_token` 簽發的單次 token**（綁定該 sid、arm、scope、分數 SHA；用過即失效、不可跨鎖、不可套用到別的輸入）。唯一公開建構子是 `make_gated_official_metric`，回傳 `GatedMetric`。鎖定時 `issue_token` 只對「已註冊的 B0 分數 SHA＋`b0_parity`」放行；B0 SHA 註冊表改為**鎖層級、一次寫入**（原本是 `GatedMetric` 自帶，攻擊者可自訂）。拒絕發生在 harness 被呼叫之前 | `EvaluatorBypassTests`（4 個）：模組公開名稱掃描（`ev`／`lk`／`runner` 無任何 raw／official evaluator 名稱）；鎖定時候選臂拒絕且 harness 呼叫次數為 0；直接伸手拿 `gate._raw` 也無法計算（無 token、偽造 token、他鎖 token、不同輸入、重複使用、事後改註冊表）；解鎖後候選只能經 gate 且逐筆寫 ledger |
| **§6.2 嚴重**：parity 與 store 綁定不足 | `check_parity_against_store(…, current_inputs=…)`（必填）新增：逐 ID `b0_point_score_sha256` 對 store 的 `meta.point_scores.B0.point_score_sha256`；`official_S4_BENCH_PCW_x30_VUS-PR`／`recomputed_S7_B0_VUS-PR`／`absolute_difference` 三者一致（`diff == |official − recomputed|`，與 S7_P1 的 `valid_progress_row` 同一判準；未定義列須兩值非有限且差 0）；頂層與逐列 `input_sha256` 必須等於**現在**輸入重算的指紋（用 S7_P1 自己的 `parity_input_sha256`，唯讀匯入，不重寫以免漂移）；頂層 `max_absolute_difference` 必須等於各列最大差。新增 `verify_store_provenance`：每個 store 的 `provenance`（manifest／groups／lineage／S4 artifact manifest／lab／HYDRA／s4_vit4ts／S7_P1 三個模組／encoder 共 11 項）必須等於現在檔案的雜湊，且 `raw_series_sha256`（頂層與 provenance 內）必須等於執行時 manifest 的 `sha256` 欄。CLI 新增必填參數 `--metrics-dir --s4-artifact-manifest --lab-path --hydra-repo`（與 `check_s7_b0_parity.py` 相同），指紋全部由實際檔案重算；成功後寫 ledger `parity_and_store_provenance_verified` | `ParityArtefactTests`：17 種錯誤 fixture 各自被拒（含 B0 SHA 不符／缺、三值不一致、值缺或非有限、頂層 max 不符、頂層與逐列 input 過期）；「parity 後 lab 檔被改」與「S7_P1 指紋被改」被拒；「token／image 未變但 store 的 B0 已改」只有 B0 SHA 綁定能發現（有測）；指紋與 S7_P1 函式逐值相等；`StoreProvenanceTests`：11 個檔案鍵逐一換值、raw SHA 錯／缺、無 provenance 皆被拒 |
| **§7 中**：別名紀錄驗證不完整 | `verify_record(…, analyze=, report=, harness=)`：重算並比對紀錄內 S4 表、`analyze_dev_core.py`、S4 報告、harness 四個 SHA，之後**在現有檔案上重跑全部檢查**（只讀名稱）；CLI 新增 `--alias-analyze/--alias-report/--alias-harness`（預設為 `stage4/` 實際位置） | `AliasCheckTests`：三個輸入各自在紀錄產生後被改→被拒（訊息含鍵名）、改回即通過；有／無 harness 的不一致被拒；偽造「雜湊相符但檢查不過」的紀錄被拒 |
| **§2 輕**：敏感度融合只驗雜湊 | 採建議，全部重算：`_verify_fusion` 對 **48 個視覺臂 × 專家 × 權重 {30,50,70}**（含 H1 閘門關閉時＝視覺臂本身）逐位元比對；排名只算一次（48＋2 次 `rank_percentile`，其餘為廉價組合），公式與 `s7.fuse_rank_scores` 及 S7_P1 寫入端相同 | `SensitivityFusionTests`：以「雜湊一致、內容錯誤」的方式竄改 5 個敏感度臂（含閘門關閉者）皆被拒；338＝48＋2＋288 覆蓋核對 |

### 剩餘限制（誠實揭露）
- 評估鎖仍是**程序內的流程護欄**：Python 無法阻止有意者以 `gate._raw`、`lock._live_tokens`、直接修改 `lock._unlock` 或另寫評估程式等方式規避（上列測試證明的是「經由公開 API 與模組名稱」及「持有 raw callable」兩條路徑都擋得住）。真正的把關仍是：解鎖檔由主模型簽發、解鎖檔綁定程式樹 SHA（改程式即失效）、ledger 逐筆紀錄與審查。
- 敏感度融合全面重算使載入時間增加（每條序列多 50 次排名與 288 次融合比對）；載入成本在真實資料上未量測。`verify_all_scores=True` 的檔案雜湊仍是主要成本（§5 第 9 點）。
- `verify_store_provenance` 只比對 store provenance 中能由 CLI 輸入重算的 11 項；provenance 內的 S4 artifact 逐 ID 雜湊、package versions、scoring blocks 等沒有重算（需 S4 vit 目錄，`check_s7_b0_parity.py` 已在其產出當下驗證過）。
- 這些修正仍未在真實 589／343 資料上跑過；需 luna 差異複審後，由主模型在 kuo 上以 `--print-fingerprints` 的輸出簽發解鎖檔。

## 9. luna 第二輪（§7 殘餘項）與 S7_P1 程式樹變更的覆蓋（2026-12-10）

`S7_P1` 仍未動（核對相同）。97 個測試通過。

**§7 別名紀錄與 DEV manifest ID 集合**
- 紀錄新增 `manifest_id_set = {n, sha256}`（600 個 DEV-core ID 的排序後雜湊；`dev_core_ids()` 取 UCR-Archive-2021＋TSB-AD-U 的 Eva 成員）。
- `verify_record(…, manifest_ids=<必填>, cohort_ids=<選填>)`：沒有 ID 集合的紀錄一律拒絕；紀錄的 ID 集合雜湊與數量必須等於**目前 manifest** 的；cohort（589）必須是它的子集；之後以目前 manifest 的 ID 集合重跑檢查，因此 S4 表的 ID 若與 manifest 不同也被拒（即使紀錄被偽造成 passed、雜湊被改成吻合，仍會被重跑抓到）。CLI 由 `--manifest` 計算，在解鎖前、任何指標之前拒絕。
- 測試：換掉 1 個 ID（同數量）／少一個／多一個／完全不同／空集合各自被拒；紀錄缺欄位、為 null、雜湊空白被拒；cohort 含集合外 ID 被拒；順序無關；偽造紀錄＋已變動的表被重跑抓到；CLI 端到端以另一組 ID 集合的紀錄被拒且 ledger 沒有任何 `official_metric`。為此把測試用 stub manifest 改成自洽（40 筆合成 TSB 為 Eva 成員＋310 筆合成 Eva＝350；S4 表 ID＝manifest 的 dev-core ID）。

**`S7_P1` 程式樹 SHA 改變後，舊的 parity／store／解鎖檔一律拒絕**
- 審視後發現原本只覆蓋到一部分：parity 指紋只含 S7_P1 的 5 個檔案（`s7_p1`、`encode_s7_tokens`、`check_s7_b0_parity`、`encode_s7_stream`、`s7_streaming_scores`）；改到其他檔案（例如 `token_cache_format.py`）時，舊 parity 不會被拒。
- 補強：每個 store 的 `visual_checkpointing.program_sha256` 本來就記錄了產生當下的 **S7_P1 整個程式樹 SHA**（`source_tree_sha256`）；`verify_store_provenance` 現在要求它等於目前樹 SHA（`expected_program_sha256` 必填），缺欄位也拒絕。parity JSON 逐列綁定 store 的 B0 SHA／token／image，因此舊 store 被拒即連帶使舊 parity 失效。解鎖檔本來就綁 `s7_p1_tree_sha256`。
- 測試（`S7P1TreeChangeTests`，**複製 S7_P1 到暫存目錄後修改副本**，不碰原目錄）：改 5 個被指紋涵蓋的檔案中任一個→舊 parity 被拒（逐檔）；改不在指紋內的 `token_cache_format.py`→舊 store 被拒；store 缺程式樹 SHA 被拒；樹變更後舊解鎖檔被拒；樹 SHA 只隨 `*.py` 變動（`__pycache__`、非 py 檔不影響）。
- 提醒：luna 修正 `S7_P1` 後，**所有既有 store 都必須重新產生**（其記錄的樹 SHA 已過期），parity 也要重跑；這是設計上的結果，非 bug。

## 10. 外部審查 R11 的修正（R11-5C／5D／5A／5E，2026-12-11）

凍結樹 `S7_P1` 的樹 SHA 核對為 `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`（與要求相同）。**我沒有改動 `S7_P1/`**；本輪開工時它與我先前的基準快照不同，是 luna 的修正落地所致（`s7_p1.py`、`encode_s7_tokens.py`、`check_s7_b0_parity.py`、測試檔），不是我寫的。118 個測試通過（約 185 秒；原 97 個）。

| R11 項目 | 修正 | 測試 |
|---|---|---|
| **5C 嚴重**：被指紋的 metric 模組 ≠ 實際執行的模組 | 新模組 `s7_a4_data.py`。`load_s4_metrics_module(--metrics-dir)` 讀取該檔位元組、核對等於指紋中的 `s4_metrics` SHA，**再用同一份位元組 `exec`**（不用 `import`，不依賴 `sys.path`），並驗 `__file__` 與內容 SHA。evaluator、zero-event 與 mechanism 的 label loader、Eva-350 歷史表**共用這一個模組物件**。`make_gated_official_metric` 不再接受 `harness_dir`／`data_dir`，只收已驗證的 module 與 record loader。`--harness-dir` 下若有另一份**內容不同**的 `s4_metrics.py` 直接停止（「refuse to guess」）。解鎖 bindings 新增 `s4_metrics_module_sha256` 與 `parity_inputs_sha256`（整份 parity 指紋字典的 SHA） | 改動**真正執行**的 evaluator 檔：舊 parity 被拒（指紋過期）；即使重跑 parity 並重新凍結收據，舊解鎖檔仍被拒（四個綁定值皆變）；放一份會 `raise` 的 decoy `s4_metrics.py` 在 `sys.path` 最前面也不被執行；`--harness-dir` 指向不同的 `s4_metrics.py` 被拒且無任何指標 |
| **5D 嚴重**：x／label 位元組未綁定 | 新腳本 `freeze_s7_data_receipt.py`（在 `S7_P1` 之外、**parity 通過之後**才可執行，否則拒絕）：對 589 個 cohort ID **加上** Eva-350 歷史表會讀到的 ID，記錄 NPZ 檔 SHA、`x`（float64）與 `label`（uint8）canonical 陣列 SHA、長度、dtype，並把 manifest 的 raw-series CSV SHA 放在**獨立欄位** `manifest_source_csv_sha256_claim`（不當作陣列／NPZ 摘要，驗證也不使用）。收據綁定 manifest SHA、parity JSON SHA、cohort ID 集合、s4_metrics 模組 SHA。Phase 1 在**任何候選計算之前**（含 `--print-fingerprints` 若提供收據）以 `verify_receipt` 逐 ID 重驗；之後所有讀取（evaluator、zero-event、機制）經 `VerifiedRecordLoader`，**每次載入都再比對**收據。解鎖 bindings 新增 `data_manifest_sha256` 與 `data_receipt_sha256`（共 9 個）。Phase 1 沒有 `--data-receipt` 一律拒絕 | 只改同名 NPZ 的 label（其他指紋輸入不變，`current_parity_inputs` 確實不變）→ 在任何指標前被拒；改 `x` 值／`x` dtype／只在 Eva-350 歷史表讀取的序列亦被拒；驗證後才被改動的 NPZ 在下一次載入被拒；收據對 manifest／parity／cohort／模組／ID 覆蓋／ID 集合指紋／schema 的 9 種不一致各被拒；收據被改動後舊解鎖檔被拒；`--print-fingerprints` 缺收據時回報 `missing_bindings`；凍結腳本在 parity 未通過時拒絕 |
| **5A 中**：x30 容量／分母不一致診斷（描述性） | 新模組 `s7_a4_x30_diag.py`，只用序列長度與參考數（無 token、分數、標籤、指標）。對 12 個參考變體（涵蓋 T7 的各尺度共用同一參考結構）計算「query view 中，產生分數的 x30 縮減滿足 `ceil(float32(n_valid)·float32(.3)) > min(n_cols, ceil(.3·n_cols))`」的比例；每個 query view 的 225 個 patch 共用同一計數，故等同 patch 比例。以序列平均、來源組宏平均、合併比例、有任何 mismatch 的序列數報告，寫入 `result["x30_capacity_diagnostic"]`、`s7_a4_x30_capacity_per_variant.csv`。B0、R1a、R1b 為精確值；**R2 依賴「其 raw-x30 清洗移除了哪些視窗」（需要 token），所以只能給下界／上界**（`lower`／`upper`），`exact` 欄標明。R1b-k3 沒有 x30 分母，恆為 0。**不執行 repaired-x30** | 判斷式對 S7_P1 的 `x30_patch_reduce` 重現 R11 表（49→無、50→有、1500→有）；B0／R1a／R1b-x30（兩種區塊寬）／R1b-k3 的旗標與真實 `score_reference_scheme` 在 45–120 views 的輸出**逐 query 完全一致**（且有實際 mismatch 被觸發）；R2 的區間與真實 `score_patch_grid_variants` 的 R2 輸出相容；原始碼不含標籤／指標讀取；Phase 1 輸出含診斷 |
| **5E 中**：parity 失敗不得併入 2% mask | 確認現況：`check_parity_against_store` 要求 589／589、無 pending、無超容差、逐列 ok，在 `run_phase1` 之前即於 CLI 執行；共同 mask 的程式碼完全不涉 parity。唯一容許的例外是**兩邊皆未定義**（`undefined_no_positive_events`，數值非有限且差 0）的零事件列，與 2% 無關 | 單一失敗列／超容差列／pending／超容差計數／缺 ID 各自在 60 條序列的 fixture 中導致停止（不論 2% 比例是否足夠）且無任何指標；「兩邊皆未定義」可通過、同時有失敗列則拒絕；原始碼順序與 mask 不含 `parity` 的結構檢查。建議 `STAGE7_LOG.md:8` 的文句改為「parity 必須 589／589；2% 僅適用於候選指標的共同 mask」 |

突變檢查（新測試）：移除 `verify_entry`→4 失敗；收據只驗不完整（`full_check=False`）→1；移除單一 metrics 來源檢查→2；從 `REQUIRED_BINDINGS` 去掉模組 SHA→1；不比對 parity 輸入指紋→1 錯誤，皆被抓到。

### 對解鎖流程的影響（需主模型注意）
1. 解鎖檔 `bound` 由 5 個增為 **9 個**：`s7_p1_tree_sha256`、`s7_a4_tree_sha256`、`store_fingerprint_sha256`、`parity_json_sha256`、`cohort_ids_sha256`、`s4_metrics_module_sha256`、`parity_inputs_sha256`、`data_manifest_sha256`、`data_receipt_sha256`。`--print-fingerprints` 會印出全部（需先有收據）。
2. 新增前置步驟：parity 通過後執行 `freeze_s7_data_receipt.py --manifest … --groups … --lineage … --data-dir … --metrics-dir … --parity-json … --output <receipt>`，再把 `--data-receipt <receipt>` 給入口。`S7_A4` 程式樹因本輪修改而改變，舊解鎖檔自動失效。
3. 入口新增 `--data-receipt`；`--metrics-dir` 現在是 evaluator 實際載入的唯一來源（`--harness-dir` 仍用於指紋與 alias 檢查）。

### 剩餘限制
- 以 `exec` 載入同一份位元組可阻止「路徑／同名檔／sys.path」造成的來源不一致，但無法保證 `s4_metrics` 所 import 的第三方套件（TSB_AD、sklearn 等）版本不變；套件版本不在本輪綁定內（`check_s7_b0_parity` 的 `package_versions` 僅屬 parity 當下）。
- 收據對 589＋Eva-350 的 NPZ 全部做兩次完整載入與雜湊（凍結一次、Phase 1 前驗證一次、之後每次讀取再比對一次），真實資料上的耗時未量測。
- 5A 的 R2 只有區間；若需要 R2 的精確比例，要在 token 還在時另存參考清洗結果，不在本輪範圍。
- 仍未在真實 589／343 資料上執行。

## 11. 修正案 S7-A6（依 R12 §6.5–§6.6）的實作（2026-12-11）

凍結樹 `S7_P1` 的樹 SHA 核對仍為 `08e35c1d6c1edc08a2e7b2e7e76ab1cf5b8834d9cea9da7bc0a07b703192592a`，**未動**；沒有執行解鎖、沒有計算任何候選指標、沒有執行遠端、沒有 commit／push。162 個合成測試全部通過（約 7 分鐘；上一版 118 個）。

### 11.1 第 10 個綁定：依賴與環境收據（S7-A6 第 1 點）
- 新檔：`s7_a4_env.py`（收據建立／驗證）、`s7_a4_env_probe.py`（子程序探針）、`s7_a4_fixture.py`（封閉形式的合成序列）、`freeze_s7_env_receipt.py`（產生收據的工具，要在 kuo 上以正式直譯器執行）。
- 收據內容：Python（版本、實作、machine、system）；NumPy／SciPy／scikit-learn／Torch／pandas／TSB-AD 版本（以 `importlib.metadata` 查，不 import torch）；官方符號 `TSB_AD.evaluation.metrics:get_metrics`、`basic_metrics:basic_metricor`、`basic_metrics:generate_curve`、`TSB_AD.utils.slidingWindows:find_length_rank` **實際定義它們的原始檔** SHA（`inspect.getsourcefile`）；`s4_metrics` 的**遞移 import 清單**——在乾淨子程序（`python -E -P`，不吃 `PYTHON*` 環境變數、不把腳本目錄放進 `sys.path`）中以「被雜湊的那份位元組」執行 `s4_metrics`，再對 3 條合成序列呼叫真的 `evaluate_one`（讓它的惰性 import 發生），之後列出所有非標準庫模組與其 `__file__` SHA（標準庫與 S7_A4 自己的檔案除外，後者由 S7_A4 樹 SHA 綁定）。
- 合成 fixture：3 條封閉形式序列（good／inverted／zero-event），經**實際的評估入口**（`make_gated_official_metric`，B0 parity scope）評估，凍結期望值（狀態、VUS-PR、AUC-PR；容差 1e-12）。zero-event 列期望為 `undefined_no_positive_events`。
- 正式入口在解鎖前 `verify_env_receipt`：版本、官方檔、遞移模組（缺一個、多一個、檔案變）、fixture 結果任一不符即拒絕（`EnvReceiptError`，在解鎖與任何指標之前）。收據 SHA 是 `REQUIRED_BINDINGS` 的第 10 個：`env_receipt_sha256`；`--print-fingerprints` 缺收據時列在 `missing_bindings`。Phase 1 沒有 `--env-receipt` 一律拒絕。
- 測試（`EnvReceiptTests`，16 個）：改套件版本（numpy、scipy、Python）、改官方 VUS 檔、改 window finder、收據多一個已不存在的模組（「少一個」）、收據少一個模組（等同新增 import）、探針回報額外 import、fixture 值或狀態不同、換了 `s4_metrics`、缺必要套件時拒絕凍結、fixture 走的是 gated 入口（候選臂仍被拒）、CLI 缺收據、依賴被改動時在任何指標與解鎖之前被拒、凍結腳本產出可驗證的收據。另外既有的 `test_changing_the_executed_evaluator…` 現在要求收據也同步重建。
- 剩餘限制：探針與正式入口是同一個直譯器與同一個 site-packages，但不鎖 `PATH`／環境變數；共享函式庫（`.so`）以 `__file__` 雜湊，不含 BLAS 執行緒數或 CPU 型號；fixture 容差 1e-12，跨機器不保證（收據應在 kuo 上產生並只在 kuo 驗證）。

### 11.2 執行紀錄與單次正式執行（第 4 點）
- 新檔：`s7_a4_run.py`、`build_s7_run_record.py`。
- **執行紀錄**（`build_run_record`，CLI 為 `build_s7_run_record.py`）：每個排程器／supervisor／wrapper／watcher（必須在 `S7_P1/` 之外，否則拒絕）列出 SHA-256、大小、mtime，以及主模型或操作者宣告的**實際執行窗口**（kind、起訖、exit status、暫停原因、`resumes_run_ids`）。從 encode／H／parity 帳本的 `slot_summary` 導出**資源暫停與續跑**：每個暫停必須有後續宣告的續跑執行；每個 slot／shard 最後狀態必須是 complete，否則報「未解決的暫停」；**帳本任何一列的時間若不在任何宣告的執行窗口內（±120 s）即拒絕**（表示有未登記的控制程式在跑）；每個 cohort ID 在 encode／parity 階段的最後狀態必須是 `ok`（CLI 強制要求 `--require-ids-stage`）。
- 正式入口 `verify_run_record`：舊樹 SHA、控制程式檔案目前的 SHA 與紀錄不符（「樹 SHA 不變不代表外部續跑邏輯沒變」）、自身檢查未全過都拒絕；紀錄 SHA 寫入正式執行指紋。
- **單次正式執行**：`--formal-run-dir`（必須在 `S7_P1`／`S7_A4` 之外）。解鎖驗證通過後、第一個候選指標之前，以 `O_EXCL` 建立 `formal_run_fingerprint.json`（run id、10 個 bindings、各收據 SHA（parity、alias、data、env、run record）、解鎖檔 SHA 與授權者、Python 版本），內含自身的規範化 SHA-256，檔案模式 0444。完成後以 `O_EXCL` 寫 `formal_run_completion.json`（結果 JSON SHA、指標呼叫數）；中途失敗寫 `formal_run_aborted.json`。**只要目錄內已有任何一個，之後任何正式執行都拒絕**——中止的執行也算用掉那一次，重跑需主模型的新修正案與新目錄。驗證失敗（發生在 `begin_formal_run` 之前）不消耗那一次。
- 測試（`RunRecordTests` 5、`FormalRunTests` 7）：紀錄內容；11 種負例（缺執行窗口、未列出的控制程式、帳本時間不在窗口內、暫停無續跑、時間倒置、無時區、缺 exit status、找不到檔、S7_P1 內的檔、缺 ID 帳本、未知 kind）；未解決暫停與失敗 ID；樹 SHA／控制程式被改／自身檢查未過；CLI 在控制程式被改時拒絕且不建立 registry；建構 CLI；正式執行完整流程（指紋含 10 個 bindings、檔案 0444 且不可寫、順序：env／run record 驗證 → 解鎖 → `formal_run_started` → 第一個候選指標）；第二次正式執行被拒（即使換新輸出目錄）且原指紋位元組不變；中止的執行消耗唯一一次；解鎖前的驗證失敗不消耗；registry 不得在程式樹內；b0-only 不需要 registry。
- 剩餘限制：實際執行窗口由操作者宣告（`executions.json`），工具能做的是和帳本時間交叉核對並拒絕任何不一致，無法獨立證明某個宣告窗口真的對應某個 PID；指紋「不可變」是 0444＋`O_EXCL`＋審查，不是檔案系統層的 immutable flag。

### 11.3 S7-A6 第 2、3、5 點在程式中的對應檢查
| S7-A6 | 檢查 | 位置 | 測試 |
|---|---|---|---|
| 2 parity 589/589，最新凍結樹，無 2% 豁免，兩邊皆未定義合法，pending／超容差阻擋，pilot 不能代替 | `check_parity_against_store(..., expected_n=589)`（正式入口帶入）：status 必須 `passed`、不得 `pilot_only`、`n_compared_ids==589`、無 `n_metric_errors`／`failed_ids`、`n_defined+n_undefined_both==589`、逐列 ok／三值一致／B0 SHA／輸入指紋對現在重算；樹 SHA 經 store 的 program SHA 與 parity 指紋把關 | `s7_a4_eval.py`、`run_s7_a4_eval.py` | `SingleFormalParityAndPopulationTests`（單一失敗列在 60 條中也停止、無 2% 容許、pilot 被拒）、R11-5E 測試、`S7P1TreeChangeTests` |
| 3 Eva 343 共同有效集合；Eva 350 僅歷史 | **新增**：在任何指標之前檢查母體恰有 343 個 Eva ID（`run_phase1`）；表的共同有效集合與歷史表標示不變 | `run_phase1` | `test_eva_population_is_fixed_to_343_before_any_metric`（呼叫次數 0）、既有 Eva 表測試 |
| 3 候選 2% mask、零事件、H1 資格分別檢查且不因結果而變 | **新增**結果欄位 `validity_audit`（pool、零事件、store 失敗、被 mask 的指標失敗、保留集合 SHA、保留序列中 H1 閘門開啟數；說明由標籤／store／狀態決定而非指標值），以及**不變量檢查**：外折 OOF、單一元件表、最終選擇的訓練集、R×T7 範圍的 ID 集合都必須等於選擇前固定的保留集合，保留集合指紋在選擇後不得改變，否則 `FailClosedError` | `run_phase1` | `test_validity_set_does_not_depend_on…`、`test_changed_metric_values_with_unchanged_statuses_keep_the_same_retained_set`、`test_validity_invariant_is_enforced`（丟掉一列 OOF 即停止） |
| 3 tie-break、內外折輸入、全池最終組合規則已凍結 | **新增** `selection_rules()`（槽順序、候選順序、平手＝預登記順序中第一個、接受門檻 .01／CI>0／各層 ≥−.02、每折最多 3 元件、內外 bootstrap 次數與 seed、折鹽、內層只用外折訓練集、最終用全部保留序列且折號 0、H 准入常數）；其 SHA 寫入每個結果（`selection_rules_sha256`） | `s7_a4_run.py` | `test_frozen_selection_contract`（逐字比對期望字典，任何常數改動即失敗）、門檻邊界行為（.0099／.0101、−.0199／−.0201、CI 下界 0）、端到端平手取第一個 |
| 5 不得混用不同 retry 的 partial 與 final | `verify_store_single_retry`（非 b0-only 時執行）：所有 store 的共享 provenance 欄位（編碼器、S7_P1 模組、lab、HYDRA、manifest、S4 manifest、upstream commit、weights、套件版本、memory fraction…）在全池只能有一個值；專家 provenance 的 `*_sha256` 欄位同樣；每個 store 目錄不得有 `visual_checkpoints/`、`*.tmp*` 等殘留；`visual_checkpoint_manifest.json` 的 SHA 必須等於 meta 記錄並與 meta 的程式樹 SHA 一致；程式樹 SHA 等於現在的凍結樹。另外 parity 帳本的最後狀態（見 11.2）要求每個 ID 以 ok 結束 | `s7_a4_run.py` | `SingleRetryStoreTests`（殘留、另一個 retry 的編碼器 SHA、另一棵樹、manifest 被改／缺／無參照） |

### 11.4 EDB 收據是否綁定 S7_A4 檔案 SHA（只檢查，未修改 `S7_EDB/`）
結論：**目前沒有任何 EDB 收據綁定 S7_A4 檔案的 SHA**。`s7_edb_*_receipt_v1.json`、`s7_edb_sanitized_receipt_chain_v1.json`、`s7_edb_model_metadata_roster_receipt_v1.json`、`s7_edb_signal_exporter_freeze_receipt_v1.json`、`s7_edb_custody_evaluator_freeze_receipt_v1.json` 全文都不含 `S7_A4`／`s7_a4`。EDB 與 S7_A4 的耦合點如下，主模型請轉知保管人（這些都是**尚未產生**的未來收據或程式引用，現在不需更新，但 S7_A4 一旦再改就會影響它們）：
1. **程式引用的結果格式**（不含 SHA）：`s7_edb_unseal_orchestrator.py:~787`、`derive_s7_edb_dev_group_differences.py:16`、`test_s7_edb_preparation.py:148,723` 讀取 `schema == "s7-a4-phase1-result-v1"`、`outer.summary.decision`、`outer.oof[*]`（`id`、`group_id`、`B0_VUS-PR`、`combo_VUS-PR`、`delta_VUS-PR`）與 `final.combination`。本輪**保留 schema 字串與這些欄位不變**，只新增 `selection_rules`、`selection_rules_sha256`、`validity_audit`（`EdbCompatibilityTests` 驗證）。
2. **未來的 DEV 資格收據** `first_complete_dev_run.runner_sha256`（orchestrator `:~852`）：應填 `run_s7_a4_eval.py` 的 SHA（或 S7_A4 樹 SHA）——本輪修改了 `run_s7_a4_eval.py`，因此**必須在正式執行後才填，且填入正式執行當下的值**。建議同時帶入本輪新增的 `formal_run_fingerprint.json` SHA 與 `formal_run_completion.json` SHA。
3. **未來的最終組合凍結 `dependencies` 清單**（orchestrator `required_roles` 含 `s4_metrics`、`b0_reference`、`streaming_scorer`、`renderer` 等）：若保管人把 S7_A4 檔案列入該清單，須使用最終版本。本輪新增／修改的 S7_A4 檔案：`s7_a4_env.py`、`s7_a4_env_probe.py`、`s7_a4_fixture.py`、`s7_a4_run.py`、`freeze_s7_env_receipt.py`、`build_s7_run_record.py`、`s7_a4_lock.py`、`s7_a4_eval.py`、`run_s7_a4_eval.py`、`s7_a4_data.py`、`synth_store.py`、`test_s7_a4_synthetic.py`。
4. `S7_P2/p2_data.py` 在匯入時把 `S7_A4/` 加進 `sys.path` 並 `import s7_a4_eval as a4`（不綁 SHA）；`s7_a4_eval` 新增了對 `s7_a4_run` 的延遲匯入，位置相同故不需調整。
5. 凍結清單中 `s4_metrics` 角色的雜湊是單一檔案；本輪新增的**環境收據**另外綁定其遞移依賴，EDB 轉移評分若要沿用同一個 `s4_metrics`，建議在 EDB 凍結收據中引用 `env_receipt_sha256`（同一環境）。

### 11.5 解鎖前待辦（主模型）
1. 在 kuo 上：`freeze_s7_env_receipt.py --metrics-dir <同 --metrics-dir>`（使用正式直譯器）→ 收據 SHA。
2. 以 `build_s7_run_record.py` 產生執行紀錄（需準備 `executions.json`：retry10 系列與 supervisor／watcher 的實際起訖、暫停原因與 `resumes_run_ids`；帳本含 encode、H CPU、parity）。
3. `run_s7_a4_eval.py --print-fingerprints`（帶 `--data-receipt --env-receipt --run-record`）取得 10 個綁定，簽發解鎖檔；準備空的 `--formal-run-dir`。
4. 單次執行；任何中止都需新修正案。
