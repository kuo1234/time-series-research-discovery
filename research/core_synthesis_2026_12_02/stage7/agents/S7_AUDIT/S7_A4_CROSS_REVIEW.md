# S7-A4 / S7-A5 唯讀交叉審查

審查日期：2026-12-10。目標為 `S7_A4` 最新提交 `b91ef20`（前一版 `04bf2b5`）及 `PREREG_S7.md` 的 S7-A4／S7-A5。**未修改 `S7_P1/` 或 `S7_A4/`，未執行候選指標，未 commit／push。** 本機執行 `PYTHONDONTWRITEBYTECODE=1 python3 -B -W error::ResourceWarning -m unittest test_s7_a4_synthetic`：72 tests passed；以本機 Stage 4 表執行 `check_s4_aliases.py`：34 項核對全數 passed。

## 結論摘要

- 指標轉接本體與 `S7_P1.official_metric_fn` 的資料載入、`evaluate_one` 呼叫及狀態映射等價；候選臂的 B0 限制由新 `GatedMetric` 有意接手。
- store 檔名、tag、hash 驗證及 gate-off H1 no-op 的主要路徑符合格式與語義。
- R→T→H 選擇、數值門檻、折號與 bootstrap seed、共同有效集合、零事件預先移除及 H 准入政策均符合 S7-A4/A5。
- 四項 R10 接線測試均有非 happy-path 測試，整套合成測試通過；但測試是合成／stub，沒有以完整真實資料執行 Phase 1。
- **尚不建議解鎖**：parity/store 的新鮮度與逐 ID B0 綁定核驗不足；另有公開的原始 evaluator 可不經解鎖檔直接計算候選指標。

## 1. `make_official_evaluator` 與 `official_metric_fn`

**【輕】本體等價；刻意差異是由外層 gate 解除 B0-only 限制。**

- `S7_P1/s7_p1.py:2354-2384` 與 `S7_A4/s7_a4_eval.py:495-510` 都載入同一 `s4_metrics`，以 `load_record(data_dir, sid)` 取得 label／`x`，分別轉為 `uint8`／`float64`，用同一個 `SimpleNamespace(id,dataset,family,train_end)` 呼叫 `evaluate_one(..., {method_name: score_float64})`。新預設 method 名為 `S7_A4` 而非舊預設 `S7_candidate`，是識別名稱差異。
- `official_error`、`official_vus_pr_status`、whole-series 的 VUS-PR/AUC-PR 篩選及 `metric_status` 狀態分支逐項相同：`S7_P1/s7_p1.py:2385-2409`；`S7_A4/s7_a4_eval.py:511-530`。兩者都只用 VUS-PR 決定 evaluator 的 `ok`；缺失／非有限 AUC-PR 在之後由共同失敗 mask 擋下，與舊路徑行為一致。
- 舊路徑在 evaluator closure 中驗 `arm=="B0"` 與 B0 SHA：`S7_P1/s7_p1.py:2351-2371`。新路徑把 float32 連續化與 B0 SHA 驗證移至 `GatedMetric`：`S7_A4/s7_a4_lock.py:266-285`；鎖定時只允許 `B0/b0_parity`，解鎖後才允許候選 scope。這是 A4 的刻意解除限制，不是 evaluator 本體差異。
- 狀態 adapter 的測試覆蓋官方錯誤、undefined、缺 VUS 列、NaN、錯 scope：`S7_A4/test_s7_a4_synthetic.py:1267-1310`。但這是 fake harness，沒有對同一真實輸入逐次呼叫新舊 evaluator 做整合式相等測試。

## 2. Store loader、命名、hash 與 H1/H2 融合

**【輕】主要讀取路徑符合；敏感度融合只驗檔案完整性，未重算公式。**

- `PointScoreStore._read_arm` 依 metadata 的 `point_scores[arm]["file"]` 載入 float32 一維向量：`S7_A4/s7_a4_eval.py:318-325`。上游 `load_score_store` 要求 `s7-streamed-point-scores-v1`、完整 arm 集、對應檔案存在，預設逐臂驗 dtype／長度／`point_score_sha256`：`S7_P1/s7_streaming_scores.py:1239-1337`。tag 使用 `B0__T7_k3` 等命名，與本次 loader 一致；`B0__T70/1` 是已停用舊 runner 的格式。
- loader 將 338 臂拆為 32 個主要臂與 306 個敏感度臂（無 H2 時 193＝21＋172）：`S7_A4/s7_a4_eval.py:158-220`。主要臂包括 B0/R/T7、H1/H2 及 `_fusion_w50`；H2 全域可用性不一致會以 `StoreIntegrityError` 停止：`:301-307`。
- gate-off 的 H1 在 writer 中把 `H1.npy` 寫成 B0 複本，metadata 標 `gated_off`：`S7_P1/s7_streaming_scores.py:1383-1415`。A4 loader 確認 `H1.npy == B0.npy`、主要 `_fusion_w50` 臂等於當前視覺臂，且 `expert()` 對 gate-off 回傳 `None`、不讀 H1 檔作專家；`fused()` 因此是當前組合的 no-op：`S7_A4/s7_a4_eval.py:378-445`。測試有負控制，證明把 B0 複本誤當專家會改變結果：`test_s7_a4_synthetic.py:269-316`。
- H2 可用時，主要融合由 `s7.fuse_rank_scores(..., 0.5)` 重算並逐位元比對：`S7_A4/s7_a4_eval.py:378-401`。敏感度 `_fusion_w30/w70` 陣列有 hash/shape 驗證，但 `_verify_fusion` 只重算主要權重 50；這些敏感度臂若內容與 metadata hash 一致但融合語義錯誤，loader 不會自行發現。建議在解除鎖前補對敏感度 H fusion 的語義驗證或明確記錄此信任邊界。

## 3. 巢狀選擇與數值規則

**【輕】符合 S7-A4/A5。**

- 固定順序 R→T→H、每槽使用當前組合比較候選：`S7_A4/s7_a4_eval.py:820-900`。候選 whitelist 是 R1a/R1b-x30/R1b-k3/R2、T7、H1/H2：`:47-55,801-808`。
- 內層每候選由 `S7_P1.accept_greedy_candidate` 計算 1,000 次組級 bootstrap，seed=`202712100702+fold`，並套用 Δ≥.01、CI 下界>0、三層各≥−.02：`S7_P1/s7_p1.py:1726-1766`；A4 在決策前先拒絕非有限差值：`S7_A4/s7_a4_eval.py:865-879`。全池 final 使用 fold 0／seed 202712100702：`:915-918`。
- 外折以 `make_outer_folds` 的來源組 hash 分折；選擇只用訓練組，held-out 組產生 OOF：`S7_A4/s7_a4_eval.py:925-985`；折公式及 bootstrap 常數為 `S7_P1/s7_p1.py:30-37,1769-1772`，與 prereg `PREREG_S7.md:24-27` 相同。
- 外折判定先嚴格拒絕 NaN／缺層／倒置 CI，再套用預登記的 +.02、下界>0、各層≥−.03：`S7_A4/s7_a4_eval.py:711-722`，轉呼叫舊分類器的有限值輸入；符合 `PREREG_S7.md:68-74`。
- 交互作用表使用 5 個 R 水準（含 none）×T7、全體與三層；採組等權，10,000 次組級 bootstrap seed 202712100703：`S7_A4/s7_a4_eval.py:1080-1131`，符合 A5 `PREREG_S7.md:194-197`。

## 4. 共同有效集合、零事件、2% 與 H 准入

**【輕】符合已採納的 S7-A5。**

- Phase 1 先由 label 預移除零事件序列、記 ledger，再開始任何主要臂官方指標：`S7_A4/s7_a4_eval.py:1505-1531`。它們另行揭露、不進 2% 分子；共同失敗以 589 原始 pool 為分母：`:633-694,1540-1548`。`run_s7_a4_eval.py:141-145` 的 store/hash/parity 檢查在此之前，但不計算 arm metric。
- 共同 mask 用全部主要臂的失敗聯集，狀態非 ok、VUS-PR/AUC-PR 缺失或非有限皆排除；H1 gate-off 的 expert-only 臂由 `applicable` 排除在該臂定義域外：`S7_A4/s7_a4_eval.py:586-630,633-694,1533-1543`。敏感度臂不在 mask 或選擇空間。
- Eva 表在固定的 Eva 343 母體上共同排除，global mask 已排除者不重複計入；額外 table exclusions 以含零事件前總數的 343 為分母：`S7_A4/s7_a4_eval.py:1137-1262,1607-1614`。
- H1 的 Pearson 中位數只用 gate-open 序列；oracle gap 對全部訓練序列計算，gate-off gap 為 0；active source group 至少 8 組，且 H2 全部 active。實作與措辭在 `S7_A4/s7_a4_eval.py:728-774,847-862`，符合 `PREREG_S7.md:154-156,187-193`。

## 5. R10 四項接線測試及測試限制

**【輕】四項均非僅 happy path；仍缺真實資料整合測試。**

1. 外折標籤不變性：改第 4 折 held-out 標籤，該折 selection audit 位元級不變、其 OOF metric 改變，並以其他折作正控制：`test_s7_a4_synthetic.py:473-512`。
2. H1 gate-off no-op：驗證儲存的 H1 是 B0 複本、naive re-fuse 會變、正式路徑不變，且不呼叫 `expert:H1`：`:269-316`。
3. 白名單：檢查 338/32/306 分割、拒絕 sensitivity/未知臂，並 spy 主要選擇只讀 primary 臂、放入會贏的 sensitivity trap：`:153-238`。
4. NaN/空集合 fail-closed：分類器 NaN、空 strata、空 cohort、單臂 metric 失敗、超過 2% 且在 nested selector 前停止等：`:619-797`。

全套 72 tests 已在本機通過；另有五項 monkeypatch mutation 測試結果記載於 `S7_A4/S7_A4_REPORT.md:35-37`。限制是資料與 harness 均為合成/stub，沒有以完整 589/343 真實 cohort 執行 Phase 1；真實 S4 別名核對只讀名稱欄位，沒有讀取或驗證指標值。

## 6. 解鎖與候選指標路徑

**【嚴重】CLI 正常路徑 fail-closed，但存在兩個解鎖前缺口，故目前不可解鎖。**

### 6.1 原始 evaluator 可繞過 unlock file

`run_s7_a4_eval.py` 的正式 `phase1` CLI 要求 unlock file 與 alias record，並在 `GatedMetric` 建立後才進 Phase 1：`run_s7_a4_eval.py:112-124,157-185`；`run_phase1` 也先 `lock.authorize`：`S7_A4/s7_a4_eval.py:1505-1509`。但 `make_official_evaluator()` 本身是公開、無 gate 的 callable，直接呼叫 `evaluate(sid, score)` 就會載入標籤並呼叫官方 `evaluate_one`：`S7_A4/s7_a4_eval.py:487-533`。因此存在「沒有解鎖檔而計算候選指標」的模組 API 路徑（報告也在 `S7_A4/S7_A4_REPORT.md:65` 揭露此限制）。若 A5 要求程式層任何路徑都 fail-closed，這是阻擋項；至少應將 raw callable 收入不可直接取得的受控介面，或在函式本身要求已授權 gate。此審查未修改程式。

### 6.2 parity JSON 未充分綁定目前 B0 store

`check_parity_against_store()` 檢查 passed、589 ID、row status、差值欄位不超容差，以及 token/image SHA：`S7_A4/s7_a4_eval.py:1402-1446`；但**沒有**核對每列 `b0_point_score_sha256` 與目前 `meta.point_scores.B0.point_score_sha256`，也不核對 `official_S4_BENCH_PCW_x30_VUS-PR`、`recomputed_S7_B0_VUS-PR` 的差是否等於 `absolute_difference`，或 parity `input_sha256` 是否匹配目前輸入。測試 fixture 本身沒有上述值仍可通過：`S7_A4/test_s7_a4_synthetic.py:1225-1239`。目前 store loader 也只把 `series_length` 與 cohort row 對上，未把 store `raw_series_sha256`/provenance 綁回執行時 manifest：`S7_A4/s7_a4_eval.py:327-377`；CLI 解鎖 bindings 僅含 store metadata fingerprint、parity JSON SHA、cohort IDs 等：`run_s7_a4_eval.py:144-151`。

因此有 stale/不一致 parity 與 store 仍被接受的可能，尤其同 token/image 但 B0 分數或原始資料指紋已改時。解鎖前應至少逐 ID 核對 B0 點分數 hash、reported official/recomputed/difference 三者一致、Parity input fingerprint，以及 store provenance 對目前 manifest；並新增錯誤 fixture 測試。parity JSON SHA 只固定檔案內容，不替代上述語義核驗。

## 7. `check_s4_aliases.py` 別名判定

**【中】本次實際別名結論正確；核對紀錄的 stale-input 驗證不完整。**

- 本機實跑 34 項全數通過。S4 表的 `method` 欄確有 `RAW_x30`、`PCW_k3` 等方法名；舊 runner 的二元別名第二個名稱 `AP_x30_ovl_PONLY`／`AP_k3_ovl_PCW_PONLY` 是 `METHOD_KEYS` 的內部分數鍵，不是表的 method 名。腳本把 score key 去掉 `score_` 後確認不在 method 欄，並核對 `METHOD_KEYS` 與 RAW/PCW 差異：`check_s4_aliases.py:93-112`；舊別名來源為 `S7_P1/run_s7_phase1.py:179-187`。故「第二個名字不會命中」的主張正確。
- 腳本也檢查表格唯一 `(id,method)`、每方法覆蓋所有 IDs、方法存在於 S4 報告與 `METHOD_KEYS`。但 `verify_record()` 驗證時只重算 S4 table SHA，並比較 alias map/score-key claims；不重算/比對 record 內 `analyze_dev_core`、S4 report、harness 的 SHA，也不重新執行 checks：`check_s4_aliases.py:121-154`。這些輸入在產生紀錄後若變更，舊 record 仍可被 phase1 接受。建議 verify 時一併核對輸入 SHA，或由 CLI 將當前檔案路徑傳入重驗。

## 最終判定

由於 §6 的直接 evaluator bypass 與 parity/store 綁定不足，在完成修正與測試前不應簽發 unlock file。沒有修改任何 S7_P1/S7_A4 程式檔案。

FIX_BEFORE_UNLOCK

## 第二輪（`e98e99e` 唯讀複審）

審查日期：2026-12-10。逐項複核 `e98e99e` 修正的 §6.1、§6.2、§7 與敏感度融合；未修改 `S7_P1/` 或 `S7_A4/`，未計算候選指標，未解鎖、commit 或 push。`git diff --check b91ef20 e98e99e` 通過。

### §6.1 原始 evaluator 路徑：已修正

`make_official_evaluator` 已移除；公開建構子 `make_gated_official_metric` 回傳 `GatedMetric`。私有 `_make_official_evaluator` 執行前會消耗同一 `EvaluationLock` 簽發的單次 token，token 綁定 series、arm、scope、score SHA；鎖定時只能為一次寫入的 B0 digest registry 簽發 `B0/b0_parity` token。以公開名稱掃描與直接呼叫 raw callable 的測試覆蓋此邊界。對 `consume_token` 放行的突變，`test_private_raw_evaluator_is_useless_without_a_live_token` 失敗，突變被攔截。

### §6.2 parity/store 綁定：已修正

`check_parity_against_store` 現在核對 cohort ID 集合、當前 parity input fingerprints（頂層及逐列）、每個有效 store ID 的 B0 point-score SHA、official/recomputed/difference 的一致性，以及頂層最大差值；store provenance 另與本次重算的輸入指紋及執行時 manifest raw SHA 綁定。對移除 B0 digest 比對的突變，`test_b0_in_the_store_changed_after_parity_is_detected` 失敗，突變被攔截。88 項合成測試包含過期／缺漏指紋、數值不一致與 store provenance 錯誤案例。

### 敏感度融合：已修正

`PointScoreStore._verify_fusion` 會重算 48 個視覺臂、可用 H 專家及 w30/w50/w70 融合；H1 gate 關閉時要求融合結果等於該視覺臂本身。對只驗證 primary visual arms、跳過 sensitivity visual arms 的突變，`test_semantically_wrong_sensitivity_fusion_with_a_consistent_hash_is_rejected` 失敗，突變被攔截。

### §7 alias record 與當前 DEV manifest：仍未修正

`verify_record()` 雖會重新核對 S4 table、`analyze_dev_core.py`、S4 report、harness 四項 SHA 並重跑名稱檢查，但其簽名沒有當前 manifest 輸入，重跑 `run_checks()` 時也未傳 `manifest_ids`。目前 `--manifest` 仍是 alias record 建立時的可選參數；Phase 1 呼叫 `verify_record()` 時亦未提供當前 DEV manifest。因此，一筆未做 manifest ID 集合核對、但其他項目通過的 record，仍可在 verify 階段被接受。以現有合成 fixture 驗證：`build_record()` 未傳 `manifest_ids` 時 status 為 passed，`verify_record()` 接受該紀錄，且 record 中沒有 `table_ids_equal_dev_core_manifest_ids` 檢查。這留下 S4 table ID 集合未必對應目前 DEV manifest 的 stale-input 缺口。

全套命令 `PYTHONDONTWRITEBYTECODE=1 python3 -B -W error::ResourceWarning -m unittest test_s7_a4_synthetic`：88 tests passed（106.9 s）。三項定向突變（raw token consumption、parity B0 digest binding、只驗 primary visual arms）各由指定測試攔截，皆為 1 failure／0 error。

## 第二輪判定

§6.1、§6.2 與敏感度融合修正通過複審；§7 的當前 manifest ID 集合重驗缺口仍在。修正並補測前，不應簽發 unlock file。本輪未解鎖。

FIX_BEFORE_UNLOCK

## 第三輪（R11 修正）

審查日期：2026-12-11。目標為 S7_A4 最新提交 `fb97f87`，依 R11 §5 複核 5C、5D、5A 與九項 unlock bindings。唯讀比對程式及測試；未執行任何指標，未改 `S7_P1/` 或 `S7_A4/`，未中斷全池 encode，未 commit／push。

### R11-5C：exec 的 metric 路徑

**結論：在現有 `s4_metrics.py` 與相同 Python／第三方套件環境下，數值路徑等價。**

`load_s4_metrics_module()` 先雜湊 `--metrics-dir/s4_metrics.py` 位元組，再以相同位元組 `compile`／`exec`，而 parity 輸入指紋也取自這個路徑。S7_P1 parity 由 `--harness-dir` 正常 import；CLI 會拒絕兩個目錄內內容不同的同名檔。即使兩路徑不同但內容相同，現行 `s4_metrics.py` 沒有相對 import，也沒有以 `__name__`、`__package__` 或 `__spec__` 決定 metric 行為；唯一的 `__name__` 分支是 CLI 的 `__main__` guard。`__file__` 被設為已驗證來源路徑，僅在 CLI 主程式記錄 code SHA 時使用，不參與 `evaluate_one()` 計算。模組全域是常數及函式；evaluator 與 label loader 共用同一個 exec 模組物件，沒有發現會使 exec／正常 import 改變數值的全域狀態差異。A4 與 P1 的 method 名稱不同，但 `evaluate_one()` 對名稱只作輸出標記，不影響分數。

仍須遵守報告 §10 的邊界：第三方套件版本不是這次新增的 binding；這不構成 exec 與 import 的差異，但 parity 與後續執行必須使用核准的同一環境。

### R11-5D：receipt 陣列是否就是 evaluator 輸入、以及耗時

**結論：是，canonical array bytes 與 evaluator 送入 `evaluate_one()` 的值逐位元相同。**

receipt 與 evaluator 都呼叫同一已驗證 `s4_metrics.load_record()`。receipt 對 `record["x"]` 轉成 C-contiguous `float64` 後雜湊、對 `record["label"]` 轉成 C-contiguous `uint8` 後雜湊；evaluator 正是以 `np.asarray(..., dtype=np.float64/uint8)` 傳入這兩種 dtype。shape、原始 dtype、長度也一併綁定。Phase 1 在任何候選計算前完整驗 receipt，之後 `VerifiedRecordLoader` 每次載入再驗 canonical array digest。NPZ 檔 SHA 在凍結與前置完整驗證時另核對；它沒有取代 array digest。

只讀 stat 遠端實際資料：589 個 eligible ID 加上 Eva-350 歷史表額外 7 個 ID，共 **596 個 NPZ、85.19 MiB，無缺檔**（目錄共 1,120 個 NPZ）。凍結器逐檔載入陣列並另讀取 NPZ 計算 SHA；依此資料量，估計約 **1–3 分鐘**，保守預留 5 分鐘。這是容量推估，沒有實際執行凍結器或量測；Phase 1 前置完整驗證還會再做一輪。

### R11-5A：x30 mismatch 診斷

**結論：主計算與 S7_P1 reducer 的容量／分母判斷及 fallback 一致；R2 僅提供上下界合理。**

診斷直接使用凍結的 `s7.x30_topk_capacity()`，並以同一 float32 `ceil(n_valid * .3)` 判斷容量不足；B0、R1a 的合法參考數、R1b 的合法 block 數及少於 3 個單位時回退 B0 的規則，均對應 `score_reference_scheme()`／`score_patch_grid_variant_specs()`。R2 清洗所刪除的是依 token raw-x30 排序的未知子集，故依合法／非法 reference 數給下界與上界；生產路徑的 raw features／scores 有有限值檢查，符合其固定刪除數假設。現有測試有將非 R2 flags 逐 query 對 reducer 比較，以及驗 R2 區間包住實際合成 reducer 結果；尚無 589 條的實際診斷輸出。

一處需精確解讀：`R1b-k3` 沒有自身的 x30 reduction，但若 legal blocks 少於 3，S7_P1 會回退到 B0；診斷也會在該分支繼承 `b0_bad`。因此「R1b-k3 一律為 0」只能描述沒有 fallback 時，不是普遍保證。程式有計入 fallback，並未發現 reducer 不一致；全池診斷完成時應照實報告其值，不應預先寫死為零。

### 九項 unlock bindings 與全池產物

**結論：新增 bindings 不會自行使目前 store 或 parity 失效；舊的五項 unlock 檔則會按預期失效。**

Phase 1 重新計算並要求九項值：P1／A4 tree、store fingerprint、parity JSON、cohort IDs、實際執行的 metric module、目前 parity-input 字典、data manifest、parity 後產生的 data receipt。當 store／parity 確實對應凍結的 P1 tree 與目前輸入，且全池 parity 通過後以同一 manifest、metrics source 產生 receipt，這些值會綁定既有產物，而非重寫或改判它們。新 A4 tree 與 receipt 會要求主模型簽發新的九項 unlock；不可沿用舊解鎖檔。

因此本次程式複審無須先修 S7_A4；仍須等全池 B0 parity 589/589 通過、凍結並驗證 receipt，再由主模型簽發綁定九項的解鎖檔。未計算候選臂指標。

READY_FOR_UNLOCK_AFTER_PARITY
