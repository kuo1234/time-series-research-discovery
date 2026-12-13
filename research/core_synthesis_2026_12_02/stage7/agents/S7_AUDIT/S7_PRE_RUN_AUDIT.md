# Stage 7 第一階段：執行前唯讀審查（S7_PRE_RUN_AUDIT）

審查日期：2026-12-09。範圍：`stage7/PREREG_S7.md`（凍結於 `d173aa2`，之後未改）、`STAGE7_BRIEF.md`、`COMPONENT_CATALOG.md`，對照 `stage7/agents/S7_P1/*`（commit `65492a5`）與其引用的 `stage4/harness/{s4_vit4ts,s4_metrics,s4_baselines}.py`、`stage4/agents/S4_ROBUST/robust_runner.py`、`stage4/agents/S4_MAIN/lab.py`。

審查限制遵守情況：只讀程式、測試、報告與預登記；未讀 P5／Stage 6 結果；未 ssh；未修改任何既有檔案、未 commit／push。報告 `S7_P1_REPORT.md` 與 `b0_parity.*` 只有 parity 與技術檢查，未出現候選元件的效果數字。唯一的本機執行是用 repo 內的輸入清單（`dev_series_v1.csv`、`groups_v1.csv`、lineage 排除名單）呼叫 `build_cohort_metadata`，以及用 numpy 驗算 ceil 的浮點行為；沒有讀任何分數或指標。本機沒有 torch，所以沒有重跑單元測試；測試結果採用報告所述（11/11），我只審查測試內容。

## 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| **嚴重** | 3 | S1 CUDA 距離函式的參考索引錯誤；S2 沒有對「S7 自己的 B0 流程」做逐序列 parity；S3 token 來源／覆蓋未解且與預登記 §8 衝突 |
| **中度** | 6 | M1 x30 的 ceil 在 float32 與 float64 不同；M2 H1 在 ACF 閘關閉序列上的准入與融合定義不明且前後不一致；M3 最終組合的 bootstrap 折號未規定；M4 測試未覆蓋正式路徑；M5 NaN／指標錯誤序列被靜默丟棄；M6 沒有端到端 runner |
| 輕度 | 6 | L1–L6，見 §3 |

**結論：FIX_BEFORE_RUN**（最後一行再次標示）。

---

## 1. 逐項核對（1–9）

### 項目 1　資料池　→ **符合**

| 子項 | 判定 | 證據 |
|---|---|---|
| 600 dev_core IDs（UCR 250＋Eva 350） | 符合 | `s7_p1.py:1059-1070`；本機以 repo manifest 重跑，確認恰為 600 |
| 扣除 lineage 名單 | 符合 | `s7_p1.py:1098-1105`；實測：排除 11 個 ID（名單 10 個 group），剩 589 ID／286 組 |
| 來源組依 `groups_v1.csv` | 符合 | `s7_p1.py:1071-1097`；缺少對映時 raise，不會靜默；`groups_v1` 沒有重複鍵（實測 0 個） |
| 外折公式 | 符合 | `s7_p1.py:1050-1052`：`int(sha256(group_id+"|S7|20261209").hexdigest()[:8],16) % 5 + 1`，與 PREREG §1 逐字一致；測試 `test_s7_p1_synthetic.py:204-211` 也固定它。實測折內序列數 94／175／128／110／82 |
| 分層 | 符合 | `s7_p1.py:1107-1116`：UCR2021→UCR；TSB-AD-U 以 `event_count` 分 MULTI（≥2）／SINGLE（=1）；TSB 事件數為 0 時 raise。實測 246／182／161 |

備註：有 28 個 group 同時含 UCR 與 TSB-AD-U 序列、30 個 group 跨層（實測）。分組依 group 切折、分層依序列，兩者都與預登記一致；層內的組平均只計該層的序列（`s7_p1.py:948-958`），合理。3 條零事件序列（UCR）VUS-PR 未定義，見 M5。

### 項目 2　指標　→ **符合**（附帶 M5）

| 子項 | 判定 | 證據 |
|---|---|---|
| 官方 harness 的 whole-series VUS-PR、`find_length_rank` | 符合 | `s7_p1.py:1512-1547` 只呼叫 `s4_metrics.evaluate_one`；`s4_metrics.py:111` `find_length_rank(raw_x, rank=1)`、`:148-151` `get_metrics(..., slidingWindow=window)`；只取 `scope=="whole_series"` |
| 組內平均後組等權 | 符合 | `s7_p1.py:908-926`、`:929-945` |
| mini-lab 不參與選擇 | 符合 | `lab` 只用於 `own/render/_sha`（token cache 查找）與 `period_acf`（H1，預登記明定）；沒有 `lab.metrics`／`vus_pr` 的呼叫 |

### 項目 3　B0 與 S4_BENCH 一致　→ **偏離（嚴重，S2）**

- 報告的 1.1e−16 是真的，但它量到的只是**官方指標函式的可重現性**：`check_b0_parity.py:99-128` 讀的是 S4_BENCH 已存的 `score_AP_x30_ovl_PCW_PONLY` 分數，再丟進 `evaluate_one`，與同一批 S4_BENCH 逐序列表比較。
- 比較的是同一指標（whole-series VUS-PR）、同一序列集合（600 IDs，依 PREREG §6.1 不套 lineage 排除；`check_b0_parity.py:24-64,81-93`，且有 ID 與 raw_sha256 的來源核對 `:99-103`）。這部分沒有問題。
- 問題：S7 的 B0（`score_visual_component(reference_component=None, use_t7=False)`，`s7_p1.py:587-629`：token→`fit_pcw`→`patch_distance_matrix`→`x30`→`patch_grids_to_official_points`）**從未跟 S4_BENCH 的 B0 比過**。報告也沒有這樣宣稱，但 PREREG §2 寫「S4_BENCH 的實作，數值必須與 S4_BENCH 逐序列表一致」，§6.1 的實質目的就在於此。
- 差異來源（都在未檢查的路徑上）：(a) token 來源與精度，見項目 8；(b) PCW 實作：S4_BENCH 先以 float32 memmap 做位置置中，再串流式 float64 ZCA（`s4_vit4ts.py:797-900`），S7 全部載入 float64 後再轉 float32（`s7_p1.py:252-274`）；(c) x30 的 ceil，見 M1；(d) S4_BENCH 為 float32 GPU 與可選 TF32，S7 的 CPU 路徑為 numpy。
- 影響：Δ 是 S7 內部配對，所以相對差本身不受 B0 身份影響；但 §5 的基準表、「B0＝S4_BENCH」的宣稱，以及 600 IDs 的外折 B0，都沒有保證。
- 建議：**實作修正**。在任何候選臂之前，用 S7 的 B0 流程對全部可得 ID 重算，與 S4_BENCH 已存的點分數（`score_AP_x30_ovl_PCW_PONLY`）逐點比較，再比較官方 VUS-PR。若在 fp16 token 或 M1 的 ceil 慣例下無法達 1e−6，需要**具名修正案**，事先寫明該路徑的容差（例如點分數最大差與 VUS 差的上限），並在看任何效果數字前凍結。

### 項目 4　元件定義

| 元件 | 判定 | 證據與備註 |
|---|---|---|
| R1a（排除帶 ≥ 480） | 符合 | `s7_p1.py:25,526-531`；`legal_reference_mask` 以 `abs(Δstart) ≥ gap`（`:146-154`）；<3 個合法參考回退 B0（`:529-531`） |
| R1b-x30／R1b-k3 | 符合 | `s7_p1.py:194-226,540-553`：絕對起點 `//960` 的半開區塊（區塊邊界有單元測試 `test:31-48`）；每 query patch 取區塊最小；x30 為 ⌈.3·區塊數⌉（`:157-178`）；k3 為第 3 小（`:181-191`）；<3 區塊回退 B0（`:550-553`）。區塊內仍套 B0 的 240 排除帶，符合「合法參考」語意 |
| R2（SP-REF q=10%） | 符合（附 L1、L5） | `s7_p1.py:436-456,495-503,532-539`；用 raw-x30 逐視窗分數（對 `normalize_features(source)` 以 B0 算，取 225 patch 平均 `:608-614`，與 `robust_runner.py:131-140` 的視窗分數同義）；Σ 仍用全窗 PCW（只換參考）；查詢視窗全保留；query 層級 <3 回退 B0（`:533-539`）。與 S4_ROBUST 的差異見 L5 |
| 少於 3 個回退 B0 | 符合 | 三者都有；`apply_fallback`（`:229-241`）有單元測試。注意測試走的是 `score_reference_scheme`，正式路徑是 `score_patch_grid`，見 M4 |
| T7（k∈{1,3}、池化→L2→重估 PCW→調和平均） | 符合（附 L2） | `s7_p1.py:277-305,625-628`；k=3 為不重疊 3×3 平均池化→5×5 網格、`l2_normalize_tokens`、再 `fit_pcw`（順序有測試 `test:66-89`）；兩尺度各自走完整的 patch→點分數流程，再對**點分數**取調和平均（`:308-314`） |
| H1（`period_acf`、ACF(m)≥.5、stumpy） | 符合 | `s7_p1.py:632-690`：m 取自傳入的 `lab.period_acf`；ACF(m) 用同一 FFT 慣例（`:640-647`，與 `lab.py:186-199` 相同）；`stumpy.stump(values, m, ignore_trivial=True)`＋`_cover_subsequence`（與 `s4_baselines.py:103-112,166-168` 一致）。額外條件 `3 ≤ m ≤ len/2`（`:676`）預登記未寫，但只在閘開後排除不可算的週期，且會寫入 `info`，歸輕度（L6） |
| H2（HYDRA README 預設） | 符合（附 L3） | `s7_p1.py:693-721`：`HYDRA(30, mode="approx")`、`compress_and_score_multi`、`ensemble_maxpool_windows`；有長度與有限值檢查；commit 與授權已記錄 |
| 融合（序列內百分位秩、權重 .5） | 符合 | `s7_p1.py:895-905`：平均秩除以長度；預設 .5 |
| 准入門檻（缺口 ≥ .03 且 Pearson 中位 < .5，訓練折） | 符合（附 M2） | `s7_p1.py:961-1004`；門檻硬編碼為 .03／.5，與預登記一致；只在訓練 ID 上呼叫（`:1240-1254`）；缺口為組等權平均 |

### 項目 5　巢狀選擇　→ **符合**（附 M3）

| 子項 | 判定 | 證據 |
|---|---|---|
| 順序 R→T→H | 符合 | `s7_p1.py:1217` |
| 每槽取 Δ 最大者，不遞補次佳 | 符合 | `:1039-1040`（`max` 取最大 Δ；通過與否只看那一個） |
| 接受條件 Δ≥+.01、CI 下界>0、三層≥−.02 | 符合 | `:1033-1036`；層內 NaN 會被拒絕（保守） |
| bootstrap 1,000 次、seed 202712100702＋折號 | 符合 | `:30-32,1017-1021`；各槽共用同一 seed，與「seed＋折號」字面一致 |
| 每折最多 3 個元件 | 符合 | 槽位結構 `:1215-1217` |
| 外折只用折外選出的組合 | 符合 | `nested_outer_evaluate`（`:1357-1375`）：`train` 排除 `test_ids`；選擇只看 `train`；`test_ids` 只用於套用選出的組合。有單元測試（`test:254-300`） |
| 最終組合在全池同一規則 | **無法判定** | 沒有對應函式或 runner。`nested_select` 需要 `fold`，預登記沒有規定最終組合用哪個折號，見 M3 |

### 項目 6　主要判準　→ **符合**（附 M6）

| 子項 | 判定 | 證據 |
|---|---|---|
| 四種判定的條件 | 符合 | `classify_primary_result`（`s7_p1.py:1143-1163`）：HARMFUL（上界<0）→ NO_ZERO_SHOT_GAIN（CI 含 0）→ EFFECTIVE（Δ≥.02、CI 下界>0、三層≥−.03）→ 其餘 POSITIVE_SMALL。邏輯互斥且完整 |
| 外折 bootstrap 10,000、seed 202712100701、組級 | 符合 | `:29,31,1447-1469` |
| 必報：元件選中次數 | 符合 | `:1356,1371-1373` |
| 必報：逐層、單元件外折差值、AP | 符合 | `:1455-1458`、`:1405-1436`、`:1402-1403`（AP 取 `AUC-PR`） |
| 必報：halo 剖面、固定候選預算召回 | 符合（函式層） | `halo_distance_profile`（`:745-812`）與 `fixed_candidate_budget_recall`（`:815-892`）與 `STAGE6_PLAN_DRAFT.md:55-65` 的規格逐項核對：六個距離區間、遠端正常點<240 記不適用、主要量為（17–60 與 61–120 兩區平均）−（>960）、候選數 ⌈p·N⌉、NMS 距離<120、同分取較早、p∈{.5,1,2,5,10}%、唯一點覆蓋、事件長度三分位——都一致。但沒有任何程式把它們接到輸出，見 M6 |

### 項目 7　敏感度（§7）　→ **無法判定／未實作**（不影響選擇，符合「不進入選擇」）

- 沒有任何敏感度程式，也沒有 runner。`nested_select` 與 `nested_outer_evaluate` 沒有讀取敏感度參數，所以不會污染選擇。
- 參數化現況：`sp_ref_keep_ids(q=)`、`fuse_rank_scores(weight=)`、`block_min_patch_distances(block_width=)`、`pool_tokens_nonoverlap(k=)` 有參數；但正式路徑 `score_patch_grid` 把 R1a 的 480、R1b 的 960、T7 的 k=3 寫死為模組常數（`s7_p1.py:527,543,304`）。要跑 §7 需要小幅改動（見 L6）。

### 項目 8　token cache 問題　→ **偏離（嚴重，S3）**

先更正前提：實作**沒有任何重新 encode 的程式**。`load_saved_token12`（`s7_p1.py:65-90`）與 `load_readonly_lab_cache_token12`（`:93-143`）都是唯讀，cache 缺失就 raise。所以你問的三點如下：

1. **重新 encode 是否與 S4_BENCH 同模型、同渲染、同前處理**：**不適用／無法判定**。沒有 encode 程式可核對。若之後要補，必須使用 `s4_vit4ts.py` 的官方路徑（pinned open_clip 模型、fp32、`encode_image`、`render_views` 前處理），而不是 `lab.tokens`（`lab.py:82-102`，經 `s2_fork_encoder.ForkEncoder`，另一份實作，且預設裝置為 mps）。
2. **重新 encode 後 B0 是否再做 parity**：**偏離**。完全沒有 token 層級的 parity（見項目 3）。
3. **是否會靜默混用不同來源的 token**：**有風險**。三個來源並存：
   - (a) S4_BENCH `token12`：實測程式 `s4_vit4ts.py:1060,1068` 只對 **UCR 且 T≤30000** 儲存，且是 **float16**（形狀 n×15×15×896）。這正好是報告的 169/600；Eva 350 全部沒有。
   - (b) S4_MAIN `lab` cache（`tok_<imagehash>_12.npz`，float16）：由另一個 encoder 實作產生。S4_ROBUST 的 runner 對長 TSB 序列裁到 40,000 點再渲染（`robust_runner.py:217-222`），所以那批 cache 的影像雜湊對完整長度序列很可能不命中；命中與否未稽核。載入器正確丟棄尾端額外視窗並只留官方的 `arange(0, T-W+1, 60)` 起點（`s7_p1.py:122-131`）。
   - (c) 新 encode（不存在）。
   兩個載入器各自獨立，回傳的 meta 只有各自的欄位，**沒有強制記錄、也沒有互相核對**。`lab` 載入器還沒有拿 S4_BENCH meta 內已存的 `render_settings.image_sha256`（`s4_vit4ts.py:1106`）與自己算出的影像雜湊對照，這是一個零成本、能證明渲染等價的檢查，目前缺。
   - 同一序列在所有臂內使用同一份 token，所以配對 Δ 一致；混用的危險在於 B0 不再是「S4_BENCH 的 B0」，且不同序列的 token 精度（fp32→fp16 vs 另一 encoder 的 fp16）不同。

   另外，預登記 §0 與 §8 寫「不需新 encode」「重用 S4_BENCH 的 token cache」，與「只有 169/600 有 token」直接衝突。

建議：**需要具名修正案**，在看到任何效果數字之前寫明：(i) 每個 ID 的 token 來源規則（優先序、禁止混用的判斷、必須在輸出表逐 ID 記錄來源）；(ii) 缺 token 的 ID 一律走官方 `s4_vit4ts` encode 路徑，逐次寫入 ledger；(iii) token 層級 parity 的容差與流程（項目 3 的修正）；(iv) 若容差過不了的序列要怎麼處置（預先決定，不能事後挑）。同時實作修正：把來源與影像雜湊寫進每序列的 meta，並加入雜湊對照。

### 項目 9　風險

| 風險 | 判定 | 說明 |
|---|---|---|
| 依結果決定的程式路徑 | 符合 | 沒有看到。唯一的外部旗標是 `hydra_available`（`s7_p1.py:1176-1183,1194`），必須由 H2 smoke（記錄在案）決定，不得依效果決定。M2 的處理方式也要在執行前定案 |
| 標籤洩漏 | 符合 | 標籤只在 `official_metric_fn`（`:1533`）與描述性 halo／budget 函式使用；選擇只在 `train` ID 上呼叫指標；H1／H2 只讀 `x`；`s7_hydra_smoke.py:38` 明確不讀標籤 |
| 靜默丟棄序列 | **偏離**（M5） | |
| seed／fold 不一致 | 符合（附 M3） | `fold_for_group` 同時用於折的建立（`:1132-1140`）與 seed 的折號（`:1360-1363`）；最終池的折號未定 |
| 與預登記不符的硬編碼 | 符合 | 常數 `:21-34` 與 `:1035,968-969,749,821` 與預登記及 Stage 6 規格逐一核對，無不符；額外常數只有 `3 ≤ m ≤ len/2`（L6）與 T7 的 top-row 數（L2） |
| 合成測試用真實資料形狀 | **偏離**（M4） | |

---

## 2. 嚴重與中度項目詳述

### S1（嚴重）`patch_distance_matrix` 的 CUDA 分支用查詢子集當參考池

- 條文：PREREG §8「每個臂約一次全池 kNN」，且 `s7_p1.py:1-10` 與報告的運算估計以 GPU 為前提。
- 實作：`s7_p1.py:369-374` 先建 `q = x[queries]`（正規化），再 `r = q.index_select(0, ref_index)`；參考向量取自**查詢子集 `q`**，不是全視窗 `x`。CPU 分支（`:354-356`）則正確取 `x[refs]`。
- 觸發：`score_patch_grid`（`:509-512`）每次只傳 4 個 `query_ids`。`ref_ids` 通常含 4 以上的視窗編號，`index_select` 會越界而 crash（大聲失敗）；若參考編號恰好都 <4（極短序列），則會**靜默**用錯誤的參考。CUDA 路徑沒有任何測試（測試都跑 CPU 預設）。
- 影響：GPU 無法使用，或在邊界案例給錯的結果；CPU 路徑每個 query 批次都重新正規化全部參考（1,500×225×896 約 1.2 GB 的 float32），對全池不可行。
- 建議：**實作修正**。CUDA 分支改為先把 `x[refs]` 取出並正規化（每個序列只做一次，批次迴圈外），再加 CUDA 與 CPU 的數值等價測試（真實形狀：n×225×896、refs≠queries）。

### S2（嚴重）沒有對 S7 自己的 B0 流程做 parity

見項目 3。這是 PREREG §6.1 的實質缺口，不是技術細節。

### S3（嚴重）token 來源／覆蓋與 §8 衝突

見項目 8。報告已誠實說明「覆蓋尚未逐 ID 證明」，但在此狀態下無法開跑，且需要修正案。

### M1（中度）x30 的 ⌈.3·n⌉ 在 S4_BENCH 與 S7 不同

- 條文：PREREG §2「最小 ⌈.3·區塊數⌉」；B0 必須與 S4_BENCH 一致。
- 實作：S4_BENCH 在 float32 做 `torch.ceil(valid_count.float() * 0.30)`（`s4_vit4ts.py:537`）；S7 用 float64 的 `math.ceil(0.30 * len)`（`s7_p1.py:176`）。
- 實證：我用 numpy 的 float32 運算驗算，3,000 個計數裡有 125 個不同，例如 n=50 時 S4_BENCH 取 16、精確值為 15；n=100 時 31 對 30；n=1,500 時 451 對 450。凡 `valid_count` 為 10 的倍數的 query 視窗都可能受影響（有效參考數在序列內隨邊緣變化，所以許多序列都會碰到）。我沒有 torch，無法直接確認 PyTorch 乘 Python 純量時是否確實以 float32 運算，所以這項標為「很可能」；項目 3 的 parity 會直接顯示。
- 影響：每個受影響視窗的 x30 多平均一個鄰居，B0 逐點略有不同；VUS-PR 差可能超過 1e−6。S4_ROBUST 用整數式 `(3*cnt+9)//10`（`robust_runner.py:117`），與 S4_BENCH 又不同，所以也不能拿來當替代基準。
- 建議：**具名修正案**，寫明 B0 的 x30 計數採 S4_BENCH 的 float32 慣例（B0 與所有候選臂一致使用，包含 R1b 的區塊 x30），或採精確整數式並接受與 S4_BENCH 的容差；二選一並在執行前凍結。

### M2（中度）H1 在 ACF 閘關閉序列上的准入與融合

- 條文：PREREG §2 准入門檻「逐序列 oracle 缺口……組等權平均 ≥ .03，且 Pearson 中位數 < .5」，沒有說明閘關閉（沒有外部分數）的序列如何計入。
- 實作：`nested_select`（`s7_p1.py:1243-1246`）把閘關閉的序列的外部分數換成視覺分數本身：缺口為 0、相關為 1.0（`:983-991`），而且這些序列仍計入組平均與中位數。這是**保守**選擇：若多數序列閘關閉，H1 幾乎不可能過門檻。
- 不一致：選擇階段（`:1257-1259`）對閘關閉序列用 `fuse_rank_scores(current, current)`＝把視覺分數換成百分位秩；外折評估（`:1383-1386`）則保留原視覺分數，不融合。兩邊的度量對象不同（百分位秩的 VUS-PR 在有大量同分或有限精度時可能與原分數略有差異）。
- 影響：H1 是否被准入是結果相關的設計決定；預登記未定。
- 建議：**具名修正案**明定：(a) 准入的分母只含閘開的序列，或含全部序列（含全部者即現況）；(b) 閘關閉序列一律維持原分數，且選擇與外折評估一致。這兩項都是不看結果即可決定的。

### M3（中度）最終組合的 bootstrap 折號未規定

- 條文：PREREG §3「最終組合：在全部資料池上執行同一套規則」、§1「seed 202712100702＋折號」。
- 實作：沒有函式。`nested_select(..., fold=)` 需要一個整數。
- 建議：**具名修正案**固定一個值（例如 0），並在 runner 內寫死；之後不得更動。

### M4（中度）測試未覆蓋正式路徑，且資料形狀不夠真實

- 正式的 patch 計分在 `score_patch_grid`（`s7_p1.py:476-554`），但 R1a／R1b／R2 的邏輯測試（`test:13-64`）走的是另一份重複實作 `score_reference_scheme`（`:390-433`）與 `sp_ref_*`；對 `score_patch_grid` 只驗證形狀與有限值（`test:328-338`），沒有與參考實作的等價測試。
- 完全沒有測試：`score_visual_component`（含 T7 兩尺度與 R2 的 raw 分數）、`patch_grids_to_official_points`、`official_metric_fn`、兩個 token 載入器（含 4D→3D 的 reshape 與起點對齊）、`build_cohort_metadata`、`official_hydra_score`、CUDA 路徑（S1）、`nested_outer_evaluate` 使用真實形狀的分數（巢狀測試用 `np.full(4, v)` 這種玩具向量，`test:279`）。
- 影響：P5 曾因合成測試傳扁平 list 而漏掉錯誤，這裡同型風險仍在；S1 即是漏網之魚。
- 建議：**實作修正**。補：(1) `score_patch_grid` 對 `score_reference_scheme` 的逐值等價測試（真實形狀，含 R2 與回退）；(2) `score_visual_component` 在小型真實形狀（例如 40 視窗×225×896 的隨機 token）上端到端跑 B0、T7、每個 R；(3) 載入器以假 npz 測 4D 與 3D 形狀；(4) 指標回呼在 constant／零事件分數上的行為（M5）。

### M5（中度）未定義或失敗的序列被靜默丟棄

- `_group_values`（`s7_p1.py:908-919`）會跳過非有限值；`nested_select` 的 Δ 也過濾非有限值（`:1266-1274`）。已知 B0 有 3 條序列 VUS-PR 未定義（報告：`3 undefined on both sides`）。
- `evaluate_one` 在分數長度不符或含非有限值時直接 `continue`（`s4_metrics.py:118-119`），`official_metric_fn` 之後回傳空 dict，`["VUS-PR"]` 會以 KeyError 大聲失敗；但官方函式例外時只寫 `official_error` 列並把 VUS-PR 設為 NaN（`s4_metrics.py:152-160`），`official_metric_fn` 完全忽略那些列，該序列就此靜默消失。
- 影響：分析單位悄悄改變；若某候選臂恰好讓特定序列變 NaN，會造成選擇偏誤而看不到。
- 建議：**實作修正**。`official_metric_fn` 要把 `official_error`／`official_vus_pr_status` 帶出；`summarize_oof` 與 `accept_greedy_candidate` 輸出每個臂「被丟棄的序列 ID 與原因」；若某臂的 NaN 數多於 B0，預先規定處置（例如該序列對該臂計 Δ 缺漏並在報告揭露，或整個臂取消資格）。

### M6（中度）沒有端到端 runner

`s7_p1.py` 開頭即聲明「no data-loading or run-at-import behavior」。目前缺：逐序列 token 來源分流、expert 快取（H1／H2 的 CPU 作業）、`score_fn`／`expert_score_fn`／`metric_fn` 的實際接線、最終池選擇、§5 基準表的資料彙整（B0／RAW_x30／PCW_k3／既有基準方法／HYDRA）、§7 敏感度、halo／budget 的輸出。報告對此講得很清楚，並非隱瞞；但這表示「實作是否忠實」只能審到原語層，runner 必須在 S1–S3 與 M1–M5 修正後，再做一次簡短的 pre-run 審查（至少核對接線）。

---

## 3. 輕度項目

| 編號 | 項目 | 位置 | 建議 |
|---|---|---|---|
| L1 | R2 的潛在 `UnboundLocalError`：`sp_ref_keep_ids` 結果為空時（`:499-501`）把 `scoring_refs` 設回 `refs` 但從未設定 `refs_for_score`。以目前的 `max(0, finite−3)` 上限實際上不會觸發（空參考才會） | `s7_p1.py:495-505` | 實作修正 |
| L2 | T7 的 5×5 網格：點分數的 top-row 數為 `ceil(5×.25)=2`（`:577`，沿用 S4 的「前 25% 列」規則）；預登記沒寫。k=5（§7）則為 1 列 | `s7_p1.py:575-579` | 在 runner 或報告記錄為實作約定；不需修正案（不影響選擇的定義） |
| L3 | HYDRA smoke 只用 3 條合成序列且環境無 `hnswlib`，所以 `mode="approx"` 實際走 sklearn 後備（報告已揭露）。「官方程式在 3 條序列上執行」符合預登記字面；但真實長序列與逐序列耗時未測 | `s7_hydra_smoke.py:40-47`、報告 | 正式跑用同一環境與同一版本；先以 3 條真實 Eva 序列（只讀 `x`）預跑；若環境改變需重記 |
| L4 | `fit_pcw` 一次載入 float64 全序列（約 3 份副本），不像 S4_BENCH 串流；長序列可能耗盡記憶體（大聲失敗）。CPU 的 `patch_distance_matrix` 對每個查詢批次都重新正規化全部參考 | `s7_p1.py:252-274,354-366` | 效能／記憶體；與 S1 一併處理；啟動前依預登記運算規則檢查 `free -g` |
| L5 | R2 與 S4_ROBUST 的差異：S4_ROBUST 先對全部視窗排序移除前 q%、再均勻抽 400 個參考；S7 先取 1,500 個參考、再於其中移除前 10%（參考池語意，符合預登記字面）。n≤1,500 視窗時兩者等價；另外上限為 `finite−3`（S4_ROBUST 為 `−2`）。T7＋R2 時 raw-x30 分數來自 k=1 的未池化 token，兩個尺度共用 | `s7_p1.py:436-456,608-614`；`robust_runner.py:131-140` | 在報告揭露；不需修正案 |
| L6 | 其他：H1 額外條件 `3 ≤ m ≤ len/2`；`admission_diagnostics` 以 `set` 交集迭代使浮點加總順序隨 `PYTHONHASHSEED` 變（約 1e−16，只在剛好壓線時才可能影響）；§7 的參數在 `score_patch_grid` 內寫死 | `s7_p1.py:676,974,527,543,304` | 排序後再加總；§7 前改為參數化 |

---

## 4. 已確認為正確的重點（供覆核者快速參考）

- 距離運算與 S4_BENCH 同式：先正規化（含 `1e-12` 下限）、對參考 patch 取最大 cosine、`0.5(1−sim)`（`s7_p1.py:354-365` 對 `s4_vit4ts.py:605,636-640`）。
- 合法參考：S4_BENCH 為 `|Δstart| < 240` 遮蔽（`:643`），S7 為 `≥ 240` 保留（`:154`），一致。
- 參考抽樣：S4_BENCH `n_views ≤ 1500` 全用、否則 `linspace(0,n-1,1500)` 去重（`s4_vit4ts.py:1115-1116`），S7 `reference_ids`（`s7_p1.py:49-57`）相同。
- patch→點分數：直接呼叫 S4 的 `stitch_vectors`、`align_upstream`，bilinear 與「前 25% 列」的 top-k 與 `view_reduce`（`s4_vit4ts.py:350-353`）相同（15×15 時 k=4）。
- 起點：`np.arange(0, T−W+1, 60)`（`s4_vit4ts.py:1223`；`s7_p1.py:122-124`）。
- PCW 超參數：先位置置中、再全域 ZCA、λ=0.1、特徵值下限（`s7_p1.py:252-274` 對 `s4_vit4ts.py:836-900`）。
- 巢狀折：以 group 雜湊切分，無 group 跨折；`nested_outer_evaluate` 結尾斷言每個 ID 恰好評估一次（`:1437-1438`）。

---

## 5. 建議的最小修復清單（執行前）

1. 實作修正：S1（CUDA 參考索引）、M4（以真實形狀補測；含 CUDA／CPU 等價）、M5（指標失敗與 NaN 的顯性處理）、L1、L6。
2. 具名修正案（在任何效果數字前寫定並凍結）：S3（token 來源規則、補 encode 流程與 ledger、來源逐 ID 記錄）、S2／M1（B0 流程 parity 的比較對象、容差與 x30 計數慣例）、M2（H1 准入與融合的閘關閉處理）、M3（最終池的折號）。
3. 實作修正：S2（把 S7 的 B0 流程與 S4_BENCH 已存點分數逐序列比較的檢查程式與報告）、M6（runner），完成後再做一次簡短的接線審查，之後才能啟動。

FIX_BEFORE_RUN
