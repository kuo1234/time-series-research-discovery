# Stage 7：全池重新 encode＋B0 端到端 parity 的就緒性複審（S7_ENCODE_READINESS）

審查日期：2026-12-10。範圍**只限**「589 ID 的 float32 重新 encode」與「B0 端到端 parity」。候選元件的選擇與評估不在範圍內。

審查對象：`stage7/PREREG_S7.md`（含 S7-A1、S7-A2；工作樹有未 commit 的 S7-A2 修改）、`stage7/STAGE7_BRIEF.md`、`stage7/agents/S7_P1/` 的 `encode_s7_tokens.py`、`check_s7_b0_parity.py`、`token_cache_format.py`、`s7_p1.py`、`test_s7_p1_synthetic.py`、`run_s7_phase1.py`（只看它對 parity 的閘門）、`S7_P1_REPORT.md`；對照 `stage4/harness/{s4_vit4ts,s4_metrics}.py`。

限制遵守情況：只讀；未讀 P5／Stage 6 結果；未 ssh；未修改既有檔案；未 commit／push。本機沒有 torch，因此沒有重跑測試（報告稱 32 通過、5 跳過）。我自己做的本機執行只有兩項：用 repo 內的輸入清單重跑 `build_cohort_metadata` 與 `deterministic_pilot_ids`，以及在上一輪用 numpy 驗算 ceil（沒有任何分數或指標）。

## 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| **嚴重（擋住這一步）** | 2 | E1 encode 的 S4 artifact 預檢會拒絕所有真實 artifact；E2 parity 的預檢有同樣錯誤，且另有 `UnboundLocalError` |
| 中度 | 3 | M1 parity 的查詢分塊與 S4 的區塊邊界不對齊；M2 CUDA／S4 對照測試尚未在目前程式上跑過；M3 pilot 通過與否、central ledger 路徑都沒有程式層的強制 |
| 輕度 | 6 | L1–L6，見 §4 |

兩個嚴重項都是**大聲失敗、且在任何 GPU 工作之前**就會停（沒有資源損失），但目前無法開始。上次的 S1、M1 已解決；S2、S3 的設計已到位，但被 E1／E2 擋住。

**結論：FIX_BEFORE_ENCODE**（最後一行再次標示）。

---

## 1. 上次項目的處置

| 項目 | 狀態 | 證據 |
|---|---|---|
| S1　CUDA 距離函式從查詢子集取參考 | **已解決**（程式層；測試待在 kuo 跑，見 M2） | `s7_p1.py:639-657`：CUDA 分支改為對 `x[refs]` 正規化成參考庫，不再從 `q` 取；`s7_p1.py:836-842`、`:859` 在每個序列／分塊正規化一次並傳入。測試：`test_s7_p1_synthetic.py:1147-1178`（查詢與參考不重疊）、`:830-887`（對照 S4 `score_memory_geometry` 逐位相等） |
| M1　`ceil(0.3·n)` 的 float32 | **已解決** | CPU：`s7_p1.py:239-247` 用 `np.float32(n)*np.float32(0.30)`；CUDA：`s7_p1.py:296-298` 用 `torch.ceil(valid_count.to(float32) * float(fraction))`，與 S4 `s4_vit4ts.py:537` 同式；容量 `x30_topk_capacity`（`:251-263`）採同一慣例（我驗證過：因 `valid_count < ref_count` 且 ceil 單調，不會與 S4 的雙精度容量產生截斷差異）。測試：`:778-785`（50→16、100→31、1500→451）、`:791-824` |
| S2　端到端 parity | **設計已到位，程式目前無法執行**（E2） | 流程見 §3 |
| S3　encode 路徑與 token 來源 | **設計已到位，程式目前無法執行**（E1） | 流程見 §2 |

---

## 2. Encode 核對（你的第 2 項）

| 子項 | 判定 | 證據與備註 |
|---|---|---|
| 同模型、同渲染、同前處理 | **符合** | `encode_s7_tokens.py:769-795`：用 `s4_vit4ts.load_source`（同 upstream commit `0be0fc5`）、同一份 `CLIP_AD`／`preprocess_time_series`／`draw_image`，pinned 權重（SHA 對 `s4_vit4ts.WEIGHTS_SHA256`，`:775-778`）、同樣的 `create_model_and_transforms` 補丁、`image_size=(240,240)`、`model.eval()`。渲染 `s4_vit4ts.render_views(..., 0.1, ...)`（`:853-855`，marker 0.1 同 S4 預設 `:1744`）。forward 與 `s4_vit4ts.encode`（`:382-417`）逐步相同：float32 像素→`.to("cuda", float32)`→`model.encode_image(batch, PATCH)`→`P.squeeze(2).float().cpu()`（`:965-974`）。seed、`cudnn.benchmark=False`、`deterministic=True` 與 S4 `:1779-1782` 一致；batch size 強制為 32（`:1176-1180`）；`allow_tf32=False`（`:765`，等同 S4 預設） |
| 輸出 float32 | **符合** | 分塊寫入 float32 memmap（`:927-930`）；快取容器為無損的位元組 shuffle＋zlib，寫入時檢查非有限值、讀回時重算全 token SHA-256（`token_cache_format.py:35-66,117-184`，`s7_p1.py:72-120`）；有真實形狀（6×225×896）的位元相等測試（`test:26-50`） |
| 逐 ID 記錄來源、影像雜湊、token 雜湊 | **符合** | 每 ID `meta.json`（`encode_s7_tokens.py:1076-1116`）含 `token_source`、`image_sha256`、`s4_bench_image_sha256`、`token_sha256`、S4／S7 程式 SHA、權重 SHA、套件版本、批次大小、裝置、slot；ledger 的 `ok` 列再記 `image_sha256`、`token_sha256`（`:1625-1647`） |
| S4 meta 有影像雜湊者逐一比對、不符就停 | **符合**（程式層） | `:857-864`：渲染後的 `array_sha256` 與 S4 meta 的 `render_settings.image_sha256` 不同就 `RuntimeError`；所有 589 ID 缺任何 provenance 欄位就在 GPU 前停（`:238-244`）。**但整個預檢目前會拒絕所有 ID，見 E1** |
| fp16 診斷（A2 §4） | **符合** | `:655-707`：重新 encode 的 float32 轉 fp16 後與已存 `token12` 逐元素比較，比例不為 1.0、缺檔或形狀不符就 raise；`:1036-1040` 在 UCR 且 T≤30,000 的每個 ID 強制執行，且在寫入快取**之前**（所以快取存在即代表通過）；預檢（`:304-312`）在 GPU 前先確認每個應有的 `token12` 存在 |
| 可續跑 | **符合** | 每個 32 視窗批次後 flush 並以暫存檔＋`os.replace` 更新 `progress.json`（`:1000-1016`）；續跑時比對 id、影像雜湊、原始序列 SHA、批次大小、S4 程式 SHA、upstream commit、權重 SHA、S7 程式 SHA、套件版本、形狀（`:885-909`，`valid_partial_progress`）；任何不符就從頭重做。批次邊界在續跑前後都對齊 32 |
| 會不會混用其他 cache | **符合** | encode 只讀：S4 artifact 的 `meta_json` 與（診斷用）`token12`、S4 原始序列、S7 自己的快取。不讀 S4_MAIN／`lab` cache、不呼叫 `lab.tokens`。`verified_existing`（`:710-748`）要求快取 meta 與本次預期（含 S4 影像雜湊、各 SHA）完全一致才算已完成。`s7_p1.py` 仍留著兩個不再使用的舊載入器（`load_saved_token12`、`load_readonly_lab_cache_token12`，見 L4） |

### E1（嚴重）預檢把 S4 的 `memory_policy` 當成 dict，會拒絕所有真實 artifact

- 條文：S7-A1 §1「每個 ID 記錄……S4_BENCH meta 中有影像雜湊的 ID，必須逐一相符，不符就停止」。
- 實作：`encode_s7_tokens.py:262` 取 `policy = render.get("memory_policy")`，之後在 `:287-289` 要求 `isinstance(policy, dict)` 且 `meta.get("gpu_runtime_policy") == policy`，並要求它含 `name`、`vllm_present`、`min_available_gib` 等。
- 事實：S4 的 dev_core artifact 裡，`render_settings["memory_policy"]` 是**字串**（`"exact_all_refs"` 或 `"uniform_1500_refs"`）：`s4_vit4ts.py:1250-1259` 設定、`:1107` 寫入 meta；`stage4/agents/S4_BENCH/harness_repro_v1_vit_run.json:28` 等處也顯示字串。dict 形態的政策在另一個鍵 `meta["gpu_runtime_policy"]`（`:1160`）。
- 結果：第一個 ID 就會因 `not isinstance(policy, dict)` 而 `RuntimeError: ...render/scoring/runtime metadata mismatch`，整個 encode 在 GPU 前停止。
- 測試為何沒抓到：`test_s7_p1_synthetic.py:196-236` 自己造的 meta 把 `memory_policy` 設成 dict，與真實形狀不同（與 P5 的「合成測試形狀不真實」同型問題）。
- 建議（**實作修正**，不需修正案）：改為檢查 `meta["gpu_runtime_policy"]`（dict）的 `name == "owner_updated_vllm_released"`、`vllm_present == False`、`memory_fraction == .08`、`min_available_gib == 20`、`max_total_gpu_processes == 6`；另外以字串形態驗證 `render["memory_policy"]` 等於由 `view_starts` 數量推得的 `exact_all_refs`／`uniform_{len(reference_ids)}_refs`。測試改用真實形狀（可直接取 `harness_repro_v1_vit_run.json` 的欄位型態）。
- 風險備註：這個預檢要求每個 artifact 都是在「vLLM 已釋放」政策（記憶體比例 .08、20 GiB、6 程序）下產生。若 S4_BENCH 正式跑的某些分片是在舊政策（`legacy_vllm_present`、.05）下產生，預檢仍會正確地在 GPU 前停止，但那就需要主模型決定是否以修正案放寬這個條件（我無法在不 ssh 的情況下確認）。

---

## 3. Parity 核對（你的第 3 項）

| 子項 | 判定 | 證據與備註 |
|---|---|---|
| 走 Stage 7 自己的完整流程 | **符合**（程式層） | `check_s7_b0_parity.py:549-551` 讀 S7 快取並驗 token SHA；`:619-623` 用 `s7.fit_pcw_official`（呼叫 S4 的 `center_positions`＋`fit_zca`，`s7_p1.py:482-509`）；`:743-754` 以 S7 的 `score_patch_grid`（CUDA、float32 x30、S4 的區塊 `query_batch`／`reference_batch`）算 patch 格；`:804-811` 以 `patch_grids_to_official_points`（S4 的內插、前 25% 列、`stitch_vectors`、`align_upstream`）轉點分數；`:814` 以 `official_metric_fn` 呼叫官方 `evaluate_one` 取 whole-series VUS-PR。全程沒有讀 S4 已存的分數。參考抽樣 `reference_ids`（`s7_p1.py:51-59`）與 S4 `:1247-1252` 相同 |
| 與 S4_BENCH 逐序列 PCW_x30 比較、容差 1e−6 | **符合** | `:812-831,834-860`：逐 ID 與 `--official-table` 的 `PCW_x30` 列比較；容差參數被限制在 `(0, 1e-6]`（`:193-194,1078-1079`）；任何超出就寫失敗標記並停止（`:868-884`），不放寬、不排除（A2 §2）。`run_s7_phase1.py:109-135` 的後續閘門也只接受 `status=="passed"` 且 589 ID、無待處理、最大差 ≤1e−6 |
| 官方表完整性 | **符合** | `:212-229`：官方表必須剛好涵蓋 600 ID 且無重複。**但這一段有 bug，見 E2** |
| 未定義指標 | **符合** | `:817-831`：只有「官方也未定義」且 `metric_status == "undefined_no_positive_events"` 才算 0 差異；任何一邊未定義另一邊有限、或 `official_error`、或狀態不明，差異設為 ∞ 並判失敗（A2 §2「非預期 undefined 立即停止」）。`s7_p1.py:2083-2133` 把 `official_error`／零事件狀態帶出，不再靜默 |
| stale input 檢查 | **符合** | `:230-244` 對 manifest、groups、lineage、官方表、`s4_metrics`、`s4_vit4ts`、`s4_nuisance`、`s7_p1`、檢查器、encoder、快取格式各算 SHA-256；進度列只有在 `input_sha256`、token SHA、影像 SHA 都一致才算數（`:82-131`）；失敗標記以輸入指紋為鍵（`:134-160`）；中途檢查點（PCW、patch 格）也各自帶指紋與分塊雜湊（`:591-612,654-721`）。快取 meta 與 S4 meta 逐欄比對（`:300-362`） |
| 589 ID cohort | **符合** | `:206-211`：必須剛好 589 eligible、11 excluded。我用 repo 清單重跑確認 589／286 組／11 排除 |

### E2（嚴重）parity 預檢：`UnboundLocalError` 與 `memory_policy` 的同一個錯誤

1. **`expected_ids` 在賦值之前被使用**：`check_s7_b0_parity.py:219` 的 `expected_all_ids = expected_ids | {...}` 先於 `:227` 的 `expected_ids = {...}`。它在函式內是區域變數，所以第一次執行就 `UnboundLocalError`。這發生在任何 GPU 或 token 工作之前，也在預檢的最前面，所以無法執行 pilot。
2. **`memory_policy` 檢查**：`:272,284-285` 同 E1：`policy = s4_meta.get("gpu_runtime_policy")` 是對的，但 `render.get("memory_policy") != policy` 會因為前者是字串、後者是 dict 而對每個 ID 成立，丟出 `invalid S4_BENCH runtime/scoring metadata`。
3. 測試為何沒抓到：唯一涉及預檢的測試（`test:335-369`）把 `_check_locked` 整個 mock 掉，只驗證鎖的持有與釋放；`test:906-970` 只測進度列與失敗標記。**沒有任何測試用真實形狀的 S4 meta 與官方表走過 `_check_locked` 的預檢區段。**
- 建議（**實作修正**）：把官方表完整性檢查移到 `expected_ids` 賦值之後；修正 `memory_policy` 檢查（同 E1）；新增一個測試，用 `harness_repro_v1_vit_run.json` 形態的 meta、假官方表（600 列）與假快取，從 `_check_locked` 的開頭跑到第一個 ID 的 CUDA 之前（CUDA 部分可 mock 或在 kuo 上跑）。

### M1（中度）parity 的查詢分塊與 S4 的區塊邊界不對齊

- S4 以 `q0 in range(0, n, query_batch)`（通常 48）處理查詢；每個區塊的 GEMM 形狀是 `(Qb·225, 896) × (R·225, 896)ᵀ`。
- S7 的 parity 先以 `PARITY_QUERY_CHUNK=256` 切段、每段呼叫 `score_patch_grid`（`check_s7_b0_parity.py:36,740-754`），其內部再以 `distance_chunk = max(query_batch, min(64, …))` 切 64 個查詢（`s7_p1.py:851-860`），最後才以 `query_batch` 切。以 `query_batch=48` 為例，邊界變成 0、48、64、112、128……，與 S4 的 0、48、96、144……不同；續跑時段起點也是 256 的倍數而非 48 的倍數。
- 影響：不同的 M 維度可能讓 cuBLAS 選不同核心，浮點累加順序隨之改變，距離有約 1e−7 的差異。這**不一定**使 VUS-PR 差超過 1e−6，但它是一個會讓 pilot 因「非缺陷」而失敗的風險；而 A2 §2 規定失敗後只能修「已確認的實作缺陷」。現有的逐位相等測試（`test:830-887`）只在邊界剛好對齊的小例（n=32、`query_batch=4`）上成立。
- 建議（**實作修正**）：令每個 ID 的段長與內部分塊都是該 ID 的 `query_batch` 的整數倍，且從 0 起算（或直接在 parity 路徑內以 `query_batch` 為唯一的分塊單位，並讓續跑起點落在 `query_batch` 的倍數上）；補一個測試，在 `n` 不是 `query_batch` 倍數、`query_start>0` 的情形下比較 S4 與 S7 的格值（在 kuo 上跑）。

### M2（中度）CUDA／S4 對照測試尚未在目前程式上跑過

報告自述本機沒有 PyTorch，5 個測試被跳過；kuo 上的 22/22 是更早的實作（`S7_P1_REPORT.md:7-19,79-81`）。S1 與 M1（float32 ceil）的證據主要在這些被跳過的測試（`test:787-904,1109-1178`）。**開跑前**請在 kuo 上以目前程式跑完整測試（含 CUDA），並把輸出附在報告裡。

### M3（中度）兩項只靠操作者的守衛

- **Pilot 先過才能繼續**（A2 §3、§4）：encode 與 parity 的完整模式都不檢查 pilot 是否已通過（只有 `--pilot-only` 旗標與「只能用 slot 0」的限制，`encode_s7_tokens.py:1174-1175`、`check_s7_b0_parity.py:1070-1071`）。建議在非 pilot 模式啟動時，要求五個 pilot ID 的快取與 parity 進度列（帶目前的輸入指紋）都已存在且為 ok，否則停止。同時，「pilot 只能用 slot 0」沒有必要；若別人佔著 slot 0 就整個卡住，建議允許任何可取得的 canonical slot。
- **central ledger 路徑**：slot 鎖的根目錄取自 `--central-ledger` 的父目錄（`encode_s7_tokens.py:453-456`）且會自動 `mkdir`。若路徑打錯，會悄悄建立一個私人的鎖目錄而繞過共用名額。建議寫死或斷言它等於 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`。

---

## 4. 運算守衛（你的第 4 項）與其他輕度項

| 守衛 | 判定 | 證據 |
|---|---|---|
| 只在 kuo | **符合** | `assert_kuo_host`（`encode_s7_tokens.py:42-48`）在兩個程式的入口都檢查；lab 不會被使用 |
| slot 鎖 | **符合** | `acquire_shared_gpu_slot`（`:445-515`）：`mkdir gpu_slotN.lock`、寫 `owner.json`；活著的 PID 持有就拒絕；死 PID 的陳舊鎖以 rename 後清除；沒有可讀 owner 的鎖（例如 shell 腳本只寫 `owner` 的鎖）一律拒絕、不搶（保守）。與 Stage 5／6 的 `mkdir` 約定相容。釋放時核對 PID 與 run_id（`:539-559`）。每個程序持鎖涵蓋預檢、處理與收尾（parity：`check_s7_b0_parity.py:1081-1140`） |
| `free -g` available ≥ 20 | **符合** | `assert_runtime_gate`（`:138-178`）：啟動時與每個 ID 前（`:1438-1442`）檢查；另外沿用 S4 的 `runtime_policy_snapshot`／`validate_runtime_start`，並要求 vLLM 不存在（A2 §5）、GPU 程序 <6、記憶體比例 .08（`:762`；parity `:204`）。parity 每個 ID 前還檢查 20 GiB＋1 GiB 的 RAM 預留（`:497-509`） |
| 時間上限 | **符合** | 每個 slot 預設 3,300 秒，上限 3,540；`SIGALRM` 看門狗在到期前丟出 `SlotDeadlineExceeded`，並在批次邊界預留 75 秒（`:55-70,942-958`）；到期則寫檢查點並暫停（可續跑） |
| 磁碟 | **符合** | `reserve_disk_space`（`:562-652`）以檔案鎖序列化跨 slot 預留；快取上界不假設壓縮（`token_cache_upper_bound`，`:365-383`）。最長序列（900,000 點、14,997 視窗，約 12 GB float32 token；暫存約 36 GB）已涵蓋在預留公式內 |
| ledger | **符合** | 每次 forward 批次一列（`record_type: forward_batch`，含 `n_forward`、`gpu_seconds`、`device`、S7／S4 程式 SHA、輸入 SHA，`:1555-1591`），同時寫本地與 central ledger，附 `fsync` 與檔案鎖（`:73-82`）。失敗批次也補寫（`:984-997`）。每 ID 另有 started／ok／failed／paused 列。與 A2 §5 一致 |
| 背景執行 | **無法判定／未提供** | 兩個程式都是前景行程，有看門狗與檢查點，但 repo 裡沒有 `nohup`／`setsid` 的啟動腳本（`stage7/agents/S7_P1/` 沒有 `.sh`）。見 L5 |

### 其他輕度項

| 編號 | 項目 | 建議 |
|---|---|---|
| L1 | A2 §4 寫「169 個保存 `token12` 的 UCR IDs」。依 manifest 與 S4 的保存規則（UCR 且 T≤30,000，`s4_vit4ts.py:1060`），UCR 250 條中只有 121 條符合（本機以 manifest 計算）。程式依規則而非依 169 這個數字行事，所以不影響正確性；但預登記的數字與規則不一致 | 在 pilot 前記錄實際診斷的 ID 數（121 減去被排除者），並在報告註明 169 的來源；若 S4 artifact 的 `token12` 比規則預期的更多，也一併記錄 |
| L2 | encode 在每個批次之間不重新檢查 RAM（只在每個 ID 前） | 長序列時可在每個批次前加一次 `free -g` 檢查 |
| L3 | 預檢強制每個 S4 artifact 的套件版本與目前 kuo 環境完全相同（`:275`、parity `:276`）。這是好的（fail-closed），但環境更新後會讓整個 cohort 停住 | 開跑前記錄環境版本，期間不要升級套件 |
| L4 | `s7_p1.py:123-201` 仍保留 `load_saved_token12` 與 `load_readonly_lab_cache_token12`，目前只有一個測試使用前者 | 刪除或加上明確的「不得用於 Stage 7 計算」保護，避免之後誤用而混入 S4_MAIN／fp16 token |
| L5 | 沒有啟動腳本 | 提供一份最小的 `setsid nohup` 範例（含 slot 編號、所有路徑參數、ledger 路徑），並用在 pilot 與全量 |
| L6 | `S7_P1_REPORT.md` 仍寫「No commit or push was made」，但 `670ca74` 已 commit；報告頂端另稱 Sonnet 審查「NOT READY」，似乎指向另一次審查 | 更新報告，讓每個審查結論與日期可追溯 |

---

## 5. 確認這一步不會執行候選元件（你的第 5 項）→ **符合**

- `encode_s7_tokens.py` 與 `check_s7_b0_parity.py` 不呼叫 `nested_select`、`nested_outer_evaluate`、`select_final_combination`、`score_visual_component`（B0 之外的臂）、H1／H2、`accept_greedy_candidate`、`summarize_oof`（對兩檔 grep 的結果沒有任何匹配；encode 內的 `candidate` 只是區域變數名）。
- parity 只計 `scheme="B0"`、`x_fraction=0.30`（`check_s7_b0_parity.py:743-754`），沒有 R／T／H 路徑。
- 候選工作在另一個程式 `run_s7_phase1.py`，且它開頭就要求 parity JSON 為 `passed`、589 ID、無待處理、最大差 ≤1e−6、輸入指紋與快取皆新鮮（`run_s7_phase1.py:5,109-160,260`）。`status=="pilot"` 的 JSON 會被擋下。本次審查沒有任何要求執行它。

---

## 6. 已確認正確的重點（供覆核者快速參考）

- Pilot 五個 ID（我用 repo manifest 與 `deterministic_pilot_ids` 本機重算，與 A2 §3 的規則逐項相符）：最長序列 `TSBADU::331_UCR_id_29_…`（T=900,000，14,997 視窗，約 12 GB token）；字典序最前且 T≤30,000 的 UCR `UCR2021::004_…DISTORTEDBIDMC1…`（T=11,000；前三個 UCR 的 T>30,000 所以被略過）；25%／50%／75% 位置的 `TSBADU::279_NEK…`（1,073）、`UCR2021::101_…`（30,066）、`TSBADU::819_Exathlon…`（43,066）。總計 cohort：589 ID、609,359 個視窗要 encode。
- S4 的點分數合約被直接重用：`stitch_vectors`、`align_upstream`、雙線性內插、前 25% 列、`view_reduce` 的語意（`s7_p1.py:961-1002`）；PCW 直接呼叫 S4 的 `center_positions`／`fit_zca`。
- 距離運算與 S4 `disjoint_knn_many` 同式：同樣的正規化下限、對參考 patch 取最大 cosine、`0.5(1−sim)`、float32、`allow_tf32=False`（`s7_p1.py:639-679`）。

---

## 7. 建議的最小修復清單（在 encode 之前）

1. **實作修正**：E1（encode 預檢的 `memory_policy`／`gpu_runtime_policy` 檢查）、E2（parity 預檢的 `expected_ids` 次序與 `memory_policy`），並把兩邊的測試改成真實形狀的 S4 meta。
2. **實作修正**：M1（parity 的分塊與 S4 的 `query_batch` 邊界對齊，含 `n` 不是 `query_batch` 倍數與 `query_start>0` 的測試）。
3. **實作修正**：M3（pilot 通過閘、central ledger 路徑斷言、pilot 不限 slot 0）；L4（移除或封鎖舊載入器）；L5（啟動腳本）。
4. **在 kuo 上**：以修正後的程式跑完整測試（含 CUDA，M2），把輸出附上；之後再做一次簡短的複審（只看 E1、E2、M1、M3 的修正與測試）。
5. 複審通過後，依 A2 §3 先跑 pilot（encode 五條→parity 五條），都通過才展開其餘。

FIX_BEFORE_ENCODE

---

## 複審（2026-12-10；commit `0a8536b`，另含 `b775b86` 的 S7-A2 正式採用）

範圍同上：只限 encode＋parity，唯讀。本次比對 `670ca74..0a8536b` 的差異並重讀相關程式；未讀 P5／Stage 6 結果、未 ssh。測試結果（41/41、含 CUDA、對照 S4、`exit_code=0`）採用主模型確認的 kuo 紀錄；我沒有重跑。

### 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| **擋住 pilot** | 1 | H1 主機守衛不認得 `spark-3994` |
| 中度 | 1 | H2 parity 送進官方指標的點分數是 float64，而 S4 的官方表是由存成 float32 的分數算出 |
| 輕度 | 4 | 見最後 |

E1、E2、M1、M3、背景啟動腳本都已修正；其餘見下表。**結論：FIX_BEFORE_ENCODE**（兩個修正都很小；修完只需對這兩處做差異檢查）。

### 1. 上次項目的修正

| 項目 | 判定 | 證據 |
|---|---|---|
| E1　encode 預檢的 `memory_policy` | **已修正** | `encode_s7_tokens.py` 新增 `validate_s4_artifact_metadata`：`render["memory_policy"]` 必須等於由視窗數推得的字串 `exact_all_refs`／`uniform_{n}_refs`；`gpu_runtime_policy`（dict）在它真正的位置另行檢查（name、`vllm_present`、`min_available_gib`、`max_total_gpu_processes`、`memory_fraction`）；`validate_s4_artifact_cohort` 改為呼叫它 |
| E2　parity 預檢 | **已修正** | `check_s7_b0_parity.py:247-262` 先由 `validate_official_reference_table` 建 `expected_ids`（含 600 ID 完整性），之後才使用；`:287-297` 改為呼叫與 encode 共用的 `validate_s4_artifact_metadata`。我逐行讀過 `_check_locked` 的預檢區段（`:225-300`），沒有其他先用後賦值的變數 |
| M1　分塊對齊 | **已修正** | `check_s7_b0_parity.py:42-52` `parity_query_chunk_size`：最大的、且為 `query_batch` 整數倍的段長（48→240、64→256）；`:606` 使用，檢查點指紋改用它。`s7_p1.py:851-856` 內部 `distance_chunk` 同樣取 `query_batch` 的整數倍。因為段起點為 0 起算的倍數，所有 GEMM 區塊邊界與 S4 的 `range(0, n, query_batch)` 一致。kuo 的 CUDA 測試涵蓋 `query_batch=48`、非零續跑起點、不整除的最後一塊（`S7_P1_REPORT.md` 的紀錄） |
| M3　pilot 閘與 ledger 路徑 | **已修正** | `encode_s7_tokens.py` 新增 `validate_central_ledger`（必須是已存在的 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`，不再 `mkdir` 私人根目錄）、`parity_input_sha256`（兩邊共用的指紋）、`validate_pilot_parity_summary`（status=`pilot`、`pilot_only`、5 個 ID 且與規則推得的 ID 集合相同、無失敗、指紋與目前輸入相同、逐列重算差異 ≤1e−6 且狀態正確、token／影像 SHA 與目前快取相同）。完整 encode：缺 `--official-table`／`--metrics-dir`／`--pilot-parity-summary` 就拒絕，並要求五個 pilot 快取存在且與預期 meta 相同（`main()` 內 `if not args.pilot_only:` 區塊）；完整 parity：`_check_locked` 在 token 驗證後呼叫同一個驗證器，`check()` 與 `main()` 也先擋缺參數 |
| 背景啟動 | **已提供** | `launch_s7_background.sh`：`nohup setsid "$@"`，記錄 PID 與 log，缺 `nohup`／`setsid` 就停止（見 L2 小備註） |
| 測試用真實形狀、不 mock 預檢 | **符合** | `fixtures/s4_dev_core_meta_shapes.json` 是從兩個真實 S4 artifact（一個 `exact_all_refs` 的 UCR、一個 `uniform_1500_refs` 的 TSB-AD-U）擷取的欄位型態；我核對過 `memory_policy` 是字串、`gpu_runtime_policy` 是 dict，且只含 metadata、沒有分數。`test_s7_p1_synthetic.py:209-260` 用它走過 `validate_s4_artifact_cohort`；`:452-` 用 589＋11 的假官方表呼叫 `validate_official_reference_table`；`:466-` 測分塊對齊；pilot 摘要與 ledger 驗證器也各有測試。限制：`_check_locked` 整個函式仍沒有端到端測試（它需要 CUDA 與全量檔案），但它的預檢區段已拆成上述被測的輔助函式，其餘由 pilot 本身驗證 |

### 2. Host guard　→ **偏離（擋住 pilot）**

- 實作：`encode_s7_tokens.py:42-48` 取 `socket.gethostname().split(".", 1)[0].lower()`，**必須等於 `"kuo"`**；兩個入口都先呼叫它（encode 在 `main()` 的 `assert_kuo_host()`；parity 在 `main()` 與 `check()`）。測試只驗證 `"kuo.example"` 通過、`"local-dev"` 被拒（`test:581-583`），報告自己也承認 SSH 別名 kuo 回報的系統主機名是 `spark-3994`（`S7_P1_REPORT.md`）。
- 結果：在真正的 kuo 上，`gethostname()` 回傳 `spark-3994`，守衛會丟 `RuntimeError: ... only on kuo, not 'spark-3994'`，pilot 與全量都會被誤擋。不會在錯誤主機上誤執行（方向是安全的），但目前完全無法執行。
- 其他與主機名有關的位置都用 `socket.gethostname()` 的實際值（slot 鎖的 `owner.host` 比對 `encode_s7_tokens.py:616,733`；摘要列 `:1253`），所以只需要改守衛這一處；ledger 列中寫死的 `"host": "kuo"` 只是標籤，不影響行為。
- 建議（**實作修正**）：以允許清單取代單一名稱，例如 `ALLOWED_COMPUTE_HOSTS = {"kuo", "spark-3994"}`（比對 `gethostname()` 的第一段，維持小寫），並把測試改為 `spark-3994` 通過、`lab`／`local-dev`／其他名稱被拒。守衛的第二層本來就存在：`validate_central_ledger` 要求 `~/core2612/S4_LEDGER/stage4_ledger.jsonl` 必須已存在，這個路徑只存在於 kuo，所以即使主機名守衛放寬，其他主機仍會在 ledger 檢查失敗。不要改成「任何主機名都放行」。

### 3. 5 條序列 pilot 與完整模式的閘

| 子項 | 判定 | 證據 |
|---|---|---|
| S7-A2 §3 的選取規則 | **符合** | `deterministic_pilot_ids` 沒有改動（不在差異內）。我上次已用 repo 的 manifest 在本機重算，並對照規則逐項核對：最長序列（同長取 ID 字典序最前）→ `TSBADU::331_UCR_id_29_Facility_tr_50000_1st_837400`（T=900,000）；字典序最前且 T≤30,000 的 UCR → `UCR2021::004_UCR_Anomaly_DISTORTEDBIDMC1_2500_5400_5600`（T=11,000；001–003 的 T>30,000 被略過）；`round(q·(N−1))`（Python ties-to-even，N=589）在 25%／50%／75% 取 `TSBADU::279_NEK…`、`UCR2021::101_…`、`TSBADU::819_Exathlon…`；已選過則往後循環，不足五條則由 75% 位置之後補足。測試：`test_s7_p1_synthetic.py` 的 `test_deterministic_pilot_includes_long_and_fp16_diagnostic_ids` |
| 完整模式強制要求 pilot 已通過 | **符合** | 見上表 M3。完整 encode 與完整 parity 都要求「當前輸入指紋、當前 pilot token／影像 SHA」下的五列通過摘要；任何程式或輸入檔變動都會使指紋失效而被擋下。備註：摘要檔由操作者提供，驗證器會逐列重新檢查數值與雜湊，但不防止有人手改檔案；這在本流程中可接受 |
| pilot 限用 slot 0 | 仍在（輕度 L1） | `--pilot-only` 只允許 slot 0（`encode_s7_tokens.py`、`check_s7_b0_parity.py`）。若別人佔著 slot 0，pilot 會被擋住，需要等待；不影響正確性 |

### 4. 新發現（上次未提）

**H2（中度）parity 的點分數 dtype 與 S4 官方表的實際輸入不同。**

- 條文：S7-A1 §2「與 S4_BENCH 逐序列的 PCW_x30 官方 VUS-PR 比較，容差 1e−6」；S7-A2 §2 規定 pilot 失敗後不得依結果改演算法。
- 事實：S4 的官方表是由「存成 float32 的分數檔」算出（`s4_vit4ts.py:1061-1064` 存 `np.asarray(value, dtype=np.float32)`；`s4_metrics.py` 由 `load_scores` 讀回）。歷史上的 600 條只驗指標的 parity 讀的也是這份 float32 分數並與官方表一致到 1e−16（`b0_parity.json`，這只含 B0 指標，沒有候選數字），所以官方表確實對應 float32 分數。
- 實作：`s7_p1.py:1003` 在這次修正中改為 `return np.asarray(aligned)`（原本是 `np.asarray(aligned, dtype=np.float32)`），回傳 `align_upstream` 的 float64；parity 把它直接丟給 `official_metric_fn`（`check_s7_b0_parity.py:820-830`）。報告稱這是在「保留 S4 的點分數 dtype」，但 S4 評估的是**存檔後的 float32**，不是記憶體中的 float64。kuo 的 CUDA 測試（`np.testing.assert_array_equal(actual, expected)`）比的是 S4 記憶體中的 float64，所以抓不到這件事。
- 影響：兩者相差約 1e−7 的相對量。float32 化會讓相近的分數變成相同值，改變 VUS-PR 的閾值與同分處理；差異多半遠小於 1e−6，但不保證。這是一個可能讓 pilot 因「與官方表輸入不同」而失敗的路徑。
- 建議（**實作修正**，一行）：在 parity 與之後所有候選臂的計分路徑上，把點分數轉成 float32 之後再送進指標（`np.asarray(aligned, dtype=np.float32)`，或在 `official_metric_fn` 的呼叫端做）；測試同時比較「S4 存檔後的 float32 分數」。`nested_outer_evaluate` 的指標快取本來就以 float32 為鍵（`s7_p1.py` 的 `cached_metric`），所以這樣也與候選流程一致。

### 5. 更正我上次報告的一處說法

上次 §6 寫「點分數合約被直接重用……前 25% 列的語意」相符，這**不正確**：S4 的 `view_reduce` 是對內插到 240×240 之後的圖取前 25% 列（60 列），而舊的 S7 在 15×15 的 patch 格上取 4 列。實作代理的 CUDA 對照測試發現了這件事，現在 `s7_p1.py` 直接呼叫 `s4_vit4ts.view_reduce`（`:997` 附近）。我現在核對的版本是正確的。這也一併解決了我第一次審查的 L2（T7 的 5×5 網格 top-row 數）：同一個 `view_reduce` 套用於所有尺度。

### 6. 其餘輕度項與建議

| 編號 | 項目 | 建議 |
|---|---|---|
| L1 | pilot 限用 slot 0 | 允許任何可取得的 canonical slot（不影響這一步的正確性） |
| L2 | `launch_s7_background.sh` 的 `$!` 在 `nohup setsid` 於非群組領導者時等同實際行程；若 `setsid` 先 fork，PID 檔會指向外層而不是工作行程 | 啟動後以 `pgrep -f` 或 ledger 的 `pid` 欄確認；非必要修正 |
| L3 | 摘要檔由操作者提供、不防竄改 | 可接受；若要加強，可把 pilot 摘要的 SHA 記入 ledger |
| L4 | ledger 列的 `"host": "kuo"` 為寫死標籤 | 改寫實際 `gethostname()`，並保留 `"kuo"` 當別名欄位 |

### 7. 修復後的最小步驟

1. **實作修正**：H1（允許清單加入 `spark-3994`，測試改寫）；H2（點分數 float32 化並加對照存檔 float32 的測試）。
2. 在 kuo 上重跑完整測試（這兩處會改到 `s7_p1.py`／`encode_s7_tokens.py`，也會讓檔案 SHA 改變），附上結尾紀錄。
3. 我只對這兩處做差異檢查即可；通過後照 S7-A2 §3：encode 五條 → parity 五條 → 以摘要檔解鎖完整 encode／parity。

FIX_BEFORE_ENCODE

---

## 差異檢查（2026-12-10；commit `6029d34`，對 `0a8536b` 的差異）

範圍：只看我複審中剩下的兩處（H1 主機守衛、H2 點分數 dtype），唯讀，未 ssh、未重跑測試。差異只動到 4 個檔案、約 49 行（`S7_P1_REPORT.md`、`encode_s7_tokens.py`、`s7_p1.py`、`test_s7_p1_synthetic.py`）；`check_s7_b0_parity.py` 與其他程式沒有變動。kuo 的完整測試（41 個、`OK`、`exit_code=0`）與日誌路徑採用主模型確認及報告所述。

### H1　主機守衛　→ **已正確修正**

- `encode_s7_tokens.py:36`：`ALLOWED_COMPUTE_HOSTS = {"kuo", "spark-3994"}`；`:43-49`：比對 `gethostname()` 的第一段（小寫），不在允許清單就 `RuntimeError`，訊息列出清單與實際值。
- 方向正確：只放行兩個明確的名稱，不是「任何主機」；`lab`、`local-dev`、其他名稱仍被拒。
- parity 共用同一個守衛（`check_s7_b0_parity.py:1090` 在 `check()`、`:1197` 在 `main()`，皆呼叫 `s7_encoder.assert_kuo_host()`），encode 在 `encode_s7_tokens.py:1336` 呼叫它。repo 內沒有其他以名稱字串比對主機的程式（我 grep 過 `== "kuo"`、`!= "kuo"`、`only on kuo`，沒有殘留）。
- 與其他主機名使用處一致：slot 鎖 owner 與摘要列使用 `socket.gethostname()` 的實際值（`spark-3994`），所以「同主機」比對不受影響。
- 第二層守衛保留：`validate_central_ledger`（必須是既存的 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`）在 encode 與 parity 的入口仍然執行，因此其他主機即使主機名守衛被繞過也會在 ledger 檢查失敗。
- 測試：`test_s7_p1_synthetic.py:581-589` 驗證 `kuo.example`→`kuo`、`spark-3994.cluster`→`spark-3994`，並以 subTest 驗證 `lab`／`local-dev`／`other-compute` 被拒（錯誤訊息含 `spark-3994`）。報告另記錄在 kuo 上 `assert_kuo_host()` 實際回傳 `spark-3994`，且 `validate_central_ledger()` 解析到既存的 canonical ledger。
- 無新問題。

### H2　點分數 dtype　→ **已正確修正**

- `s7_p1.py:1003`：`return np.asarray(aligned, dtype=np.float32)`。有限值檢查（`:1000-1002`）仍在轉型之前、對 `align_upstream` 的 float64 輸出執行；分數範圍遠小於 float32 上限，轉型不會產生新的非有限值。
- 與 S4 一致：S4 存檔時對同一個 float64 的 `align_upstream` 輸出做 `np.asarray(value, dtype=np.float32)`（`s4_vit4ts.py:1061-1064`），之後讀回並在 `evaluate_one` 轉 float64。S7 現在先轉 float32，再由 `official_metric_fn` 轉 float64（`s7_p1.py` 的 `evaluate`：`np.asarray(score, dtype=np.float64)`），兩邊的舍入與型別路徑相同。
- 影響範圍：`patch_grids_to_official_points` 的呼叫者有 parity（`check_s7_b0_parity.py:820`）與候選流程（`s7_p1.py:1088`、`run_s7_phase1.py:367`）；候選臂也因此改以 float32 計分，與指標快取以 float32 為鍵（`cached_metric`）一致，不會出現 parity 與候選臂的 dtype 不同。T7 的調和平均仍先升到 float64 計算、再輸出 float32，沒有新問題。
- 測試：`test_s7_p1_synthetic.py` 的兩個對照測試改為比較 `align_upstream(...).astype(np.float32)` 並斷言輸出 dtype 為 float32（`:1044-1049`、`:1299-1304`）；kuo 日誌記錄 CUDA 對照 S4 的測試有實際執行。我確認對照對象是「S4 存檔後的 float32」，而不是記憶體中的 float64，符合我上次的建議。
- 無新問題。

### 其他

- 這兩處修改使 `encode_s7_tokens.py`、`s7_p1.py` 的 SHA 改變；pilot 尚未執行，所以沒有需要作廢的快取、進度或摘要檔。pilot 摘要的指紋會在 pilot 時以目前的檔案產生，並由完整模式的驗證器逐列核對。
- 先前的輕度建議（pilot 不限 slot 0、ledger 列的寫死 `"host": "kuo"`、啟動腳本 PID）不影響這一步，維持原樣即可。
- 未發現引入的新缺陷；報告提到的 slot 1 在測試結束後已被他人重新取得，且被保留未動，這是正確的行為。

### 結論

兩處修正正確，沒有引入新問題；encode＋parity 的就緒條件滿足。下一步依 S7-A2 §3：以 `--pilot-only` encode 五條 → parity 五條（`--pilot-only`）→ 以產生的 pilot 摘要解鎖完整 encode 與完整 parity。

READY_TO_ENCODE

---

## S7-A3 差異檢查（2026-12-10；commit `35a9615`，對 `6029d34` 的差異）

範圍：修正案 S7-A3（串流、點分數儲存、R10 前的指標鎖、manifest 指定的參考集合）。唯讀；未讀 P5／Stage 6 結果、未 ssh、未重跑測試（採用主模型確認的 kuo CUDA 46/46 OK 與報告所述）。審查的檔案：`PREREG_S7.md`（S7-A3）、`encode_s7_stream.py`（新）、`s7_streaming_scores.py`（新）、`encode_s7_tokens.py`、`check_s7_b0_parity.py`、`s7_p1.py`、`run_s7_phase1.py` 與測試／報告。

### 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| 嚴重 | 0 | 串流的科學正確性與 R10 前的指標鎖沒有發現缺陷 |
| **中度（擋住 pilot 的可行性）** | 2 | A　最長序列（pilot 必含）在單一 slot 內很可能算不完，且沒有序列內的續跑，會形成「每個 slot 都重頭開始」的循環；B　H1／H2 在持有 GPU slot 的程序內執行，且 parity 要求它們先完成 |
| 輕度 | 4 | C　slot 鎖不辨識 `owner`（安全但訊息誤導）；D　指標鎖綁的是呼叫端提供的標籤；E　分塊對齊只對 `query_batch` 為 16／32／48 的情形成立；F　其他 |

**結論：FIX_BEFORE_ENCODE**（理由是 A、B 兩項可行性風險，不是正確性；修正方式都很小，見 §6）。

### 1. 串流流程　→ **正確**

| 子項 | 判定 | 證據 |
|---|---|---|
| 所有臂用同一份 token | 符合 | `s7_streaming_scores.py:189-358`：`score_preregistered_points` 接收一個 `values`（記憶體中的 float32 token），raw-x30 輔助格（`:234-245`）、k1 的 PCW（`:281-287`）、每個池化尺度（`:303-327`）都由它導出；沒有第二次 encode、沒有讀任何快取。`encode_s7_stream.py:247-304` 只 encode 一次 |
| T7 在池化後重新估計 PCW | 符合 | `_fit_official_scale`（`:167-186`）：`pool_tokens_nonoverlap`→`l2_normalize_tokens`→`s7.fit_pcw_official`（S4 的 `center_positions`＋`fit_zca`，CUDA）；k1 尺度不做 L2（與 B0 相同）。融合為兩尺度**點分數**的調和平均（`:311-313`） |
| R 與 T7 的組合 | 完整 | 12 個參考設定（4 個主設定＋8 個敏感度；`:17-40`）× {不加 T7、T7 的 k∈{1,3,5}}＝48 個視覺臂；R2 的 raw-x30 視窗分數對所有尺度共用（與先前一致）。`load_score_store`（`:361-428`）逐名檢查完整集合 |
| §7 敏感度 | 都有算 | R1a 的排除帶 480（2W，主設定）／960（4W）；R1b 的寬度 480／960／1920，x30 與 k3 都有；R2 的 q 5%／10%／20%；T7 的池化 k=1／3／5（5 為 3×3 格）；H 的融合權重 .3／.5／.7（`:49,563-592`，對每個視覺臂、每個可用專家）。共 338 個點分數臂（`:44-54`、`test` 中 `338 * series_length * 4` 的上界檢查） |
| 單次距離計算服務多個設定 | 正確 | `s7_p1.py:936-1105` `score_patch_grid_variant_specs`：一次距離、B0 基線 `x30_patch_reduce_many`；R1a 依各自的 gap、R2 依各自的 q（`r2_columns_by_q`）、R1b 依寬度快取（`width_cache`，x30 與 k3 共用）；回退到 B0 的規則與先前相同。B0 的分塊起點為 0 起算的 `query_batch` 倍數（`:1021`，`query_batch=48` 時為 48） |
| 點分數 | 符合 | 每個格都經 `patch_grids_to_official_points`（S4 的內插／`view_reduce`／拼接／尾端）後以 float32 存檔（`:262-274`），與 S4 存檔的型別一致 |
| H 在分數層 | 符合 | `append_expert_point_scores`（`:462-560`）：H1 閘關閉＝視覺分數不變（A1 §3），H2 不可用需明確標記；融合以序列內百分位秩、權重 `(1−w)·視覺＋w·專家`（`:563-592`） |
| fp16 診斷在記憶體中 | 符合 | `encode_s7_stream.py:313-321`：在 token 仍在記憶體、丟棄前，與 S4 存檔的 `token12` 逐元素比較，且在計分之前 |
| 不寫 token | 符合 | 串流路徑沒有 `write_token_cache`；`encode_s7_tokens.encode_one`（`:1171`）直接 `raise`；舊 CLI 轉交串流 |

### 2. R10 之前的指標守衛　→ **符合（附 D）**

我搜尋了 `S7_P1/` 下所有非測試程式中的指標入口（`evaluate_one`、`get_metrics`、`import s4_metrics`、`official_metric_fn`、`metric_scope`、標籤載入）。所有路徑：

| 路徑 | 狀態 |
|---|---|
| `s7_p1.official_metric_fn`（`:2270`） | 建構時必須 `metric_scope == "b0_parity"`，呼叫時必須 `arm == "B0"`，否則 `PermissionError`（`assert_official_metric_allowed`，`:2262-2267`）。唯一的生產呼叫者是 parity（`check_s7_b0_parity.py:415-419,505` 附近：`metric_scope="b0_parity"`、`arm="B0"`），輸入是由 `load_score_store` 讀回且已驗證雜湊的 `B0.npy` |
| `run_s7_phase1.run`（`:238`） | 第一行 `raise PermissionError`，其後為不可到達的舊程式（保留的 `record_metric`、`official_metric_fn(..., metric_scope="selection")`、標籤載入都在它後面，執行不到）；`main()` 只呼叫 `run`。測試 `test_official_metric_guard_allows_only_b0_parity` 也驗證 `run()` 會被擋 |
| 串流編碼器與分數儲存 | 沒有任何標籤讀取（`load_series(include_all=False)` 為無標籤路徑）、沒有指標；`load_score_store` 會拒絕 meta 中出現 `metrics`／`VUS-PR` 等鍵，並要求 `official_metrics_computed is False` |
| `check_b0_parity.py`（舊檔） | 只讀 S4 自己存的 B0 分數（`score_AP_x30_ovl_PCW_PONLY`），不涉及 S7 的候選臂 |
| `nested_select`／`nested_outer_evaluate`／`select_final_combination` | 需要呼叫端傳入 `metric_fn`；唯一的內建 `metric_fn` 就是上面被鎖住的那個。不傳就不會有指標 |
| 讀取候選臂的點分數 | `load_score_store(verify_all_scores=True)` 與 `append_expert_point_scores` 會讀候選臂的點分數做雜湊／融合，但它們不是指標，也不含標籤；A3 的限制是「不計算、不讀取任何指標」，符合 |
| 光碟上的 `.npy` | 任何人都能離線自行計算；這屬於程序性限制，程式碼層無法防止 |

**D（輕度）鎖綁的是標籤而不是內容**：`arm="B0"` 是呼叫端自報的字串；若有人把候選臂的分數連同 `arm="B0"` 傳入，守衛不會發現。出貨的程式碼沒有這個呼叫。建議（實作修正，可選）：讓 parity 的指標函式接收 `(sid, 分數)` 並檢查分數的 SHA-256 等於該 ID 儲存的 `B0` 項，才放行。

### 3. 以 manifest 為準的參考集合　→ **符合**

- **manifest SHA 核對**：`encode_s7_tokens.py:37` 釘住 `de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f`（與主模型提供的前綴 `de903a24…` 一致）；`load_s4_artifact_manifest`（`:474-531`）：計算實際 SHA 不符就停；要求 schema `stage4-dev-core-manifest-v1`、`status=complete`、`scope=all`、600 列、ID 不重複、profile ∈ {`dev_core`,`all_plus_rarity`}、`output_sha256` 為 64 位十六進位、狀態為 `ok` 或附 `source_id` 的 `aliased`，且 `gpu_profile_counts` 與列內統計一致。
- **逐 ID artifact 對應**：`s4_artifact_path`（`:534-549`）把 manifest 的路徑解析為真實路徑並確認落在 artifact 根目錄之下；`validate_s4_artifact_cohort`（`:586-690`）逐 ID 讀 `meta_json`、核對 `meta["id"]`、影像 SHA、程式碼／upstream／權重 SHA、artifact 檔案 SHA（指派到本程序的 ID 一律核對 `output_sha256`；`verify_artifact_ids` 為 `None` 時全部核對）、並要求 `score_AP_x30_ovl_PCW_PONLY` 存在。`aliased` 與 profile 資訊會寫入每個序列的 provenance。parity 以同一個 manifest 解析 artifact（`check_s7_b0_parity.py:101-138`），逐 ID 比對 manifest 的 profile 與 artifact meta。
- **影響 B0 的設定一致性**（`validate_s4_artifact_metadata`，`:334-460`）：兩種 profile 都要求 `scoring_matmul=="ieee_fp32"`、套件版本與目前環境相同、image batch 32、視窗 240／步幅 60、marker 0.1、`reference_rule`（≤1500 全用、否則 1500 個 linspace 不重複索引）、`normalization`（detrend＋minmax）、`tail`、`marker "*"`、dpi 100、黑色、線寬 1、畫布 240×240、ylim [0,1]、`n_views`、`memory_policy`（字串）、`view_starts` 與 `reference_ids` 的逐項相等、runtime policy（`owner_updated_vllm_released`、無 vLLM、20 GiB、6 程序、記憶體比例 .08）；`overlap_exclusion` 在 `all_plus_rarity` 必須為 `abs(start_i-start_j) >= 240`、在 `dev_core` 則必須不存在；`code_dependencies_sha256` 在 `dev_core` 必須等於目前 `s4_nuisance.py` 的 SHA、在 `all_plus_rarity` 必須不存在；且兩種 profile 都要求 B0 的 `AP_x30_ovl_PCW` 讀出含 `PONLY`，並核對 PCW 幾何描述字串（`dev_core`：位置置中＋P 尺度 ZCA λ=0.1、最小 ⌈0.30·m_q⌉；`all_plus_rarity`：X=0.3、`m_q` 的定義、逐尺度 ZCA λ=0.1）。每個 ID 使用自己 artifact 的 `query_batch`／`reference_batch`（`encode_s7_stream.py:336-339`）。
- **限制**：我無法在不連線的情況下確認那 79 個 `all_plus_rarity` artifact 的實際欄位值，這由主模型報告的 kuo 上 589/589 預檢通過來支撐；最終的證據是 pilot 的逐序列 parity。

### 4. 磁碟、儲存、可續跑與雜湊　→ **符合（附 A）**

| 子項 | 判定 | 證據 |
|---|---|---|
| 磁碟守衛依新的儲存量 | 符合 | `point_score_storage_upper_bound`（`s7_streaming_scores.py:102-109`）：338 個陣列×（點數×4＋512）＋512 KiB；`score_store_upper_bound`、`encode_s7_stream.py:667-670` 對**未完成的 ID** 加總後作為 `required_cache_bytes`；暫存改為 `/dev/shm` 並以 `tmpfs_working_set_upper_bound`（2×token＋512 MiB）預留（`:671-692,755-764`）；RAM 守衛為 `stream_working_set_upper_bound`（4×token＋渲染＋8 GiB）加 20 GiB（`:725-736`）。對 36.7 M 個點約為 50 GB 等級，遠小於先前的 459 GiB |
| 分數儲存的雜湊 | 符合 | 每個陣列為 float32 `.npy`，先寫暫存檔、`fsync`、再 `os.replace`（`:135-164`），meta 內含逐陣列的 `point_score_sha256`、grid SHA、token SHA、影像 SHA、provenance；`load_score_store` 會重算並比對（`:435-459`）；meta 也以暫存檔＋`os.replace` 寫入 |
| 可續跑 | 部分符合 | 已完成（含專家）的序列會被 `_score_store_matches` 辨識並跳過（`provenance` 逐欄相符才算）；「視覺臂完成、H 層未完成」可以只補 H（`_visual_score_store_matches`、`:824-849`），不需重新 encode。**但序列內沒有檢查點**：一個序列在 encode 或視覺計分中途被中斷（slot 到期、資源閘延後），所有工作都丟棄，下次從頭開始（`encode_s7_stream.py:250-253,322-325`）。見 A |
| 影像雜湊／token 雜湊 | 符合 | 渲染後 `array_sha256` 對照 S4 meta，不符就停（`encode_s7_stream.py:240-245`）；token SHA 在記憶體中計算並寫入 meta（`s7_streaming_scores.py:90-99,223`） |
| 完整模式的 pilot 閘 | 符合 | `validate_pilot_stream_summary`（`encode_s7_stream.py:107-173`）與 parity 的完整模式皆要求目前指紋下的五序列 B0 parity 摘要；指紋涵蓋新檔案（含 `lab` 與 HYDRA 原始碼樹的 SHA） |

### A（中度）最長序列在單一 slot 內很可能算不完，且不能續跑

- pilot 的固定集合必含最長序列（`TSBADU::331_UCR_id_29_Facility_tr_50000_1st_837400`，T=900,000，14,997 個視窗）。串流版現在對這一條序列要在一個程序、一個 slot（≤3,300 秒）內完成：encode、5 個 PCW 擬合（含 raw 輔助通過）、4 個尺度的距離計算，以及每個視窗×12 個設定的縮減。
- 熱點：`block_min_patch_distances`（`s7_p1.py:346-378`）對每個查詢、每個寬度、每個尺度，用 Python 迴圈對每個區塊做 `np.min(distances[:, members], axis=1)`（`:373-376`）。900,000 點、1,500 個參考時，三個寬度共約 2,900 個區塊；以每次約 25 µs 粗估，每個查詢每個尺度約 70 ms，×14,997 個查詢×4 個尺度，約 70 分鐘，已超過一個 slot。這是我的粗估（沒有量測，無法 ssh），但數量級足以讓它成為必須先確認的風險。先前的實作只對 B0 計分，沒有這個成本；現在所有 R1b 設定都走它。
- 後果：一旦 slot 到期，`SlotDeadlineExceeded` 丟掉整條序列的進度；下個 slot 從頭開始，同樣算不完，pilot 永遠無法完成（循環）。
- 建議（**實作修正**，結果不變）：(1) 參考的起點已排序，區塊在欄位上是連續的，可改用 `np.minimum.reduceat`（或對連續區間切片）一次算出所有區塊的最小值，並以現有程式做逐位等價測試；(2) 在開跑前，用一條中等長度的序列量測全套串流的實際耗時，據此推估最長序列；(3) 若仍超過，加入序列內檢查點（例如以 `(尺度, 查詢區間)` 為單位保存暫存格，像 parity 的格檢查點那樣），讓序列可以跨 slot 完成。

### B（中度）H1／H2 在持有 GPU slot 的程序內執行，parity 又要求它們先完成

- `_append_expert_scores`（`encode_s7_stream.py:78-104`）在同一個程序、同一個 GPU slot 內執行 H1（STUMPY）與 H2（HYDRA）。它只在開始前檢查剩餘時間；STUMPY 的 numba 核心不會被 `SIGALRM` 中斷（信號處理器要回到 Python 才會執行），所以長序列（pilot 的 900,000 點若通過 ACF 閘）可能讓持有 GPU slot 的程序超過一小時的上限。它是純 CPU 工作，不需要 GPU slot。
- 另外 parity 在載入分數儲存時要求 `require_expert_scores=True`（`check_s7_b0_parity.py` 的 `load_score_store` 呼叫），所以 pilot 的 parity 必須等 H 層也算完；H 層一旦卡住，B0 parity 也被卡住，儘管 parity 只需要 B0。
- 建議（**實作修正**）：把 H 層拆成不持有 GPU slot 的 CPU 程序（現有的 `_visual_score_store_matches` 續跑路徑已支援「視覺完成、只補 H」），在視覺臂完成後釋放 GPU slot；pilot 的 parity 改為只要求視覺臂完整與 B0 雜湊（H 層完成度在進入完整模式之前另行檢查）。

### 5. Slot 鎖（你的第 5 項）　→ **安全，但不辨識 `owner` 格式（C，輕度）**

- 事實：S7 的 `acquire_shared_gpu_slot`（`encode_s7_tokens.py:814-868`）這次沒有修改。遇到既有的鎖，它只讀 `owner.json`；Stage 6 的鎖（`s6_runtime.py` 寫 JSON 到 `owner`）與 Stage 5 的 shell 腳本（`key=value` 寫到 `owner`）都沒有 `owner.json`，所以 S7 會丟出 `RuntimeError: GPU slot lock exists without readable owner metadata`，結束。
- 安全面：這不會把他人的鎖判成遺留、也不會刪除或改名它（遺留判斷與 `rename` 只發生在 `owner.json` 可讀且其 PID 已不存在之後）；`release_shared_gpu_slot` 只處理自己的 `owner.json`，且 `rmdir` 只會移除空目錄；磁碟預留的掃描讀不到 `owner.json` 時直接略過（`reserve_disk_space` 的 `OSError` 分支）。Stage 6 在 S7 持鎖時只會因 `mkdir` 失敗而跳過，不受影響。
- 但它**不是在辨識兩種格式**：訊息會誤導（說「沒有可讀的 owner 資料」而不是「被他人佔用」），也不會顯示對方是誰。因為完整模式把分片編號綁在 slot 編號上（`records_for_slot`，`index % 6 == slot`），Stage 6 佔著 slot 0 時，第 0 片也不能改由其他 slot 的程序處理，必須等它釋放。
- 建議（**實作修正**，小）：在 `FileExistsError` 分支讀取 `owner.json` 或 `owner`（JSON 或 `key=value`），以 agent／pid／host 組出「已被某某使用」的訊息，並一律不修改該目錄；只有 `owner.json` 是 S7 自己的格式且 PID 已死才可清除。另可把 `--shard` 與 `--slot` 分開，讓任何空閒 slot 都能處理任何分片。測試加入兩種他人格式的鎖。

### 6. 其他輕度項

- **E**：`score_patch_grid_variant_specs` 的 `distance_chunk = max(query_batch, min(32, query_batch*8))`（`s7_p1.py:1021`）只在 `query_batch` 為 16、32、48 時對齊 S4 的區塊邊界；artifact 實際值為 48（fixture）與 legacy 政策的 32，所以目前沒有問題，但最好寫成 `(32 // qb) * qb or qb` 之類的通用形式。
- **F**：(i) H2 的 `ImportError`／`FileNotFoundError` 會被當成「該序列不可用」（`encode_s7_stream.py:91-98`），可能讓不同序列有不同的 H2 可用性；之後的分析應以全域一致的 `hydra_available` 為準，並在 pilot 前以 3 條真實序列確認 HYDRA 可用。(ii) `run_s7_phase1.py` 的 `run()` 之後保留了不可到達的舊程式，建議在 R10 前刪除或搬到註解，避免日後誤解鎖。(iii) `S7_P1_REPORT.md` 仍寫「No commit or push was made」，但已有 commit。

### 7. 修復後的最小步驟

1. **實作修正（A）**：R1b 的區塊最小值向量化＋逐位等價測試；在 kuo 上量測一條中等長度序列的完整串流耗時並推估最長序列；必要時加序列內檢查點。
2. **實作修正（B）**：H 層改為不持有 GPU slot 的 CPU 續跑程序；pilot 的 parity 不依賴 H 層完成。
3. **實作修正（C）**：辨識 Stage 5／6 的 `owner` 格式（只讀、不改），訊息清楚；可選：分片與 slot 解耦。
4. 其餘（D、E、F）建議一併處理但不擋。
5. 修完後我只需對 A、B、C 的差異做檢查，通過就照 S7-A2 §3 先跑 pilot。

FIX_BEFORE_ENCODE

---

## A／B／C 差異檢查（2026-12-10；commit `8ad4e51`，對 `35a9615` 的差異）

範圍：我上一輪列的 A、B、C 與輕度 D–F 的修正。唯讀；未讀 P5／Stage 6 結果、未 ssh、未重跑測試（kuo 51/51、含 CUDA 與對照 S4，採用報告與主模型所述）。差異涉及 `s7_p1.py`、`encode_s7_stream.py`、`encode_s7_tokens.py`、`check_s7_b0_parity.py`、`s7_streaming_scores.py`、`run_s7_phase1.py`、測試與報告。

### 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| **中度（擋住）** | 1 | G1　GPU 編碼迴圈把「H 層已完成」的序列當成「未完成」，會重新 encode 並覆寫掉 H 層 |
| 條件 | 1 | G2　最長序列的 26 分鐘推估只對「單一程序、無其他 GPU 工作」成立；完整模式需要實測門檻（不擋 pilot） |
| 輕度 | 3 | G3 H 層續跑程序沒有 RAM／執行緒守衛；G4 同一分片可被兩個程序同時處理；G5 其他 |

**結論：FIX_BEFORE_ENCODE**。G1 的修正只有幾行，但它必須在 pilot 之前修：pilot 摘要的輸入指紋含 `encode_s7_stream.py` 等程式的 SHA，pilot 之後再改程式會使 pilot 閘失效，整個 pilot 要重做。

### 1. A　R1b 向量化與計時　→ **正確；計時推估合理但有條件（G2）**

- **逐位等價**：`s7_p1.py:366-385` 現在先取合法欄位、依區塊號做穩定排序、對每個連續群組用 `np.minimum.reduceat(distances[:, ordered_columns], group_starts, axis=1)`，再處理非有限值。`min` 沒有算術，順序不影響結果；群組以區塊號遞增排列，與 `present = np.unique(...)` 的順序一致，輸出形狀與型別（float32）不變。測試 `test_vectorized_block_min_is_bitwise_equal_to_reference_loop`（`test_s7_p1_synthetic.py` 新增）以逐位比較舊迴圈，涵蓋寬度 480／960／1920、三組（查詢、gap）組合，且含 `inf` 欄；我認為涵蓋足夠。
- **計時是否涵蓋所有臂**：報告稱 1,501 視窗（T=90,240；1,500 個參考）在 `spark-3994` 上，渲染 6.5 s、encode 14.1 s、「全部 48 個視覺點分數臂」130.8 s，總計（含載入模型）155.2 s。48 個視覺臂＝12 個 R 設定×（不加 T7、T7 的 k=1/3/5）（`s7_streaming_scores.py:44-47`），也就是 §7 的敏感度與 T7 組合都在內，且包含 raw-x30 輔助通過與 4 次 PCW 擬合。H1／H2 不在內（已拆出，見 B）；fp16 診斷只對 UCR 且 T≤30,000，不影響最長序列。
- **推估方法**：每視窗成本在參考數固定為 1,500 時近似與序列長度無關（距離是查詢×1,500 個參考），渲染、encode、PCW 擬合、計分都與視窗數成正比，所以線性外插合理：14,997 視窗→約 1,551 s（25.9 分），與 3,300 s 有約 1.75 倍餘裕。可能偏低的地方：(1) 900,000 點時 1,500 個參考間隔約 600 點，R1b 的區塊數（約 1,500／937／469）比 90,240 點時（約 188／94／47）多，後處理的 x30／k3 欄數也較多，但向量化後這部分每查詢成本只是小幅增加；(2) 基準是隨機合成輸入、單一程序、**沒有其他 GPU 程序**。
- **G2（條件，不擋 pilot）**：完整模式規劃用最多 6 個 S7 GPU 程序同時跑，另外還有他人的工作；GB10 的 GPU 是分時共用，距離計算與 encode 的 GPU 部分在並行時可能被拉長數倍，餘裕 1.75 倍就不夠。因為已沒有序列內檢查點，一旦超時，該序列整條重來而且下次仍可能超時。請把下列規則寫進執行程序：(a) pilot 的 ledger 會記錄最長序列的實測總時間；若實測 > 1,650 秒（slot 的一半），完整模式前必須先加序列內檢查點（例如以 `(尺度, 查詢區間)` 為單位保存暫存格，像 parity 的格檢查點）；(b) 即使通過，也應讓最長序列所在分片最先、且在其餘 S7 GPU 程序尚未啟動時單獨執行。

### 2. B　H 層拆分　→ **不影響 B0 parity、不計算候選指標；但 G1**

| 子項 | 判定 | 證據 |
|---|---|---|
| H 層不持有 GPU slot | 符合 | `encode_s7_stream.py` 新增 `--experts-only`（`_run_expert_continuation`）：不傳 `--slot`（傳了就拒絕）、不取鎖、不載入 encoder；仍執行 `assert_kuo_host()` 與 `validate_central_ledger`，並重新驗證 S4 artifact manifest 與每個序列的視覺分數 provenance，不符就停。GPU 編碼不再呼叫 `_append_expert_scores`、也不再載入 `lab`；`encode_stream_one` 在丟棄 token 後即結束 |
| H 層不影響 B0 parity | 符合 | `append_expert_point_scores` 只新增 `H1.npy`、`H2.npy` 與融合陣列，並以暫存檔＋`os.replace` 重寫 `meta.json`；它不碰 `B0.npy`，也不改 `provenance`、`token_sha256`、`image_sha256`、B0 的點分數雜湊。parity 讀的是這些欄位（`valid_progress_row` 只比對 token／影像 SHA；`expected_provenance` 比對 `provenance`），而且 parity 已移除 `require_expert_scores=True`（`check_s7_b0_parity.py` 兩處 `load_score_store`），只需視覺分數完整。`meta.json` 的替換是原子的，parity 不會讀到半寫入的檔案 |
| 不計算候選指標 | 符合 | 續跑程序只呼叫 `h1_matrix_profile_score`、`official_hydra_score`（只用 `x`）與分數層融合；序列以 `load_series(include_all=False)` 載入（無標籤）；沒有任何指標入口。D 項見下 |
| 完整模式仍要求 H 完成 | 符合 | `_score_store_matches`（`:35-58`）要求 `require_expert_scores=True`，並且 `expert_provenance["host"]` 等於目前主機；完整模式的 pilot 檢查（`:913` 附近）使用它，所以 pilot 的 H 層必須已完成（且在同一主機）才可解鎖 |
| H2 可用性一致 | 符合（F） | `_probe_hydra` 每次續跑只判定一次（匯入失敗即整個續跑視為不可用，並寫入 `expert_provenance["hydra_available"]`）；既有 H 分數若來自不同主機、不同原始碼樹或不同可用性會被拒絕（`RuntimeError`），不會混用 |

### G1（中度，擋住）GPU 編碼迴圈會重新 encode 並覆寫 H 層已完成的序列

- 事實：GPU 路徑用 `_visual_score_store_matches` 判斷「這條序列的視覺臂已完成」（`encode_s7_stream.py:982` 的 `already_done`，以及 `:933`、`:1007`、`:1144`）。這個函式要求 `meta.get("expert_scores_present") is False`（`:60-79`）——它本來的意思是「視覺完成且 H 尚未做」，供舊的「續做 H」路徑使用。拆分之後，這個條件變成「**H 層尚未完成**」才算視覺臂完成。
- 後果：序列的 H 層一旦完成（`expert_scores_present is True`），`already_done` 為 `False`：
  1. 完整模式的第一個動作就會碰到：pilot 的五條序列（含 900,000 點那條）都有 H 層（完整模式要求如此），而它們屬於某些分片；那些分片的 GPU 程序會把它們**重新 encode 並覆寫**（`score_preregistered_points` 重寫 `meta.json` 並把 `expert_scores_present` 設為 `False`，H 的 `.npy` 變成孤兒）。這會浪費約 26 分鐘 GPU，並使其他分片的完整模式因為「pilot 的 H 層不完整」而被自己的閘門擋下。
  2. 任何分片被暫停後再啟動（slot 到期等），若中間跑過 H 續跑，已完成 H 的序列會被整條重做。
  3. 分片結束時的 `assigned_complete` 也用同一個函式，會永遠回報 `paused`。
  4. `:933` 的 `unencoded` 會高估磁碟需求（無害）。
- 測試為何沒抓到：新增的測試只測 `_score_store_matches`（H 完成）與 `_append_expert_scores`，沒有「H 完成後再跑 GPU 迴圈」的情境。
- 建議（**實作修正**）：新增 `_visual_layer_complete(...)`，載入分數儲存後只檢查視覺臂完整、`provenance` 相符、影像 SHA 相符，**不論 `expert_scores_present` 為何**；GPU 迴圈的 `already_done`、`unencoded`、`remaining_ids`、`assigned_complete` 都改用它；「H 尚未完成」的判斷只保留在 H 續跑程序。加測試：(a) H 完成的儲存會被 GPU 迴圈跳過且檔案內容（含 H 陣列與 meta）不變；(b) 視覺完成但 H 未完成的儲存也被跳過（GPU 不再重做）；(c) provenance 不符的才會重做。

### 3. C　slot 鎖與分片　→ **絕不修改他人的鎖：符合**

- 唯讀解析：`encode_s7_tokens.py` 新增 `_read_slot_owner`（先讀 `owner.json`、再讀 `owner`）與 `_parse_slot_owner_text`（JSON 或 `key=value`），訊息中顯示 agent／PID／host／來源。測試 `test_shared_slot_foreign_owner_formats_are_read_only_and_identified` 涵蓋 Stage 6 的 JSON `owner`、Stage 5 的 `key=value` `owner`、以及他人的 `owner.json`，並斷言目錄與檔案位元組不變、沒有任何 `.stale.*` 目錄。
- 清除遺留的條件現在很窄：只有 `_is_s7_slot_owner` 為真才會進入（來源必須是 `owner.json`、agent 為 `S7_P1_STREAM` 或 `S7_P1_B0_PARITY`、有 `run_id` 與 `slot`），且主機相同、PID 已不存在，才會 `rename`＋刪除自己的遺留鎖；其他任何情況（他人的 agent、`owner` 檔、不同主機、PID 存活、JSON 損壞）一律丟出 `RuntimeError` 並保持原狀。PID 被重用時會被當作存活而拒絕（保守）。
- 釋放：`release_shared_gpu_slot` 在找不到 `owner.json` 時不再 `rmdir`（`:977` 附近），PID 或 `run_id` 不符則直接返回。測試 `test_release_without_own_owner_marker_leaves_lock_untouched`。我確認沒有任何路徑會對非 S7 自己的鎖做 `rename`／`unlink`／`rmdir`；磁碟預留掃描只讀 `owner.json`。
- 分片與 slot 解耦：`records_for_slot(..., shard=...)`（`:781-803`），`--shard` 預設等於 `--slot`，parity 也接受 `--shard`；pilot 的五個 ID 一律交給所選 slot。測試涵蓋 `shard=0` 在 slot 5。

### 4. D–F　→ **符合（附 G3–G5）**

- **D**　`official_metric_fn` 現在要求 `expected_b0_score_sha256`（`s7_p1.py:2279-2310`）：先檢查 `arm=="B0"`，再把輸入轉成 float32 連續陣列、計算 SHA-256，必須等於該 ID 儲存的 B0 雜湊，否則 `PermissionError`；parity 的期望雜湊取自分數儲存 meta（而 `load_score_store` 已驗證 `B0.npy` 與該雜湊一致）。這把守衛從「自報標籤」改成「綁定內容」，測試加入錯誤分數被拒。
- **E**　`distance_chunk = max(query_batch, (32 // query_batch) * query_batch)`（`s7_p1.py:1029`）；`query_batch=48` 時為 48，`6` 時為 30，皆為整倍數；測試 `test_variant_query_chunk_is_aligned_for_nonstandard_query_batch`。
- **F**　`run_s7_phase1.py` 只剩 `_load_period_acf`、`_check_parity` 等輔助函式與一個 `run()`（直接 `raise PermissionError`），不可到達的舊候選流程已移除（–431 行）；`encode_s7_stream.py` 仍從這裡匯入 `_load_period_acf`（只讀 `lab` 的週期函式）。HYDRA 可用性見 B。
- **G3（輕度）H 層續跑程序沒有資源守衛**：它不跑 GPU，但 STUMPY（numba，預設用滿所有核心）與 HYDRA 在 900,000 點的序列上可能佔用大量 CPU／RAM，而 kuo 是共用主機。建議加入 `free -g` ≥ 20 GiB 檢查（每條序列前）、限制 `NUMBA_NUM_THREADS`（Stage 6 用 8），並在 ledger 記錄單序列耗時。
- **G4（輕度）同一分片可被兩個程序同時處理**：`--shard` 與 `--slot` 解耦後，沒有分片鎖；兩個程序處理同一分片時，寫入以原子替換進行，不會產生壞檔，但會重複計算且可能交錯寫入同一序列的陣列。建議以操作程序避免，或加一個簡單的分片鎖檔。
- **G5（輕度）**：`S7_P1_REPORT.md` 仍寫「follow-up is uncommitted」但已有 commit `8ad4e51`；H 層的 `expert_provenance` 只比對主機名稱與輸入指紋，沒有記錄環境套件版本，建議一併記入。

### 5. 修復後的最小步驟

1. **實作修正（G1）**：`_visual_layer_complete`＋三個測試（見上），並在 kuo 上重跑完整測試。
2. 把 G2 的實測門檻（最長序列 > 1,650 s 就先加檢查點；並讓它單獨先跑）寫入執行程序；G3、G4 建議一併處理。
3. 修完後我只需對 G1 的差異做檢查；通過後照 S7-A2 §3 先跑 pilot（GPU 編碼五條→`--experts-only` 補 H→B0 parity 五條→以摘要解鎖完整模式）。

FIX_BEFORE_ENCODE
