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
