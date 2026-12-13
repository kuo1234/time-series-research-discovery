# Stage 7 序列內檢查點：唯讀差異審查（S7_CHECKPOINT_REVIEW）

審查日期：2026-12-10。範圍：commit `8c8c290` 相對於我上次放行（`8ad4e51`，G1 第二輪 `READY_TO_ENCODE`）的差異，只涵蓋序列內 query-chunk 檢查點、續跑、停止旗標、計時，以及它們與 B0 parity／評估鎖的關係。

限制遵守情況：唯讀；未讀 P5／Stage 6 結果；未 ssh；未修改其他檔案；未 commit／push；本機沒有 torch，沒有重跑測試（kuo 56/56 採用報告所述）。

## 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| **【嚴重】** | 1 | S1　預設的檢查點塊大小（≤32）與 S4 的真實 `query_batch=48` 互斥：正式路徑在第一條序列就會丟 `ValueError`，且就算放寬也會破壞與 S4 的區塊對齊 |
| **【中】** | 3 | M1　續跑測試沒有涵蓋真實形狀與 GPU 路徑，指紋失效情境與停止旗標也缺測試；M2　每塊每臂 3 次 `fsync` 加上每塊兩筆（含共用 ledger）的計時列，對最長序列是不小的額外成本；M3　`MEMORY_FRACTION=0.25` 與「全體比例總和 ≤ 0.9」沒有程式守衛 |
| **【輕】** | 3 | L1　續跑要重做 encode 與 PCW，而且把「token／PCW 位元重現」當成前提；L2　parity 不核對塊大小對齊；L3　A4 預告的 `classify_primary_result` NaN 處理尚未實作（評估鎖之後的工作，非本次回歸） |

核心設計（原子塊＋sidecar 雜湊＋輸入指紋＋程式 SHA、續跑時驗證並只補算缺塊、停止旗標、評估鎖）本身是對的；我找不到會讓舊的或不完整的塊被當成完成的路徑。擋住 pilot 重跑的是 S1：它是塊大小參數與真實 artifact 設定不相容，一行就會失敗。

**結論：FIX_BEFORE_ENCODE**（見最後一行）。

---

## 1. 續跑後的分數能否與一次算完逐位元相同

### 1.1 設計上成立的部分【符合】

- **每個塊是純函數**：一個塊（query 範圍）的結果只取決於特徵、參考集合、`raw_x30_window_scores`、query 範圍與各臂的設定（`s7_p1.py:947-1170` `score_patch_grid_variant_specs`，新增 `query_start/query_stop/normalized_reference_bank`）。沒有跨塊的累積狀態，所以哪些塊在哪一次執行中算出來，不影響值。
- **跨塊狀態都在塊之外重算，並被納入指紋**：
  - PCW 統計量：每次執行都由 token 重新擬合（`s7_streaming_scores.py:564` `_fit_official_scale`，用 S4 的 `center_positions`＋`fit_zca`）；`make_store`（`:670-690`）把特徵本身的 SHA-256（`feature_sha256`）放進每個尺度的輸入指紋。兩次執行得到不同的 PCW 特徵時，舊塊因指紋不符而被整批拒絕，不會混用。
  - 參考集合：`reference_ids_sha256`、`starts_sha256` 在指紋內（`:634-650`）；參考庫每次重新正規化（`_normalized_reference_bank`，與先前同式：`bank / bank.norm(dim=-1).clamp_min(1e-12)`）。
  - R2 的 raw-x30 視窗分數：raw 輔助格本身也走同一個檢查點機制（`:691-722`），並把 `raw_x30_grid_sha256` 放入之後各尺度的指紋；R2 的保留欄位由每個塊內部的 `sp_ref_keep_ids` 重算（結果只取決於這份分數，確定性）。
  - R1b 區塊最小值：逐查詢獨立（`block_min_patch_distances`，每個查詢只讀自己的 `distances[local_q]`）。
  - T7 融合：塊只存 patch 格；點分數與調和平均在所有塊都驗證完成後，依原順序用未改的 S4 內插／拼接路徑重組（`load_checkpointed_grid` `:424-446` → `patch_grids_to_official_points` → `harmonic_mean_scores`）。**一次算完與續跑走的是同一條路徑**（都是「先存塊、再讀塊重組」），沒有第二條路徑。
- **浮點累加順序**：塊內運算（距離 GEMM、x30、區塊最小值）的批次形狀只取決於塊的範圍與 `query_batch`，與是否中斷無關；`raw_window_scores` 的列平均逐列獨立，與先前整體 `mean(axis=1)` 相同。
- **RNG**：計分路徑沒有任何隨機性。

### S1【嚴重】塊大小上限 32 與 S4 的 `query_batch=48` 互斥

- 事實：真實 S4 artifact 的 `scoring_blocks.query_batch` 是 **48**（`fixtures/s4_dev_core_meta_shapes.json` 兩個樣本都是 48；`encode_s7_stream` 用每個 ID 自己的值）。
- 實作：
  - `encode_s7_stream.py:1006`：`--score-query-chunk-views` 必須在 `[4, 32]`，預設 32。
  - `encode_s7_stream.py:1309-1315`：每條序列開始處檢查 `args.score_query_chunk_views % scoring_query_batch`，`32 % 48 = 32 ≠ 0` → `ValueError`。
  - `s7_streaming_scores.py:284-290`：`chunk_views < query_batch or chunk_views > 32 or chunk_views % query_batch` → 同樣會 `ValueError`；因為 `[48, 32]` 是空區間，**任何**設定都過不了。
- 結果：正式路徑在第一條序列就失敗（大聲失敗、無 GPU 損失，但 pilot 無法重跑）。
- 即使只放寬上限，仍要滿足對齊：S4 以 `range(0, n, query_batch)`、每塊 48 個查詢做 GEMM（`s4_vit4ts.py:619`）。塊大小若不是 48 的整數倍，內部會用 `<48` 的形狀呼叫 `patch_distance_matrix`，與 S4 的矩陣形狀不同，這正是我先前 M1 擔心的、可能造成 1e−6 級 parity 差異的來源。
- 測試為何沒抓到：所有檢查點測試都用 `query_batch=4`、`chunk_views=32`（`test_s7_p1_synthetic.py:1611-1760` 附近），沒有用真實的 48。
- 建議（**實作修正**）：塊大小應由 `query_batch` 決定（預設就是 `query_batch`，允許其整數倍，例如 48 或 96），移除「≤32」與 CLI 的 `[4,32]`；`score_variant_grid_chunks` 的檢查改為「正整數且為 `query_batch` 的倍數」；加入以 `query_batch=48`、`chunk=48`、特徵為 `(n,225,8)` 左右小維度的續跑測試，以及一個 kuo 上用真實 token 形狀的 CUDA 續跑測試（見 M1）。

---

## 2. 指紋與 hash 驗證

我逐一檢查「會不會把舊的或不完整的塊當成完成」的路徑。

| 情境 | 判定 | 證據 |
|---|---|---|
| 程式改了但沿用舊結果 | 擋得住【符合】 | 每個塊的 sidecar 記錄 `program_sha256`（`source_tree_sha256(S7_P1 目錄)`，涵蓋所有 `*.py`，`s7_streaming_scores.py:633`）；`read`（`:120-167`）逐項比對，不符就拒絕並記錄原因。S4 的程式 SHA 在 `provenance`（`s4_vit4ts_sha256` 等）內，隨輸入指紋一起核對 |
| 輸入改了（token、影像、序列、參考、特徵、raw-x30 格） | 擋得住【符合】 | `common_input`（`:634-650`）含 `token_sha256`、`image_sha256`、`starts_sha256`、`reference_ids_sha256`、`series_length`、`query_batch`、`reference_batch`、`device`、`query_chunk_views`、各臂規格與 T7 設定、`provenance`；`make_store` 再加上尺度、`feature_sha256` 與 `raw_x30_grid_sha256` |
| 配額設定改了 | 擋得住【符合】 | `provenance` 內含 `memory_fraction`（`encode_s7_stream.py` 的 `provenance_by_id`，現為 `common.MEMORY_FRACTION=0.25`），成為輸入指紋的一部分；`_visual_layer_complete` 也比對 `meta.provenance == provenance`（`encode_s7_stream.py:83-168`）。從 0.08 改成 0.25 的舊輸出因此不會被沿用（報告也是這樣處理） |
| 部分寫入（只寫了資料或只寫了 sidecar） | 擋得住【符合】 | 寫入順序為：資料暫存檔→`fsync`→計算雜湊→`os.replace`→sidecar 暫存檔→`fsync`→`os.replace`→目錄 `fsync`（`:169-233`）；崩潰發生在兩次 `replace` 之間時，會出現「新資料＋舊（或沒有）sidecar」，`read` 要求 `file_sha256` 與 `array_sha256` 都與 sidecar 相符、檔案存在且形狀／dtype／有限值正確，否則視為缺塊並重算 |
| 內容被竄改 | 擋得住【符合】 | 檔案 SHA 與陣列 SHA 雙重核對；`test_corrupt_visual_query_chunk_is_rejected_and_recomputed`（翻轉最後一個位元組）通過，並確認只重算被毀的範圍、`rejections` 有記錄 |
| 塊被當成完成後，最終格仍被再次驗證 | 符合 | 計算後 `load_checkpointed_grid` 對每個塊再次呼叫 `read`（`:424-446`），缺塊就 `ValueError`，不會用未驗證資料重組 |
| 完成判定 | 符合 | `_visual_layer_complete` 要求 meta 完整、`provenance` 與影像 SHA 相符、48 個視覺臂陣列的 dtype／形狀／SHA 相符、`visual_checkpoint_manifest.json` 存在且其 SHA 與 meta 內記錄相同；任何不符都視為未完成。完成後才移除暫存塊（`s7_streaming_scores.py:986`），meta 是最後一個被原子安裝的檔案 |

沒有發現可讓舊的或不完整的塊被當成完成的路徑。`program_sha256` 涵蓋整個 `S7_P1` 目錄（含測試檔），所以連修改測試也會使檢查點失效，這是保守的選擇，沒有問題。

測試覆蓋見 M1：目前只有「竄改一個位元組」被測，程式 SHA 不符、輸入指紋不符、配額改動、缺 sidecar、sidecar 被改、只有資料沒有 sidecar 等沒有逐一測試。

---

## 3. 停止旗標【符合；附 L1】

- **旗標機制**：`encode_s7_stream.py:1073-1089`：SIGINT／SIGTERM 的處理器只設 `STOP_REQUESTED` 與原因；slot 的 `SIGALRM`（`common.arm_slot_deadline(deadline, on_expire=...)`）也只設旗標，不再丟例外。`--max-runtime-seconds` 上限降為 3,300（`:1004`）。
- **encode 階段**：`encode_stream_one` 在每個 32 視窗批次**之前與之後**檢查（`:754-762`、`:817-822`），旗標或「剩餘時間＋75 秒保留」成立就丟 `SlotDeadlineExceeded`；已完成的批次不會被丟下一半，因為檢查點在批次之間。
- **計分階段**：`score_variant_grid_chunks` 在計算前、每個塊提交前後、各尺度開始前、每個臂拼接前後都檢查旗標（`s7_streaming_scores.py:263-421`、`:620-800`），並以 `ScoreCheckpointPause` 暫停；`encode_stream_one` 把它轉成 `SlotDeadlineExceeded`，走既有的暫停路徑（寫 `paused_slot_deadline` ledger 列）。
- **不留下半寫的檔案**：塊與點分數都先寫暫存檔再 `os.replace`，`finally` 會移除自己的暫存檔（`s7_streaming_scores.py:223-228`）；工作區（`/dev/shm` 的渲染與 PCW 暫存）在 `with tmpfs_work_dir` 內，例外時一併清除；token 本來就只在記憶體。只有 SIGKILL 才可能留下以 PID 命名的 `.tmp` 檔，無害。
- **slot 鎖**：`finally` 先 `update_slot_reservation`，再 `release_shared_gpu_slot(lock_dir, run_id=...)`（`encode_s7_stream.py:1605-1624`），釋放函式只在 `owner.json` 的 PID 與 `run_id` 都是自己時才動作，沒有任何路徑會刪除別人的鎖（與我上輪的審查一致，這次沒有改動）；之後還原信號處理器並釋放分片 `flock`。SIGKILL 後留下的 S7 自己的死鎖，由既有的「S7 自己的 `owner.json` 且 PID 已死」路徑回收（報告也是這樣處理 slot 1），他人的鎖不會被碰。
- 限制：旗標只在邊界生效，所以暫停延遲＝目前的塊或不可中斷的階段（渲染、PCW 擬合、特徵雜湊、單次內插）的耗時；對最長序列可能是數十秒到一分鐘。SIGTERM 不再終止行程，監督者在寬限期後只能用 SIGKILL，這是預期的取捨。

---

## 4. 計時程式碼【符合】

- 新增的只有 `time.perf_counter()` 與 `torch.cuda.synchronize()`（`s7_p1.py:1077` 等，並以 `device == "cuda"` 保護；`torch` 只在 CUDA 分支匯入，與保護條件一致）以及各臂累計計時；沒有改變批次、dtype、運算順序或呼叫的核心。`synchronize` 只影響時序，不影響數值。
- 計時資料寫入 sidecar 的 `timing` 欄位與 meta 的 `timing_seconds`／`per_visual_arm_gpu_seconds`；這些欄位**不參與**塊的有效性檢查，也不進入點分數雜湊。
- 計時標籤誠實：`gpu_timing_method` 標明「同步 CUDA 牆鐘、共用成本平均分配」。

---

## 5. 與 S4 parity 的關係【符合；附 L2】

- parity 讀的仍是同一份 `B0.npy`（`check_s7_b0_parity.py` 未改動計分邏輯，只把記憶體比例改成常數），且經 `load_score_store` 驗證其檔案雜湊與 meta 一致，指標函式還要求輸入的 SHA-256 等於儲存的 B0 雜湊（`s7_p1.py` 的 `official_metric_fn`，這次沒變）。
- B0 的點分數是由已驗證的塊重組後，經未改動的 S4 內插／拼接／尾端路徑得到，與其他臂同一條路徑；一次算完與續跑的最終 `B0.npy` 在位元上相同（見 §1），所以 parity 比對的就是正式計分的輸出，而不是另一個重組版本。
- L2【輕】：parity 不核對 `visual_checkpointing.query_chunk_views` 是否為該 ID `query_batch` 的整數倍。修好 S1 後，建議把這個條件加入 `_visual_layer_complete` 或 parity 的 provenance 檢查，避免有人以非對齊的塊大小產生 B0。

---

## 6. 測試是否真的覆蓋【中：M1】

已覆蓋：
- `test_visual_query_checkpoints_resume_twice_bitwise_at_90k`：1,497 視窗、兩次隨機中斷後續跑，與一次算完逐位元相同，經 `patch_grids_to_official_points` 比較點分數；
- `test_corrupt_visual_query_chunk_is_rejected_and_recomputed`；
- `test_visual_layer_complete_ignores_h_and_rejects_invalid_visual_store`；
- `test_streamed_point_score_store_real_token_shape_and_no_tokens_or_metrics`（以 mock 的計分函式驗證 49 個塊記錄、計時欄位與 meta）。

### M1【中】測試只涵蓋 happy path 與簡化形狀

1. **形狀與裝置**：續跑測試用 `query_batch=4`、`chunk_views=32`、`device="cpu"`、特徵 `(n,4,4)`、參考每 64 個取一個（`test_s7_p1_synthetic.py:1611-1700`）。真實設定是 `query_batch=48`、CUDA、特徵 `(n,225,896)`；S1 就是因此漏掉。報告所說「kuo 的 T≈90k 隨機中斷測試」跑的是同一個 CPU 測試。尚無任何測試在 GPU 上用真實形狀驗證「PCW 特徵與 token 在兩次執行間位元相同、塊被重用而不是被拒絕」。
2. **指紋失效情境**：沒有測試證明程式 SHA 不符、輸入指紋不符、記憶體比例改動、缺 sidecar、sidecar 被改、只有資料沒有 sidecar 時都會被拒絕並重算。
3. **停止旗標**：沒有測試涵蓋 encode 階段的停止（批次邊界）、`ScoreCheckpointPause` 轉成暫停後 slot 鎖被釋放且他人的鎖不受影響、SIGINT／SIGTERM／SIGALRM 處理器。
4. 建議（**實作修正**）：(a) S1 修好後，加入 `query_batch=48` 的續跑測試；(b) 指紋失效表驅動測試（一個測試迴圈，逐一改動各欄位或檔案，斷言 `read` 回 `None`）；(c) 在 kuo 上用 pilot 中的中等長度真實序列（例如 T=11,000 或 30,066 的那條）做一次真實 GPU 的「中途停止→續跑」冒煙測試：比對最終 `B0.npy` 與一次算完的位元相等，並記錄 `n_rejected_chunks_recomputed == 0`（證明 PCW 與 token 在兩次執行間可重現）；(d) 停止旗標測試至少涵蓋 encode 批次邊界與鎖釋放。

---

## 7. 評估鎖與 NaN fail-closed【符合】

- `assert_official_metric_allowed`、`official_metric_fn` 的 B0 雜湊綁定、`run_s7_phase1.run` 的 `PermissionError`、`fail_closed_common_cohort` 在本次差異中都沒有被改動（`s7_p1.py` 的差異只在 `score_patch_grid_variant_specs` 與一個 `import time`；`run_s7_phase1.py` 不在差異內）。H 層續跑與檢查點程式不讀標籤、不計算指標。
- L3【輕，非回歸】：S7-A4 §2(d) 要求 `classify_primary_result` 遇到 NaN 必須報錯；目前（`s7_p1.py:1862-1880`）NaN 的 CI 會因比較皆為假而落入 `POSITIVE_SMALL`。這屬於評估鎖解除之前要完成的 A4 工作，不影響這次的 pilot。

---

## 8. 其他發現

### M2【中】每塊每臂的 `fsync` 與 ledger 量

- 寫入一個（尺度、臂、塊）要做 3 次 `fsync`（資料、sidecar、目錄），共有 5 個尺度（含 raw 輔助）×12 臂。按塊大小 32、最長序列 14,997 視窗計，約 469 塊 × 5 × 12 ≈ 2.8 萬次寫入、8 萬多次 `fsync`，外加兩倍的小檔案數量（資料＋sidecar）。在共用磁碟上這可能佔去可觀的秒數，而最長序列正是被 1,650 秒門檻擋下的那條。
- 另外每個塊會經 `record_timing` 把「knn」與「checkpoint_committed」兩筆事件寫進本地 ledger **與共用的 central ledger**（`encode_s7_stream.py:1406-1425`），每筆都帶 `code_sha256s` 與整份 `input_sha256` provenance（約 2 KB）：約 5 個尺度 × 469 塊 × 2 ≈ 4,700 筆、約 10 MB，每條長序列都如此；共用 ledger 還有其他代理在讀取。
- 建議（**實作修正**，結果不變）：(1) 每個塊的 12 個臂合併成一個檔案（例如單一 `.npz` 或帶臂軸的 `.npy`）與一個 sidecar，把 `fsync` 與檔案數量降低約 12 倍；(2) 計時事件在本地 ledger 以彙總方式（每個尺度一筆）寫入，central ledger 只放摘要；(3) 在 kuo 上量一次單塊的寫入成本，再決定塊大小（例如 48 或 96）。

### M3【中】GPU 記憶體比例的總和沒有程式守衛

- STAGE7_BRIEF 的新條款要求「所有程序的比例總和不超過 0.9」。現在每個 S7 GPU 程序要求 0.25（`encode_s7_tokens.py:31`，`load_encoder` 設定於 `:1206`；parity 也用 0.25），完整模式規劃最多 6 個 S7 程序，即 1.5；加上 Stage 6 等其他程序更高。程式只檢查「程序數 < 6」與 `free -g`（`assert_runtime_gate`），不檢查比例總和，也不檢查 vLLM 之外的條件。
- 建議（**實作修正**或**操作程序**）：slot 的 `owner.json` 加入 `memory_fraction` 欄位，`assert_runtime_gate` 在啟動前讀取所有存活 S7 程序的比例並累加（他人程序以 0.08 估），總和超過 0.9 就延後；或至少在執行程序中明寫「同時最多 3 個 S7 GPU 程序」。

### L1【輕】續跑要重做 encode、渲染與 PCW，並以「可重現」為前提

- 續跑時 token 不保存，會從視窗 0 重新 encode（約 141 秒）、重新渲染（約 65 秒）、重新擬合 5 個 PCW 並重新計算特徵雜湊；這些成本隨每次暫停重複，對 3,300 秒的 slot 是可接受的開銷。
- 前提是 encoder 與 PCW 在兩次執行間位元相同（`cudnn.deterministic=True`、同一張 GPU、同樣的批次邊界）。若不成立，輸入指紋會變，所有舊塊被拒絕（安全，但會變成「每次都重算、永遠無進展」）。M1(c) 的 kuo 冒煙測試就是在驗證這個前提；請在 pilot 前做。

---

## 9. 最小修復清單（pilot 重跑之前）

1. **實作修正（S1，必須）**：塊大小以 `query_batch` 為準（預設等於 `query_batch`、可為其整數倍），移除 `[4,32]` 與 `≤32` 的限制；補 `query_batch=48` 的測試。
2. **實作修正（M1，必須）**：指紋失效表驅動測試；停止旗標與鎖釋放測試；kuo 上真實 GPU 的「中途停止→續跑」冒煙測試（位元相等、`n_rejected_chunks_recomputed == 0`）。
3. **建議在 pilot 前處理（M2、M3）**：每塊合併成單檔；計時改為彙總寫入 central ledger；加入 GPU 記憶體比例總和的守衛或明確的並行上限。
4. L1–L3 可併入同一輪或之後。
5. 修完後我只需對 S1 與 M1 的差異做檢查；通過後才能重跑 5 條序列的 pilot，並把最長序列單獨先跑。

FIX_BEFORE_ENCODE

---

## 第二輪（2026-12-10；commit `606a7e4`，對 `8c8c290` 的差異）

範圍：我上一輪提出的 S1、M1、M2、M3，以及主模型特別關心的 L1（續跑時 encode 的可重現性）。唯讀；未讀 P5／Stage 6 結果、未 ssh、未修改其他檔案、未 commit／push；沒有重跑測試（kuo 同步測試 60/60、GPU 專用測試 3/3 採用報告所述）。

### 摘要

| 等級 | 項數 | 內容 |
|---|---|---|
| 【嚴重】 | 0 | — |
| 【中】 | 0 | S1、M1（計分路徑）、M2、M3 已解決，未發現新的正確性風險 |
| 【輕】 | 4 | L1（續跑的 encode 可重現性，尚無測試；可作為重跑的第一步）；N1 停止旗標的 encode 階段與信號處理器仍無測試；N2「配額改動」測試只驗證任意改動的雜湊會被拒；N3 central ledger 不再收 forward 批次列 |

**結論：READY_TO_ENCODE，限 5 條序列的 pilot 重跑，附 §5 的三個條件**（最重要的是第一步先確認 encode 在獨立程序間位元可重現，失敗就停下）。

### 1. S1　塊大小一律為 `query_batch` 的整數倍　→ **已解決**

- **預設與來源**：塊大小預設等於該 ID 的 S4 `query_batch`（真實值 48）：`encode_s7_stream.py:1360-1396` 逐 ID 計算 `query_chunk_views`（`--score-query-chunk-views` 預設 `None`，指定時必須為 `query_batch` 的正整數倍，否則 `ValueError`，`:1372`），舊的 `[4,32]` 與 `≤32` 限制已移除。
- **所有路徑都會重新驗證，沒有路徑能產生不對齊的塊**：
  1. `main`：上述逐 ID 檢查（`encode_s7_stream.py:1360-1396`）；
  2. `score_preregistered_points`：`query_chunk_views < query_batch or % query_batch` 即 `ValueError`（`s7_streaming_scores.py:810` 一帶）；
  3. `score_variant_grid_chunks`：同樣條件（`:452`）；
  4. 塊內部：`score_patch_grid_variant_specs` 的 `distance_chunk = max(qb, (32 // qb) * qb)`，且塊起點為 `query_chunk_views` 的倍數、因此是 `query_batch` 的倍數，所以內部每個 `patch_distance_matrix` 的起點都落在 S4 的 `range(0, n, query_batch)` 邊界上（`qb=48` 時每次呼叫恰好 48 個查詢，與 S4 的 GEMM 形狀相同）。
- **記憶體上限**：`visual_query_chunk_memory_estimate`（`:322`）：0.25 配額減去 2 GiB 模型與配置器保留、參考庫、距離工作區後，每查詢視窗以「12 臂×225×4 位元組×2」估計輸出；上限取「記憶體可容納」與「該序列視窗數進位到整批」的較小者，並在 `qb=48` 時對 900,000 點序列、0.25 比例下遠大於 48，因此預設 48 永遠通過。我檢查過算式與單位，沒有發現錯誤。
- **parity 的記錄與核對**：
  - `_check_locked` 對每個 ID 核對 `visual_checkpointing.schema == "s7-visual-query-chunk-v2"`、`query_batch` 等於 S4 artifact 的值、`query_chunk_views ≥ query_batch` 且為其倍數、`query_chunk_aligned is True`、`alignment_multiple == views // batch`（`check_s7_b0_parity.py:391-422`）；
  - 每個結果列記錄 `query_chunk_views`、`s4_query_batch`、`alignment_multiple`、`query_chunk_aligned`（`:605-615`），摘要有 `query_chunk_alignment_by_id`（`:757-768`）；
  - `valid_progress_row` 也核對這些欄位（`:140-190`），舊格式的進度列會被視為過期；
  - 完整模式的 pilot 閘 `validate_pilot_stream_summary` 逐 ID 比對對齊欄位並比對整份 `query_chunk_alignment_by_id`（`encode_s7_stream.py:651-715`），而 `_visual_layer_complete` 要求完成的儲存也帶有對齊資訊（`:130-145`）。

### 2. M1　真實 GPU 測試　→ **計分路徑為 production；encode 與信號路徑仍不在內**

- 檔案 `test_s7_checkpoint_cuda.py`（新）：
  - `test_query_batch_48_stop_resume_is_bitwise_equal_for_all_point_arms`（`:104`）呼叫的是**正式的** `stream_scores.score_preregistered_points`，不是測試專用的捷徑：`query_batch=48`、`ref_batch=512`、`device="cuda"`、token 形狀 `[96,225,896]`、真正的 CUDA PCW 擬合（`_fit_official_scale`→S4 的 `center_positions`／`fit_zca`）、真正的 GPU 距離與 x30、官方拼接路徑；`query_chunk_views=None` 走預設 48。流程：先完整算一次；另一個目錄先在第一個 `pcw_k1` 塊提交後停止（`ScoreCheckpointPause`），確認有 `.npz`、沒有 `.tmp*`；再續跑完成。斷言：塊大小 48、`query_batch` 48、已對齊、`n_rejected_chunks_recomputed == 0`、兩個目錄的 48 個 `.npy` 檔名相同且 `tobytes()` 逐位元相同。這涵蓋我上輪 M1(a)(c) 的要求，並且**包含「兩次 GPU PCW 擬合得到相同特徵」**（否則指紋會失配、被拒塊數不為 0）。
  - `test_real_shape_cuda_chunk_rejects_program_input_and_quota_fingerprints`（`:183`）：真實形狀的 CUDA 塊在程式 SHA、輸入、配額指紋改變時，`read_chunk` 回 `None` 並記錄 1 筆拒絕，且沒有 `.tmp*`。
  - `test_cuda_stop_commits_one_file_and_releases_only_its_locks`（`:247`）：停止後恰有一個完整的 `.npz`、沒有暫存檔；擁有者為死 PID 的 Stage 6 風格 `owner` 鎖在 S7 自己取得／釋放另一個 slot 後仍完好。
- 還有：同步測試新增了塊的單檔打包、預設 48 與配額上限、GPU 比例守衛、pilot 摘要對齊核對。
- 限制（皆為【輕】，見 §4）：
  - **N1**　測試的停止是由 `pause_requested` 回呼觸發，沒有走 `main()` 的 SIGINT／SIGTERM／SIGALRM 處理器，也沒有涵蓋 encode 批次邊界的停止；鎖的釋放也是測試自己呼叫，不是 `main` 的 `finally`。這些程式碼我逐行讀過（`encode_s7_stream.py:1118-1140,1605-1624` 一帶，沒有改動），邏輯正確，但仍沒有自動測試。
  - **N2**　「配額」案例是以手動組出的雜湊（把 `memory_fraction` 放進一個測試自建的字典）驗證，並非驗證 `provenance.memory_fraction` 真的流入 `common_input`；我已讀程式確認它確實流入（`s7_streaming_scores.py` 的 `common_input["provenance"]`），而且首個測試傳入含 `memory_fraction` 的 `provenance`，所以風險很低。

### 3. M2、M3　→ **沒有引入新的正確性風險**

**M2　單檔打包**（`s7_streaming_scores.py:110-300`）

- 一個（尺度、query 範圍）一個 `.npz`，內含 `__metadata__`（JSON）與各臂陣列。寫入：暫存檔→`fsync`→`os.replace`（`:290`）；暫存檔以 PID 命名，`finally` 會移除。
- **部分寫入不會被誤判為完成**：`read_chunk` 以 `allow_pickle=False` 打開，並要求：`__metadata__` 存在；`schema`、尺度、輸入指紋、程式 SHA、範圍都相符；`chunk_sha256` 等於以這些欄位加上各臂陣列 SHA 重算的值；壓縮檔內的名稱集合恰好等於 metadata 的臂集合加 `__metadata__`；每個臂的 dtype／形狀／有限性與陣列 SHA 都相符。截斷或損毀的 zip 會得到 `BadZipFile`／`EOFError`／`ValueError`／`OSError`，都被捕捉後轉為「拒絕並重算」；缺少某個臂的檔案，在 `score_variant_grid_chunks` 的 `set(saved) != set(specs)`（`:464`）下被視為待算。
- 取消的 `_fsync_directory` 不影響正確性：重新命名在崩潰後消失只會導致缺塊重算，而不是殘留不完整的檔案。
- 最終拼接改為 `load_checkpointed_grids`（`:579`）一次讀每個塊並分給各臂，仍經 `read_chunk` 的完整驗證；缺塊或形狀不符就 `ValueError`。
- 一次算完與續跑仍走同一條「存塊→讀塊→重組」的路徑，沒有第二條路徑。

**M3　記憶體比例守衛**（`encode_s7_tokens.py:883-1052`）

- 讀取：`nvidia-smi --query-compute-apps=pid`（失敗就 `RuntimeError`，fail-closed）與 `gpu_slot[0-5].lock` 內的擁有者（只讀，用既有的 `_read_slot_owner`，同時支援 `owner.json` 與 `owner`；不修改、不刪除）。只有同主機且 PID 存活的擁有者才計入；GPU 上的 PID 與擁有者 PID 取聯集，沒有重複計算；擁有者有 `memory_fraction`（S7 現在會寫入 `owner.json`）就用它，否則（含 Stage 5／6 與未知程序）以 0.08 計。已知偏差都偏向保守（例如 shell 腳本的 PID 與其 python 子程序都被計為 0.08）。
- 序列化：取鎖前先對 `.gpu_memory_fraction_guard` 做 `flock`，在同一臨界區內檢查總和（現有＋要求的 0.25 ≤ 0.9）、`mkdir` 鎖目錄並寫入含 `memory_fraction` 的 `owner.json`，之後才釋放，因此兩個 S7 程序同時啟動不會雙雙通過；守衛失敗時沒有建立任何鎖目錄、並釋放 `flock`。
- 呼叫端：串流編碼器（`encode_s7_stream.py:1115`）與 parity（`check_s7_b0_parity.py:841`）都傳入 `memory_fraction`。
- 沒有發現讀錯其他程序的情況；`--experts-only` 不取 slot，不受影響。
- 本地 ledger 與 central ledger：現在 central ledger 只收每序列的開始／完成與 slot 摘要（含計時彙總），forward 批次與每塊計時寫在本地 ledger 與序列目錄的 `visual_timing.jsonl`。這與先前我要求的方向一致（N3，見 §4）。

### 4. L1（主模型特別關心）：新開程序的 ViT encode 是否位元可重現

**測試是否涵蓋：沒有。** 上述 CUDA 續跑測試在**同一個程序**內以**同一份 token 陣列**呼叫兩次（`make_tokens` 產生，沒有經過 encoder），所以它證明了：PCW 擬合與距離計算在兩次呼叫之間可重現（`n_rejected_chunks_recomputed == 0` 且所有輸出位元相同）；但沒有證明：(a) 新開程序、重新渲染並重新 encode 後，token（`token_sha256`）與先前相同；(b) 新程序的 CUDA 內核選擇（cuDNN／cuBLAS）與先前相同。報告也如實承認這一點（L1 "not fully addressed"）。

**如果不可重現的後果**（我同意主模型的判斷）：每個序列的塊指紋含 `token_sha256`，一旦它改變，所有舊塊被拒絕，第二段從零開始，不產生錯誤結果，但最長序列會一直沒有進展。這是效率風險，不是正確性風險。

**我的判斷：不需要在重跑前另開一輪審查或獨立的前置工程；把「兩個獨立程序各 encode 一次並比對 SHA」做成重跑的第一步，失敗就停下即可。** 理由：(1) 失敗不會產生錯誤輸出，只會浪費時間；(2) 檢查本身很便宜；(3) 有一個零成本的既有證據可以先看——

- **免費證據**：pilot 的 `TSBADU::279_NEK…`（T=1,073）已經在兩次**獨立程序**中完整計分過（0.08 的第一次嘗試，輸出在 `S7_A3_G1_PILOT_20261210/`；0.25 的重跑，輸出在 `S7_A3_G1_PILOT025_20261210/`，報告稱 1.992 秒重生成）。兩個分數儲存的 `meta.json` 各自記錄了 `token_sha256` 與 `B0.npy` 的 `point_score_sha256`（只是雜湊，不是任何效果數字）。請比對這兩組雜湊：若相同，代表 encode 與整條計分在獨立程序間位元可重現（這兩次的配額不同，反而更能說明不受配額影響）；若不同，就停下並回報。
- **S4 對照證據**：pilot 中 `UCR2021::004_…DISTORTEDBIDMC1…`（T=11,000）屬於 S7-A2 §4 的 fp16 診斷範圍，重新 encode 的 float32 token 轉成 fp16 後必須與 S4 在另一個時間、另一個程序存下的 `token12` 逐元素完全相等；這雖然不能證明 float32 位元相同（fp16 會吸收小於約 1e-3 的差異），但可以排除 encode 大幅漂移。
- **專用檢查（如果免費證據不可用）**：用 pilot 中最短的兩條或 T=11,000 那條，在兩個獨立程序中各 encode 一次（不計分），比對 `token_sha256`，約數分鐘。

### 5. 重跑條件（限 5 條序列的 pilot）

1. **第一步**：比對 §4 的免費證據（`279_NEK` 兩次輸出的 `token_sha256` 與 `B0` 雜湊）。相同→繼續；不同或無法取得→先做專用的兩程序 encode 比對，仍不同就停止並回報，不要重跑 900,000 點那條。
2. **最長序列單獨先跑**：只有一個 S7 GPU 程序，上限 3,300 秒（不要再用 1,650 秒的外部停止），其他 S7 程序不啟動。若它在 slot 上限暫停，續跑時看序列目錄的 `visual_timing.jsonl`／ledger：第二段開始後第一個 `checkpoint_committed` 事件的 `n_rejected_chunks` 若接近已完成塊數（代表舊塊全被拒絕），立即停止並回報，不要再燒第三段。
3. **同時 S7 GPU 程序上限**：守衛會拒絕總和 > 0.9 的啟動，但請操作上仍維持最多 3 個 S7 程序，並在 ledger 記錄每次啟動時守衛報告的 `fractions_by_pid`。

### 6. 其他輕度項

- **N1**：補測 `main()` 的信號處理器與 encode 批次邊界停止（例如以子程序送 SIGTERM，確認回報 `paused`、鎖已釋放、他人的鎖未動）。pilot 重跑中的真實停止就是第一個實地驗證，但建議之後補成自動測試。
- **N2**：補一個測試，斷言改變 `provenance["memory_fraction"]` 會改變 `score_preregistered_points` 內部的輸入指紋（目前只有人工組合的雜湊）。
- **N3**：central ledger 不再收 forward 批次列：請確認本地 ledger 路徑會在最終報告中被引用，並在 central 的每序列完成列內保留 `n_forward`、GPU 秒、裝置與程式 SHA（目前已有 `n_forward`、`gpu_seconds`、`code_sha256s`）。S7-A2 §5 與 brief 的「每個 forward batch 都要記錄」由本地 ledger 滿足。

READY_TO_ENCODE
