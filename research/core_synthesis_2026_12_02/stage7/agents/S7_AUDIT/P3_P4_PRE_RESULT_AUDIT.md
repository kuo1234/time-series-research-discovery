# P3／P4 開跑前程式審查（結果出來之前）

- **審查時間**：2026-12-14。此時 P2 還在 `EVALUATE`，P3（PID 3275319）停在 `P3_WAITING_P2`，P4（PID 4003576）停在 `P4_WAITING_P2`，PT（PID 4003577）停在 `PT_WAITING_P4`。
- **範圍**：`stage7/agents/S7_P3/`、`stage7/agents/S7_P4/`，以及它們讀取的 `S7_P2/p2_{data,model,pipeline,eval}.py` 和 `S7_P1/s7_p1.py`。依照指示，沒有審查平行評估的改動（`s7_parallel_metrics`）。
- **方法**：
  - 靜態對照 `PREREG_S7_P3.md`、`S7_P3_DESIGN.md` §3.2、`PREREG_S7_P4.md` v1 與 A1–A3，以及 R13 審查附錄的長度樹程式。
  - 在 kuo 上只做唯讀核對：部署程式的 SHA-256、Phase 1 結果的欄位結構、score store 的檔案、資料收據的 `x_shape`、只用標籤無關的中繼資料模擬取樣，以及在 CPU 上用合成資料跑反例。
  - 沒有讀取任何 P2、P3、P4 的指標，沒有修改任何程式或程序。
  - **揭露**：第一次模擬時沒有加 `-B`，Python 在 kuo 上自動寫了一個位元組碼快取 `~/core2612/S7_P4_RUN_20261213/code_a3/stage7/agents/S7_P1/__pycache__/s7_p1.cpython-312.pyc`（2026-12-14 00:53）。它由 SHA 相同的原始碼編譯而來，Python 會依原始碼的 mtime 與大小驗證它，所以不影響行為。之後的執行都加了 `-B`。我沒有刪除它，以免再做一次修改；要不要刪由 Owner 決定。
- **部署一致性【事實】**：
  - kuo 上 `S7_P3_RUN_20261212/code_a1`、`S7_P4_RUN_20261213/code_a3`、`S7_P2_RUN_20261212/code` 的 `p3_*.py`、`p4_route.py`、`p4_pt.py`、`p2_*.py`、`s7_p1.py`，與本機 HEAD `f570e80` 逐檔 SHA-256 相同。
  - 三個 runner（`run_p3_unattended.py`、`run_p4_unattended.py`、`run_pt.py`）與本機工作樹不同，但差別只在本機未提交的 `import s7_parallel_metrics` 與 `install()` 兩行，也就是另一位代理的平行化改動。部署版就是 HEAD 版。

## 總覽

| # | 等級 | 性質 | 摘要 |
|---|---|---|---|
| F1 | **中** | 事實＋推論 | P4-SERIES 的閘門在訓練時看到的是 batch 裡同序列的 1–3 個視窗，推論時看到的是整條序列平均。兩者分布不同，P4-ROUTE − P4-SERIES 與「逐欄局部路由」的主張可能被高估。主比較 P4-ROUTE − P2 不受影響。 |
| F2 | 輕 | 事實 | P2 對照的逐條核對放在所有 GPU 訓練之後（fail-late）。結果不會因此出錯，但不一致時會浪費整輪 GPU。 |
| F3 | 輕 | 事實＋推論 | PT 的「多變量各通道分別計算」在本池不會觸發：596 筆資料收據的 `x` 全是 1 維。應在報告中寫明，免得被誤讀。 |
| F4 | 輕 | 事實 | PT 的點殘差在訓練時沒有參與，只在推論時用欄權重放大。這符合 A2 的寫法，但報告應揭露：PT 權重是為欄層級訓練的。 |
| — | 無誤 | 事實 | 第 1、2、4、5 題列出的其他項目全部逐一核對，沒有發現會影響結果的錯誤，細節見下方「已核對無誤」。 |

---

## F1【中】P4-SERIES 訓練與推論的閘門輸入不一致

**位置**
- 訓練：`stage7/agents/S7_P4/p4_route.py:58-68`。只把**這個 forward batch 裡**屬於同一序列的視窗 `hidden.mean(1)` 做平均。
- 序列 ID 由 `p4_route.py:222` 傳入：`sequence_ids=[s for s, _ in batch]`。
- 推論：`p4_route.py:164-172`。`sequence_prediction` 用 `item.hidden_mean`，也就是 `p2._model_hidden_mean` 對**整條序列所有視窗、所有欄**取的平均（`p4_route.py:238`）。
- 取樣：`S7_P2/p2_model.py:259-280`。每組抽 256 個視窗後，跨組做全域 permutation，再切成 256 一批，所以同一序列在一個 batch 內通常只有極少數視窗。

**事實（kuo 上只用 T、group 的中繼資料模擬第 1 折訓練集，seed 20261208，沒有使用標籤）**
- 訓練組有 225 個，每個 epoch 57,600 列。
- 依「同一序列在該 batch 裡有幾個視窗」分，各列的占比：
  - 1 個視窗：41.7%
  - 2 個：33.2%
  - 3 個：16.6%
  - 4 個：6.3%
  - 5 個以上：2.1%
- 訓練序列的視窗數中位數是 392。SERIES 閘門在一個 batch 中看到的，是該序列視窗數的中位 **0.35%**。

所以訓練時，SERIES 實際上接近「每個視窗一組權重」：權重由 1–3 個視窗的欄平均特徵決定。推論時才變成「整條序列一組權重」，而且輸入是約 400 個視窗的平均，這是訓練中幾乎沒出現過的輸入。

**連帶事實**：同一序列分散在不同 batch 的視窗，在訓練中會得到不同的權重。A1 說的「每條序列只輸出一組權重」只在單一 batch 內成立。

**反例（合成資料，在 kuo 上用 CPU 跑，使用部署的 `p4_route.Route(SERIES)`）**
- 設定：一條 400 視窗的序列，前後各半屬於兩種外觀狀態。把閘門最後一層放大 100 倍，代表一個已訓練、判斷有把握的閘門。
- 訓練時的情形：每個 batch 每條序列只有 1 個視窗。
  - 狀態 A 的視窗：49 個選專家 2，151 個選專家 5。
  - 狀態 B 的視窗：全部選專家 2。
  - 各視窗權重的平均是 `[0, 0, .640, .053, .005, .298, .004]`。
- 推論時的情形（`sequence_prediction` 的作法）：權重是 `[0, 0, .835, .016, .005, .140, .004]`，第 5 位專家的權重少了一半以上。
- 另外，平均後的特徵範數比單視窗小（3.03 對 3.38；ReLU 特徵取平均，必然縮向中心）。推論輸入在系統上偏離訓練分布。
- 這只說明機制存在，不是 DEV 上的效應量。

**影響（推論）**
- SERIES 在推論時處於訓練分布之外，它的分數可能系統性偏低。
- 因此 P4-ROUTE − P4-SERIES 可能被高估。這正是 A1 用來支持「逐欄局部路由」的必報比較。
- 主要判準 P4-ROUTE − P2、P4-ROUTE − P4-LEN、ROUTE+PT − ROUTE 都不受影響。
- A3 修正的目的是讓兩臂「只差逐欄或整序列」。現在兩臂的梯度路徑一致了，但多出了一個 SERIES 獨有的訓練與推論落差。

**最小修法**（需寫成具名修正案，例如 P4-A4，而且要在任何 P4 數字之前；P4 尚未開始）
- **A（建議）**：訓練時把 SERIES 的閘門輸入改成 straight-through：
  ```python
  pooled_st = full_mean_cached + (pooled_batch - pooled_batch.detach())
  ```
  - `full_mean_cached` 就是 `items[s].hidden_mean`，已經在 `p4_route.py:212` 每個 epoch 更新，batch 中也已經有 `means`。
  - 前向的數值等於整序列平均，和推論一致；梯度仍經過當次的 `hidden` 回傳到 APP，保留 A3 要的梯度對等。
  - 快取在一個 epoch 內會過時，但 ROUTE 的 ctx32 也是同一份快取，兩臂一致。
  - 改動大約 3 行（`p4_route.py:65-67`），並要求 `forward` 收到 `hidden_mean`（已經有了）。
- **B（不改訓練時的最低要求）**：在報告中揭露這個落差，並加一個不重訓的推論對照。對照的作法：每個視窗用自己的欄平均特徵算 softmax 權重，再把整條序列的權重取平均，作為 SERIES 的權重。這個對照和訓練分布一致，可以量出 F1 的大小。

---

## F2【輕】P2 對照的逐條核對是 fail-late

**事實**
- P3 和 P4 載入 P2 外折預測時，會先用 SHA-256 核對 `receipt.score_files.P2` 的檔案：
  - P3：`S7_P3/run_p3_unattended.py:57-62`
  - P4：`S7_P4/run_p4_unattended.py:120-125`
- 但「P2、B0、P1 的逐條 VUS-PR 與 P2 自己的評估 JSON 在 1e-12 內相同」這項核對，放在**全部外折訓練之後**：
  - P3：`run_p3_unattended.py:194-202`
  - P4：`run_p4_unattended.py:262-267`
  - PT：`run_pt.py:138-144`

**背景**：P3、P4 的標籤與原始序列用 `s7_a4_data.VerifiedRecordLoader` 讀取（`run_p3_unattended.py:82-95`、`run_p4_unattended.py:151-172`），P2 則用 `s4_metrics.load_record`（`S7_P2/run_p2_unattended.py:175`）。

**影響**：結果不會被汙染，因為不一致就會報錯。但萬一兩個載入器有差別，要等 15 個以上的 GPU fit 跑完才會發現。

**最小修法**：P2 的 `STATUS` 一變成 `P2_COMPLETE`，就先只用 P2 的 OOF、B0、P1 分數和已載入的標籤，算一次 `official_metrics_by_id` 並逐條比對，再開始訓練。這一步只用 CPU，而且不會產生任何 P3 或 P4 的數字。

---

## F3【輕】PT 的多變量條款在本池不適用

**事實**
- `s7_data_receipt_source_repair_20261212_retry3.json` 的 596 筆 entry，`x_shape` 全部是 1 維，沒有任何多通道序列。
- `p4_pt.point_expert` 會把 1 維輸入視為單通道（`p4_pt.py:14-15`），之後 `max(axis=1)` 不起作用。所以 PT 的定義實際上就是單變量的一階差分 robust-z。
- PT 的定義本身照 A2 逐項核對無誤（`p4_pt.py:12-28`）：
  - `d[0]=0`
  - 中位數 m 與 1.4826 × MAD
  - MAD 為 0 時改用 IQR／1.349，仍為 0 時 PT 全為 0
  - `PT[t]=max(|d[t]-m|,|d[t+1]-m|)/s`，末點只用 `d[t]`
- run 端用 loader 讀到的 `x` 重算一次，並與存檔逐條 `array_equal`（`run_pt.py:106-109`）。

**推論**：分層名稱 TSB-MULTI 依 Stage 4 報告的用法，指的是「多事件」，不是多通道。報告中應寫明「本池皆為單變量，A2 的多通道規則沒有被觸發」，免得讀者以為 PT 在 MULTI 層使用了跨通道最大值。

---

## F4【輕】PT 的點殘差沒有參與訓練

**事實**
- 訓練時，PT 只以欄級 rank logit 的身分作為第 7 個閘門專家（`p4_pt.py:31-42`），損失仍是欄級 BCE（`p4_route.py:221-225`）。
- 點殘差 `gate_PT × (rank − 欄平均)` 只在推論時加上（`p4_pt.py:63-65`）。

**影響**：這和 A2 的文字一致（「點重建時」），不是錯誤。但 PT 欄權重是為欄層級目標學到的，拿它乘上點殘差的尺度，沒有經過任何最佳化。A3 另報的 (a)「關掉點殘差」對照已經可以把這個效應分開。

**建議**：在報告中寫明「點殘差的尺度未經訓練」，並把 (a) 對照和主比較並列呈現。

---

## 已核對無誤（事實；附檔案:行號）

### 1. P3-RANK（`S7_P3/p3_model.py`）

**pair 的建構**（`:172-323`）
- 事件由訓練序列的逐點標籤中連續的正例區段定義（`:159-164`）。
- 正欄：與該事件重疊點數最多的欄，同分取較小的欄索引；`np.argmax` 取第一個（`:234-252`）。
- hard normal：在同一 view 中 `targets == 0` 的純正常欄裡，取 `max(logit_P1, logit_B0)` 最高的一欄，同分取較小的欄索引（`:220-230`）。這裡用的是 P2 的固定輸入 rank logit，不是 P3 的當前輸出。
- 去重：同一 (ID, window) 只算一次，並只附在第一個抽樣 occurrence 上（`:183-185`、`:279`）。
- 每個事件只取一個 pair，用 `sha256(seed|epoch|ID|event_start|window_start)` 最小者（`:167-169`、`:267-288`）。
- 權重是 `1/(G_pair × E_g)`，`G_pair` 是有 pair 的組數（`:290-316`），每個 epoch 的總權重為 1。

**損失的縮放**（`:584-610`）
- pair 項以 `Σ w·softplus(1−(z_e−z_h)) × steps_per_epoch` 計算，再乘 λ = 0.25 加到 BCE 上。
- BCE 也是每個 epoch 總權重 1、乘以 `steps_per_epoch`（= 訓練組數 = 每個 epoch 的 batch 數）。兩項的縮放一致，符合設計 §3.2 的「以 P2 同 batch 的 steps_per_epoch 縮放方式累計」。
- margin 1.0、λ 0.25 都寫成常數（`:41-42`）。

**與 P2 的配對性**
- 與 P2 相同的 `_set_seed`、模型類別與建構順序、`default_rng(seed)`、`_sample_group_epoch`；pair 的建構不消耗任何 RNG。
- 因此 P3-RANK 與 P2 的初始化和視窗順序完全相同，是乾淨的配對比較。

**外折標籤隔離**
- `p2_pipeline._train_fold_modes` 只把 `labels_for_training = {train_ids}` 交給 trainer（`S7_P2/p2_pipeline.py:125`、`:147`）。
- P3 再檢查一次 `set(test_ids) & set(train_labels)` 必須為空（`p3_model.py:459-460`）。
- pair 只在抽到的訓練 sid 上建構（`:192-194`）。
- isolated 子程序以 fork 繼承同一份 kwargs（`p3_isolated.py:117-124`），沒有其他標籤來源。
- **外折標籤沒有路徑可以進入 pair 的生成。**

### 2. P3-PATH（`p3_model.py:47-124`）

- `l_local = app.head(relu(app.proj(app.norm(token))))`（`:94-95`），沒有 `app.position`、沒有經過 `app.layers`。
- `l_ctx` 就是 `app(token)` 的欄平均，與 P2 相同。
- head 是同一個 `self.app.head`，兩條路徑共用。
- 閘門是 `softmax` 4 路，順序為 `[P1, B0, local, ctx]`（`:104-115`）。
- 推論時檢查權重總和為 1（`:388-391`），評估端也再檢查一次（`p3_eval.py:261-269`）。
- 參數量 530,277（+65）。

### 3. P4 的專家與脈絡

**專家讀取**（`run_p4_unattended.py:158-170`）
- 依 `FIXED` 的順序，逐 ID 讀取 `<store>/<sid>/<arm>.npy`。
- 檢查 dtype 為 float32，SHA-256 等於 `meta.json` 的記錄。
- B0 必須與 P2 的 baseline B0 完全相等。
- `series()` 檢查長度等於 `length`、starts 符合 240／60 幾何、token 形狀正確（`p4_route.py:89-103`）。
- kuo 上的 store 確實有 `R1a.npy`、`R1b-x30.npy`、`R1b-k3.npy`、`R2.npy`、`B0__T7_k3.npy`、`B0.npy`。

**欄級 rank logit**：與 P2 共用 `data.point_scores_to_column_rank_logits`（`S7_P2/p2_data.py:442-466`），轉換方式相同。

**脈絡維度**
- `grid_context_stats` 對每一對專家輸出 `[mean, std, skew] × 2`。P4 以三對串接，得到 18 維，順序與 FIXED 相同（`p4_route.py:101`）。
- 加上 ctx32 共 50 維，閘門輸入為 128 + 32 + 18 = 178（`:44`）。
- PT 再加 3 維，共 53 維（`p4_pt.py:37-40`）。

**參數量**：531,240（ROUTE、SERIES）與 531,497（ROUTE+PT），與 kuo 上 `STATUS` 的記錄一致。

**還原 P2 的兩個固定槽**（`p4_route.py:146-154`）
- 第 3 折的 Phase 1 選擇是 T7（kuo 上 `fold_audit` 已核對），所以 `offset = 15` 取 T7 那一組統計量。
- 用重建的 `[T7, B0]` 統計量擬合 scaler，其 mean 與 scale 必須和 P2 收據相等。這也間接確認 P2 的 T7 組合檔就是 `B0__T7_k3`。

**ROUTE 與 SERIES 的對等**
- 兩臂的參數量、專家、脈絡、配方、seed 相同。
- A3 修正後，SERIES 讀取當次前向的 `hidden`，梯度路徑對等。
- 唯一殘留的差異是 F1。

**P4-LEN**（`p4_route.py:289-325`）
- `max_depth=2`、`min_samples_leaf=30`、`random_state=104`。
- `w = 1/組內序列數`，每個訓練來源組的總權重為 1。
- 依 `outer.oof` 的原始順序；專家欄的順序為 R1a、R1b-x30、R1b-k3、R2、T7、B0，B0 的目標差為 0；推論取 argmax。
- 在 kuo 上用 sklearn 1.7.2 重算，LEN − B0 的組等權差為 **+.02499**，與 R13 附錄（sklearn 1.8.0）的 +.02499 完全一致。這個數字在 R13 中已經公開，不是新數字。

**PT 尾端修正**（`p4_pt.py:67-75`）
- 點殘差只套在 `[:covered]`，尾段只外插欄的基礎分數。
- `stitch_window_probabilities(corrected, starts, covered)` 的 starts 幾何檢查成立。
- 兩個對照 `PT-column-only` 與 `PT-A2-tail` 都有存檔。

### 4. P2 對照

- P3、P4、PT 讀的都是 P2 `STATUS.oof_predictions_path`，也就是 `oof_scores/P2.npz`。這個路徑會先與 `s7_p2_nested_training_receipt.json` 的 `score_files.P2` 核對路徑和 SHA-256。
- 群體都是 `receipt.cohort_ids`，也就是 Phase 1 `outer.oof` 的 586 條，與 P2 本身評估所用的 `records` 相同。kuo 上 `n_pool=589`、`n_zero_event_removed=3`、`n_retained=586` 已核對。
- 種子平均與檔案寫出走的是同一個 `p2_pipeline`。
- 最後會逐條核對 VUS-PR 與 P2 自己的評估相同（見 F2，唯一的問題是核對的時機）。

### 5. 評估

**P3**（`S7_P3/p3_eval.py`）
- 判定順序：先 fail-closed，再依 HARMFUL → EFFECTIVE → POSITIVE_SMALL → NO_GAIN（`:189-244`）。
- HARMFUL 不需要 Holm，與預登記本文一致。設計 §5.2 原本要求 Holm，但預登記說明兩者不同時以預登記為準。
- EFFECTIVE 與 POSITIVE_SMALL 都要求通過 Holm。
- 中心化 p 值為 `(1+#{|Δb−Δ̂|≥|Δ̂|})/(B+1)`（`:124-134`）。
- Holm 為 step-down、`≤ .05` 即拒絕、同分時依固定順序處理（`:30-58`）。
- seed 202712111501；組內先平均、再組等權（`s7_p1.paired_group_bootstrap`）；三個分層各自做 bootstrap，缺層時報錯。

**P4**
- `classify` 以 `holm_passed=True` 呼叫同一張判定表（`p4_route.py:343-346`），符合「單臂、不納入 Holm」。
- seed 202712132101，ROUTE+PT 為 202712132345。
- 必報的 ROUTE − SERIES、ROUTE − LEN、SERIES − P2、ROUTE − B0、AP、1% 事件召回、各專家的閘門權重都有。
- 平均閘門對照只在 ROUTE − P2 ≥ .02 時執行，符合 A3。

## 建議的處理順序

1. F1 在 P4 開跑之前處理：寫 P4-A4，套用修法 A（約 3 行），或至少加入修法 B 的推論對照並揭露。
   - 如果 P2 在修正案寫好之前就完成、P4 已經自動開跑，那麼 SERIES 的 OOF 仍然可以照原定義報告，但 ROUTE − SERIES 必須附上 F1 的警語與修法 B 的對照。
2. F2：把逐條核對前移，不影響數字，可以視時間決定。
3. F3、F4：只需要在報告中揭露。
