# MM-D 預封存：cardinality-matched 隨機排除診斷（一次性；owner 2026-10-31 授權 GPU；Reviewer 5723359640 技術條件式同意）

## 目的
隔離 OEWK（= AP_k3_ovl）在 NAB 上的增益是否來自「排除時間重疊的窗口」，而不是「參考窗口數變少」。
這是對已讀資料做的**診斷**，不是 confirm，也不做任何新穎性主張。

## 範圍（封存）
- **序列：** E-CONFIRM 群組 A3（100）、NABDEV（11）、NABU（34），共 145 條。A4 不納入。
- **encode 上限：** 6,917 次（= 已提交的 `real_info.json` 中這三組的窗口總數），開始 encode 前就檢查。超過上限、或沒有任何排除卻 ≠ 6,917，就 STOP。
- **重新 encode 的理由：** kuo 上只有 G2 的 w28 token（5 條 A3），沒有 w240 token。這次會把 patch token 以 fp32 存在 kuo，並記錄 sha256，之後的對照不必再 encode。
- **編碼器與前處理：** ViT-B-16-plus-240 laion400m_e31，使用既有的 Phase R／E-CONFIRM line images，下游流程為 FIXED。評分程式沿用 MM-1 封存的 `mm_score.py`（33f37bf6…），沒有修改。
- **不做的事：** 不調任何超參數、不呼叫 VLM、不碰新資料、不重跑；claim 檔 `$RUN/mmd.claim` 保證只執行一次。

## 不讀標籤的資格規則（固定不變）
- T ≥ 240、所有值都是有限數，而且窗口數 ≥ 10（保證每個 query 在排除重疊窗口後的參考集合 |V_i| ≥ 3）。
- 不合格的序列會從**所有** arm 排除並列出。任何 arm 都沒有 `min(k, |V|)` 這種退回機制。
- 預期這 145 條全部合格：窗口數最少的是 NABU 的 15。

## Arms（每條序列共用一份 token）
- **M0：** 原始的 median reference。
- **AP_{k1,k3,med}_{self,ovl}：** self 代表只排除自己；ovl 代表排除 |i−j| ≤ 3 的時間重疊窗口。
- **RX_{k1,k3,med}_d{0..4}（cardinality-matched 隨機排除）：**
  - 對 query i，令 e_i = #{j ≠ i : |i−j| ≤ 3}。
  - 除了自己，再從 {j ≠ i} 中**均勻、不放回**隨機排除 e_i 個窗口，完全不使用時間資訊。
  - 亂數為 `default_rng([20261101, d, h(series), i])`，h 取序列名稱 sha256 的前 8 個 hex。
  - 因此 |V_i^RX| = |V_i^ovl| 完全相等。
  - 5 個 draw 都事前固定；每條序列先算每個 draw 的指標，再取 5 個 draw 的平均。不挑最好的 draw，也不看 GT 選 seed。

## 閘門（逐條序列；第一次失敗就 STOP，保留部分結果）
- M0 與已存的 FIXED 向量相比，max|d| ≤ 1e−6。
- AP_k1_ovl、AP_k3_ovl、AP_k1_self、AP_k3_self、AP_med_self、AP_med_ovl 與 MM-2 已存分數相比，max|d| ≤ 1e−6。

## 指標
- **主要：** VUS-PR。
- **次要（事前指定）：** M2 = causal EWMA 後的 point AP、M1 = raw point AP、事前固定 α=0.01 的 Orion pooled TP/FP/FN 與 F1。
- **統計：** 以序列為單位的 bootstrap（2,000 次，seed 20261031）。分開報告 A3、NABDEV、NABU，以及合併的 NAB（NABDEV+NABU）。

## 預測與判定
- **D1（主要）：** 合併 NAB 上 VUS(AP_k3_ovl) − VUS(RX_k3)。
  - CI 下界 > 0 → `TEMPORAL_EXCLUSION_SUPPORTED`
  - CI 上界 < 0 → `RANDOM_EXCLUSION_BETTER`
  - 其他 → `EXCLUSION_NOT_DISTINGUISHABLE_FROM_CARDINALITY`
  - 我的先驗：NABDEV 為正；NABU 的效果小（MM-R 中 k=3 的 ovl − self 只有 +0.012）。
- **D2：** 合併 NAB 上，k=1 的對比（AP_k1_ovl − RX_k1）平均大於 k=3 的對比。
- **D3：** A3 上 |AP_k3_ovl − RX_k3| 的 VUS 平均 < 0.01（點異常、密集事件）。
- **D4：** 合併 NAB 上 |AP_med_ovl − RX_med| 的 VUS 平均 < 0.01（median 對排除方式不敏感）。
- **D5：** 合併 NAB 上 |RX_k3 − AP_k3_self| 的 VUS 平均 < 0.01（只減少參考數量本身沒有效果）。

## 報告
每條序列的窗口數、參考集合大小、encode 與 arm 的 wall time、GPU 記憶體高峰、pairwise 數；以及 RX 各 draw 的平均與 SD。
不論結果如何，都不構成 confirm，也不構成新穎性證據。
