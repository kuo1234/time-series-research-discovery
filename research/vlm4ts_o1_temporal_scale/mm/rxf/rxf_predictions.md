# RX_far（RXF）預封存：乾淨的 cardinality-matched 隨機排除對照（一次性；owner 2026-11-01 授權 GPU，0 encode）

## 目的
MM-D 的 RX 對照是從全部 n−1 個窗口中隨機排除 e_i 個，所以平均也會連帶排除重疊集合的 e_i/(n−1)（見 `../mmd/MMD_RESULT.md` §5）。它因此不是完全沒有時間資訊的對照。

RXF 只從**不重疊**的窗口中隨機排除 e_i 個，並**保留所有時間重疊窗口**。這樣可以把 OEWK 相對 AP_k3_self 的增益乾淨地拆成兩部分：
- 時間排除：AP_k3_ovl − RXF_k3
- 參考數量：RXF_k3 − AP_k3_self

這是對**已讀資料**做的**診斷**，不是 confirm，也不做任何新穎性主張。MM-D 的 D1–D5 判定不改。

## 範圍（封存）
- **序列：** 與 MM-D 相同的 145 條（A3 100、NABDEV 11、NABU 34），名單取自 MM-D 的 `out/scope.json`。
- **encode：0 次。** token 從 kuo 的 `$RUN/mmd_tokens_w240` 讀取。每條序列的 sha256 必須等於 MM-D 的 `token_manifest.json`，否則 STOP。不建構 CLIP 模型。
- **評分程式：** 沿用 MM-1 封存的 `mm_score.py`（33f37bf6…），沒有修改。FIXED 下游、w240/s60 與 3 個尺度融合全部固定。
- **不做的事：** 不調超參數、不呼叫 VLM、不碰新資料、不重跑。claim 檔 `$RUN/rxf.claim` 保證只執行一次。

## RXF 定義（`rxf_sets.py`）
對 query i：
- O_i = {j ≠ i : |i−j| ≤ 3}，e_i = |O_i|；F_i = {j : |i−j| > 3}。
- 從 F_i 中**均勻、不放回**抽 e_i 個排除，O_i 全部保留：V_i = O_i ∪ (F_i \ drop)。
- 因此 |V_i^RXF| = n−1−e_i = |V_i^ovl|，大小完全相等。
- 亂數為 `default_rng([20261102, d, h(series), i])`，d = 0..4，h 的定義與 MM-D 相同。
- 每條序列先算每個 draw 的指標，再取 5 個 draw 的平均。不挑最好的 draw，也不看 GT 選 seed。
- 可行性：最小窗口數 15 時 |F_i| ≥ 8 ≥ e_i，不需要任何退回機制。

## 閘門（第一次失敗就 STOP）
1. **本機契約測試**（`test_rxf_sets.py`）。RX 集合與 MM-D 的 `rx_sets` 逐項相同。RXF 要滿足：排除自己、O_i ⊂ V_i、|V_i| = |V_i^ovl| ≥ 3、恰好排除 e_i 個遠窗口、結果可重現。
2. **token sha256** 等於 MM-D manifest。
3. **分數一致：** 所有 AP_* 與 RX_*_d* arm 與 MM-D 已存分數相比，max|d| ≤ 1e−6。
4. **指標一致：** 用封存的 `mmd_metrics.one()`（未修改）重算 AP_* 與 RX_*_d*，必須與 MM-D 的 `mmd_per_series_arm.csv` 相同：VUS/M2/M1 差 ≤ 1e−9，TP/FP/FN 完全一致，共 145×21 列。

## 指標
- **主要：** VUS-PR。
- **次要：** M2、M1、事前固定 α=0.01 的 Orion pooled TP/FP/FN 與 F1。
- **統計量：** 一律是**每條序列有號差的平均**（修正 MM-D D3–D5 的歧義）。
- **不確定性：** 以序列為單位的 bootstrap（2,000 次，seed 20261031）。分開報告 A3、NABDEV、NABU 與合併 NAB；VUS 的 NAB n=44（無事件序列不計）。

## 預測與判定（全部以合併 NAB 的 VUS 判定）
- **F1（主要）：** AP_k3_ovl − RXF_k3。
  - CI 下界 > 0 → `TEMPORAL_EXCLUSION_CLEAN_SUPPORTED`
  - CI 上界 < 0 → `FAR_RANDOM_EXCLUSION_BETTER`
  - 其他 → `NOT_DISTINGUISHABLE_FROM_FAR_RANDOM`
  - 先驗：正，而且比 MM-D 的 D1（+0.0142）大；NABU 單獨看仍可能含 0。
- **F2（乾淨的 cardinality 效果）：** RXF_k3 − AP_k3_self。
  - CI 下界 > 0 → `CARDINALITY_EFFECT_PERSISTS`
  - CI 上界 < 0 → `CARDINALITY_REDUCTION_HURTS`
  - CI 含 0 且 |mean| < 0.005 → `CARDINALITY_NULL_CLEAN`
  - 其他 → `CARDINALITY_INCONCLUSIVE`
  - 先驗：`CARDINALITY_NULL_CLEAN`，或很小的正值（MM-D 低污染組 +0.0034）。
- **F3（RX 污染）：** RX_k3 − RXF_k3。
  - CI 下界 > 0 → `RX_CONTAMINATION_SUPPORTED`
  - CI 上界 < 0 → `RX_CONTAMINATION_CONTRADICTED`
  - 其他 → `NOT_DISTINGUISHABLE`
  - 先驗：`RX_CONTAMINATION_SUPPORTED`。
- **F4（k=1）：** |mean(RXF_k1 − AP_k1_self)| < 0.005。先驗成立，因為最近鄰幾乎一定是被保留的相鄰窗口。
- **事前指定的描述（不判定）：**
  - 合併 NAB 上 dil = mean_i e_i/(n−1) 與 RX_q − RXF_q（q = k3、k1）的 Spearman 相關。
  - 拆解恆等式 (ovl − self) = (ovl − RXF) + (RXF − self)。
  - 各組的 k1/med 對應對比、RXF 各 draw 的 SD。

## 報告
每條序列的 arm 時間與 GPU 記憶體高峰，以及上面列出的所有對比。不論結果如何，都不構成 confirm，也不構成新穎性證據；OEWK 維持凍結候選。
