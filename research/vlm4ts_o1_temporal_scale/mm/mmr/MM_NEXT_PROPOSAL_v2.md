# MM 後續提案 v2（MM-R 後；取代 v1 的主線候選）

> v1（`MM_NEXT_PROPOSAL.md`）保留為歷史紀錄。主要差異：
> - 主線候選由 PCWK 改為**單一機制 OEWK**。
> - 相位條件化降為「契約修正後才做合成壓力測試」的附屬項目。
> - confirm 預設 `CONFIRM_BLOCKED`。
>
> 本文件仍是提案；所有新穎性為 UNVERIFIED。

## 1. 單一主機制：OEWK（Overlap-Excluded Window-kNN memory）
- **定義（固定參數，等同 MM 的 `AP_k3_ovl`）：**
  - d_ijp = 0.5·min_r(1 − cos(z_ip, z_jr))，同一尺度內計算。
  - V_i = {j : |i−j| > 3}，在 w240/s60 下等於「原始時間支援區間不重疊」。
  - 分數 = V_i 上 d_ijp 的第 3 小值；其餘沿用 FIXED（三尺度 /3、bilinear、stitch agg 0.25、causal EWMA、Gaussian 門檻）。
- **k=3 的理由（事前說明）：** k 只在 MM-1 預先指定的 {1, 3} 中選擇。選 3 是依據 MM-1 的機制結果：k=1 最容易受重複異常 masking 影響，也最容易受自我匹配影響。這個選擇已經看過 MM-2 的結果，所以 k=1 必須保留為對照組，不宣稱 k=3 較優。
- **可否證的失效條件（mechanism claims）：**
  1. **中位數原型壓縮：** M0 用逐位置的中位數合成向量，會遮蔽「只在少數窗口出現的正常模式」與孤立事件。預測：OEWK − M0 > 0。
  2. **重疊窗口的自我匹配：** 只排除自身時，異常 patch 會在重疊窗口的平移位置找到自己。預測：OEWK − AP_k3_self > 0；k=1 的對比效果更大。
  3. **重複異常 masking（反向預測）：** 異常在 ≥ k 個不重疊窗口重複出現時，OEWK 會失效。這要由獨立建構的合成壓力測試檢驗，不從真實資料挑。
- **必要的對照組（不能只和 M0 比）：**
  - M0、M1（LOO）、AP_k3_self（隔離 exclusion）、AP_k1_ovl、AP_med_self（論文 all-pairs）、PH_med。
  - 原始數值：POLY、Matrix Profile（同一個 exclusion-zone 最近鄰概念的原始數值版本，也是最直接的先行方法）、Chronos-Bolt residual、季節模板 N0_tmpl、DIFF、SubPCA。
  - size-matched 隨機參考（|V| 固定、隨機抽 j），用來檢查增益是否只來自「換掉中位數」。
- **指標：**
  - 主要：M2（causal EWMA 後的 point AP）與 VUS-PR。
  - 次要：事前固定 α=0.01 的 Orion pooled TP/FP/FN 與 F1、M1（raw）、成本（encode 次數、pairwise 數、wall time、記憶體）。
  - F1-max over α 只作描述，因為它是看標籤選出來的。
- **資料型態：** 不以 GT 挑「有利的異常族」。confirm 的主要判定用全部 holdout 序列；事件長度分層只作描述。

## 2. confirm 的資料狀態與選項
- **嚴格判定：** 沒有未碰過的資料集，預設 **`CONFIRM_BLOCKED`**（見 `MMR_RECONCILIATION.md` §4）。
- **選項 A（需要 owner 與 Reviewer 決定）：** 使用 TSB-AD-U 非 eval 中「序列層級從未評分」的 UCR 158 條與 WSD 91 條。必須揭露 family 已在 X 中暴露；判定前先封存名單、hash 與統計契約。
- **選項 B（不需要新資料）：** 獨立建構的合成壓力測試，檢驗上面三個失效條件。要使用與 MM-1 不同的生成器設計與 seed。結果只能說明機制，不能說明真實資料上的效益。
- **選項 C：** 新的外部資料集，需要另外搜尋與授權。

## 3. 相位條件化（降級，只做合成測試）
在任何真實資料主張之前，契約必須先修正並預註冊，候選規則如下（不依 GT 選擇）：
1. **週期估計：** 要求 ACF 先出現谷值，再取第一個有足夠 prominence 的峰；最小 lag ≥ 16（一個 patch 的時間寬度）。
2. **相位判定：** 用整數週期，並逐窗口檢查累積漂移；若 P̂ 與整數的偏差超過門檻，就不做相位分組。
3. **最小參考集合：** 相位分組後若 |V_i| 低於固定門檻（例如 8），就退回 OEWK。
4. **驗證項目：**
   - 在 MM-1 型的合成資料上檢查：精確整數週期、擾動整數週期、真正的小數週期、長週期（P > window）。
   - 和 size-matched 隨機參考、打亂相位的參考比較。
   - 這需要重新 encode，屬於 GPU 呼叫，必須另外授權。

## 4. 其他方向（優先序不變，但都排在 OEWK 之後）
- **原始數值 × vision 的 regime 融合：**
  - A3/A4：Chronos／DIFF 的 VUS 0.69–0.90，ViT 只有 0.27–0.47。
  - NABU：ViT-OEWK 0.464，Chronos 0.164；NABDEV：0.542 vs 0.166。
  - 兩者明顯互補，但必須和 raw-only 以及 max-fusion 基線比較，也需要 holdout。
- **向量化 order statistic：** OEWK 只需要 pairwise 張量，NABU 每條序列從 33 s 可望降到秒級。
- **Stage 2：** Stage 1 的增益必須先獨立站得住。之後在新的候選集合上，用固定的 Delete-only VLM 重新執行；不能把舊的 Stage 2 回應套到新候選上。

## v2.1 補充（2026-10-31，回應 Reviewer 5723359640；以上 v2 原文保留）
1. **範圍更正：** 我在 PR 留言寫了「僅 NAB 與 A3，約 9.5k 次 encode」，兩者自相矛盾。正確數字：A3 + NABDEV + NABU = **6,917** 次，四組全部 = 9,417 次。MM-D 封存的範圍是 6,917（A4 不納入）。
2. **對照組補上 AP_med_ovl**，完成「median／order statistic」×「self／overlap」的 2×2。
3. **cardinality-matched 隨機排除（RX）：** 每個 query 排除的窗口數與 OEWK 相同，但排除哪些窗口以固定 seed 均勻抽取，不使用時間資訊（定義見 `../mmd/mmd_predictions.md`）。從 OEWK 既有參考中再抽子集不是正確的對照，所以不採用。
4. **固定不變的邊界規則：** T < 240、有非有限值、或任一 query 的 |V_i| < 3（在 w240/s60 下等同窗口數 < 10）的序列，從所有 arm 排除並在看分數前公告；任何 arm 都不用 `min(k, |V|)`。
5. **主要指標：** VUS-PR。M2 是事前指定的次要指標；不採用「任一指標顯著就算通過」。
6. **MM-3 的主要比較：** OEWK 對 AP_k1_ovl，以及最便宜的強原始數值基線（依族群事前指定）。
7. **UCR/WSD：** 若使用，只能稱為 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`，而且要在看標籤前完成凍結與稽核（Reviewer 的條件 1–3）。目前尚未下載或讀取。
