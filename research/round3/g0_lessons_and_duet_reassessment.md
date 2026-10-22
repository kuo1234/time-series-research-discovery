# Round 3（一）：G0 留下了什麼，以及 DUET 是否還值得做

本文件**不修改** G0 的結論或紀錄（Draft PR #2，凍結 commit `39038c9`，結果 commit `9d1c451`；Reviewer 判定 `G0_NO_COMPELLING_SIGNAL — ACCEPT AS NEGATIVE EXPLORATORY RESULT；G1 NOT AUTHORIZED`）。

證據標記：
- `MEASURED`：G0 實測。
- `DOCUMENTED-CODE`：讀官方程式碼確認，附檔案與行為。
- `DOCUMENTED-PAPER`：論文原文。
- `PLAUSIBLE`：推論。
- `SPECULATIVE`：尚未檢驗。

## 1. G0 的結論維持不變

- 在 L=96 的每窗設定下，Welch MSC 對 Bavaria-Donau 直接實體邊的排序，比 DUET-style 未訓練振幅 proxy 和 lagged xcorr 都差。這個結論穩定，R2-1 的 MSC 路線停止。`MEASURED`
- 事後的「多天平均」探索**不**作為任何新方向的依據，本輪也不延長窗口、不調整 MSC、不更換評估指標。
- M0 的 `A=I` 只是未訓練 proxy。本輪不宣稱 MSC 不如訓練後的 DUET，也不宣稱 DUET 的 CCM 有效或無效。

## 2. 與 MSC 無關、可帶到下一步的方法教訓

1. **只看單一短窗、不經學習的關係統計量，雜訊很大。**
   - MSC 的相鄰窗排序 ρ=0.034，xcorr 為 0.189。`MEASURED`
   - 推論：任何「每個樣本從回看窗重新估計通道關係」的設計，都要面對這個估計問題。`PLAUSIBLE`
2. **振幅 proxy 最穩定的部分來自水準（DC）。** 拿掉 DC 後，AUROC 從 0.702 降到 0.593，相鄰窗 ρ 從 0.687 降到 0.512。`MEASURED`
   - 同一主河道上，相鄰站的標準化水準本來就接近。這屬於地理或尺度上的混淆，不代表預測依賴。`PLAUSIBLE`
3. **外部實體圖只能當 proxy。** 子集是單一路徑，負對都有間接連接，而且共用降雨。
   - 下一步的機制驗證應以**對預測結果的介入或消融**為主：控制組、移除機制、打亂配對等。
   - 不應再把「與圖的 AUROC」當成主要證據。

## 3. 重讀 DUET 程式：CCM 的官方實作與論文描述不一致

核對範圍：DUET 官方 repo `decisionintelligence/DUET` commit `dcc6e6780a9138731b64b9b5398a94a1d97033f0`，以及 arXiv 2412.10859v3（KDD 2025）。

| # | 論文描述 | 官方程式碼實際行為 | 證據 |
|---|---|---|---|
| D1 | 式 (1)–(3)：`X_norm = InstanceNorm(X)`，`M = CCM(X_norm)` | `DUETModel.forward` 把**未經 instance norm** 的 `input` 傳給 `mask_generator`；這是 TFB 全域 StandardScaler 後的值。RevIN 只在 `Linear_extractor_cluster` 內部用於 TCM。因此 `\|rFFT\|` 的 DC 項（= L × 窗口均值）會進入距離。 | `DOCUMENTED-CODE`（`models/duet_model.py`、`utils/masked_attention.py`）；G0 的 DC 敏感度與此一致：`MEASURED` |
| D2 | 式 (20)：被遮罩的位置設為 `−∞`，也就是硬遮罩 | `FullAttention`：`scores*mask + where(mask==0, −ln(1e10), 0)`，之後才乘上 `scale = 1/√E`。被遮罩的 logit 是固定的 `−23.03/√E`，不是 −∞。在 136 組官方腳本設定中，這個值介於 −0.51 到 −8.14；59/136 組為 −1.02（E=512）。被遮罩的配對仍會分到注意力；若某個未遮罩配對的縮放分數低於這個常數，被遮罩的配對甚至得到**更高**的權重。 | `DOCUMENTED-CODE`（`masked_attention.py` 的 `FullAttention`）；設定分布由本輪解析官方 `scripts/multivariate_forecast/*/DUET.sh` 與 `DUET_unified_seq_len_96.sh` 計算 |
| D3 | 論文未說明推論時如何處理 Bernoulli 遮罩 | `Mahalanobis_mask.forward` 每次呼叫都做 Gumbel 硬取樣，沒有區分 `self.training`，所以**測試時的預測是隨機的** | `DOCUMENTED-CODE` |

意涵：
- 官方實作中的 CCM 是一個**水準主導、注意力有洩漏、推論時隨機**的軟偏置，不是論文描述的硬性稀疏連接。`DOCUMENTED-CODE` 加上 `PLAUSIBLE`。
- R2-1 原本建立在「CCM 的度量決定了誰和誰連接」這個前提上，而這個前提在官方程式中被 D2 大幅削弱。所以即使換了度量，對預測的影響也可能被稀釋。`PLAUSIBLE`

## 4. 判斷：不建議 `CONTINUE_DUET`

1. 修正 D1–D3，也就是改用 instance-norm 輸入、改成真正的 −∞ 遮罩、推論時用期望或閾值遮罩，屬於**實作與論文對齊**的工程修正，不是方法貢獻。這也正是 Reviewer 明確排除的「前處理或修 bug 型」主線。
2. 若要在 DUET 上提出**新的**機制假說，就必須先證明「CCM 在官方實作中真的影響預測」。這需要訓練 DUET；G1 尚未授權，Reviewer 也明確停止了 DUET 訓練。
3. DUET 剩下的可改點都和已停止的 R2-1 同一主題。TCM 的路由使用未經 RevIN 的窗口，experts 才看 RevIN 後的輸入，這種設計本身合理，沒有發現明確缺陷。若重開 DUET 方向，很容易被視為 MSC 的變形。

**建議處置**：把 D1–D3 作為**可重現性紀錄**附在 Round 3，供 Reviewer 參考，例如日後是否向原作者回報。它們不構成本研究的主線。
