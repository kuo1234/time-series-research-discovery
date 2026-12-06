# Stage 4 確認設計草案（尚未凍結；凍結版將另存 PREREG_S4.md 並在確認資料評分前 commit／push）

## 流程
1. DEV-A：方法選擇與參數決定（已曝光，可自由探索）。
2. DEV-B：內部保留檢查（歷史上已曝光，但 Stage 4 沒有用它選方法）。只在 DEV-A 決定方法後計算一次；結果不能回頭改方法。
3. 凍結：方法程式 sha、參數、主要／次要假說、判準、統計方法、排除規則，push 後才對確認資料做 encode 與評分。
4. 確認：INCART（主要；病患為 group）、MCM（次要；domain 為 group；檢驗不同領域是否傷害）。

## 候選（暫定，待 S4_BENCH 全量結果）
- 主方法：OEWK（AP_k3_ovl）＋ token 幾何正規化 PCW（每序列：每 patch 位置置中 → 總共變異數 ZCA，λ=0.1），layer 12，zero-shot self-reference，0 額外 encode、0 訓練。readout（LMP 或 P）由 DEV-A 決定。
- Anchor：上游 FIXED（M0）與 OEWK。
- 強基線：TSB-AD MatrixProfile（find_length）、多尺度 discord、Sub-PCA、POLY、IForest、KShapeAD、NUM_knn1_m4、DIFF；train 前綴契約的 AB-join 另列。

## 假說草案
- H1（主要）：INCART 上，PCW − OEWK 的 VUS-PR 平均差 > 0，以病患為單位的 paired bootstrap 95% CI 下界 > 0。
- H2：INCART 上，PCW 相對 TSB-AD MatrixProfile 與 Sub-PCA 的差（報告點估計與 CI；不預設勝負方向，或預設非劣界 −0.02）。
- H3：MCM 上，PCW − OEWK ≥ −0.02（非劣），以 domain 為單位。
- H4（機制，描述）：增益與序列的準週期性／視圖干擾比例的關係。
- 合法操作點（次要）：train 前綴 99.5% 分位門檻下的事件召回、point FAR、false episodes。

## 風險
- INCART 的異常拍可能很頻繁（不符合異常偵測情境）→ 預先登記排除規則（無異常或異常點比例 > 10%）。
- 單點尖峰型異常在白化下下降（id_137）；ECG 的 V 類拍形態變化大，預期有利，但需誠實報告。
- 若 DEV-B 不支持，回到 DEV-A 重新分析失敗原因，不直接進確認。
