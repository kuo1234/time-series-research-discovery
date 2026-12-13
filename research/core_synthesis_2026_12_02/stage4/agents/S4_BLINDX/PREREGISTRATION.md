# S4_BLINDX 預登記（DEV-A pilot）

**凍結時間：** 2026-12-07，分析前。  
**範圍：** 只用 DEV-A；不讀 DEV-B 標籤。主實驗集是 `SAMPLE.csv` 所列 30 個不同 group，每層 UCR／MULTI／NONUCR 各 10 個。名單由 `e20_list.csv` 以 NumPy `default_rng(20261207)` 分層無放回抽樣；不以標籤或方法分數選樣。每組至多一條。`T` 和 `n_views` 僅用於估算輸入大小／encode 配額。

## Pilot A：凍結 CLIP 的語言語義判讀（8,981 vision forwards 上限）

- 不訓練、不調提示詞；使用每序列 Own detrend＋min-max、240 點窗、stride 60、240×240 灰階圖。每窗只讀一次凍結模型的 CLIP global image embedding；相同圖另取 layer-12 patch tokens 不列入本 pilot。
- 固定 8 條英文描述，各 4 條：
  - normal：`a plot of a normal time series`; `a line graph showing typical time-series behavior`; `a chart of a regular signal without anomalies`; `a visualization of a usual signal pattern`
  - abnormal：`a plot of an anomalous time series`; `a line graph showing abnormal time-series behavior`; `a chart of an irregular signal with anomalies`; `a visualization of an unusual signal pattern`
- 對每個文字分別算 L2-normalized image/text cosine。視窗分數 = 四條 abnormal 的平均相似度 − 四條 normal 的平均相似度。以窗口覆蓋平均映回點分數，不做平滑、校準或資料族群提示。
- 8,981 個視窗是硬配額；遇到 cache／錯誤不重試超額。ledger 每個實際 vision forward 記帳，預定一張圖一次 forward。

## Pilot B：可逆短暫事件的雙邊界分數（0 新 encode）

- 直接使用 `lab.own(x)` 後的序列，不讀 token、不做近鄰比較。候選事件長度固定為 `L ∈ {8,16,32,64}`；每個候選區間 `C=[a,a+L)` 需有等長左鄰區間 `P` 和右鄰區間 `F`。
- 定義 `D(A,B)=|mean(A)-mean(B)|/(1.4826*MAD(x)+1e-8) + |log1p(sd(A)/s)-log1p(sd(B)/s)|`，其中 `s=1.4826*MAD(x)+1e-8`。候選分數 `min(D(C,P),D(C,F))/(1+D(P,F))`；分數投到 C 內取 max。候選起點步長為 `max(1,L//4)`；不同 L 取 max。無法構成 P/C/F 的邊界位置不計分。
- 這是「偏離兩側、且兩側回到相近狀態」的事件級分數；不以異常在整序列中是否重複、稀有或近鄰遠近作判據。

## 評估與停止規則

- 每條序列依 mini-lab 同一 `lab.metrics` 算 VUS-PR（固定 slidingWindow=100）及 AUC-PR。主要指標為 VUS-PR；比較對照為既有 `e20_s*.csv` 的 `RAW_k3`、`RAW_x30`、`PCW_k3`、`PCW_x30`。
- 每個 pilot 對每個對照計算逐組 paired VUS 差值；以 10,000 次、seed `20261208` 的 group bootstrap（重抽 30 個獨立 group，percentile 95% CI）估計平均差。另列三個 stratum 的未加權均值；不以它們選提示詞或參數。
- 不剔除困難序列、不改參數、不依結果重跑。DEV-A 結果只供早期否證／排序，不能作獨立確認集。
- 預先否證訊號：Pilot A 若平均 paired VUS 差對四個對照均 ≤0，或任一 stratum 對四個對照均為負，則停止語言路線的全量投入；Pilot B 若對四個對照均無正向差且任一 stratum 大幅為負，則不再投入此固定雙邊界分數。無論結果如何，均不回看後調整。
