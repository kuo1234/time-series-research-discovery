# P0-C Addendum 2（事後、執行前宣告；描述性）

> 寫於 Addendum 1 結果之後、執行 `p0c_addendum2.py` 之前。CPU、純合成、0 模型、0 真實資料。

Addendum 1 只看零容忍 AP。之前的 ViT4TS 研究主要用 VUS-PR（TSB-AD `generate_curve(label, score, win, 'opt', 250)[7]`；本地 `TSB_AD/evaluation/metrics.py` sha256 `13957d15…094d` 與 repo 釘選值相同；`basic_metrics.py` sha256 記錄於結果檔）。VUS-PR 會把標籤向兩側延伸，所以讀出擴散在 VUS 下的代價可能比 AP 小、甚至被部分獎勵。

**要算的東西：** 用 Addendum 1 完全相同的合成序列、stroke 規則與理想 patch 偵測器（s = 0.01 為主，另報 s = 0、0.03），win = 24（A3 `vus_win` 中位數），計算各讀出臂在 w ∈ {240, 60, 28} 的 VUS-PR。另加兩個**不經 renderer／讀出**的參考分數（同一個 s 的 i.i.d. 雜訊）：`DELTA`（只有事件點 +a）、`DIFFLIKE`（事件點與其後一點 +a，模擬 |x_t − x_{t−1}| 在尖峰上的兩點響應）。

**讀法（描述，不作判定）：** 比較「理想偵測器＋上游讀出」與 `DIFFLIKE` 的 VUS 差距，對照 A3 已提交的 FIXED 0.440、PONLY 0.495、DIFF 0.903（`elayer_A_per_series.csv` 平均）。若 FIXED 臂在 w240 的理想上限已遠低於 `DIFFLIKE`，讀出幾何在 VUS 下仍是 A3 落後 DIFF 的充分條件之一；若接近，A3 的 VUS 落差就必須由 patch 層級（token／memory）解釋。
