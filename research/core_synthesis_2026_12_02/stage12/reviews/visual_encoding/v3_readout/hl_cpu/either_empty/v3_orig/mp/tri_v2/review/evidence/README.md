# tri_v2 原機表格摘錄

[審查結論](../README.md) · [個案與封存](../AUDIT.md) · [正式 ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v2-f2f8862) · [CPU ZIP](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v2-cpu-f2f8862)

每份 CSV 只選取來源表的既有列與欄，保留原欄名、原始字串及順序。沒有重算分數、彙總、抽樣或補空格。正式來源是 `tri_v2_results.zip/summary/`。檔名有 `dev_` 前綴的三份來自 `tri_v2_cpu.zip/summary/`，其中的 S 僅指 S4–S6。正式表的 S 指 S7–S9。除下表明列的別名外，來源檔名相同。

|表格|來源及讀法|
|---|---|
|[contrasts](contrasts.csv)|雙向主要比較、方向、批次、兩種計分及關鍵消融。`target_F1`、`ref_F1` 用 0–1，`delta`、區間及 `source_delta` 用百分點。含減號的交互比較，兩側分別已為差值|
|[thresholds](thresholds.csv)|新 S 四背景的 0.001 列。`F1_alpha` 和 `match_F1_alpha` 是各自所選的最高檔|
|[risk_by_arm](risk_by_arm.csv)|各範圍同一門檻的原機總數。`repeated` 為作者 TP 超出相異覆蓋的次數。`normal_alerted` 以整條為單位|
|[background](background.csv)|來自 risk_by_arm。X、FULL 在 S 和 CLOSE2 分背景的兩類覆蓋與標中|
|[quiet](quiet.csv)|來自 risk_by_arm。另列 QUIET95 合計及逐長度的正常觸發和損失|
|[stage_cost](stage_cost.csv)|同一檔的 method 減 ref_method。FP、FN、外點以少為佳，標中以多為佳|
|[proposals](proposals.csv)|ADD 的 component 計連通補段，FULL 的 added 計中心。混合來源以同一欄記載，不可逐來源重複記帳|
|[event_exchange](event_exchange.csv)|固定 0.1 的逐件交換。`only_old` 指只有參照保有，`lost_still_covered` 在 hit 列顯示失去峰但仍在區間內的件數|
|[original_retention](original_retention.csv)|位序為 ref_method、X、Y。請保留位元字串開頭的零。`events` 是該格件數，`retained` 依 cov 或 hit 計。空格分母沒有保留率|
|[capacity](capacity.csv)|固定 0.1。`width=0` 為長度類別彙總。ADD 與 FULL 各用自己的區間，不能跨類別相加上限|
|[cuts](cuts.csv)|來自 risk_by_arm。比較 PICK、FULL，含 CLOSE2 的五個間隔、近距離與整體。`effective_marked` 只在有效分離對中計數|
|[decisions](decisions.csv)|原機判決原文。保留數值、資格與主張三欄，外部可驗範圍另看稽核|
|[dev_contrasts](dev_contrasts.csv)|CPU contrasts 的 all 群，保留已抑制欄位。舊真實資料限診斷|
|[dev_risk](dev_risk.csv)|CPU risk_by_arm 的兩組舊真實資料整體計數，沒有個案列|
|[dev_cuts](dev_cuts.csv)|CPU risk_by_arm，舊 CLOSE 的 FULL 與 MIDPOINT 控制組|

檔案只含審查引用範圍。其餘方法、分層、全精度分數、逐件合成紀錄、時序與摘要見原始 ZIP。
