# 審查用原機表格索引

[研究判讀](../README.md) · [封存與版本](../AUDIT.md) · [正式結果包](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-tri-v1-4841f6e/tri_v1_results.zip) · [舊資料 CPU 補查包](https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-tri-v1-cpu-4841f6e/ad_cpu_audit.zip)

檔案保留原表欄位名與儲存格字串。除整份複製的 coverage 外，僅選取審查引用的列和欄，未重算或跨列加總。正式來源為正式包 `summary/`，舊來源為 CPU 包根目錄。兩包都有 `S`，本目錄的 S 一律取自**正式 S4–S6**。舊包的 R_P11、R_EXT6 均已曝光。完整逐檔及全方向結果請回原表查閱。

|摘錄|原表|怎麼讀|
|---|---|---|
|[coverage](coverage.csv)|正式 coverage.csv|完成狀態與 seal SHA。R_NEW 的 NA 不可補零|
|[f1](f1.csv)|正式 contrasts.csv|雙向和單向、配對差、部分索引與方向診斷。`target_F1`、`ref_F1` 為 0–1，`delta` 和兩組上下界為百分點。`delta_A+B` 等交互列的兩個輸入值為各方向內的差|
|[joint](joint.csv)|正式 decisions.csv|主次比較、同段標峰、校準、聯合條件與缺口。固定段的 `values` 兩組依序對 A 峰和 L 峰，每組依序單點、2–60、長事件|
|[risk](risk.csv)|兩包 risk_by_arm.csv|雙向原樣、全來源全長度、對 orig。`arm=A` 的 `one_peak` 為 A3P，`ref_one_peak` 為 ORIG 原峰。區間風險恆等|
|[exchanges](exchanges.csv)|兩包 risk_by_arm.csv|雙向固定檔含來源，嚴格檔列整體。`comparison=AM0` 直接比較 A＋B 與 A＋D000，`gain` 是前者獨有，`lost` 是後者獨有，`lost_peak_still_covered` 是後者獨中且前者仍有覆蓋。`comparison=A3P` 固定定位公式比較區間|
|[policy](policy.csv)|正式 risk_by_arm.csv|A＋B 雙向 guard 的不同參照以及各臂 cal95 對原版。T 分層和 ALL 不可相加|
|[capacity](capacity.csv)|正式 capacity.csv|S、CLOSE 兩類短事件，A＋B 固定檔雙向。每個子集單獨配對|
|[markers](markers.csv)|正式 location_by_mask.csv|方波單點，固定 A＋B 雙向區間。`gain_same_LGM` 表示該列標點器獨中，`lost_same_LGM` 為三路獨中|
|[lag](lag.csv)|正式 index.csv|`kind=raw_lag`，正數為 D111 領先 D000。相關係數無量綱，領先量以時間點計|
|[development](development.csv)|舊 contrasts.csv|P11、EXT6 的 `population=all` 原樣直接比較與時移對照|
|[sensitivity](sensitivity.csv)|舊 sensitivity.csv|P11 的 `kind=contrast`，雙向作者 F1-max 相對原 A，分排除條件|

查主比較時可在 f1.csv 選 `batch=S, metric=author, alpha=max, arm=A+B, ref=A, direction=Bi, ref_direction=Bi, policy=raw, ref_policy=raw`。查看事件互補時，在 exchanges.csv 選 `source=ALL, arm=A+B, comparison=AM0`，分開讀各批與 α。`CLOSE_near` 是 CLOSE 的子集。
