# PAPER11_MA_P0_RESULT 勘誤 1（append-only；回應 Reviewer 第十三輪 6736211803）

原結果檔與 sealed 檔都沒有修改，數值不變。

- **E1（事前敏感度未履行）：** 協定 §4 承諾的「Paper11 S1 五組」敏感度，sealed runner **沒有執行**，應標為**未履行**。結果文件 §1 表中那一欄是 **POSTHOC** 補算：使用既有 488 條的逐序列數值與相同的 bootstrap 種子。它不能被讀成事前完成的敏感度，也不改變主要的 P1。
- **E2（R5 的定義）：** R5 是 **OEWK − FIXED（M0）= +0.0681 [+0.0475, +0.0902]**，不是 OEWK − ORIG。FIXED − ORIG（+0.0235）是另一個既有修正，引用時要分開。
- **E3（加法分解的性質）：** R0 + R1 + R2 = R5 是沿固定路徑的**代數 telescoping 恆等式**。其中 47%、9%、43% 是**代數貢獻**，不是消融的獨立因果比例；換一個拆解順序，各步的貢獻可能改變。R0 同時改變了 prototype 與逐窗口比對、以及自我匹配集合，不能歸為單一新演算法。
- **E4（R1 的措辭）：** 原文「R1 不穩健／不是可推廣的機制」改為：**「未觀察到跨 11 組的穩定平均增量」**。CI [−0.0149, +0.0308] 不排除部分真實正向效果；NAB Art、Tweets 與 Yahoo A2、NAB AdEx 的方向相反。不能寫成「order statistic 無用」。
- **E5（R3／R4 的措辭）：** `NO_MATERIAL` 是預訂 ±0.01 band 下的**描述性** CI 判定，不是 Holm 校正後的正式等效性檢定，也不表示每一組都沒有差異。R4 在個別 Yahoo、SMAP、Traffic 可能為負，必須看逐組結果。
- **E6（R2 的範圍）：** R2 是值得保留的 benchmark 正向效果。但 OEWK − AP_k3_self 同時改變了可用 memory 的數量，而 Paper11 全範圍沒有做 cardinality-matched random exclusion。所以不能宣稱純時間因果效果，也不能把 Matrix Profile 的 exclusion zone 當成新發明。
- **E7（證據等級）：** 證據等級為 `PAPER_BENCHMARK_REPRODUCIBLE_EXPLORATORY`。同一批資料族已多次被用來選方法，這不是獨立確認。
