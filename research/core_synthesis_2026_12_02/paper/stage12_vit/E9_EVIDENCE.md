# E9　ViT 第三批終版證據表

[證據索引](EVIDENCE.md) · [事前計畫][plan] · [驗收規格 §四][contract] · [終版][final] · [發行紀錄][release] · [獨立外審][review]

|問題|登記結果|
|---|---|
|終版已交付？|是。凍結實作 `8b5f9aa4`，終版 `2c7b9c88`，[五批終態][terminal]均為 `DONE`。已發布 ZIP 與摘要，獨立外審 `6e142e78` 已完成。終版保留當時的 `REVIEW_REQUIRED`，審查結論另記。|
|研究門檻通過？|R1 未過唯一排名主檢定。L1 未保住全部舊長命中，H 僅通過介面檢查。維持 M2-P0 的分數、母框與主峰。|
|已納入正文？|否。v3.5 及 v3.6 僅採 E1–E8 及其封存子項。真實面板皆已曝光且部分重疊，沒有新增獨立真實確認集。|

## 預定判定與本輪核對

本輪由終版 [`stats/gates.csv`][gates] 按面板、組別、條件核對 **180 個唯一條件，140 項通過、40 項未過**，與 [`decision.json`][decision] 的 `passed_total` 逐組相符。下表分母是各組條件數。各組用途不同，不能合成方法勝率。四面板指 U350、U279、CHECK3、SHIFT3。

|終版組別|面板與比較臂|通過／條件|判定與限制|
|---|---|---:|---|
|primary|U350，R1 對 M2，NONE 原生 VUS-PR|0／1|`NO_GO`。僅首關啟動。|
|transfer|四面板、Minus3、New248，R1 對 M2|11／13|`NO_GO`。U279 下界未大於零，移除 YAHOO、Exathlon、WSD 的 Minus3 淨差未大於零。|
|alarm|U350、U279，R1 對 M2、N0，Bi 與 CAP240|70／96|`NO_GO`。F1、誤報及保護條件未全過。|
|L1 次要定位|四面板，固定 M2 框，L1_SAFE 對 A|34／36|`PROPOSAL_ONLY`。CHECK3、SHIFT3 均未通過 `lost_long_zero`。|
|L2 預列探索|四面板，同額 L2_GUARD_LOCK2 對 D、C|19／28|`NO_GO`。例如 U350 對 D 的短、長、單點均退步。|
|H 介面|U350、U279，B_SAFE、GUARD_SAFE、L1_SAFE 各對原位|6／6|`INTERFACE_OK`。只查幾何改善空間。`VLM` 和 `JOIN` 都是 `NOT_RUN`，沒有模型聯測成績。|

**R1 的停止位置。** 依事前規格，檔等權差值、來源整群重抽的雙側 95% 區間下界、逐一刪來源最差值須同時大於零。U350 共 350 檔，終版 `primary` 報 R1−M2 **+0.004518**，區間 **[−0.002262, +0.012091]**，最差 **+0.002998**。本輪用未四捨五入值套用規則，下界未過，與首關旗標及主判定一致。下列估計及區間僅引用終版 [`stats/summary.json`][summary]。

|U350 順序|比較臂|VUS-PR 差與 95% 區間|檢定狀態|
|---|---|---|---|
|1|R1−M2|+0.004518 [−0.002262, +0.012091]|`NOT_STABLE`，停止|
|2|R1−W2_L4|−0.000066 [−0.000200, +0.000005]|`NOT_REACHED`，僅報估計|
|3|R1−N0|+0.162910 [+0.087345, +0.228828]|`NOT_REACHED`，僅報估計|

後兩關不計入失敗數。即使對 N0 的區間全為正，也不能跳過前兩關。此處 N0 為同協議重播。

**L1 的失敗單位是原先命中的長事件。** 以下數字引用終版 [`stats/local.csv`][local]、[`stats/summary.json`][summary] 與外審 [`results/retention.csv`][retention]。本輪獨立核對的是兩列門檻未過，未從事件鍵重建四格。

|M2 Bi 0.1，A → L1_SAFE|固定名額 K|短命中|長命中|失去／原已命中長事件|新增長事件|
|---|---:|---:|---:|---:|---:|
|CHECK3|8,183|1,547 → 1,571|532 → 528|4／532|0|
|SHIFT3|4,845|735 → 755|265 → 265|1／265|1|

SHIFT3 補回一件別的長事件，舊命中仍少一件。兩批合計失去五件，依原規格保留原位。外審 [`results/lost.csv`][lost] 的端點分析只計這兩批，排除 DEV3 的開發例。

## 外審事後診斷，僅引用

以下均來自 `6e142e78`。本輪未重做置換、逐件聯結或縮額，這些結果不改變預定檢定。

|原始表與面板|比較臂及分母|外審觀察|解讀限制|
|---|---|---|---|
|[`results/hard_random.csv`][hard]，U350|HARD 對 M2，放行 78／350 檔。固定各來源放行數，在來源內置換 10,000 次|HARD 的 VUS-PR 差 +0.002302。置換平均 +0.002247，有 4,681 次達到或超過 HARD|來源組合可重現大部分平均增益。尚無充分證據支持同來源內的挑檔能力。次數不作確認性 p 值。|
|[`results/recut.csv`][recut]，U350 Bi 0.1|M2 D → W2_L4 重切 D，各用 5,551 → 5,873 槽|短命中 449 → 508，新增 95、失去 36。新增中 90 件原已被 M2 框覆蓋|此處多 322 槽。原已覆蓋不代表原先已精確命中。|
|[`results/quota_D.csv`][quota]，U350 Bi 0.1|同兩臂，逐檔取兩者較小 K，保留主峰，依槽序縮至每臂共 5,485 槽|短命中期望差 +38.18，舊範圍 445–449、新範圍 479–493。長命中期望差 −7.98，舊 615–619、新 601–614|只縮減既有候選，框、圖及成本未等化。長命中仍有代價，不能據此升級。|

## 離線核對與範圍

在論文目錄執行 `python3 -I check_e9.py`（Python 3.10 以上）。[程式](check_e9.py)僅以標準庫唯讀隨稿的 [decision.json](evidence/vit_parallel3/decision.json) 和 [stats/gates.csv](evidence/vit_parallel3/stats/gates.csv)，先核對固定版本的 SHA-256，再核對列鍵、通過數、首關規則、順序及判定。缺列、缺欄或空旗標會拒收，不補零。負例在記憶體內把 `R1` 從 `NO_GO` 改為 `GO`，必須由判定檢查拒收。

[發行摘要][archive]列 ZIP 為 132,781,485 bytes，SHA-256 為 `3294bfd7d984c999aa57acb8d845e21915664ab7accca6a8ec7356a3a9a13f7e`。ZIP 內容核驗、原生計分抽查與重抽重播沿用[外審 §1][review]，本輪只查發行紀錄及固定提交的小表，未下載 ZIP、重算區間或重跑模型。單類或缺分母的統計仍不可評。STRESS3 的 160 份重繪控制不另算獨立樣本。

[plan]: https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_plan_20261225/README.md
[contract]: https://github.com/kuo1234/time-series-research-discovery/blob/dfbbcfea71eba19f9c9da9cde0cb7df4da7ae694/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_plan_20261225/RETURN.md
[release]: https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-vit-parallel3-2c7b9c88
[final]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/README.md
[terminal]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/receipts/batch_terminal.json
[gates]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/stats/gates.csv
[decision]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/decision.json
[summary]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/stats/summary.json
[local]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/stats/local.csv
[archive]: https://github.com/kuo1234/time-series-research-discovery/blob/2c7b9c88409bb5adebff0a65314e4a92a4b79657/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3/archive.json
[review]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/README.md
[retention]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/results/retention.csv
[lost]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/results/lost.csv
[hard]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/results/hard_random.csv
[recut]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/results/recut.csv
[quota]: https://github.com/kuo1234/time-series-research-discovery/blob/6e142e78858558077e12373c3f64e752354542d4/research/core_synthesis_2026_12_02/stage12/autofocus_v1/vit_parallel3_review_20261226/results/quota_D.csv
