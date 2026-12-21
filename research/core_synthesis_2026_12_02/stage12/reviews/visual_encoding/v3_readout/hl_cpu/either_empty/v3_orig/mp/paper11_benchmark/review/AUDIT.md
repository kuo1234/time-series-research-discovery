# PAPER11 檔案與評分核對

[回到結論](README.md) · [執行規格](../RUN.md) · [core 留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7902091488) · [all 留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7903126419)

## 收件與重現範圍

|原機彙總包|SHA-256|逐組逐檔列數|
|---|---|---:|
|[paper11_core.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-paper11-core-9450246)|`0e225b656ccdb0b6c9b322cdd87fc1c6a6f835e19bea15787beb53d6dcc9b7d1`|1,848|
|[paper11_all.zip](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-paper11-all-9450246)|`99d7ff928cca02fb984ac31165143685e14d8dac2ea8eeff9dc945262258cccf`|2,178|

兩包的外層 .sha256 和內層 SHA256SUMS 共七個成員各自核對通過。以 all 為主，core 僅供一致性檢查。從 all 排除 N7 列，六張 CSV 連同列序、表頭與小數都和 core 逐位元組相同。兩包預測摘要涵蓋的模型不同，不要求整個預測檔相同。

|核對項目|直接核到的內容|
|---|---|
|執行版本|[run.py](../run.py) 對應 `94502463`，SHA-256 為 `e543e612be197ab4fabee105732fedf2bafa3a8c1e17f0205a458ec942406075`。兩包 `checks.json` 登記的 22 個神經融合 Python 檔與 19 個 tri_v2 Python 檔逐一符合 [prepare.sh](../prepare.sh) 指定的 `edfcc627`、`f2f88625`。|
|模型登記|只取[核心登記](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-train-9423e4f)及 [N7 登記](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-n7-9423e4f)的 `model_registry.csv`。核心 36 列與 core 登記摘要相符。接上 N7 的 18 列資料、僅留一次表頭，取得 `783113338fceeeba2b2e51c614c0069d0c23dff97966a6fffbdc98b7565b6a1f`，符合 all 及[凍結公告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7903153170)。比對 core 25、all 30 個主模型的權重摘要與登記狀態，全部相符。|
|覆蓋|ORIG、X、FULL 各自固定，N2–N7 各五個種子，兩個方向、三個 α、11 組的鍵完整且唯一。每組條數符合[原名冊](../datasets.csv)。all 有 66 列宏平均、198 列固定檔、726 列逐組最佳、1,800 列對照。|
|歷史基準|以資料集、方法、方向及 α 對齊[舊計數](../existing_counts.csv)，兩包各 198 列的 21 個整數欄均一致。包含條數、TP／FP／FN、覆蓋、重複相交、正常時間與全正常條，以及單點、2–60 點、長事件的母數、覆蓋與標中。這 198 列和固定檔表的 198 列定義不同。|

原機執行器會檢查 492 條點分、N0／N1 別名逐段逐峰一致、原 A 單向逐條歷史計數、作者評估器，以及 all 的第 3／6／9／12 層收據與末層五路。另有取層時 29 路的一致性旗標。先封存所有預測，再由評分函式讀取真值。這些是程式要求和原機回報。公開包沒有私有預測、逐條點分、取層收據或真值。本次只核檔案、程式與既有彙總，沒有重跑模型、載入權重、重算成績或重新抽樣。

## 兩個會改變解讀的細節

### 附錄的 TP 集合與釋出版實作有差異

[arXiv v2 附錄](https://arxiv.org/pdf/2506.06836v2) 的 Data Preprocessing, Postprocessing and Evaluation 一節用「存在相交真事件的預測索引 j」定義 TP 集合。照集合大小讀，一段碰到多件只算一次。[作者釋出版](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L291-L317) 第 308–310 行則把每段相交的真事件數全部加進 TP。下載該檔得到 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`，與原機評估器要求一致。

以 [A2 原 A F、α＝0.01](evidence/counts.csv) 為例，175 段警報、TP 181、FP 25、FN 19。TP 已超過所有警報段數。原機精確率 0.879、召回率 0.905、F1 0.892 對上附錄 Tables 9、15。這支持沿用釋出版比較。文稿宜寫「依作者釋出版事件 F1-max」，再說明相交對計法。另列一對一只供診斷，一對一同時限制兩側配對，和附錄集合讀法也有差異。

### 資料完整仍有版本差距

[coverage.csv](evidence/coverage.csv) 的單點與集體事件數全部符合附錄 Table 4。AWS、AdEx、Traffic、Tweets 的總點數依序多 22、2、2、120，Tweets 陽性點多 12。沒有刪除曾曝光的資料，也沒有為對齊附錄截短任何一條。

[原 A 單向逐檔對照](../../../../../../../v3_paper11/tables/paper_check.csv) 中，A4 三檔的 F1 分別為 44.23%、28.77%、18.03%，刊載為 56.5%、45.3%、35.4%。0.1 檔精確率及召回率也同時偏低。附錄提及 A4 在已知變點前後分別標準化，現有版本未重現這項細節。無法只靠相同點數確認訊號與前處理一致，也無法把差距全歸給這一步。附錄更短視窗的 A3／A4 示範另屬消融，這批沒有改窗實驗。主表保留原始 A4，未借用標籤校正。

## 表格怎麼查

[evidence](evidence/) 只收 all 公開表中的原值，未重新合計。完整資料以發行包為準。

- [macro](evidence/macro.csv)、[fixed](evidence/fixed.csv)、[coverage](evidence/coverage.csv) 為完整原表。`sd` 描述 11 組之間的離散程度。`P_defined` 是有定義精確率的組數，部分嚴格門檻少於 11 組，不宜直接比較剩餘組的精確率。F1 仍保留全組。
- [selected](evidence/selected.csv) 取三個基準與各首種子兩方向的欄位。`match_F1` 使用作者最佳 α，`match_F1max` 允許一對一自行選最佳 α。`repeated` 是同一事件多次被碰到的額外相交數，無法用來數一段涵蓋幾件。
- [counts](evidence/counts.csv) 保留原 A 單向三檔、本文主要方法的雙向 0.1，以及 A2、Art、Tweets 的雙向 0.01。`tp11` 是固定區間下一對一最多可配對件數。每段只給一點時，這是可標中的上限。
- [contrasts](evidence/contrasts.csv) 取首種子及基準的最大值對照，另收雙向對原 A、FULL 的其他種子最大值、雙向固定檔首種子同向對照及 0.1 對 FULL 的各種子差。`alpha=max`、`metric=F1` 才是論文主表配對差。
