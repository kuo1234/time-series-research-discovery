# A＋D 回傳包、程式與判決審核

[研究判讀與數據](README.md) · [驗收規格](../README.md) · [交付規格](../RETURN.md) · [原機補查清單](#followup)

## 1　證據邊界與封存

本次核對 [PR #123 的事前版本](https://github.com/kuo1234/time-series-research-discovery/commit/a30eaf6e07e5f5d626b5099444f13e5b93557fc7)、下列兩個 release、六批收據及封存程式。實作在實驗分支，審查提交只加入文件與原機彙總節錄。兩包同名，請分目錄保存。

|內容|實作與回報|`ad_v1_results.zip` SHA-256|
|---|---|---|
|[v1 的 S1、S2、S3、Q](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v1-0d9dfef)|[0d9dfefc](https://github.com/kuo1234/time-series-research-discovery/commit/0d9dfefc7d237371aa87cf4ea12958254e0640fb) · [原機報告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7886552014)|`f556e9ebd8efc96b0ba8b89f0b7cbc02aad777e652046e2174625aedd506771f`|
|[v1.2 的 P11、EXT6 與合併摘要](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v12-79b3b63)|[79b3b63b](https://github.com/kuo1234/time-series-research-discovery/commit/79b3b63be6abc9dd116338b8b9d15f7c869315b8) · [原機報告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7887453637)|`9ee33177838ee0177c1160aede7730b60989e369bff770631ba70bb478a172db`|

**本次直接查驗的部分**

- 兩份結果 ZIP 及六份 `ad_v1_<批次>_points.zip` 的外層 SHA-256、內層 `SHA256SUMS` 通過。解包後各批 NPZ 檔名清單及逐檔雜湊均符合 `seal.json → receipts`，每份收據的 A／A11、B／B11、D／D111 分數摘要相等。
- [六批清單](evidence/coverage.csv)與 PR 封存摘要一致。S1–S3 各 576 條，Q 544 條，P11 492 條，EXT6 42 條。無回報缺檔、失敗、排除或續跑。核對清單、兩張預測表、`checks.json` 記載的評估表雜湊及實作檔案。兩包 `code/research/` 內檔案分別吻合對應 Git 提交。
- [合成封存公告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7885343533)為 10:53:29 UTC，原機評分開始 10:53:42，四批 `reveal_utc` 在 10:54:01。[R 封存公告](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7887342662)為 13:13:45 UTC，原機評分開始 13:13:51，EXT6 與 P11 的 `reveal_utc` 在 13:13:53、13:13:54。流程與先公布再評分相符。公告和機器時間不能證明資料以前從未曝光。

**沿用原機的證據。** 陣列內容逐位元組重播、舊版回歸、作者計數、GPU 推論、標籤評分、統計與重抽均採用原機紀錄。本次未載入陣列做新分析，沒有復原真值或重算任何研究指標。v1.2 的 S 與 Q 沿用 v1，不能再算一次重現。六批 `checks.json` 的 `seal/replay/aliases/unchanged_intervals/peak_bounds/gain_lost` 均報通過。

### 實作與推論邊界

下列程式連結固定在原機 v1.2 提交。合成的原始執行版本見上表 v1。

|核對位置|結果與限制|
|---|---|
|[detect.py](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/detect.py#L51-L99) 和[預測迴圈](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/detect.py#L128-L181)|正、反向各自平滑後再混合。雙路逐條 Z 分數相加，以合成分數自己的平均與母體標準差重定門檻，使用嚴格大於，峰讀未平滑值。時間平移在平滑前、端點複製。支援判斷只要求兩路各有過檻點，兩點可以不同。|
|[evaluate.py](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L52-L92) 和[同段核對](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L117-L175)|半開區間轉作者閉區間時右端減一。作者 TP 是所有相交配對。另在時間排序且各自互斥的區間做一對一配對。換峰沿用相同母段並斷言區間清單與計數相等。|
|[封存檢查](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L480-L538) 與[開標流程](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L583-L595)|核對封存、程式、清單和逐列預測後才進入評分。可確認程式路徑，無從據此認證獨立資料血緣。|
|[paper.py](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/paper.py#L53-L82)|歷史比對限單向 A 的三檔 TP／FP／FN，P11 1,476 列與 EXT6 126 列均 MATCH。不能延伸到雙向、每一點分數或刊載 Table 1 完全相同。後續若回傳 `DIFFER` 或 `UNAVAILABLE` 要另擋下重現宣稱。|
|[stats.py 配對與群重抽](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/stats.py#L26-L88) 及[彙總](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/stats.py#L249-L311)|S 先合併三批同背景的各檔計數，再取最高並等權。四背景完整枚舉。另在種子、背景、T 內將正常與注入作同一對，所有方法共用抽樣並重選檔，PCG64 種子 4217301 抽 10,000 次。P11 以資料集抽 10,000 次，種子 4217302。EXT6 完整枚舉。Q 只有一個背景，不提供群區間。|
|[cohorts.py](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/cohorts.py#L25-L87)|S 種子 2026122101–03。Q 種子 2026122104、T＝2,880、半週期 144，同 block 共用起點與噪音。S 的正常／注入成對，注入距端點至少 240 點。現有證據不能涵蓋密集多事件及靠邊事件。|

## 2　會影響結論或使用方式的發現

### 高優先　數值 PASS 不能當作獨立確認

[實作](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/stats.py#L163-L191)用至少四個有事件的 `source` 計入數值判定，[跨域函式](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/stats.py#L314-L320)讀取 S 與固定名稱 R_P11 的單向狀態，將曝光資訊留在旁欄。回傳的 `reason` 明說只看數值，PR 留言也有揭露。若下游只讀 `status`，會誤把已曝光資料算成獨立 PASS。

- [登記](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7886900513)明載 P11 有 69 條與 DEV 重疊，另有 4 對輸入完全相同，其中一對跨 A3、A4。重複輸入可能有不同標註。Yahoo A1–A4、NAB 五組與 NASA 來源的相依性沒有靠換資料集名稱消失。保留原 11 組等權以對齊論文，重抽結果只描述這組資料集的敏感度。
- EXT6 是選出 A＋D 的資料。兩批所有資料集均含事件，`all` 和 `event_groups` 重合。不能把兩個欄位視為兩次實驗。S 的三批也不能當成 12 個獨立領域。
- **建議分欄**　保留 `numeric_status`，新增 `eligible_independent`、`lineage_group`、`eligibility_reason` 與 `claim_status`。這輪 P11、EXT6 的獨立資格均為 false，合格 R 未跑，跨域宣稱填 `INSUFFICIENT`。新測試要覆蓋「正增益但已曝光」「來源群不滿四個」「有獨立 R 但名稱非 P11」。只有審定獨立的群組可進確認判決。

<a id="width"></a>

### 確認的報表錯誤　精確寬度的可達上限錯置

**[回傳列](evidence/width_issue.csv)可直接反證。** P11 的 A1、單向 A＋D、α＝0.1、LGM₀，寬度 4 的覆蓋為 3 件，`capacity` 卻是 5。寬度 6 的標中為 3，上限卻是 2。寬度 17 也出現標中 1、上限 0。這些都不可能是真正的寬度別上限。

[評分器第 149–175 行](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L149-L175)針對每條序列的單點、2–60、長事件三類各自做最大配對，只將整類上限填到該類**第一件**，同類其他事件填 0。[彙總第 285–329 行](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/evaluate.py#L285-L329)先按類別加總可以復原原值，但再按精確寬度加總時，第一件的寬度會拿走全類名額。逐事件表的 `capacity` 也不能解釋為那一件是否可命中。

**影響與修正。** 停用 `widths.capacity` 做多事件混合寬度歸因。`markers` 三大類的容量、實際覆蓋、實際標中、FP／FN 與 F1 不經過這個錯誤彙總。S 與 Q 一條注入序列只有一件，沒有混寬問題。原機可選擇移除錯誤欄，或按「序列 × 偵測器 × 方向 × α × 精確寬度」另建事件子集，以同一批警報重新配對，再跨序列加總。**不可加總不同寬度的上限來取代整類上限。**

驗收要求每個有效格滿足 `0 ≤ peak ≤ capacity ≤ covered ≤ events`，同段不同標點器的上限一致。另做一段同時碰到寬 4、寬 6 各一件的測例。單獨看各寬度時各可達 1，合併 2–60 時只能達 1。更換兩事件先後順序也要成立。修正後舊的三類主表和 F1 應逐值不變。

### 數值處理　保留版本界線與受影響範圍

[原機說明](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7887342662)記錄 v1.1 在封存前因 D111 與 D 不一致而中止。近常數序列的餘弦距離出現微小負值，調和平均分母可能抵消。原機在 534 條掃描中指出 P11 的 MSL 2 條、SMAP 6 條涉入，EXT6 沒有。受影響清單沿用原機記錄。

- [v1.2 變動](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/scores.py#L61-L104)對索引讀出的網格先以 0 取代非有限值。[原 D](../../signals.py#L98-L105)本來就有同樣的非有限值規則，再獨立斷言 D111 等同 D。A＋D 主區間不靠 D000 產生，不應將修正當成主區間 F1 改善的來源。
- D000–D110、within、位置相關、三路峰及讀這些值的保護或縮邊結果則要留註。等名額對照也可能隨保護名額變化。這些路徑究竟改了多少件，不能由 8 條名單推算。P11 的單點樣本在 Yahoo A1–A4，這項修正無法解釋 A3、A4 的單點現象。
- 後續記錄每路非有限值位置的**彙總數量**、歸零規則與影響範圍。若改成限幅或改調和平均分母，請另立版本並重新封存，避免更動原作者重現基線。

### 公開範圍　留原機稽核副本，公開彙總

[匯出檢查](https://github.com/kuo1234/time-series-research-discovery/blob/79b3b63be6abc9dd116338b8b9d15f7c869315b8/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/ad_validation/driver/export.py#L156-L220)會攔截直接標籤欄位。若資料授權僅允許衍生分數和彙總，還要檢查跨檔連結後可揭露的資訊。建議複核已上傳的 R 結果包，原機保留完整稽核副本，公開版移除可對應單筆真值的逐事件細節，另發版本與雜湊並註明取代關係。若須限縮舊包存取，請一併處理原公開資產。本審查未推回任何真值，亦未修改 release。隨附 CSV 僅含群組與樣本數彙總。

<a id="followup"></a>

## 3　哪些需要補，哪些不需要

**目前的判決不缺檔案。** 不需重新上傳六份點分、原始值、權重或逐事件標籤。若要修正報表及決定下一輪主候選，建議以下工作在原機用現成資料做 CPU 補查。這些是看過結果後的探索，不能增加獨立驗證次數。

|順序與建議檔名|只用原機既有資料的工作|驗收方式|
|---|---|---|
|1　`width_check.csv`、`claim_status.csv`|修正或停用精確寬度上限。把獨立資格從數值判決拆開。補列是否通過上述回歸測例|三大類結果及論文 F1 不動。已曝光兩批不得輸出獨立確認成功|
|2　`risk_by_arm.csv`|讀 `per_series`、`markers`、`thresholds`，按 S1–S3、合併 S、P11、EXT6 分表。F／Bi 三檔均列 A、A＋D、A＋B、A＋D000 對同向 A，另對 A＋D|按來源列原始 TP／FP／FN、重複 TP、事件內外陽性點及分母、純正常 FP／觸發條數／分母。兩類短事件各列覆蓋、標中、增加與失去。列固定檔及嚴格檔判決，無純正常分母標不足|
|3　`location_by_mask.csv`|四組區間共用三路峰，另列 A 原段配 A 原峰。區間內再測 L、G、LG、M₀、A 峰及三路峰。A＋B 缺完整換峰組時從已存分數與區間讀回，僅用 CPU|固定遮罩逐值不變，峰落在原段內。列單點、2–60、長事件各自分母、上限及標中。可依 [VLM 前置檢查](../VLM.md)分開報任一點及限定候選的最大一對一配對。無需呼叫 VLM|
|4　`sensitivity.csv`|完整表保留。另做排除受影響 8 條、排除 DEV 重疊、每個重複輸入群只保留事先定序的代表，以及逐一移除 Yahoo、NAB、NASA 來源家族。分別執行，勿選最好版本|每個版本列入選與排除數，按來源重新合計各檔後重取最大。附同向比較、A00 對稱比較、固定檔風險與定位差。報跨資料集重複值處理及替代代表。家族敏感度不作獨立 R|
|5　`README.md`、`SHA256SUMS`|列實作提交、原封存 SHA、指令、表格單位、修正前後差異和未執行項目|若執行補查，將彙總打包 `ad_cpu_audit.zip`，另附 `ad_cpu_audit.zip.sha256` 後回報 PR #123。只回傳授權可公開的群組資料|

真正要驗證「穩定勝過原版」仍須另登記未參與選法、來源可分離的 R，至少四個有事件的獨立來源群，另含足夠純正常序列以判斷誤報。每個方向用相同資料與基準。新 R 的納入規則、主臂、門檻與判決先凍結，再公布預測摘要後開標。沿用[原機工作單](../RUN.md)與[既定 ZIP 規格](../RETURN.md)，真實資料分享限於授權範圍。

## 4　隨附表如何追溯

CSV 保留原機欄位及數值字串，僅選列、選欄或合併相同結構的節錄。正文四捨五入顯示。來源為上列 v1 的 S1–S3、Q 和 v1.2 的 R、`summary/`。無逐事件座標或逐序列識別碼。

|附表|來源與讀法|
|---|---|
|[coverage](evidence/coverage.csv) · [paper_table](evidence/paper_table.csv)|v1.2 同名摘要原表。`paper` 與 `A_F` 都用 0–1，尾碼 `_pp` 為百分點|
|[contrasts](evidence/contrasts.csv)|同名摘要選列。`target_F1/ref_F1` 為 0–1，`delta/low/high/drop_min/pair_low/pair_high` 為百分點。`delta_AD` 行的前兩值是各方向的融合差。R 取 `all`。原表另存所有逐來源差與刪一結果|
|[decisions](evidence/decisions.csv)|同名摘要含判定理由、分母及曝光標記。`ref` 區分原 A 與未加工 A＋D。保留原機的數值 PASS 字樣，研究判決見第 2 節|
|[thresholds](evidence/thresholds.csv)|S 的 `summary/pooled_thresholds` 及其他批次 `tables/thresholds`。A 與 A＋D 保留三檔，A＋B、A＋D000 保留固定檔與最佳檔摘要|
|[markers](evidence/markers.csv) · [overlap](evidence/overlap.csv)|P11 同名表，α＝0.1。`arm` 指區間，`marker` 指峰。`bits` 按 L、G、M₀ 排列，請以文字匯入保留前導零。`000` 也含未覆蓋者|
|[lag](evidence/lag.csv) · [switches](evidence/switches.csv)|各批 `lag_summary` 的全長度彙總，以及 S 的 `pooled_index`、P11 的 `index` 選列。開關 `delta` 為從全零狀態只打開該開關的差，`contribution` 為跨順序平均。`contrast` 列是整體差，全部採 F1 原單位|
|[square](evidence/square.csv) · [width_issue](evidence/width_issue.csv)|Q 的 `square_summary` 弱注入、寬 1 或 2、嚴格檔節錄。後者是 P11 的 `widths` 原錯誤例，僅供回歸驗收|
