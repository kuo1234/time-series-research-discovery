# PR #123 第三次詳細審查｜多感知融合保留了哪些事件？

**審查範圍**　[PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123) 的 [14d010e 至 45ec3ab](https://github.com/kuo1234/time-series-research-discovery/compare/14d010e0b370bfc5e019cea5657737cb673847b2...45ec3abe327019fa36a89b4724bdb27bc11d9c91)，共五筆新提交。逐行連結固定在 `45ec3abe327019fa36a89b4724bdb27bc11d9c91`。本 PR 用於研究審查，以下建議依研究結論受影響程度排序。

**結論**　建議修正 C1s 校準及重現流程，保留 Part L 的 `FUSE_NO_GAIN`，並把 B0＋W6 平均列為下一輪單一優先驗證候選。目前有互補訊號，尚無足夠證據將它當成優於原始 ViT4TS 的預設方案。分支可以漏掉某些事件。需要追蹤的是加入它後，同樣能發 K 個告警的系統實際多救、少救哪些事件，以及正常負擔和成本。

|優先度|發現|影響及建議|
|---|---|---|
|P1　數值正確性|#806 完整前綴的常數被除以約 6.94×10⁻¹⁸|完整前綴 C1s 偏移錨點平均 6/11 應修為 5/11，取大 5/11 應修為 4/11。重建相關表格、個案與日誌。|
|P2　結論歸因|B0＋W6 平均的兩件新命中，B0 單改池化也選到完全相同的窗|驗證時保留 W6 單支、同精度 L12 欄讀出及 B0 池化對照。|
|P2　可重現性|B 主線補了指紋，敏感度快取及缺臂路徑仍可能沿用舊結果。PREFIX 入口仍少一個步驟|修正續跑與乾淨環境入口。沒有發現本次結果已被舊快取污染。|
|P2　證據完整度|B 封存足以重建 B 的選窗。E 尚缺部分實際融合的候選分數|補存最終融合窗均值、前綴尺度及來源指紋，優先補 W6。|
|P3　解讀|精確起點和時間覆蓋對分支重複程度給出不同訊號。L 的增益集中在少數來源|保留預登記主表，另列下文敏感度和配對結果。|

### 提交逐筆核對

|提交|內容|結果|
|---|---|---|
|[b9167d7](https://github.com/kuo1234/time-series-research-discovery/commit/b9167d7)|[預登記](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE.md#L5-L41)|確認預先指定比較基準、告警額度、融合方式、來源組及主要判準。C1s 無可用尺度與 Jaccard 的單位仍須明定。|
|[0b980cd](https://github.com/kuo1234/time-series-research-discovery/commit/0b980cd)|[Part L](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L3-L55)|主要數字可重現，未證實週期窗平均融合改善固定額度召回。|
|[a620aa8](https://github.com/kuo1234/time-series-research-discovery/commit/a620aa8)|[Fixture v3](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/REPORT.md#L12-L39)|配對良性變化與獨立門檻有補齊。新增命中中乾淨的交換辨識集中在兩個設定。|
|[014490d](https://github.com/kuo1234/time-series-research-discovery/commit/014490d)|[Part E](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L5-L37)|主格逐件結果成立。C1s 另表有一件實際翻轉，詳見 §1。|
|[45ec3ab](https://github.com/kuo1234/time-series-research-discovery/commit/45ec3ab)|[B 尺度、續跑、封存](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/REPORT.md#L61-L67)|前次 §3.3 的主要問題已有處理，另有兩條續跑路徑待補。|

## 1　P1　常數前綴使 #806 的偏移錨點多算一件

[建構 C1s](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/evaluate.py#L90-L104) 把每圈同一分數平鋪到多個時間點。[配對程式](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/evaluate.py#L59-L65) 看見任何有限前綴值便進入 [calib](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_eval.py#L26-L31)。IQR 為零時採用 `p.std() or 1.`，這只處理浮點數恰等於零的情形。

用 [#806 原始 C 檔](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/C/v2/artifacts/806.npz) 與 PERIOD 的 FIX240 逐點分數回放，[提交中的資料列](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/events.csv#L152-L158) 可以原樣重建。切點 500，事件 [893,894)，有效區間 [614,1316)，K＝1。完整前綴兩個錨點各只有兩圈有分數，每圈 117 點。各自的 234 點全都相同，最大值減最小值及 IQR 都是 0。

|錨點|唯一有限值|NumPy 標準差|原程式使用的除數|
|---|---:|---:|---:|
|原錨點 a0|0.04872505881776127|0|1|
|偏移 sh|0.04139247823882137|6.938893903907228×10⁻¹⁸|6.938893903907228×10⁻¹⁸|

偏移支的極小除數把平均融合最佳事件窗推到 **2.19×10¹⁴**，取大達 **4.79×10¹⁴**。這個數量級來自對同一個常數反覆加總的浮點殘差。對 #806 採兩種事先可解釋的回退，結果如下。表內起點都是絕對座標，正常點超標採個別系統的前綴 p99。

|完整前綴 sh|平均起點／命中／超標正常點|取大起點／命中／超標正常點|
|---|---|---|
|提交版本|800／中／233|800／中／233|
|常數明確採尺度 1|980／漏／0|920／漏／8|
|該支不可校準時只用 B0|980／漏／8|980／漏／8|

**影響範圍**　依[完整前綴 C 表](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/tables.md#L33-L43)，平均保留 #048、#189 兩件增量，移除 #806 後變 **5/11**。取大只補 #048，變 **4/11**。採尺度 1 時平均的正常超標點由 51,110 降為 50,877。兩種處理都不改原錨點平均的 4/11。此處不影響主格 W6、FIX、Part L，也不應把修正套到 `C_partial` 的 6/11。後者包含跨切點、在測試期才完成的圈，只適合當離線敏感度對照。#780、#797 的 partial 原錨點只有同一圈的 32 個相同前綴值。

**建議修法**　為忠實修復本版，先檢查有限前綴的 `np.ptp(p) == 0`，常數直接用尺度 1，再處理 IQR 為 0 但有實際變異的分布。對新驗證方案，建議事先約定無有效變異時將該支標為不可用、全段回退 B0，另記有效圈數、不同分數數量、實際尺度及回退原因。近零尺度採與資料精度及幅度有關的容差，避免把常數除以另一個任意小量。同步重建 [E 報告](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L29-L35)、CSV、表格及 [日誌](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/STAGE12_LOG.md#L159-L163)。回歸案例可固定這兩個常數、空前綴和「IQR＝0 但有離群值」三種情況，核對選窗、p99 和可用性。

## 2　Part E　W6 值得驗證，融合目前仍漏掉第二支的部分能力

[主表](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/tables.md#L1-L31) 的 11 條依 B0 命中狀態挑選，共 9 個來源組。#134 為診斷另列。每條各自以完整 240 點窗、60 點步距、起點相距至少 120、K＝⌈候選數／100⌉ 選窗。各系統合計 81 窗。B0 是 W240／S60 的原始 ViT4TS L12 PCW patch NN x30，W6 為同窗 L6 OM-PERM。

|系統|命中|相對 B0 新增|流失|純正常窗|AP／VUS-PR|前綴 p99 超標正常點／段|
|---|---:|---|---|---:|---|---:|
|B0|3/11|基準 #001、#419、#780|—|74|.2508／.3866|3,513／134|
|W6 單支|7/11|#048、#387、#797、#806|0|69|.2579／.3675|3,543／152|
|B0＋W6 平均|5/11|#387、#806|0|72|.2834／.4545|3,644／143|
|B0＋W6 逐點取大|5/11|#797、#806|0|72|.2669／.3844|3,761／158|
|B0＋C15 FIX 平均|6/11|#048、#387、#189|0|73|.2868／.4431|25,421／675|
|五支等權 F|5/11|#387、#806|0|73|.3208／.4500|4,708／173|

### 2.1　真正要驗證的增量

- **W6 已涵蓋全部三件 B0 命中。** 平均融合保留 W6 額外四件中的兩件。#048 為 NMS 後第 8、K＝2，#797 為第 2、K＝1。取大把 #387 換成 #797。這批資料支持保留 W6 的訊號，還無法證明等權平均優於 W6 單用。W6 單用的 VUS-PR 比 B0 低，不能單靠 7/11 推薦換掉 B0。
- **兩件增量都有便宜對照。** [A 的逐件結果](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/A/a_events.csv) 中 B0 單改窗內最大值或最高 10% 均值，#387、#806 均選到與 B0＋W6 平均完全一樣的窗 [5346,5586)、[680,920)。兩者也都沒有丟掉原三件。這裡的窗內最大值和上表的逐點跨分支取大是兩種操作。[先前 559 條池化結果](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/pooling/REPORT.md#L19-L31) 顯示全域改 max 會新增 601 件漏報、補 292 件，應把它當歸因對照，保留 mean 基準。
- **層別和讀出各有作用。** [B 的單支紀錄](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_events.csv) 中，同精度 W240-L12h OM-PERM 為 6/11，與 W6 的差異只有 #797。W240-L6 不限位置也達 6/11，與 W6 的差異只有 #048。#387、#806 在這兩個對照都中。僅看這兩件，尚無法判定必須同時使用 L6 和排列讀出。
- **分數改善高度集中。** B0＋W6 平均的逐條 AP 平均多 .03259，其中已命中的 #419 占淨增量 76.5%。VUS-PR 平均多 .06790，其中 93.1% 來自仍未入選的 #797。逐條移去該最大貢獻後，兩指標差分別為 +.00841、+.00514。這是單例影響分析，11 條仍全部保留在主表。
- **命中與時效分列。** #387、#806 的事件內 p99 首次超標偏移都是 0，但選中窗分別到 5586、920 才完整，距事件開始至少 37、27 點。全段 PCW、參考和事後排名另有等待時間。[delay 的定義](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/evaluate.py#L26-L42) 不能當作實際發布延遲。

### 2.2　#189 是有意義的融合個案，還不能推出固定欄應普遍加入

[帳本與消融](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L13-L25) 的 2,415 個候選中，每個系統取 25 窗。事件 [158250,158251) 只有一點。下列名次是經完整 NMS 後第一次與事件相交的窗。

|組合|名次|最佳事件窗均值減第 25 窗|判讀|
|---|---:|---:|---|
|B0／FIX 各自單用|131／34|各自低於門檻|兩支都漏|
|B0＋FIX 平均|13|+.22462|融合才中，事件點本身也超過前綴 p99|
|B0＋FIX 逐點取大|34|−.05899|仍漏|
|五支 F|40|−.07590|仍漏|
|F 去 IND／去 PERM|24／24|+.01046／+.00950|兩種都入選，事件點本身都沒超過自身前綴 p99|
|F 同時去 IND 和 PERM，僅此案例補算|20|+.09145|起點 158220，入選|

最後一列是**事後診斷**。在 #189 主格各分支都無缺值，窗均值具線性。由[同窗帳本](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/ledger189.csv) 的三個已存均值可還原剩餘三支的等權平均 `[4×(F 去 IND) + 4×(F 去 PERM) − 5×F] / 3`。重排後最佳事件窗 1.409431，第 25 窗 1.317978。這只回答 #189 的權重問題，未推算其他十條的總成績。單移除兩者之一也會把 FIX 的權重從 1/5 提高到 1/4，無法據此認定被移除者有害。

[預登記](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE.md#L23-L24) 訂入選窗 Jaccard ≥ .8 才成對移除。提交採（序列、精確起點），IND／PERM 為 58/104＝.558，依這個定義未觸發，處理合理。若改量每條入選窗實際覆蓋的時間點，先合併同系統重疊區，交集 14,760／聯集 17,040＝**.866**。從 B 存下的全部候選均值算逐條 Pearson 相關，範圍 .9886–.9985，中位 .9971。密集重疊窗本身會提高相關性。建議 E 補列整組移除 IND＋PERM 的探索結果，V 預先固定單位，避免重複訊號被計兩份權重。

**成本與負擔**　B0＋FIX 平均多 21,908 個超標正常點，其中 21,660 點（98.9%）來自同源 #081、#189，這一組也占新增 541 段中的 480 段。應報來源分布和最壞組。按[表格](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/tables.md#L5-L18)，每條等權編碼密度為 66.69／15.82＝4.22 倍，這批資料實際所需唯一編碼窗合計是 24,789／10,006＝2.48 倍。兩者分母不同，排程可用後者，跨資料集外推須配合長度與 P₀。W6 可共享 10,006 個輸入窗，額外層輸出、PCW、近鄰與排列成本仍應實測。

**#234**　[單點分解](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L19-L21) 中 C6 的異常點測試排名第 4，但被另外 239 點平均稀釋，最佳事件窗 NMS 後第 72，K＝14。這是匯總造成的盲區，適合保留作短事件診斷。現有資料不足以據此全面改池化，或要求每個感知都得找到它。

## 3　Part L　有可用的互補訊號，平均融合沒有證實召回淨增益

[預登記主讀數](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE.md#L26-L35) 使用已曝光 DEV 559 條，排除 E 的 9 個完整來源組共 109 條。剩下 450 條／217 組，其中 449 條／216 組有事件，共 14,945 件。每系統選 4,131 窗。逐序列先算事件召回，再對來源組內序列平均，最後各組等權。下表單位為百分點，區間為來源組配對 bootstrap 10,000 次的百分位 95% 區間。

|融合|相對各自基準的召回差|補回／流失|其中兩支單用皆漏|
|---|---:|---:|---:|
|**PERk 平均，主要**|**−0.538 [−1.416, +0.073]**|39／41|4|
|PERk 取大|+0.058 [−0.371, +0.439]|17／11|4|
|PER1 平均|−0.604 [−1.387, −0.011]|70／67|3|
|PER1 取大|−0.057 [−0.524, +0.348]|44／38|6|
|PERk-PREF 平均|+0.146 [−0.184, +0.474]|23／21|4|
|PERk-PREF 取大|+0.205 [−0.155, +0.582]|23／16|9|

[主表](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L25-L55) 的 B0 61.814% → 61.277%，保留 `FUSE_NO_GAIN`。區間跨零，無法確認提升，也不能宣稱等效。PER1 平均的事件總件數多 3 件，來源組等權差仍為負，這是不同權重的結果。次要比較有多個，避免事後用取大改判。[窗寬規則](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/period.py#L32-L42) 中，PER1 用估計週期 P₀ 作單圈窗，PERk 用 P₀ × max(1, round(240/P₀)) 取接近 240 點的整數圈窗，兩者均固定步距 60、沿用 B0 讀出。這也沒有測到給定真實週期及相位邊界的情境。**這裡沒有 559 條 W6、C15 相對步距或欄位融合成績。**

### 3.1　第二支的命中有多少被系統留下？

以下由 [series.csv](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/series.csv) 的事件位元逐件配對。PERk 缺失時第二支欄依提交規則填 B0，所以前兩列「同中／同漏」包含回退。各欄為件數，單支聯集只用來描述差異。

|兩支的狀態|事件數|平均融合命中|取大融合命中|
|---|---:|---:|---:|
|兩支都中|1,628|1,628|1,626|
|兩支都漏|13,170|4|4|
|只有 B0 中|74|33|65|
|只有 PERk 中|73|35|13|

平均融合拾回 **35/73（47.9%）** 的第二支獨有命中，另有 4 件融合才中，代價是原先 B0 獨有的 74 件中失去 41 件。取大保留 65 件 B0 獨有命中，卻只拾回 13 件 PERk 獨有命中，連兩支都找到的也丟了 2 件。逐點取大仍要重新平均、排序和抑制，因此無法保證保留任一支的前 K 名。這是後續應量化的融合取捨。

- **集中度。** 主比較有 9 組出現救回，16 組出現流失。以各組內的召回淨變化看，216 組中 5 組正、8 組負、203 組持平。單條 TODS #287（222 件）就占 23 件救回及 21 件流失。282 條單事件序列為 +0／−3，167 條多事件序列為 +39／−38。持平也可能有命中互換。
- **來源排除。** [全部 559 條](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L58-L68) 為 +0.400 [−0.905, +1.930]。單獨移除 #797 和 #806 各自所在組，其他 E 同源組仍留著，便變 −0.493 [−1.363, +0.097]。此事後敏感度說明全體正值很容易受少數組影響。
- **有效比較。** 450 條內 99 條無 PERk，351 條可配對，其中 100 條 PERk 窗寬也等於 240（含 1 條無事件），這 100 條沒有事件得失。另 251 條窗寬有改變，重算這批的組等權差為 −1.047 個百分點。這是條件描述，不能用它取代預登記全體比較。
- **右界。** [計分](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/fuse_l.py#L117-L158) 的右界是向下對齊 60 後的 T，候選起點另以 train_end 對齊。報告列出 51 件延伸至右界外。若按最後完整候選的實際右端判斷，22 條內有 53 件連一點都無法被任一候選覆蓋。兩個數字定義不同。只保留可覆蓋事件後有 1 條不再有事件，主差為 −0.540 [−1.410, +0.067]，判讀不變。建議表格加列可覆蓋率。

### 3.2　排序品質有改善訊號

B0＋PERk 平均的 AP .5226 → .5309，VUS-PR .6479 → .6536。使用相同來源組配對方法補算，AP 差 **+.00826 [+.00121, +.01843]**，VUS-PR 差 **+.00576 [+.00169, +.01077]**。這是額外探索，未做多重比較調整。AP 從逐點分數重算，VUS-PR 使用已發布逐列值。兩者描述整體分數排序及範圍品質，和少量候選窗能涵蓋幾件事件是不同問題。

固定預算下，純正常窗 2,275 → 2,251。測試段 p99 的正常超標點 147,653 → 144,445，段數 7,018 → 6,114，平均每段 21.04 → 23.63 點。編碼估計 16.61 → 28.77 窗／千點，未扣同寬共享。L 的標準化和 p99 使用完整測試段，E 使用前綴，兩表的負擔無法直接合併比較。PREF 另有全體 70 條、主要樣本 67 條缺基準而共同回退 FIX240，已在[偏離說明](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L3-L7) 揭露。這些結果只適用於離線檢索。

## 4　Fixture v3　新增命中有多少能排除良性變化？

[設計](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/PLAN.md) 將同底波、同時間噪音下的交換、抖動、良性旋轉對齊，使用獨立正常資料校準。從六份逐點 NPZ 重建 top1、等時短段、獨立雙上限和 p99 後，與 [pairs.csv](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/pairs.csv) 一致。下表是固定一個 240 點告警窗的比較。「只中交換」要求交換命中，同段抖動及旋轉均未命中。

|系統|命中／72|相對 B0 補回／流失|全部只中交換|補回中只中交換|補回中同段旋轉也中|
|---|---:|---:|---:|---:|---:|
|B0|33|—|8|—|—|
|B0＋L12 排列平均|41|13／5|13|3|9|
|B0＋L12 固定平均|43|13／3|8|4|9|
|B0＋L6 排列平均|43|13／3|16|5|8|
|B0＋L6 固定平均|42|14／5|9|6|8|

最值得追蹤的是 **L6 排列新增的 13 件中，只有 5 件同時通過兩種負例對照**，其中 P＝240、噪音 .03 占 3 件、.15 占 2 件。P＝120 與高噪音設定均沒有這類新增。13 件中 12 件第二支單用已中。只看補回子集時固定欄也有 6 件乾淨新增，整體乾淨數卻較低，說明保留原有能力也要一起看。72 次注入來自 24 條底波，跨格重用 seed，不能當成 72 個獨立來源。

[兩種負擔口徑](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/REPORT.md#L25-L39) 已交代。top1 的 1% 是候選數向上取整，實際合計時間占 11.111%，等時短段才是 .972%。獨立校準有相同上限，實際負擔仍有差異。未來應先固定主要口徑。另依[旋轉診斷](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/REPORT.md#L41-L63)，token 移位能還原，原值即使精確移 4P/15 再渲染仍全部超標，只把誤差歸因於 P/4 無法整除欄寬並不充分。

**轉用限制**　[v3](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/run.py#L130-L162) 使用 FP32、固定 R 與[精確線性指派](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v2/gpu.py#L160-L174)。[B 的 W6](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/ARMS.md#L37-L40) 採 FP16 快取、全段自參照及 [50 次 Sinkhorn](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L96-L137)。同意 [Dot 的提醒](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7776804695)，這支持探索無硬順序限制的欄讀出。若要將機制直接外推到 W6，先在相同成本矩陣上報指派差、近鄰重疊、入選窗與命中翻轉。

## 5　程式審查與前次待辦

### 已處理

1. [SOFT 定義](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/ARMS.md#L14-L18) 已寫明共用同一窗政策的 L12 尺度。[自定尺度](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/sensitivity.md#L18-L35) 的 λ＝.25 下 W240-L6 仍為 7/11，C15-L6 從 6 降到 5，少 #189。這是 SOFT 的敏感度，與 OM-PERM 是兩種讀出。
2. [B 主線](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L299-L354) 目前將現行 A 起點、參考、實際臂、尺度來源與值、窗寬和步距納入比對，也重算舊檔內的陣列雜湊。[封存](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/archive.py#L11-L43) 的 60 份檔案均可驗 SHA-256，2,340＋192 列的選窗、命中、NMS 後名次與純正常窗數均重現。
3. [x30 取整](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/REPORT.md#L61-L67) 保留 S7 FP32 的 190→58，便於對齊原始 B0。另須區分 [fixture v3](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/fixture/v3/REPORT.md#L79-L86) 在 m＝100 的選 30 除 31。該格為固定正倍率，原理上由該格的 median／IQR 抵消。後續若改取整，應另列版本。
4. 上次要求的固定 K 融合、逐件得失、分支移除、#189 帳本與 #234 稀釋，以及抖動和旋轉負例均有交付。P4、MIDDLE 與 PERIOD 的既有結論此次無新變更。

### P2　續跑仍有兩條漏檢路徑

- [sensitivity.py 第 55–64 行](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/sensitivity.py#L55-L64) 只按序列鍵與 rep 取 `own_scale/*.json`。檔案存在便直接讀取，[one() 內的 token SHA 與 λ＝0 核對](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/sensitivity.py#L28-L48) 會被跳過。[audit_report.py](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/audit_report.py#L24-L26) 只要求 216 列。更換 B 產物、參考或 λ 配置後重跑，有可能把舊敏感度列混入新報告。建議在 JSON 中記錄上游 NPZ 或等價輸入指紋、計算版本、實際 λ 集合，再檢查序列鍵與每格完整性。這次 216 列共用尺度均與 index 一致，36 組 λ＝0 的入選、命中與超標點數也與原臂相符。
- [b_run.py 第 328–331 行](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L316-L354) 在 `resolve()` 找不到必需臂時只記錄 skip 並繼續，沒有令 `done=False`。若磁碟上碰巧仍有舊輸出，[archive.py 第 15–20 行](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/archive.py#L13-L22) 早先的存在檢查仍能通過，後續可能打包沒有經新計畫核實的產物。建議必要臂缺失時回報不完整，讓封存只接受當次程序明確驗過的五個 rep。此風險是由控制流程推得。

### P2　PREFIX 的乾淨環境重現仍待補

[run.sh](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/run.sh#L16-L22) 在 prefix.py 後直接執行 metrics.py score。[calibration_override](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L112-L149) 遇到合法參考中斷的序列要求遮罩校準檔存在。依[作者留言](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7774268808)，lab 已有四份檔案，現有批次無須因此中止。建議在 repo 入口補上 [calib_fix.py](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/calib_fix.py#L73-L97) 或完整驗證既有輸入的步驟，再檢查受影響 ID、切點、有效位置、合法數與 F1 重算誤差。到受審提交為止，尚無本批完整結果可審。

### P2　B 的封存與 E 的證據範圍要分開

[B 封存程式](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_X/B/archive.py#L23-L38) 的跨表示融合只輸出 OM-FIX／ORD-FIX，沒有一般性保存 [E 實際算出的 W6、C6、F 等融合](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/evaluate.py#L107-L123)。E 有逐件入選起點，且 #189 有完整帳本，足以核對這些窗是否命中。對其他序列，僅有 B 的兩支原始窗均值，無法重新驗證每個 E 融合是否從正確的次序選到前 K。

建議封存 E 每個系統實際參與排序的窗均值、候選起點規則、有效區間及 SHA，並保留各支 prefix median、IQR、實際尺度及缺分點資訊。完整覆蓋時平均可以線性重建，逐點取大再池化無法從兩個窗均值還原。若要核對 AP、VUS 和超標段，另需逐點分數或與其等價的可重算來源。[L 的程式](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/fuse_l.py#L19-L28) 也建議將共用的排序和統計函式移出審查文件目錄，降低以後更新審查稿對計算入口的影響。

## 6　Part V 的決策建議

建議沿用 [Part V 預登記的邊界](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE.md#L37-L41)，等 PREFIX 結果公開後再鎖定方案。本輪沒有對 V 套用任何設定。

1. **保留唯一主要比較。** 原始 B0 對 B0＋W240 L6 OM-PERM 等權平均。事前寫定層別、精度、參考範圍、校準、缺支與無有效尺度時的回退，以及告警窗、K、NMS 和最小可接受效益。C15 FIX 保留為理解 #189 的研究對照，暫緩大規模重編。
2. **加入能回答歸因問題的對照。** 同次輸出列 W6 單支、B0 的固定 max 池化，同精度 L12h OM-PERM 比較層別，資源允許時再列 L6 不限位置比較讀出。預先標示主次，不從留出成績改選主方法。若只贏 B0 而未贏廉價對照，應直接說明新增成本換得哪些負擔或時效優勢。
3. **按來源留出。** 排除參與 E 選法的完整來源組與同源變體。記錄哪些 DEV 已在 L 或其他探索中曝光，若使用相同集合，結論限於未參與該候選選法的驗證。事前列出來源組、配對統計、無事件與不可覆蓋事件處理。維持 EDB、CONFIRM 封存。
4. **分開報離線與線上。** 離線主要看固定額度下來源組召回配對差及區間、單支獨有事件留下多少、兩支皆漏卻補回多少、犧牲多少。線上主張需另以當時可見資訊建庫與校準，在相近正常超標時間和段數下，從實際發布時刻算延遲與及時召回。另列 PCW、近鄰、耗時及峰值記憶體。
5. **判讀先寫定。** 若召回跨零而 AP／VUS 改善，就報排序收益與召回未定。若要主張降低負擔且召回相當，應另定事前非劣界值和負擔目標。不能用區間跨零直接宣稱相當。

## 附錄　獨立核對的範圍

本次依已提交產物及 [PERIOD 分數 release](https://github.com/kuo1234/time-series-research-discovery/blob/45ec3abe327019fa36a89b4724bdb27bc11d9c91/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/POINT_SCORES.md#L1-L13) 進行唯讀核對。[獨立核對程式](pr123_review3.py) 不匯入 PR 的評分或前次審查程式。[完整核對輸出](pr123_review3_results.txt) 可供逐項比對。補算的來源敏感度、其他指標區間、時間覆蓋、成對移除與常數回退均在看到資料後進行，沒有改動原判準。

|範圍|核對結果|
|---|---|
|L 原始分數|release SHA-256 正確，2,322 個陣列。559 條完整測試段 B0 的排序一致。|
|L 正式口徑|4,472 列重算命中位元、第二支、回退、額度、正常窗、p99 超標點和段數。4,464 列有事件的 AP 最大絕對差 4.45×10⁻¹⁶ 以內。12 組召回差及區間一致。|
|E|478 列核對候選、K、所選窗座標和間距、命中與來源分類。120 列對照 A／B。#189 兩份帳本共 98,959 列核對次序、抑制者、入選與事件。C／C_partial 88 列配對融合從分數重現起點、命中和超標正常點。|
|B、fixture|B 的 60 份封存和 2,532 列結果均可重建。fixture 六份 NPZ 雜湊一致，逐點重算四種政策共 3,744 列的入選起點、交換、抖動、旋轉及淨辨識。|

**限制**　沒有重跑模型、GPU 編碼、專案測試套件或新驗證。L 的事件區間取自已提交的 alerts.jsonl，未回到外部原始標籤核對。VUS-PR 依已提交逐列結果彙整，未從原始波形重跑 TSB-AD。E 部分融合缺全量分數，核對深度見 §5。

在固定版本的 stage12 目錄，用 Python 3.11 以上、NumPy、pandas 執行。完整回放另需 zstd 和 release 檔，省略第二個參數可只讀 PR 內產物。

```sh
python3 reviews/pr123_review3.py . /path/to/s12_period_point_scores.tar.zst
```
