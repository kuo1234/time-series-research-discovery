# PR #123 第四次審查｜PREFIX 成效、Part V 執行前核對與第三次審查追蹤

[第三次審查](CODEX_STAGE12_REVIEW3.md) 之後的 [19 筆提交](https://github.com/kuo1234/time-series-research-discovery/compare/11e4701a35b0cdce5eb8752d410621843e5b7668...99489d73252ae99bd522935ffdf102a77baf8199)，審查至 `99489d7`。原始碼連結固定在受審版本。文中的 F1 是每窗獨立去趨勢與正規化的方案名。E0 指 Part V 固定的 450 條 DEV，E1 指先前探索樣本所屬的 109 條 DEV。

**建議保留離線 B0＋W6 等權平均主比較，先修正 Part V 評估流程，再開啟標籤。線上候選優先驗證 F1。** 本版有 PREFIX 結果及 Part V 五筆無標籤計時，尚無 Part V 全量融合成績。PREFIX 的 F1 相對固定前綴改善明確，與離線原始模型仍有差距。W6 能否補回其他分支的盲區，仍要看固定告警額度下的配對得失。

|優先度|核對發現|建議處理時點|
|---|---|---|
|P1|Part V 用測試段計算 p99，與前綴門檻約定衝突。E1 例中，同一支 B0 僅改門檻來源就使正常超標點從 3,513 變為 3,960。|首次標籤評估前修正。分數可保留。|
|P1|已完成的 runner 重進會把 `labels_loaded` 改回 false，中斷狀態會自動重讀。現行收表腳本也會再次對 E0 執行已要求停用的比較。|續跑或收表前分開處理。|
|P1|PREFIX 的 `compare` 有兩條讀標籤路徑。已揭露的 4 條之外，另有 2 條常數前綴，合計 6 條 E0。|更正資料使用紀錄，保留原產物，不重算。|
|P2|本機 S7 基準和 release 尚缺全量連結。五筆計時的 B0 已逐筆核實符合 release。|已附 450 條逐 ID 雜湊，建議在開標籤前核對全數。|
|P2|線上計畫有三個來源組各只有 5 窗。K＝64、256 無法按八組等額且不重複抽樣。|線上設定凍結前明定不足、補配和回退。|
|P2|原始成本外推使用窗數平方，實作參考庫上限 1,500。按查詢數乘參考數估算，敏感度約 26.8 小時。|用實際進度分段更新，不更換主臂。|

附 [獨立核對程式](pr123_review4.py)、[數字輸出](pr123_review4_results.txt) 與 [FIX240 逐 ID 索引](pr123_v_fix240.csv)。沒有啟動遠端程序、模型或專案測試套件，沒有讀 E0 原始標籤、計算新的 E0 帶標籤候選成績或進入封存資料。額外的 p99 對照只用已曝光的 11 條 E1。核對結果與 [Dot 的 runner 審查](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7795515513) 在門檻、基準和續跑三點一致。

## 1　Part V 程式審查

### 1.1　P1　門檻來源會改變研究結論中的正常負擔

[預登記 §4](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE_V.md#L29-L33) 要求「前綴 p99 超標點與段數、段長」。[run_part_v.py 第 476–480 行](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L464-L498) 使用 `signal[cut:]` 的第 99 百分位做門檻。全測試段約 1% 的點會越線，實際比例受同分影響，正常點占比仍隨事件分布而變。若測試段整體分數漂移，門檻也跟著移動，會掩蓋部署時要承受的變化。

為隔離影響，我從 PERIOD release 取回 E1 的 B0，保留相同的事件區間與 Part E 的計分右界，只切換門檻來源。測試 p99 按 runner 取完整測試段。數字為超標正常點／連續段。

|E1 已曝光案例|前綴 p99|測試段 p99|
|---|---:|---:|
|001|959／35|28／4|
|387|601／23|19／2|
|234|122／4|797／16|
|全部 11 條|3,513／134|3,960／132|

兩個方向都會發生。只看總段數接近，會忽略個別來源的明顯改變。這個例子不預測 Part V 效果。固定 K 的事件選窗在求門檻之前就已完成，這一處錯誤不會直接改變該召回、AP 或 VUS-PR。

**修正與驗收**　各系統先從自身 `signal[:cut]` 的有限值取 p99，凍結後套到測試段。無門檻時標記不可用並列分母，避免將缺值當零次誤報。補上超標段平均長度、前綴有效點數、缺支回退原因。可將測試尾段改成離群值，要求前綴門檻不變。B0 和 B0_max 共用相同逐點分數，兩者的前綴門檻與逐點負擔應完全一致。另在報告註明這裡兩支仍使用全段擬合與自參照，前綴門檻只是一項離線負擔診斷。

### 1.2　P1　續跑可能抹掉讀標籤的歷史，或重複啟動評估

[主流程](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L751-L770) 在第二輪檔案驗證後無條件寫入 `labels_loaded=false`。[evaluate_all](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L377-L425) 只對 complete 直接返回，對 running 會重新執行。對照[交接的單次評估約定](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/RUN.md#L8-L10)，有三種可由控制流程確定的情況。

|重新進入前|目前結果|建議|
|---|---|---|
|not_started|驗分後進入標籤評估|保留。先核對完整清單和 release。|
|running|先寫 false，再寫 true，從第一條重讀，開始時間被覆寫|保留首次讀取紀錄，預設停止。明確恢復時記錄原因、版本與進度。|
|complete|先寫 false，隨後跳過，不驗舊報告雜湊|在初始化 GPU 與寫 manifest 前，驗三份輸出 SHA。通過即唯讀退出，缺檔或不符則明確報錯。|

另有兩個容易忽略的關聯：

- [檔案驗證與重算](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L299-L346) 遇到缺少 NPZ 或 sidecar 會回傳 False。[主迴圈](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L715-L744) 可能重建該筆，之後卻因舊評估 complete 而沿用舊報告。建議用排序後的全部分數雜湊綁定評估報告，且把「是否曾開啟標籤」與「目前在哪一階段」拆開。
- [程式指紋](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L158-L183) 涵蓋整個 runner。[續跑入口](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L349-L367) 要求完全一致。如果尚未啟動，先修再凍結最簡單。若已有分數，不要直接清除指紋或在原目錄換腳本重跑。先確認原程序是否仍會自動進入評估、是否已讀標籤。保留原始分數、manifest 及日誌，經獨立檢查核對資料、模型、計分程式與四臂分數後，為僅改評估的版本另建可追溯紀錄。若已讀過標籤，修訂結果須列為更正並保留舊輸出。

### 1.3　P2　將本機 B0 鎖到指定的 FIX240 release

[正式規格 §2](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/PREREG_S12_FUSE_V.md#L11-L18) 指定 S12-PERIOD release 的 FIX240。[runner](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L240-L265) 會檢查新編碼的數值與有限值遮罩，但來源是 [xlib.STORE](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/A/xlib.py#L15-L23) 的本機 B0.npy。只記錄本機檔案雜湊可偵測續跑時是否被替換，還要補上它與指定 release 的對應。

**本輪已補核對**　先驗[整包 SHA-256](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/POINT_SCORES.md#L1-L11)，再依正式名單抽出 450 個 FIX240，核對一維長度、FP32 及有限性。五筆 [COST timing](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/out/retry2/cost-output-retry2/timings.csv) 的 `l12_b0_sha256` 與對應 release 陣列的原始位元組雜湊 **5/5 一致**。尚未取得遠端 450 份新分數，不能把此核對寫成全量通過。

附檔 [pr123_v_fix240.csv](pr123_v_fix240.csv) 的 `npy_sha256` 含 NPY 標頭，`values_sha256` 只含長度 T 的 little-endian FP32 值。比對本機 store 及新 NPZ 時使用後者，避免檔頭或容器格式差異。核對程式固定索引 SHA-256 為 `91b5a5a961f1721e086ff3b9461d2cf14ad25c23a436317ff21e3d07abd84fce`，唯讀指令見附錄。

### 1.4　候選格與輸出完整性

- [正式起點和右界](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L98-L133) 已改正。450 條、217 組的兩份 metadata 與 Part L 的 E0 和 PERIOD 逐 ID 對上，合計 **390,812 個候選、每系統 4,131 個名額**。用 T 當右界會令 202 條多一窗，其中只有 SED 236 會改 K，正式應為 600 窗、K＝6。建議加入[現有測例](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/test_run_part_v.py#L39-L52)。[Part L](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L91-L105) 已列同格的覆蓋率 14,892／14,945，正式報告應交叉核對，保留預定主分母。
- [七個系統與融合](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L405-L450)、[組內再組間的配對差](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L568-L591) 符合主要設計。次要對照相對主臂目前輸出「主臂減對照」，解讀時應明列正負方向。建議以明確欄位輸出 V_GAIN／V_NO_GAIN／V_LOSS、排序收益條件、多重比較未調整及兩支獨有命中的保留表。
- [官方評分器](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage4/harness/s4_metrics.py#L113-L161) 可跳過非有限分數，或在例外時產生 official_error 及 NaN。[runner](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L456-L461) 只取兩個指標，[彙總](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L525-L579) 再跳過空值和非有限值。某一臂評分失敗時仍可能宣告完成。請明列每對每指標有效序列數、排除 ID 與原因，檢查有事件的名單一致。另保存實際入選起點、可覆蓋性及有無回退，供同預算核對。
- [均值池化](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/run_part_v.py#L104-L122) 對全段做累積和，早期 NaN 會污染後續完整窗。現有 [S7 拼接](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/s7_p1.py#L1253-L1257) 已拒絕非有限輸出，此為防護缺口。若允許缺值，改用有限值累計與缺值數雙軌，避免無關的窗一起失效。


## 2　PREFIX　哪裡真的改善了？

### 2.1　重建結果及與原始模型的距離

由 [series.csv](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/series.csv)、[arms.json](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/arms.json) 與 [calibration.json](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/calibration.json) 核對共同樣本及兩條常數更正。獨立重建 [results.json](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/results.json) 的 1,638 格主表、36 格 P2 分層、42 格正常對照，共 **1,716 格**的條數、組數、估計與 95% 區間，差異在 10⁻¹² 以內。每格按來源組抽樣 10,000 次，seed 202712162000。五個原始輸出的 SHA 也都符合 [outputs.sha256](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/outputs.sha256)。

|489 條／166 組，同一名單|VUS-PR|AP|固定額度事件召回|
|---|---:|---:|---:|
|ppp，正規化、PCW、參考庫全用前綴|.4155|.3973|44.78%|
|F1，各窗獨立正規化，PCW 和參考庫使用前綴|.5289|.4807|61.40%|
|fff，同機全段離線原始設定|.6225|.5942|65.30%|
|F1 減 ppp|+.11339|+.08349|+16.619 個百分點|
|F1 減 fff|−.09364|−.11346|−3.902 個百分點|

- **對前綴基準的改進可信。** 召回配對差的 95% 區間為 [+11.455, +21.968] 個百分點。VUS-PR 差為 +.11339 [+.07850, +.15062]，dev +.09458、validation +.13221。符合[事前規則](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/PREREG_S12_PREFIX.md#L34-L41) 的整體點估計至少 +.10 且兩半同向。區間下界仍低於 .10，不宜解讀為至少提升 .10 已有統計保證。
- **與原始離線模型仍有距離。** F1 減 fff 的 VUS-PR 區間 [−.12819, −.06117]、AP [−.15049, −.07843]。召回差區間 [−7.960, +.013] 個百分點，跨零也不足以宣稱等效。以同一批組等權平均的差值計算，F1 補回 fff 與 ppp 落差的 54.8%（VUS-PR）、42.4%（AP）及 81.0%（召回）。這些比例是描述性拆解。
- **比較界線。** [PX-A1 核對](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/REPORT.md#L3-L12) 中 ppp 相對 FIX240-PREF 的 VUS-PR 最大差 0。fff 對同機 P1 OFF 的逐點一致由上游 check 記錄，原跨機 FIX240 規則仍有 110／489 條超過 10⁻⁹，最大 .0001014374。本輪核對了兩角的逐列 VUS 差，未重新取得同機逐點檔。另有 70 條因參考不足被排除，不能將 61.40% 套用至全 559 條或實際線上發布。
- **正規化和參考來源應一起看。** [因子與路徑](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/REPORT.md#L33-L60) 的 N、C、R 主效應分別為 −.1587、−.0679、+.0087，C×R 為 +.2868。同在 N＝前綴時，C 用全段，R 從全段改為前綴的差是 .3131−.4987＝−.1856。C 也用前綴時，同一個 R 改動變成 .4155−.2924＝+.1231。R 的平均值掩蓋了方向翻轉。這支持保留 C×R 對照，尚無法預測跨來源的前綴資料庫會贏。
- **F1＋L 是特定融合的結果。** [計算式](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/cells.py#L86-L97) 先把 F1 轉成前綴經驗分位數，再混入位準分支。F1＋L 相對 F1 的 VUS-PR 差 −.0937 同時包含這兩個改變。若要定位原因，可在允許的 E1 範圍加一個只做相同分位數轉換的 F1 對照。未確認位準分支在其他融合方式下也無用。

### 2.2　P1　同一次校準比較另有兩條 E0 標籤路徑

[報告範圍註記](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/REPORT.md#L162-L166) 與 [PR 說明](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7787190367) 列了四條遮罩目標。從程式與實際保存的 JSON 可再分出以下範圍。

|路徑|既有紀錄|核對|
|---|---|---|
|[遮罩前後比較](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L314-L343)|005、013、026 NAB 和 147 MSL|四條都在 E0。F1 測試分數最大差 0 是不需要標籤的核對，另做的命中及官方評分讀取標籤。|
|[常數前綴更正](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L344-L365)|531、534 SMAP|兩條都在 E0，均有 control 和 scores。第 360 行直接讀 label，第 363 行再經 [evaluate](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/metrics.py#L48-L71) 評分，結果由 [report.py](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/report.py#L26-L39) 寫入正式彙總。|
|同一條常數分支的排除|140 MSL|status 為 insufficient，程式在讀取該分支的標籤前跳過，不計為第七條。|

因此，**這次 compare 後處理可確認有 6 個不同 E0 ID 用於帶標籤計算**。四條是遮罩診斷，兩條是 L、F1＋L 及正常對照更正。此計數限定 compare，與 PREFIX 本來就在 DEV 上產生的主表分開。沒有看到上述程序計算 W6 或改變 V 的選臂，F1 本身的主比較也不依賴這兩條 L 更正。建議更新 METHOD、[報告產生器](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/report.py#L224-L226)、日誌與 PR 交接，保留「未參與 W6 候選選法的已曝光 DEV」定位。

**避免再次觸發。** [METHOD 第 17–19 行](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/METHOD.md#L17-L19) 同時推薦 `bash collect.sh` 並要求不得再跑 compare，但 [collect.sh 第 13 行](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/collect.sh#L6-L17) 仍會透過 SSH 無條件執行該流程。建議將已存在的 calibration.json 和 SHA 納入唯讀收表，缺少就明確停止。將歷史帶標籤比較從預設入口移除。現階段可用已提交的 CSV、JSON 和本次核對程式重現統計，無須連線到 lab。

### 2.3　線上計畫有兩個設計缺口

[ONLINE_PLAN](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/ONLINE_PLAN.md#L15-L43) 的 E1 索引去重後為 109 條／9 組，75 條 UCR、34 條 TSB-SINGLE，沒有 TSB-MULTI。以每條 train_end 和 240／60 起點直接計算完整前綴窗，不用標籤。

|窗預算或檢查|自身前綴足夠的序列／來源組|限制|
|---|---:|---|
|K＝3|109／9|僅指有三個窗，尚未排除與查詢重疊者|
|現行 PREFIX 初次合法參考至少 3|106／6|780、797、806 各自只剩 2 個合法參考|
|K＝16|106／6|已排除上述三個單例組|
|K＝64|54／4|觀測來源組合改變|
|K＝256|32／3|只剩三個來源組|
|完整前綴至少 1,500 窗|2／1|計畫的「全部」採逐條截頂，這列只顯示能達到上限的條數|

1. **等額抽樣的可行性。** 留一組後有八個 donor 組。九組可用前綴窗合計按組排序為 5、5、5、1,034、1,045、1,191、1,924、4,060、18,561。即使留出一個小組，仍至少兩組各只有 5 窗。K＝64 需要各 8 窗，256 需要各 32 窗，無放回無法滿足。K＝3 也無法整除八組。建議先凍結限額均分、餘額循環分配、隨機種子及抽樣是否放回。報實際每組唯一窗數和權重；若要求嚴格等額，清楚標記不可行格。各 K 同時報可用名單及固定交集，避免把來源組更換解讀成資料量效應。
2. **因果回退與實際發布時間。** 計畫把 fff 排除在線上候選之外，卻寫「缺分時回退 B0」。若沿用 Part V 的全段 B0 就會用到未來資訊。建議明定可因果取得的 ppp、已凍結的跨來源備援，或標記尚不可發布。ppp 在冷啟動本身亦可能失效。另需區分單一窗的發布時刻 s＋239、跨窗拼接後分數可取得的時刻，以及為了抑制相鄰告警而增加的等待。固定一個時刻，任意替換之後的資料，已發布告警必須保持不變。


## 3　多感知與第三次審查的修正

### 3.1　已完成及剩餘限制

|先前項目|第四次核對|
|---|---|
|C1s 常數尺度|[E 校準](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/calibration.py#L5-L36) 已把常數設為不可校準並回退。806 的兩個錨點各 234 個前綴值、只有一種值，702 個有效計分點皆回退。完整前綴偏移平均 5/11、取大 4/11。平均正常超標 50,885 點，尺度 1 對照 50,877 點，兩者可區分。歷史 C_partial 的 6/11 僅作離線敏感度。[更正表](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L33-L39)可採納。|
|B 舊檔與缺臂|[主程式](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/B/b_run.py#L316-L355) 要求五個表示都通過，[封存](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/B/archive.py#L13-L23) 逐份重驗，[敏感度快取](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/B/sensitivity.py#L55-L85) 加入 NPZ SHA、版本、λ、切點、長度和完整性檢查。上次兩條漏檢路徑已有針對性處理，本次為程式審查。|
|E 實際融合選窗|[封存](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L47-L49) 輸出的 567 列、364,707 個候選均值已獨立重建排序、NMS、K、命中和純正常窗數。所有已存選窗吻合。完整逐點分數仍僅存於計算主機。|
|IND 與 PERM|[雙支移除](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/E/REPORT.md#L13-L19) 驗證了 189 從第 40 進到第 20。相對五支 F，同時失去 806。仍為 5/11，來源組等權差 −5.56 個百分點，p99 正常點 4,708 → 5,714、段數 173 → 224。不能只靠覆蓋重疊 .866 就決定一起刪掉。|
|Part L|[追加表](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/L/REPORT.md#L89-L120) 已分開預登記和事後敏感度，與第三次審查的覆蓋率、兩支獨有命中及來源集中度相符，維持 FUSE_NO_GAIN。|
|PREFIX 入口|[run.sh](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/run.sh#L16-L25) 已加入 calib_fix.py，[F2-PREF 入口](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/run_f2pref.sh#L11-L31) 等待校準釋放 GPU 並分開驗收。乾淨環境缺步驟已有修正。收表另見 §2.2。|

### 3.2　配重能改變命中，尚不足以改選 Part V

[校準探索](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/CALIBRATION/REPORT.md#L11-L35) 使用已曝光的 11 條／9 組，W6 是 FP16 快取。下表全都保留 B0 原有的 001、419、780。

|策略|額外命中|命中總數|前綴 p99 正常超標點／段|
|---|---|---:|---:|
|B0|—|3|3,513／134|
|W6 單支|048、387、797、806|7|3,543／152|
|Z50，W6 權重 50%|387、806|5|3,644／143|
|Z25，W6 權重 75%|048、387、806|6|3,590／149|
|Z75，W6 權重 25%|—|3|3,640／136|
|R50，前綴分位數等權|387|4|3,482／149|
|ZR，KS 配重|—|3|3,623／133|
|RR，分位數加 KS 配重|—|3|3,663／157|

**解讀**　預定的 R50 對 Z50 少一件 806，正常超標點少 162、超標段卻多 6。Z25 比 Z50 另保住 048，但仍未保住 W6 原先找到的 797。這些新增都能由 W6 單支解釋。兩支皆漏、融合後才找到的 189 仍出現在其他感知組合中。現有證據支持保留不同分支和對照，不支持依這 11 條把 V 主臂改成 25:75。

**為何可靠度配重與固定 25% 很接近？** [公式](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/CALIBRATION/calibration.py#L58-L74) 為 `w₆ = 0.5 × r₆ / (r₀ + r₆)`，兩支可靠度一樣時，W6 天生只分得 25%。實測權重 .206–.262，ZR 和 Z75 有 **10/11 條連入選起點和順序都相同**。這次探索同時改變了中心權重和自適應幅度，適合用 Z75 作固定對照，單獨解釋自適應本身的貢獻。

**核對深度**　77 列的選窗合法性、命中和七臂報表已重算。B0、Z50 的 22 列與 E 的已存 AP、VUS、入選和正常負擔一致。由 E 儲存的單支窗均值、前綴尺度及權重可線性重建 Z50、Z25、Z75、ZR 共 44 列的候選排序，全部吻合。分位數轉換是非線性，缺少遠端 points.f64 時無法由窗均值還原 R50、RR。[manifest 程式](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/CALIBRATION/run.py#L248-L263) 只對 run.py 本身取 code_sha256，建議也記錄實際計算校準的 calibration.py、evalx.py 和資料身份。

## 4　計時、資源與執行順序

[成本試跑](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/COST.md#L5-L34) 確為最長五筆，原始 x 雜湊四種。計時 16,025.86 秒中，兩層不限位置 B0 讀出占 74.69%，L6 PCW＋OM-PERM 占 5.80%。後者未含同時擷取兩層輸出的邊際成本。56.1 分鐘是五筆之每筆中位數，含次要對照及共享主機影響。

[RUN.md](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/RUN.md#L52-L56) 以查詢窗數平方外推，但 [S7](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/s7_p1.py#L52-L60) 把參考數設成 `min(n,1500)`。[B0](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_X/A/xlib.py#L109-L137) 和 [OM-PERM](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/cost_trial.py#L103-L144) 都比較查詢窗與參考庫。450 條共 489,018 個編碼窗，其中 372 條的窗數不超過 1,500，而計時五筆都在上限之上。對超長序列用 n² 擬合會把較短序列的單位讀出成本估得偏低。

以五筆各階段總秒數除以對應總工作量，編碼與兩層 PCW 線性項約 6.35 小時。讀出以 n² 作工作量，合計約 **15.17 小時**；改用 `n × min(n,1500)` 則約 **26.83 小時**，仍在原來 15–30 小時規劃內。這是同一份計時推導出的兩種敏感度，沒有計入等待、固定開銷與官方標籤評估。建議依短、中、長序列實際 throughput 更新。單程序 .25 與 run directory 鎖無法單獨證明多程序合計 ≤.95，需另留主機層資源紀錄。

**建議順序**

1. 先確認 Part V 的實際啟動狀態，核對本機 store 與附錄雜湊。若已啟動，保留既有主機狀態和分數，確認自動進入標籤階段的時點。
2. 修正 p99、狀態機與報表完整性。核對 450 條基準後才做預登記的評估；已完成的評估則保留原始版本並明示更正。不要靠換權重解決評分錯誤。
3. 更正 PREFIX 兩條額外 E0 路徑，停用預設 compare。線上探索先釐清 donor 配額、首窗合法性、因果回退和發布時間，再依原計畫只在 E1／合成資料做機制驗證。

## 附錄　唯讀核對方式

在本 PR 的 stage12 目錄使用 Python 3.11 以上、NumPy 和 pandas。第一行只核對本次已提交的資料。第二行另需 zstd 和 [PERIOD release](https://github.com/kuo1234/time-series-research-discovery/blob/99489d73252ae99bd522935ffdf102a77baf8199/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/POINT_SCORES.md#L1-L11)，會從正式來源重建索引並比對，不解壓到磁碟。

```sh
python3 -B reviews/pr123_review4.py
python3 -B reviews/pr123_review4.py --release /path/to/s12_period_point_scores.tar.zst
```

本次執行第二行，輸出見 [pr123_review4_results.txt](pr123_review4_results.txt)。以下兩個入口供擁有對應檔案的計算主機唯讀核對。只需本次的 Python 腳本與 CSV 索引放在同一目錄，不開標籤、不呼叫模型。第一個讀 `<key>/B0.npy`，第二個讀 `<key>.npz` 的 ID 和 L12_B0，均要求 450 條完整相符；沒有在遠端執行。這兩項只驗 B0，其他臂、輸入及版本仍需保留 runner 原有的檢查。

```sh
python3 -B reviews/pr123_review4.py --check-store /path/to/S7/scores
python3 -B reviews/pr123_review4.py --check-scores /path/to/out/full/scores
```

本報告使用既有的官方指標值核對表格和差值，沒有從原始波形重跑官方評分器。時間外推、前綴預算可行性和 E1 門檻對照均屬審查補算，沒有改動預登記。
