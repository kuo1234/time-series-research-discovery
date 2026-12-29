# N0 的實作與證據來源

本頁為[論文](MANUSCRIPT.md)的方法補充與稽核紀錄，對應[證據索引](EVIDENCE.md)的 E2c。表中的實作設定用來辨認版本，不產生新的成績。

## 哪一個 ViT4TS？

本文把 **N0** 限定為本研究在 TSB-AD-U 上封存的全景視窗重播分數。其主要技術依據為 He、Alnegheimish 與 Reimherr 的 [AAAI 論文，pp. 21692–21694](https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280) 及[作者早期釋出程式](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa/src)。論文、同一研究的[預印本 v2 附錄](https://arxiv.org/pdf/2506.06836v2)與不同版程式的細節並不完全相同。

|依據|時間窗與步長|影像與骨幹|可據以判斷的事|
|---|---|---|---|
|AAAI 正文與預印本附錄|正文設步長為窗長四分之一向下取整。附錄第 13 頁比較設定列出 224、56。|正文將窗長與圖寬對齊。附錄第 10 頁列出 OpenCLIP ViT-B/16、LAION-400M。|可追溯方法動機、兩種參考策略及比較協議。缺乏逐檔紀錄時，無法由描述判定所有表格實際採用的設定。|
|作者早期版 `0be0fc5`|命令列預設 240、60|240 × 240，ViT-B-16-plus-240，`laion400m_e31`|本地 N0 對照的實作依據。見[繪圖入口](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L266-L305)及[視覺模型](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py#L61-L92)。|
|作者後期版 `8ab8c16`|[類別預設](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/vit4ts.py#L74-L90)為 224、56。[實驗入口](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/run_experiment.py#L80-L102)明訂窗長 240，步長 60。|兩個入口均為 224 × 224，ViT-B-16，[OpenAI 權重](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/models/clip_vision.py#L80-L93)。|時間點數與圖寬是兩個參數。後期設定沒有另行跑分，不能以 N0 的數字代填。|
|本稿 N0|240、60，僅完整窗|240 × 240，15 × 15 個圖塊，視覺權重摘要見下文|可比較同檔封存輸出。只有實際通過的檔案與版本核對才主張一致。|

## 從圖像到分數

下表按執行順序列出借鑑、相符之處與差異。舊版腳本的檔名與物件名稱沿用該提交。表內的 M2 只說明比較設計，效果須另查配對表。

|步驟|作者方法或公開實作|N0 實際做法|M2 或本文評估的改動|
|---|---|---|---|
|輸入與圖像|早期 [preprocess](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L175-L205) 逐檔去線性趨勢、縮放，固定縱軸。[draw_image](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py#L115-L153) 寫入記憶體中的 PNG，再轉 RGB 張量。|使用清理後的輸入，整檔去趨勢與縮放，極差為零時取零。重用 Matplotlib 畫布與折線，直接取 Agg 的 RGB 通道除以 255。線寬 1、星號標記 0.1、縱軸 [0,1]。幾何與樣式相近，沒有逐像素等價證據。|灰階線段距離光柵化、固定外框及多個窗長。不能由 N0 → M2 單獨估計尺度的因果效果。|
|編碼|早期版從 OpenCLIP 取圖塊向量。|依權重鍵重建視覺前向，取末層 `ln_post` 後向量，去除類別向量，不投影至文字空間。FP32、批次 16、停用 TF32。|M2 用原生圖塊輸出，另行白化。執行環境及精度差異須保留。|
|空間尺度與記憶|[圖內池化](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py#L33-L57)取單格、2 × 2、3 × 3。主版本先建中位數參考圖。|全檔視窗均進入各尺度的記憶，包括自身與重疊窗。逐位置、逐維取下中位數。L2 正規化後，在同尺度的全部記憶位置找最大餘弦相似度，以 (1−相似度)/2 計距。|M2 的白化仍看全檔，同尺度匹配才排除時間重疊。每參考窗各取最佳位置後，平均距離最小的三成。此處借鑑圖塊互評與排除平凡匹配，改變了聚合順序與參考範圍。|
|回投與融合|正文用調和平均概述多尺度融合。早期版對兩個池化尺度各自做[調和回投](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L22-L59)，[三張圖再取算術平均](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L66-L85)。|保留早期索引行為，先零起算回投，再將兩張池化圖各平移一個攤平格，單格圖不移。三圖平均後才處理非有限值。|M2 直接讀末層單格，不經此池化回投。跨窗長的權重對照應看 Equal。|
|降為時間軸|正文寫跨列 `q=0.25` 分位數。早期[程式](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L284-L337)在各窗先平均每欄最高四分之一，再平均重疊窗。|沿用程式語義。先雙線性放大到 240 × 240，再逐欄取最高 60 個像素平均。排序選取與 `topk` 的和可能有浮點差異。|M2 在圖塊欄取最高 4 列後才沿時間內插。兩個「平均」的空間解析度與順序不同。|
|末端|早期[對齊函式](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L133-L181)先內插至已覆蓋長度，未滿窗尾端以末兩點斜率外推。|呼叫上述固定摘要的函式。餘段沒有額外編碼。|M2 另納入貼齊末端的完整窗。尾端有無觀察是另一個差別。|
|平滑、門檻與 F1|[早期評估器](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L48-L102)預設前向指數平滑，跨度為 `max(1,int(0.01T))`。用常態上尾門檻及嚴格大於，輸出閉區間。[作者程式版全相交 F1](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L291-L318)逐對計真陽性。|原分不帶門檻。重播時將閉區間 [a,b] 對應到 [a,b+1)。式 (16) 允許同一事件或框貢獻多對。|兩法共同施用 Bi 或 CAP240。固定 α 與來源內三點擇優分列。來源等權、一對一、精確峰命中及原生 VUS-PR 是本稿評估設計。不得把 Bi 報為作者預設。|

**為何須列明 F1 的版本？** [He 等人預印本 v2 第 11 頁](https://arxiv.org/pdf/2506.06836v2#page=11)按至少命中一次的預測框索引 j 去重。固定相交關係時，每個命中框只貢獻一次 TP。[作者程式 L304–315](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L304-L315) 將每個預測框的 `overlap_count` 加入 TP。兩者都將純空框計入 FP、完全未覆蓋的事件計入 FN。式 (17) 則限制框與事件各用一次，未配對的兩側即使有相交也會計入 FP 或 FN。表 III 採作者程式版全相交 F1，表 D.1 另列最大一對一 F1。預印本的公式只作定義比較。

**索引為何不能稱為「晚一個時間點」？** 早期遮罩的圖塊編號從 0 開始，回投卻在輸出位置 `i` 查詢 `i+1` 的成員。這改變的是池化鄰域到攤平格的地址。每列最右格會跨到下一列，最後一格沒有成員，兩張池化圖在該格產生非有限值，三圖融合後該格歸零。這項差異在上採樣、欄聚合與重疊窗平均之前發生，不能用整條時間軸平移一點替代。N0 保留此行為。零起算的修正版是另一個干預，不得拿它的結果覆寫 N0。

## 封存的連接方式

1. [U350 預測封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea)的 `freeze.json` 指向 `4841f6ea`。`checks.json` 內 `encode.tri_driver_code` 記錄實際檔案摘要。依序查[繪圖與排程](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/predict.py#L90-L123)、[權重與編碼](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/encode.py#L51-L87)、[A 分數出口](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/scores.py#L87-L113)、[平移及融合](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/signals.py#L34-L78)和[中位數、配對與拼接](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/multiscale.py#L9-L112)。`A` 取全景路徑，與另一路分帶視圖無關。
2. [歷史重播 T01](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev-v1-b5736f43) 的 `b0_rescore_v1/code/prep.py` 讀取 `A` 至 `raw["N0"]`。`SEAL_pred.json` 記載輸入比對及 Bi 曲線與警報的逐位一致檢查。此處的一致性以本地歷史輸出為對象。
3. [CPU 補查 E2](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1) 的 `freeze.json` 記載同一份 T01 預測清單摘要。`protocol.json` 指定 N0 的原分欄位為 `H__N0__none`。`code/replay.py` 分別以 T01、U 與 T02 驗證原分、前向或雙向平滑與限幅平滑。表 III 保留 E2 本批區間。分組圖的配對區間另取第二批。
4. `checks.json` 的視覺權重 SHA-256 為 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`，與 `encode.py` 的要求相同。評估器 SHA-256 為 `1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae`，對得上早期釋出檔及 E2 的要求。核對評估器檔案無從證明所有原始圖像、權重載入後的運算及逐點分數完全一致。

[封存核對程式](check_provenance.py)驗證上述歷史清單、欄位、摘要及路徑。原始碼內容另依固定提交逐一核對。指令見[證據索引](EVIDENCE.md)。

## 審查可下的結論

本文能回答的是固定本研究的檔案、排名程式、平滑和計分規則後，兩組已封存分數的相對表現。論文表列資料、作者早期實作、後期類別與實驗入口不可任意混用。如欲驗證不同版本的絕對等價性，仍需在相同輸入、權重、圖像、精度及計分條件下逐步比對中間輸出。此處沒有將這項待驗條件當成結論。
