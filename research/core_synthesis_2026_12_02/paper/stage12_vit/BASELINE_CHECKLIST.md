# 審查 #2　ViT4TS、N0 與 M2 的逐層可比性核對表

[實作依據](BASELINE_PROVENANCE.md) · [E1a、E2a、E2c](EVIDENCE.md) · [v3.5 論文 §IV-D、表 III](MANUSCRIPT.md)

表 III 支持本地 N0 與 M2 的同檔比較。**尚未建立作者早期程式與 N0 的端到端數值等價。** 同一時間窗可以畫成不同寬度的圖，重播相同的警報也無法反推像素相同。後期版和 M2 有已知設計差異，須保留自己的設定和結果。

## 版本與路徑

|下文代號|固定版本與讀法|本次核對依據|
|---|---|---|
|早|[作者 `0be0fc5` 的 src](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa/src)，視覺路徑|`preprocessing/` 下的繪圖與資料處理、`models/` 下的模型與推論、`evaluation/` 下的評估。核對指定版本檔案與實際函式參數。|
|後|[作者 `8ab8c16` 的 src](https://github.com/ZLHe0/VLM4TS/tree/8ab8c16414eb2c1a861dfc3e76f458180035a879/src)，`run_experiment.py` 的 ViT 路徑|另核 `models/vit4ts.py` 類別預設。`model_utils.py` 與 `clip_vision.py` 在 `models/`，`preprocess.py` 與 `data_utils.py` 在 `preprocessing/`。|
|N0|[本地 `4841f6e`](https://github.com/kuo1234/time-series-research-discovery/tree/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig) 的 `encode.py`、`mp/` 及 `mp/tri_validation/driver/`|[U 封存](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea) 的 `checks.json → encode.tri_driver_code` 與本頁引用的五支本地程式摘要相符。只取全景 A。|
|M2|[E1 開發包及同一發行的補件](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev2-c309fbe4) `run350/`，下文 Python 檔均在 `code/`|`autofocus_dev2_c309fbe4.zip` 加 `autofocus_dev2_seal_supplement.zip` 中的 `frame.npy` 與 `roster0.csv`。合併核對 `SEAL.sha256` 所列 16 檔，清單摘要 `c309fbe4…`。檢查程式與外框資產，未重新產生圖像。|
|共同評估|[T01](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-autofocus-dev-v1-b5736f43) 的 `autofocus_dev_v1/b0_rescore_v1/` 和 [E2 CPU](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-m2-n0-cpu-v1) 的 `code/`|`prep.py:60–68`、`SEAL_pred.json`、E2 的 `freeze.json` 與 `protocol.json` 串接全景 A、N0 及 `H__N0__none`。M2 取 E1 的 `AF`。|

已勾選表示讀過指定原始碼或核對封存紀錄。空格留給原機持有者核實實際輸出。只在有可追溯證據時勾選，缺件記「未驗」，設計已改記「不同設計」。請保留版本、匿名檔鍵、是否實測、核對欄位和證據位置。無須為了勾選而重跑模型。

## 逐層檢查

### 1　輸入、時間順序與清理

- [x] **早** `preprocess.py:168–188,295–304` 依 CSV 列序讀 `value`，預設使用樣本序號。**後** `run_experiment.py:129–157`、`data_utils.py:8–33`、`vit4ts.py:149–169` 先依 `timestamp` 排序，再以樣本序號繪圖。兩版在上述預設下均對整檔去線性趨勢、縮放至單位區間，零極差取零，見早 `preprocess.py:20–49`、後 `preprocess.py:13–42`。
- [x] **N0** `encode.py:24–27`、`predict.py:148–153` 用整檔去趨勢與縮放。**M2** `eng.py:41–52`、`af350.py:73` 先 `dropna`，取首欄再處理。E2 `replay.py:18–27,43–48` 與 `roster.csv` 可查清理後長度、輸入及標記摘要。E2 的名冊無法證明兩版作者程式有相同列序。
- [ ] **待驗**　各版本記原長、保留長度、有序列索引摘要、排序及重複時間戳處置、輸入值與去趨勢後向量摘要。原機先核同一檔案映射，列序不同時停止逐點等價判讀。

### 2　窗長、步長與起點

- [x] **早** `preprocess.py:193–206,266–270`、`draw_image.py:241–242`，預設 240 點、步長 60，僅完整窗。**後** `vit4ts.py:74–88,166–189` 預設 224、56，[實驗入口](https://github.com/ZLHe0/VLM4TS/blob/8ab8c16414eb2c1a861dfc3e76f458180035a879/src/run_experiment.py#L78-L88) 指定 240、60，`preprocess.py:192–215` 保留完整窗。
- [x] **N0** `predict.py:71–73,90–103` 使用 240、60。**M2** `run.sh:7–10`、`official.py:10–17`、`eng.py:55–59`、`af350.py:66–81` 使用 60、60 與 240、60，長度至少 2,640 時另有 480、120。每尺度補貼尾完整窗。30 點與步長參數 0 的路徑供對照使用。
- [ ] **待驗**　每檔每尺度的窗數、首末起點、起點列表摘要、尾餘長、逐點覆蓋次數摘要。後期版分列類別預設與驅動程式實參，不將兩者合併。

### 3　像素與模型實收張量

- [x] **早** `draw_image.py:111–155`、`preprocess.py:301–304`，240 × 240，Matplotlib 折線經 PNG、RGB 轉張量。**後** `vit4ts.py:166–189`、`preprocess.py:100–131`，同樣經 PNG 與 RGB，預設及實驗入口均為 224 × 224。入口的 240 是時間點數。
- [x] **N0** `predict.py:90–118` 重用畫布，直接從 Agg 讀 RGB、除以 255。**M2** `eng.py:65–99`、`af350.py:19–24` 用線段距離繪製 240 × 240 灰階、疊固定外框、擴成三通道。兩者繪圖器不同。
- [ ] **待驗**　記圖像順序、尺寸、色序、資料型別、畫布與外框設定、正規化前後張量摘要。同形狀且同窗時，由原機回報不等像素數、最大絕對差、首個差異所在步驟。禁止先縮放至同寬再宣稱原圖相同。

### 4　視覺權重、執行精度與 token

- [x] **早** `vision_inference_subproc.py:19–24`、`clip_vision.py:61–94,127–144` 使用 ViT-B-16-plus-240 與 `laion400m_e31`。**後** `vit4ts.py:74–88,110–112`、`clip_vision.py:61–94,128–144` 使用 ViT-B-16 與 OpenAI 權重。兩者取圖塊輸出，原生網格分別為 15 × 15 與 14 × 14。
- [x] **N0** `encode.py:51–86`、`predict.py:110–118,133–134`，依視覺權重重建前向，去掉 CLS，取 `ln_post` 後未投影的 225 × 896 token。U 收據記 FP32、TF32 關閉，權重摘要見[稽核紀錄](BASELINE_PROVENANCE.md)。**M2** `eng.py:13–32`、`af350.py:19–24`，GPU 路徑由外部 `CLIP_AD` 建模，使用 `encode_image(im)[1]`、FP16 自動混合精度與半精度快取。CPU 備援程式中的模型名無法證明 GPU 實際載入的權重。
- [ ] **待驗**　逐版本記視覺參數摘要與權重來源、實際 OpenCLIP 版本、硬體、資料型別、TF32 與自動混合精度設定、token 層位與形狀。比較同層同形狀的逐窗摘要、最大誤差與非有限值數。無須傳送權重或完整特徵。

### 5　空間池化、參考集合與比對

- [x] **早** `clip_vision.py:33–57`、`model_utils.py:90–112,138–178`。**後** `clip_vision.py:33–57`、`model_utils.py:75–95,121–176`。除單格外，以步長一格平均池化 2 × 2、3 × 3。各尺度先做跨窗逐位置逐維中位數，再與該尺度參考圖的空間位置比對。
- [x] **N0** `signals.py:45–60`、`multiscale.py:9–48`，保留上述尺度與查詢窗，偶數時取較低中位數，計算半餘弦距離。**M2** `af350.py:28–60`，只取原生格，白化含查詢，匹配時才屏蔽時間重疊。每個參考窗取最佳位置，再平均最近三成合法窗。此處未執行白化樣本干預。
- [ ] **待驗**　提供各尺度的池化索引與張量摘要、參考成員有序摘要、有效參考數、距離圖形狀和摘要。相同策略才逐元素比對，先區分池化、記憶建立及距離這三個可能分歧處。

### 6　圖塊回投與融合

- [x] **早** `model_utils.py:16–28,43–59`、`vision_inference_subproc.py:69–85`。**後** `model_utils.py:11–41`、`vit4ts.py:313–345`。遮罩零起算，池化圖在攤平格 i 查 i+1 的成員，調和回投後才把三張圖算術平均並處理非有限值。單格不平移。
- [x] **N0** `signals.py:34–49,67–77` 先零起算回投，取下一個攤平格，末格留非有限值，融合後歸零。**M2** `af350.py:52–60`、`readout.py:6–9` 使用原生距離圖，省去池化回投。跨列的地址改變不能直接譯成延後一個時間點。
- [ ] **待驗**　各路回投前後摘要、無成員格數、列末與最後一格的處理、融合前後非有限遮罩及分數差。另立索引修正版時不得覆蓋 N0。

### 7　降為時間軸、拼接與尾端

- [x] **早** `model_utils.py:266–340`、`evaluation.py:136–146`、`evaluation_utils.py:133–180`。**後** `vit4ts.py:203–209,341–361`、`model_utils.py:180–253,384–430`。各窗先放大，再逐欄平均最高四分之一。**後期實驗入口有兩個步長**，224 像素寬的分數圖每隔 56 欄拼接，240 點輸入每隔 60 點取窗。先將拼接結果內插至時間窗覆蓋的長度，再按末兩點斜率外推未覆蓋的尾段。早期 240 像素與 240 點的步長數值一致。
- [x] **N0** `multiscale.py:87–112`，雙線性放大、每欄取最高 60 個值平均、重疊平均後呼叫早期對齊函式。**M2** `readout.py:6–30`、`official.py:26–32`，先取每欄最高 4 個圖塊列平均，再按欄中心內插、重疊平均及跨窗長加權。末端有貼尾完整窗。
- [ ] **待驗**　記每窗欄向量、拼接長度、覆蓋長度、對齊後長度、尾端處理方式與原分摘要。按原機實際窗數驗證後期入口的 `224 + 56(n−1)` 至 `240 + 60(n−1)` 映射。分別回報覆蓋段與外推段的誤差。

### 8　平滑、警報與評分

- [x] **早** `evaluation.py:136–146`、`evaluation_utils.py:5–12,48–102,347–361`。**後** `run_experiment.py:150–181,234–235`、`vit4ts.py:234–246`、`model_utils.py:256–262,301–353`。兩版視覺評估預設向前指數平滑，以全檔平均、標準差和常態上尾門檻取嚴格超過的連續段。以函式實參為準。
- [x] **計數口徑**　[預印本 v2 p. 11](https://arxiv.org/pdf/2506.06836v2#page=11) 以命中預測框數計 TP。[早期程式](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L304-L315) 累加相交對數，對應作者程式版全相交 F1。最大一對一 F1 另列。見[定義回歸檢查](check_metrics.py)。
- [x] **N0、M2** 同用 E2 `base.py:18–27,38–48`、`replay.py:45–62`。原分用於主要排名。前向 F、正反向平均 Bi、跨度上限 240 的 CAP240 分開，固定 α 和依來源擇優也分開。N0 的歷史自比對不能當成作者版與本地的外部等價證明。
- [ ] **待驗**　同一操作點逐檔記原分及平滑向量摘要、跨度、方向、實際門檻、同分處置、警報數、警報遮罩與區間集合摘要、TP／FP／FN、原生版本及有效性旗標。先核閉區間轉半開區間所含樣本相同，再比較固定操作點與擇優結果。

## 原機最小回條

只需在原機有現成證據且需要等價主張時提供。每列用 `version, entry, file_key, scale, step_name, dtype, shape, ordered_digest, reference, compared_count, mismatch_count, max_abs_error, nonfinite_count, status`，另附一次性的輸入順序、環境及數值容差規格。結構或順序不同時不算逐元素誤差。需採容差的比較先依精度與用途固定門檻，再看結果。位元相等、容差內相符、不同設計、未驗四種結論分列。對外只需各步的匿名核對摘要及首處差異，私有鍵、原序列、圖像、權重與完整向量留在原機。
