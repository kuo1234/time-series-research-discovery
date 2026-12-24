# 原機實作單　同一批原圖，四種讀出

[總計畫](README.md) · [合成](SYNTH.md) · [評分](EVALUATION.md) · [交付](RETURN.md)

## 1　建立獨立工作目錄

舊程式分散在不同提交。以這份計畫的 PR commit 為規格，固定下表的程式版本。PR 分支不含所有原機 driver，請用原機舊 checkout 或從下列 SHA 取唯讀副本，保留原相對目錄和相依套件。不要把整個研究分支合進 PR。

|沿用|來源和改動位置|
|---|---|
|原圖、編碼及投影|`4841f6ea` 的 [predict.py](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/predict.py#L90-L158)、[scores.project](https://github.com/kuo1234/time-series-research-discovery/blob/4841f6ead653b90b6573fee5dd7906f076c95838/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/tri_validation/driver/scores.py#L87-L110)。覆用 [encode.py](../../../encode.py)、[signals.py](../../signals.py)、[multiscale.py](../../../multiscale.py) 對應的 full 路徑|
|平滑、警報、事件計數|`edfcc627` 的 [nf.py](https://github.com/kuo1234/time-series-research-discovery/blob/edfcc62793975e5aac13017b3f2fb9ee16e8c808/research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding/v3_readout/hl_cpu/either_empty/v3_orig/mp/neural_fusion/driver/nf.py#L121-L217)。取 `smooth / alarms_from / count / f1`，不載入融合模型|
|官方評分|[tsb_score.py](../tsb_score.py)、[指標設定](../protocol.json)、[原機準備](../u_final/RUN.md) A 節的 TSB checkout 與 `lab_check.py`。沿用資料與評分介面，替換方法登記、評估範圍及彙總權重|
|舊名冊與歷史核對|[前輪回傳包](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea)、[勘誤](../u_final/review/AUDIT.md)。只給準備與事後稽核端。前輪 N2、VLM 和 p7 的規格均不執行|

**請實作以下功能，檔名可等價替換。** `make_synth.py` 產生合成與私有答案，`prepare.py` 產匿名名冊和輸入，`readout.py` 計算四組，`predict.py` 只讀匿名輸入並封存，`evaluate.py` 在封存後讀標記，`aggregate.py` 產生配對統計與判決，`test_*.py`、`check_bundle.py` 驗證。保留實際命令、相依版本以及所有新程式。每次建立新 `WORK/{private,public,logs}`，工作檔與發布目錄分開。

## 2　不可變條件

1. 沿用完整序列去趨勢、min–max、原版 full 黑色折線圖。每次取 `x[s:s+240]`，`s=0,60,…≤T−240`。原窗數 `1+floor((T−240)/60)`。不把補尾視作新完整窗。T<240 為不支援的輸入，測例顯式拒絕，正式遇到時報缺件。圖為 240×240。原機先核對權重摘要及 renderer。固定 OpenCLIP ViT-B-16-plus-240、batch 16、FP32、關 TF32 和 autocast、推論模式。不得另做裁切或換預處理。
2. 末層 `ln_post` 後，去 CLS、未投影，原圖 `raw[W,225,896]`。按 row-major 還原成 `[W,15,15,896]`。四組共用同一物件或逐位相同的檔。舊五路、29 路點分或平滑曲線無法重建 token。只有來源、視窗順序、權重、渲染、dtype 和摘要都對得上才重用 token，否則只重編 full 一次。無需 V3 或其他層。
3. 取 `p,m,l,_ = signals.distances(raw,False)`。原 P 是每一空間位置跨窗的逐維下中位向量，再以查詢 patch 匹配所有位置的最近者。保留 N0 本來包含本窗的記憶庫。M、L 沿用原池化、調和聚合、平移一格、最後一格及非有限值處理。**不要順手修正索引。** 本輪只改 P，不改畫法、窗大小、有效時間、平滑或定位規則。
4. 計分前所有方法只能取得 full token 和必要的視窗座標。x 只給原圖程式及開標後的官方評估窗長，時間只作對齊和篩選參考。禁用值域殘差、斜率、FFT、週期、資料集、時間標籤、檔名、`tr_`、官方正常段、外部跨檔參考或任何擬合。新合成只作開發和檢驗，無梯度訓練。

## 3　選擇參考和計算距離

給定完整查詢窗起點 s。在同檔合法起點中取 `s ± 240m`，m 是正整數。遞增排序為 R，長度 n。按 60 步窗編號等價於同餘 mod 4 且排除自己。查詢和參考之間、各參考之間均不共用取樣區間，仍共享全檔前處理。允許剛好相接的窗，沒有額外空隙。機制測試的固定參考庫單獨見 [合成 §1](SYNTH.md)。

- n>16 用 `R[floor(t×(n−1)/15)]`，t=0…15，含首尾。n=3…16 全取。n<3 整窗三組回退原 P，無效處直接複製，禁止用零替代，保留這些檔和事件。報 0、1、2、3、4–16、>16 各檔占比。恰三窗仍可挑不同欄。
- 對查詢 q 及參考 r，以最後一維做 L2 單位化，epsilon＝1e−12。原向量非有限或全零須另記並查明。用 FP32 計算餘弦，裁到 [−1,1]。令 i、h 為垂直列號，j、k 為時間欄號，全採零起算。

~~~text
d_i(j,k;r) = 0.5 × (1 − max_h cosine(q[i,j], r[h,k]))
D(j,k;r)   = mean_i d_i(j,k;r)                   i,h ∈ 0…14
g(j,k;r)   = D(j,k;r)
c(j,k;r)   = mean_{u ∈ {−2,−1,+1,+2}} D(j+u,k+u;r)
~~~

1. 對每個 `j=2…12`，G 以 g，C 以 c。每個 r 在 `k=2…12` 找最低成本，平手取較小 k。左右四欄共用同一 r、k 與位移，不能各找最有利鄰居。
2. 依 `(成本, r 起點, k)` 升序取三個不同 r。G、C 分別取自己的三對，再用三個中央 `d_i(j,k;r)` 逐列算術平均得到 `P_new[i,j]`。C 只在選擇時排除中央，計分時只看中央。不要把挑選成本當輸出。
3. S 直接使用 C 選出的三對，固定 `k′=2+((k−2+5) mod 11)`，讀 `d_i(j,k′;r)`。保留原 k 和 k′。不重新選窗、不改查詢、不以分數決定偏移。此負對照也改變圖內位置，單獨勝 S 不能證明背景有效。
4. `P_test[i,j] = 0.5 × p[i,j] + 0.5 × P_new[i,j]`。欄 0、1、13、14 和回退窗保持 p。只做此一次混合。G 的中心距離本來傾向小，C 可能整體偏大，判斷依配對方向、排序及誤報，不看絕對均值。記錄各組分數分位數供診斷，禁止拿 U 估新映射。
5. 按查詢和參考分塊，共用每對窗的 d 與 D。只需保留各 j 在每窗的最小成本、k、中央列向量及對應的錯位列向量。分塊不得改可選集合或把塊當成新序列。N0 的跨窗中位數仍取同一檔全部窗。記錄真正執行時間、記憶體及回退比例。

## 4　回投和對照

下列為介面示意。原機可直接複用既有函式，在獨立輸出表存四條新鍵。舊 `scores.validate` 期待完整 29 名，且 V3 已使用 C，不能將本輪名稱塞回舊檔。

~~~python
p, m, large, _ = sg.distances(raw, False)
# grids maps N0 to p, and each other name to its mixed P in [W, 225].
for method, grid in grids.items():
    a = sg.vectors(grid, m, large, None, T, eu)["A"]
    a = np.ascontiguousarray(a, dtype="<f8")
    for direction in ("F", "Bi"):
        H = nf.smooth(a, direction)
        alarms = nf.alarms_from(H, a)
        seal(method, direction, a, H, alarms)
~~~

核對 `fuse(shifted(L),shifted(M),P_test)`、15×15 放大、每個時間點取垂直最高四分之一平均、重疊窗平均及 `align_anomaly_vector` 尾端規則。這些步驟和舊路徑順序要相同。保留未平滑 a 定位，H 用於排序和圈段。F 採 `ewm(span=max(1,T//100),adjust=True).mean()`，Bi 為正反 F 對齊平均。F 的平滑單向，全條去趨勢、縮放、記憶、回填、長度和門檻仍可見未來，**兩方向都是離線比較**。

末層 token 經全窗注意力，左右欄可能已含中央資訊。這項實驗只能說挑選公式跳過中央，不能聲稱模型完全看不到中央。若確認有訊號，之後可另立輸入遮罩對照。本輪不加入遮罩、額外位移、多庫、門檻搜尋或訓練。

## 5　原機測例和完整性

|測例|預期及失敗處理|
|---|---|
|人造 token 小矩陣與慢速逐項版本|同向量距離 0、正交 0.5、反向 1。改中央時，固定 r、k 的 c 不動，g 和中央距離可變。測例直接改 token，不能用重編影像代替。核對行列、同窗同 k、S 循環和邊欄|
|窗與排序|手列首中尾、互接、重疊、n=0/1/2/3/16/17、同成本、重複片段、切塊次序。每個入選窗合法且互異。回退與零混合時 N0 完全相同|
|共用編碼與重播|在開發集用舊 `scores.project(...,False)["A"]` 與新 N0 比。相同輸入、相同精度的零混合要逐位相同。分塊對慢版絕對差 ≤1e−6 且選中索引一致。近平手有差須鎖定同一運算順序後重驗。多機先用相同無標記開發樣本對齊，警報、峰和入選索引須一致|
|時間與定位|首點、末點、常數分數、最高平手、只差一格的單點、窗尾餘數 1/59、長短相連、隔一個正常點。重播 H、嚴格大於門檻、半開段、峰和遮罩。原版已知的末格處理另計，不掩蓋新非有限值|
|防洩漏與評分|打亂封存外的標記、來源及檔名，預測摘要不動。驗證單類、空警報、一對多、多對一、等量 K=0、刪來源、重抽重複群、群大小不同下兩種權重、U 子集一致。檢查器刻意刪一鍵或改一個摘要時必須失敗|

每項記錄實際參數、預期、觀察、誤差、狀態。舊版 M/L 移位末格的規定處理可保留，所有最終點分和 H 必須有限。技術錯誤不得視為整窗回退。正式失敗時保存原輸出和新版本，按 [回傳規格](RETURN.md) 標為缺件。
