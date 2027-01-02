# 給 PAPER11 和神經融合加上 TSB-AD 評分

> **最終審查已完成**　[兩表 D 通過、C 未達標，保留純 ViT 並停止固定區間選峰實驗](u_final/review/README.md) · [封存、官方九項與方法限制](u_final/review/AUDIT.md)。下方保留原計畫與歷史紀錄。

> **TSB-AD-U 最後一輪**　[進入 VLM 的判準](u_final/README.md) · [原機工作單](u_final/RUN.md) · [CPU 定位上限](u_final/CEILING.md) · [ZIP 回傳](u_final/RETURN.md)

> **後續主基準採 TSB-AD-U**　[350 條正式比較、279 條重疊檢查與轉入 VLM 選峰的停止點](U_STOP.md)。下方保留歷次實驗的原始規格與結果。

[PR #123](https://github.com/kuo1234/time-series-research-discovery/pull/123) · [原機工作單和 ZIP](RUN.md) · [機器可讀規格](protocol.json) · [逐條評分](tsb_score.py) · [原機測例](lab_check.py)

> **補測已完成**　[逐方法審查與結論](review/README.md) · [資料完整性與方法限制](review/AUDIT.md) · [原機數據摘錄](review/evidence/)

**保留 ViT4TS 釋出版事件 F1-max 作原論文比較，新增 TSB-AD 官方九項指標，優先看 VUS-PR。** 每個方法還要用三檔實際警報評分。這能分辨「排序有改善」、「門檻合適」與「區間剛好碰到真事件」三種情形。所有運算交原機。舊成績不變。下列為原測試規格。

## 哪些要補測

|範圍|必測內容|結論適用範圍|
|---|---|---|
|[PAPER11](../paper11_benchmark/README.md)|沿用 [Table 1 的 11 組](../paper11_benchmark/datasets.csv)、492 條，包括已曝光條目、4 組合成及 4 條純正常。按原 key，不以重複內容去重|基準比較。主表全 11 組，另列非合成七組與合成四組|
|[神經融合正式回傳](../neural_fusion/review/README.md)|S10、S11、S12 各 576 條，逐批及合併 S。CLOSE3 的 672 條、Q4 的 544 條各自列壓力測試|已開標的補充分析。CLOSE3 按 gap 分表，Q4 按既有條件分表|
|後續驗證|沿用相同規格。R_NF 取得合格名冊才執行，目前列 `NOT_RUN`|沒有未見真實資料結果時，不能把前兩列描述成未見真實泛化|

本次引入 TSB-AD **評估方法**，沒有加入 TSB-AD-U／M 資料集、訓練來源或新偵測器。這份增補不改[已登記的主要假說](../neural_fusion/protocol.json)、[驗收門檻](../neural_fusion/EVALUATION.md)或已封存預測。禁用這次結果重選權重、種子、方向、平滑、閾值及定位器。模型繼續只讀 ViT 分數。

每批必測原 A（N0／ORIG）、A＋B（N1／X）、tri_v2（V2／FULL）和 N2–N7。前三者各一版，神經臂各列 26011–26015，26011 為原指定版本。每版都跑 F 與 Bi。既有消融、安靜模式或換峰若另報，標明其母臂及實際可用的檔位，分表呈現。沒有逐點輸出的論文刊載值不代填 TSB-AD。

## 同一條序列要交哪些成績

釘選 [TSB-AD 1.5 程式碼 2d7471eb](https://github.com/TheDatumOrg/TSB-AD/tree/2d7471eb05d94061bdb5ffbbc38741201124e9e9)。沿用[單變量評估流程](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/benchmark_exp/Run_Detector_U.py#L55-L88)、[兩個官方入口](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/metrics.py)和[指標實作](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py)。評分單位是單條完整序列。有連續輸出的方法每個方向保留一條偵測分數 H。所有方法每方向各有三份二元警報遮罩。

|分表|必交欄位|讀法|
|---|---|---|
|`rank`，每方向一次|**VUS-PR**、VUS-ROC、AUC-PR、AUC-ROC|用連續 H 比較。VUS 掃過多種時間容忍窗。AUC-PR 依官方 `average_precision_score`，即 AP，逐點評估、不擴張標籤|
|`oracle`，每方向一次|Standard-F1、PA-F1、Event-based-F1、R-based-F1、Affiliation-F|同一次 `get_metrics(H, y, slidingWindow=w, pred=None, version="opt", thre=250)` 的其餘五項。各自依該條真值搜尋門檻，僅描述分數可達表現|
|`fixed`，每方向逐檔|上述五項 F，加 VUS-Recall、VUS-Precision、VUS-F|`get_metrics_pred(score, y, pred, slidingWindow=w)`。`pred` 用該方法實際最終區間的聯集。固定 α＝0.1 先報，0.01、0.001 各自完整列出。VUS-F 為官方逐窗 F 平均，與 VUS-PR 分欄|

五項 F 的意義如下。

- **Standard-F1** 計逐點 F1，直接反映預測區間內的錯點與漏點。
- **PA-F1** 依真值把命中部分延伸到同一事件內。單靠這個分數不能證明邊界準確。
- **Event-based-F1** 結合逐點精確率和事件召回率。與釋出版逐對相交計 TP 的 F1-max 分開呈現。
- **R-based-F1** 考量區間的存在、重疊和拆碎情形。**Affiliation-F** 以事件附近的相對距離評估精確率與召回率。兩者都不能代替精確標峰。

舊 [Stage 4 入口](../../../../../../../../../stage4/harness/s4_metrics.py)使用 `mean + 3σ` 產生 `pred`。本輪保留其 AP 定義和取窗方式，五項 F 明確分成官方真值選檔與現有三檔警報。不得將 Stage 4 舊固定檔混入本表。原論文評分照舊，PA 的調整只在該指標內部使用。

## 哪些方法可直接比較

|方法|`rank` 和 `oracle` 使用的 H|`fixed` 使用的警報|
|---|---|---|
|原 A|`s(A)`|原 A 的當檔區間|
|A＋B|`Z(s(A)) + Z(s(B))`|X 的當檔區間|
|N2–N7|`s(float64(d))`，d 是偵測頭輸出|同模型、方向和檔位的警報|
|tri_v2 FULL|逐欄 `NA / NO_CURVE`|使用保留、縮邊、補段和拆分之後的最終遮罩，完整比較八項|
|同一區間只換 N7 的峰|沿用母臂適用性和成績|逐點相同，所有固定檔指標都應相同。另看短事件標中|

`s` 直接呼叫凍結版 `nf.smooth`。F 是原單向 EWMA，Bi 是同一原始分數正反向平滑後對齊平均。沿用原 `nf.Z`。全長對齊，禁用額外平滑、偏移、裁掉邊緣或以定位頭 `p` 當 `d`。雙向可見未來，只作離線對照。

**FULL 對 X 做了依門檻變化的區間操作，沒有最終連續 H。** 以 X 的 VUS-PR 代表 FULL 會把兩者的差異抹去。禁用二元遮罩、三檔投票、峰高或線性插值冒充連續分數。比較 FULL 時先看相同方向與 α 的 Standard-F1、R-based-F1、VUS-F，再核對作者 F1、FP、FN、正常時間與短事件。若要主張「VUS-PR 贏 FULL」，需先有可獨立驗證的連續輸出方法，這輪不作該主張。

## 評分與驗收

1. **取窗一次。** 用與封存輸入 SHA 相同的原始一維序列，呼叫 [`find_length_rank(x.reshape(-1,1), rank=1)`](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/utils/slidingWindows.py#L7-L53)。所有方法、種子、方向共用 w。它只決定 VUS 評估範圍，不能回饋偵測器。照官方保留回傳 125 的情況，不能把所有 125 都當成失敗。禁止用影像窗 240、事件寬度、模型輸出或套件預設 100 代替。
2. **核對座標。** y 和 pred 為長度 T 的有號 0／1 整數，H 為同長有限 float64，值愈大愈異常。時間零起算、區間 `[a,b)`。不串接序列，不加前後填充。固定檔完全使用已封存的遮罩。原機應驗起點、末點、單點、全空及相鄰事件。釘選版 [`_get_events`](https://github.com/TheDatumOrg/TSB-AD/blob/2d7471eb05d94061bdb5ffbbc38741201124e9e9/TSB_AD/evaluation/basic_metrics.py#L309-L360) 在事件延伸至尾端時寫入 `tim-1`，可能漏計最後一點。另列首尾陽性條數和差異案例，保留官方輸出。精確事件檢核仍用本專案原座標。
3. **保留母數。** TSB 彙總統一限同時含正負點的序列。PAPER11 名冊 492 條，4 條全正常另列 `NO_POSITIVE`。全異常列 `NO_NEGATIVE`。即使函式可回傳慣例值也不混入兩類齊備的平均。全部序列仍進原制 F1、正常觸發、事件外點、FP／FN 表。空警報仍評分，官方有限零照收。若空警報使 VUS-Precision 或 Affiliation-F 無定義，僅該格記 `UNDEFINED`，另列空警報數及全漏數。常數 H 不加擾動。錯檔、非有限輸入或執行例外須追查並標 `ERROR`，不得整列補零。
4. **先逐條，再等群。** 各模式、指標、α、方向、種子分開。逐組對有效序列等權平均，再對組等權平均。另列全體有效序列等權，便於對照 TSB-AD 常用的逐序列平均。S 合併三批後按四背景，CLOSE3 按背景，Q4 單群。每格交總數、雙類條數、有效數、各缺值原因和共同比較數。無有效群留 NA 並標缺群，不能少算一群仍稱全 11 組。
5. **成對比較。** 同一指標、模式、方向和檔位，逐條對齊雙方共同有效的 key，再按上列方式平均差。神經臂彼此比較時配對相同 seed，每個 seed 各自對同一固定基準。略過自比和沒有 H 的排序比較。各臂對 N0、N1，固定檔再對 V2。另列各臂 Bi 減 F、N6 Bi 對 N0 F。不得用不同分母的兩個總平均相減。若有效樣本隨空警報而變，須並列全漏率和固定檔 Standard-F1，不單靠刪去空警報後的平均判勝。
6. **穩定性。** 對 VUS-PR 及固定 0.1 的 Standard-F1、R-based-F1、VUS-F，回報逐群差、勝平負、刪一群最小差、群配對 95% 區間和五種子方向。依 [PAPER11](../paper11_benchmark/RUN.md) 用 PCG64 4218402 重抽 11 群 10,000 次，S 枚舉四背景，另依[訂正說明](../neural_fusion/review/AUDIT.md)用 4219401 分層重抽 10,000 次整對，這裡重算逐條指標的群平均，無須重選 α。不可把種子當獨立資料。CLOSE3／Q4 保留共享 block，僅描述。缺漏未釐清或區間跨零，不能宣稱穩定提升。

### 結論要回答的問題

|看到的結果|接著要核對的證據|
|---|---|
|VUS-PR 上升，AP 下降|時間容忍可能掩蓋點位偏差。查單點、2–60 點逐件覆蓋、精確標中及原有命中得失|
|`oracle` 好、`fixed` 差|檢查實際三檔的 FP、FN、警報外伸的正常點數和全漏率。不可用真值搜尋的門檻部署|
|作者 F1 上升，Standard-F1 或 R-based-F1 下降|查重複 TP、一對一 F1、錯切長事件、密集事件合併和正常點誤報|
|FULL 換峰後固定檔改變|先查輸出遮罩、座標和評分輸入是否變動，暫停將差異歸因於定位|

上述分表均屬補充證據。原作者 F1、風險、覆蓋和標峰各照既有規則下結論。不要從九項挑一個勝出的指標改寫原判決。
