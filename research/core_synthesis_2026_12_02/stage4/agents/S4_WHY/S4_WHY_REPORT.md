# S4_WHY：為何移植技術在 ViT4TS 上多成負結果？

**範圍：**只讀 Stage 4 既有結果與公開論文；DEV-A 標籤統計只用於既有已評估的 DEV-A 序列；不讀 DEV-B 標籤、不跑新模型、不做新 encode、不用 GPU。  
**分析單位：**以 `dev_split_v1.csv` 作唯一 split 篩選來源；主要效應在 source `group_id` 內先平均，再對 group 等權。  
**交付：**本報告、前提矩陣 CSV、CPU/pandas 分析程式與逐組／分層 CSV 均位於本目錄。

## 摘要

### 【事實】

1. ViT4TS 在此 Stage 4 契約中，是**每條測試序列各自做無標籤、轉導式自參照**：240 點重疊視窗（stride 60）畫成折線圖，使用凍結 CLIP layer-12 patch tokens，在同序列視窗間檢索；PCW 又以該序列的 tokens 估位置均值與共用收縮協方差。這不是固定乾淨正常訓練庫，也不是互相獨立的影像測試批次。
2. E20 的 DEV-A 289 條／222 組中，group-mean `PCW-k3 − RAW-k3` 為 **−0.047**，95% group-bootstrap CI **[−0.071, −0.023]**。依 E20 分層：MULTI 194 條／185 組為 **−0.085 [−0.108, −0.062]**；UCR 75 條／18 組為 **+0.226 [+0.154, +0.306]**。族群方向不同。
3. 同一批 E20 資料中，`PCW-x30 − PCW-k3` 全體為 **+0.073 [+0.050, +0.096]**、MULTI **+0.091 [+0.067, +0.117]**、UCR **−0.086 [−0.148, −0.036]**。而 `PCW-x30 − RAW-x30` 全體 **+0.007 [−0.013, +0.027]**、MULTI **−0.024 [−0.040, −0.008]**、UCR **+0.258 [+0.175, +0.351]**。因此不能將 x30 或 PCW 描述成普遍增益。
4. 被移植的具體實驗已有多個負／未確立結果：WinCLIP 式凍結文字塔融合 pilot 為 **−0.370 [−0.473, −0.270]**；PPR pilot（MULTI）為 **−0.384 [−0.494, −0.269]**；合成注入 selector 對最佳固定臂為 **−0.051 [−0.082, −0.023]**；P3 adapter 的 DEV-A 整體 LMP VUS-PR 增量為 **+0.006 [−0.007, +0.019]**。Recurrence plot 的早期盲測差值 CI 跨零，後續 RP+PCW 對折線圖 PCW 為負。
5. 【事實】並非所有前提失配都能用「缺乾淨正常資料」統一解釋：MuSc 原本就用未標註工業測試影像互評，BERT-whitening 也可用完整未標註目標語料；真正需要問的是其**正常 patch 比例、參照樣本獨立性、語義對齊、協方差來源與任務單位**是否在時間序列中成立。

### 【推論】

負結果更像是**移植時保留了算子名稱或外觀，卻改變了原方法所依賴的參照母體、資料單位、語義／標籤訊號及模型選擇目標**，而不是原論文結論被 ViT4TS「推翻」。目前的 DEV-A 證據支持族群異質性及某些技術前提不匹配；它不識別單一因果機制。

## 1. 分析範圍與可重現性

`analyze_dev_a.py` 先從 `dev_split_v1.csv` 篩出 DEV-A，再以每列第一個或明列的識別欄確認 DEV-A 後，才解析含事件統計或分數的資料列。分析使用：

- `data_manifests/dev_series_v1.csv`：只解析 609 條 DEV-A 的事件／長度／訓練前綴統計。
- `agents/S4_MAIN/e20_all.csv`：289 條／222 組的 E20 四因子近鄰統計結果。
- `agents/S4_MAIN/e19_rp_all.csv`：153 條／93 組的 RP／折線圖已存分數。
- `agents/S4_ONLINE/per_series_metrics.csv` 與 `train_prefix_audit.csv`：既有線上記憶評估的 DEV-A 子集。

腳本完全不解析 DEV-B 標籤列，沒有讀波形或 token cache，沒有新增 encode／GPU 執行。輸出稽核見 `analysis_run.json`。統計用 10,000 次 group bootstrap；Spearman 相關的 p 值為未校正的探索性值，並非因果檢定。CSV 如下：

- `dev_a_group_effects.csv`：E20 逐組平均效應與 DEV-A manifest 特徵。
- `dev_a_stratum_effects.csv`：全體及 MULTI／UCR／NONUCR 的 group-mean 效應與 bootstrap CI。
- `dev_a_group_associations.csv`：全體與分層的特徵—效應 Spearman 關聯。
- `dev_a_e19_group_effects.csv`、`dev_a_e19_summary.csv`：既有 RP／折線圖逐組差異與交互作用。
- `dev_a_online_group_effects.csv`、`dev_a_online_summary.csv`：既有 online arms、乾淨前綴診斷及組級效應。

### 分析邊界

- E20 只代表 Stage 4 已評估的 289 條 DEV-A 序列，不是 DEV-A manifest 的全部 609 條。
- 相同 source group 內先平均多條序列；若組內有不同數量的序列，組內仍是等序列平均。各 stratum 表為描述性切片，跨 stratum 重複的 group 可能在不同切片各出現一次。
- 特徵相關可能受 stratum、資料長度、事件標註定義和組內序列數影響；同一批結果也已曝光並參與探索，不能當作獨立確認。

## 2. 移植前提矩陣重點

完整逐技術矩陣（含原文具體條件、ViT4TS 實際轉譯、已見結果、未滿足／未知前提、最便宜的區辨實驗與來源 URL）見 [`premise_technology_matrix.csv`](premise_technology_matrix.csv)。

| 技術與原方法 | 原論文中可核實的成功條件 | 在 ViT4TS 上的關鍵差異 |
|---|---|---|
| **BERT-whitening / PCW** | BERT-whitening 的任務是句向量相似度檢索；它以代表性的 NLI 向量或整個未標註 target corpus 的均值／協方差做白化。WDiscOOD 用有標籤 ID 訓練資料的類內協方差。它們都不是「任意測試序列內估計的協方差必然更好」。 | PCW 在每條含重疊視窗的時序樣本內，做逐位置置中＋共享 covariance ZCA。參照可能含異常，也可能混合多個正常 regime；窗口 tokens 不獨立。DEV-A 結果明確依 stratum 改變方向。 |
| **MuSc / x30** | MuSc 用無標籤工業測試影像互評；其論文依據是正常 patch 可在其他影像找到相似 patch、異常 patch 較少且常不相似，報告 MVTec AD／VisA 測試影像正常像素比例約 97.26%／99.45%。最低 30% 間隔平均是為降低彼此差異大的正常影像造成的誤報。 | ViT4TS 將相似比例統計用於同序列歷史視窗。重疊視窗非獨立；時序異常可能重複、延長或佔多個視窗。manifest 的 `event_count` 並不能證明事件形態彼此相同。 |
| **RareCLIP / MemStream 線上記憶** | RareCLIP 用影像 patch 原型記憶估稀有度；官方實作先用既有記憶評分再追加當前特徵，稀有度本身不是寫入 veto。MemStream 則明確先評分，只有低於設定 β 才 FIFO 寫入，因此依賴可用的初始參照與可解釋的門檻。 | Stage online warm-up 的前綴不一定乾淨，22/59 條多事件序列曾有前綴異常標籤；M3 在 PCW 主臂 0 次接納。實驗亦採整段序列正規化，並非嚴格端到端因果管線。RareCLIP 與 MemStream 是兩種不同機制，不能合稱「異常閘控記憶」。 |
| **Goswami 合成注入選模** | 原方法在資料集層級比較多種 candidate detector，以多類 proxy 計算排名，再用 robust rank aggregation；注入區為 pseudo-positive、其餘點為 pseudo-negative，作者也明確提醒真實異常可與注入類型不同、原有異常會被當成負例。 | S4_SELECT 改成單序列內對四個 ViT4TS arms 直接 argmax 六種注入的 AUC-PR proxy，沒有原研究的多 proxy 排名聚合；真實異常對 proxy 仍是未知。 |
| **WinCLIP 文字塔** | WinCLIP 是工業物件異常分類／分割；使用狀態詞與 prompt templates 的組合，搭配 window／多尺度視覺特徵。共享 CLIP 權重不保證未經任務對齊的局部 patch token 已能承載異常文字語義。 | Stage pilot 直接投影時間序列折線圖 patch token 到 joint space，使用固定 normal/abnormal prompts，沒有物件類別語義或 patch-text 訓練頭；VUS-PR 大幅低於 RAW-x30。 |
| **CBLOF、Series2Graph、PPR** | CBLOF 依小群與大群的距離評分；Series2Graph 是直接 TS 子序列方法，將低維行為區域及其時間轉移建圖，並明確處理 recurrent anomalies。 | S4_GRAPH 測的是所有重疊 ViT 視窗的無向 mutual-kNN 圖，從最大連通分量做 PPR；它既不是 CBLOF，也不是 Series2Graph 的時間轉移圖。其 pilot 失敗只否定該 PPR 設計，不是否定圖式 TSAD。 |
| **Recurrence plot** | 原始 recurrence plot 是動態系統狀態軌跡的相似／復現視覺化；延遲、嵌入維度、距離及 threshold/recurrence-rate 等設定依分析目的決定，不應把所有 RP 限定為單一二值形式。 | E19 的 `1-exp(-|z_i-z_j|/0.10)` 是原始 scalar 振幅間的 soft dissimilarity，未做延遲狀態重建；RP row/column readout 也與折線圖 P-only 不同。這是特定轉譯，不等於標準化 RP 管線。 |
| **P3 adapter** | 這不是外部論文移植，而是前期內部合成監督的 adapter。成功條件限於既定合成事件生成族、訓練資料與 VAL_BAL 選參數契約；此條件不能自動推出真實異常轉移。 | 凍結 adapter 在 DEV-A 99 條／59 組的整體 LMP 增量小且 CI 跨 0；合成 FREQ/FREQX 效果未在真實 DEV-A 重現成整體正增量。 |

## 3. DEV-A 群組分析

### 3.1 幾何 × 近鄰數／聚合

| E20 組級 VUS-PR 對比 | 全體 222 組 | MULTI 185 組 | UCR 18 組 | NONUCR 20 組 |
|---|---:|---:|---:|---:|
| PCW-k3 − RAW-k3 | −.047 [−.071, −.023] | −.085 [−.108, −.062] | +.226 [+.154, +.306] | +.057 [+.008, +.116] |
| PCW-x30 − RAW-x30 | +.007 [−.013, +.027] | −.024 [−.040, −.008] | +.258 [+.175, +.351] | +.075 [−.007, +.160] |
| PCW-x30 − PCW-k3 | +.073 [+.050, +.096] | +.091 [+.067, +.117] | −.086 [−.148, −.036] | +.043 [−.007, +.108] |
| 幾何×統計交互作用 `(PCW-x30−PCW-k3)−(RAW-x30−RAW-k3)` | +.054 [+.037, +.072] | +.060 [+.043, +.078] | +.032 [−.051, +.102] | +.018 [−.066, +.096] |

區間為本分析以 source group 等權、10,000 次 percentile paired bootstrap 重算；四捨五入後的個別數字可能與報告其他章節採用的 E15／E20 pipeline 或樣本集有微小差異。E20 MULTI 結果與既有報告方向及量級相符；**不能把本表的小 NONUCR 切片當成所有非 UCR 資料的結論**。

### 3.2 事件特徵與效果的相關

【事實】全體 222 組混合 strata 時，`event_count` 與 `PCW-k3−RAW-k3` 的 Spearman rho 為 −.285（名目 p=.000017）；但將 MULTI 單獨分析後，rho 僅 +.055（185 組，p=.457）。因此全體相關明顯可能帶有群體組成／stratum 混淆，不能寫成「事件越多，PCW 必然越差」。

【事實】在 MULTI 分層，manifest 事件中位長度與：

- `PCW-x30−PCW-k3` 的關聯為 rho **+.539**（名目 p=2.5×10⁻¹⁵）；
- 幾何×近鄰統計交互作用的關聯為 rho **+.526**（名目 p=1.5×10⁻¹⁴）；
- `event_count` 與上述兩個效果的 rho 分別為 +.057、+.043，均無相同方向訊號。

【推論】這比單純「事件數多」更符合近鄰統計受異常區段長度／其視窗覆蓋比例影響的描述。但標註事件長度不等於同形態異常的重複率；相關未控制資料族群、事件負荷、視窗數與其他共變項，不能證明長事件造成 x30 增益。

### 3.3 線上記憶的前綴純度

【事實】既有 online 子集 79 條／71 個唯一組中，22 個多事件組存在前綴異常標籤。主分析 `ON_FULL−ON_K1` 為 +.005 [−.001,+.012]；`ON_M23−ON_K1` 為 +.001 [−.002,+.003]。排除污染來源組的敏感度仍為 +.003 [−.003,+.009]。多事件 cohort 的前綴乾淨率僅約 62.7%；UCR cohort 為 100%，但樣本只有 13 組。

【推論】這是「方法要求或預期乾淨啟動參照，但實驗參照不保證乾淨」的直接協定差異；但污染存在不能單獨解釋近零效應，因乾淨前綴排除後增量仍小。另 M3 在 PCW 沒有觸發接納，故不能把該輪說成有效驗證了「隔離後吸收新常態」機制。

### 3.4 Recurrence plot

【事實】E19 子集（依原 `src` 定義：MULTI 38 組、UCR 18 組、NONUCR 39 組）中，RP-PCW-k3 減折線圖-PCW-k3 的差值為：

- 全體：**−.128 [−.173, −.085]**（Stage 4 報告數字）。
- 本分析重算 MULTI：**−.089 [−.152, −.027]**；NONUCR：−.176 [−.256, −.098]；UCR：−.080 [−.156, −.016]。
- MULTI 內部幾何×近鄰統計交互作用為 **+.084 [+.031, +.147]**，與折線圖上的交互作用方向接近；其他 strata 的 RP 交互作用 CI 跨零。

【推論】稀有度與 whitening 的資料型態效應可能跨 renderer 延續；但 RP 沒有令總體指標變好。E19 和 E18 的 covariance token 限制、readout 與 renderer 都有差異；這是已曝光資料上的表示管線比較，不是完全獨立重現。

## 4. 負結果的主要解釋

以下每點均是能解釋部分結果的**推論或待驗假說**，不是已識別的因果。

### 4.1 「缺乾淨正常參考」是重要因素，但不是總解釋

【事實】ViT4TS 的同序列自參照會把該序列內所有符合取樣規則的視窗放入候選池；這不是先由正常資料訓練出的記憶。線上 warm-up 的前綴異常污染已在 DEV-A 部分序列被實際稽核到。

【推論】凡是依賴「正常才入庫」或需要清楚設定異常分數門檻的方法，若直接拿混合測試序列自參照取代正常訓練庫，就改變了參照分布。

【重要限制】MuSc 的要點本來就是用未標註測試影像互評，PCW 的 BERT-whitening 類比也可用未標註 target corpus；它們不因沒有正常訓練資料就必然失效。需要檢驗的是**目標池內的正常比例、樣本獨立性、異常重複／持續性及幾何統計的穩定性**。

### 4.2 原方法所需的資料單位不同

【事實】MuSc 的 peer unit 是一張張不同產品／材質影像；ViT4TS 的 peer unit 是同一條訊號內高度重疊的滑窗。WinCLIP 的語意單位是工業物件圖及局部視窗；ViT4TS 的圖像是沒有 object identity 的單變量折線圖。

【推論】在原論文中有效的「其他影像的正常 patch 可以互相支持」、「異常 patch 少且不同」或「產品類別詞有意義」等前提，到了時間序列就不再自動成立。把一個序列拆成許多 window 並不會創造出同數量、同分布的獨立 peer images。

### 4.3 多數負結果不是忠實複現

【事實】S4_SELECT 的候選池、選樣單位、proxy、rank aggregation 均與 Goswami et al. 不同；S4_GRAPH 的 PPR 與 Series2Graph／CBLOF 也不是同一演算法；E19 的 soft amplitude dissimilarity image 不是把原始 RP protocol 逐項照搬；WinCLIP pilot 只取其提示思路，並未使用完整的 WinCLIP 多尺度視窗特徵流程。

【推論】正確結論是「本次具體轉譯沒有增量」，而非「Goswami selector／所有圖方法／WinCLIP／RP 本身無效」。引用原論文的成功數字，也不能取代同一方法、同一資料單位、同一任務契約的重現。

### 4.4 選擇器要求的監督訊號與開發樣本不匹配

【事實】Goswami selector 用多種注入代理來估計候選方法排名，並在資料集層級選方法；S4_SELECT 用單序列合成注入分數直接挑 arm。它在 DEV-A 上低於最佳固定設定。P3 的 alpha 與 adapter 訓練來自合成事件監督；真實 DEV-A 整體 transfer CI 跨零。

【推論】合成事件若沒有覆蓋「目標真實異常」的形態，selector／adapter 會優化錯誤目標。這與 E20 中異常長度特徵和比例統計效果相關相容，但目前無法分辨 generator coverage、序列群體差異或統計量機制。

### 4.5 目標函數／評估契約不相同

【事實】來源論文混用影像 AUROC、pixel AP／PRO、最佳 F1、句子相似度相關等指標；Stage 4 主要看 TSB-AD VUS-PR、group-level contrasts，另有合法門檻操作點要求。來源論文數字並非在相同 split、標註粒度、分組或閾值資訊下所得。

【推論】「原論文在任務 X 成功」並不能推出「同一算子在每條時間序列的 VUS-PR 會上升」。本報告比較機制前提及本地 Stage 4 結果，不拿跨論文表格直接比較排名。

## 5. 最便宜的前提辨識實驗（未執行）

以成本與能消除的歧義排序。下列都是後續提案，不在本次授權範圍內；DEV-A 已曝光的結果不應再被描述成獨立確認。

1. **事件數是否代表同形態重複？（最低成本，CPU、0 encode）**：只在已曝光 DEV-A 做診斷，對標註事件計算事件間 shape 相似度／間隔，與 `event_count`、事件長度分開；檢驗「重複形態」是否比單純事件數更能對應 k3→x30 的差異。不得以此重新選方法或宣稱泛化。
2. **記憶閘門是否因暖機污染失效？（快取 tokens、0 encode）**：新資料或未用過的 source groups 上，事先定義乾淨正常 prefix；固定容量、先 score 後 write、threshold 只用正常 prefix 校準；報 test-only event recall、point FAR 與 false episodes。不要在已看過的 DEV-A 重新調 β 或 M3。
3. **whitening 的協方差來源是否重要？（外部資料最佳）**：在同一獨立 cohort、同一 scorer 下只比較 clean-normal-prefix covariance、整段 unlabeled covariance 與 raw/no whitening，其他條件固定；另測估計穩定性但不得用同一評估結果再挑 covariance。這才可區分「幾何改善」與「混合序列統計不穩」。
4. **注入 selector 是否只是不匹配 generator？（獨立確認集）**：固定注入族、selector 和選擇單位；以新的 group-disjoint labeled dataset 評估每個資料集選出的 top-1 方法，對比最佳固定／隨機及事後 oracle。不得用同一序列的真標籤或 DEV-A 挑 injection family。
5. **文字塔是否缺 task alignment？**：停止現有 direct-projection 版本；若重啟，先用新來源和時間序列專用語義類別測 patch-text alignment，並把 frozen prompt 與小型受訓投影頭分開評估。不可在已曝光 pilot 上反覆改 prompt 後再稱 zero-shot。
6. **RP 是否因具體表示設定而失敗？**：先做小型 CPU toy，鎖定狀態向量定義、距離、threshold/recurrence-rate 與 sampling；若更換影像表示，ViT 特徵需重 encode，且必須另用新 group-disjoint 評估集。不能把 E19 結果拿來事後掃參數。
7. **圖模型是否缺時間轉移結構？**：不要調 PPR teleport 參數去救已失敗 pilot；若有新獨立資料，先用快取 embedding 比較忠實的 directed transition graph 與既有 undirected window similarity graph，再決定是否有必要做影像 encode。

## 6. 分級結論

### 【事實】

- DEV-A E20 中 PCW-k3 對 RAW-k3 整體為負、UCR 類分層為正、多事件分層為負；x30 對 k3 的方向也依分層改變。
- MULTI 內事件中位長度與 PCW-x30 相對 PCW-k3 及幾何×統計交互作用呈正相關；事件數本身在同一 MULTI 分層內沒有這種關聯。這是未校正、開發資料上的描述性相關。
- 既有線上 memory 前綴污染、P3 transfer、WinCLIP pilot、PPR pilot、selector、RP 後續實驗均有可查逐序列／組級報告；無一能支持其通用增益。
- 本次只讀 DEV-A 分數／標籤統計，未讀 DEV-B 標籤、未做新 encode 或 GPU 計算。

### 【推論】

- 移植失敗的一個主要模式是**原論文的方法成功條件沒有隨著算子一併移植**：例如乾淨正常記憶、獨立 peer images、正常 patch 佔大多數、物件語義對齊、資料集層級多 proxy 選模、時間方向的子序列圖或合成生成器對真實事件的 coverage。
- 但這不是單一解釋。MuSc 與 target-corpus whitening 原本就允許 unlabeled target data；結果仍異質，顯示必須具體檢查密度、相關性和目標任務，而不能把「未用乾淨正常集」當萬用理由。
- 現有證據支持「方法效應受資料族群及表示／聚合交互作用影響」；不支持「已證明某個單一前提失配造成所有負結果」。

### 【假說】

- 高度重疊的同序列視窗，使在影像 peer pool 上成立的低比例互評對照，變成對同一局部事件的多次重複投票；x30 效果可能因此更依賴事件視窗覆蓋率與正常模式多樣性。
- 對 PCW 而言，目標序列協方差可能同時吸收正常 regime 變化與異常差異，導致低變異方向被放大、高變異方向被縮小；這或可解釋 UCR／MULTI 差異，但需獨立、預先分層資料區辨。
- WinCLIP、P3 與圖／RP 類負結果可能主要源自語義／表示未對齊或轉譯偏離，而不一定是原論文的核心機制無效。

## 7. 主要文獻與 Stage 4 來源

- Su et al., *Whitening Sentence Representations for Better Semantics and Faster Retrieval*（BERT-whitening）：https://arxiv.org/abs/2103.15316
- Li et al., *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images*：https://arxiv.org/abs/2401.16753
- He et al., *RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection*：https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html
- Bhatia et al., *MemStream: Memory-Based Streaming Anomaly Detection*：https://arxiv.org/abs/2106.03837
- Goswami et al., *Unsupervised Model Selection for Time-series Anomaly Detection*：https://arxiv.org/abs/2210.01078
- Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*：https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html
- Boniol & Palpanas, *Series2Graph*：https://www.vldb.org/pvldb/vol13/p1821-boniol.pdf
- Eckmann et al., *Recurrence Plots of Dynamical Systems*（原文掃描）：https://www.ihes.fr/~ruelle/PUBLICATIONS/%5B92%5D.pdf；Marwan, *Historical Review of Recurrence Plots*：https://arxiv.org/abs/1709.09971
- Stage 4 背景及各臂報告：`STAGE4_REPORT.md` §6–§9、`agents/S4_MAIN/MAIN_LOG.md`、`agents/S4_LIT/sources.csv`、`agents/S4_ONLINE/S4_ONLINE_REPORT.md`、`agents/S4_SELECT/S4_SELECT_REPORT.md`、`agents/S4_WINCLIP/S4_WINCLIP_REPORT.md`、`agents/S4_GRAPH/S4_GRAPH_REPORT.md`、`agents/S4_ADAPT/S4_ADAPT_REPORT.md`。
