# Track B：ViT4TS 對應機制與相位容忍度先例審閱

**日期：** 2026-11-24
**基準：** Issue #89 共用工作目錄，commit `10d98c4809590058cadc43582501c8dcd591f119`；上游實作鎖定 `ZLHe0/VLM4TS@0be0fc57112debc488b646202884547465d4a0fa`。
**範圍：** 只讀 ViT4TS v2、pinned `few_shot`、兩篇使用者資料夾中的 matching/alignment 論文，以及本目錄的 `DEEP_READ_SYNTHESIS.md` 和 cross-paradigm scout。未打開 benchmark 標籤、分數或結果，未執行模型／程式，未修改研究程式碼。本文是文獻與方法設計稽核，不是實驗結論。

## 核查結果

### ViT4TS 的兩種 reference 形式

ViT4TS arXiv v2（2025-11-25）先將每個滑動時間窗畫成 line plot，抽取 patch grid；橫向影像欄位對應時間，縱向列對應數值高度。論文的 all-other-window 形式對每個 query patch，在每個其他視窗各自找任意位置的最近 patch，最後對視窗分數取中位數。median-reference 形式則先在相同 patch 位置跨視窗取特徵中位數，再讓每個 query patch 對整張 median patch map 任意位置取最近鄰。論文指出，任意位置 cross-patch 能容忍不規則季節位移、趨勢和週期 motif；附錄另比較了較耗記憶體的 all-pairs 形式與較省記憶體的 median reference。這裡的「中位數在距離前或後」是兩種不同的運算順序，不可混稱為同一 scorer。

Pinned `few_shot` 的實際運算是後者：輸入 memory `[L,N,D]` 先沿視窗軸 `L` 對各固定 token 座標逐特徵維度呼叫 `torch.median`，再把該 prototype 正規化；query token 也正規化，之後每個 token 對 `N` 個 prototype token 做 universal nearest-neighbour，回傳 `0.5 × min(1 − cosine)`。若 `L` 為偶數，PyTorch `torch.median` 會取較低的中位次序值；不等同於將兩個中間值平均。此函式沒有跨視窗第三近鄰彙總。

`build_memory` 從 dataloader 收集所有輸入視窗，註解假定其 normal；這段程式本身不做 normal eligibility filter，也不排除之後會被評分的 query。若新 pilot 改用事先固定、乾淨且 query 之前的 support bank，這是有意識地修正 reference protocol；所有對照都須用同一組 support IDs，且不應稱為逐細節重現未分割 query 的原始記憶體流程。

### Token、row、column 幾何

| 項目 | 論文 v2 預設 | Pinned source / 本案候選 |
|---|---:|---:|
| Line-plot 影像 | 224×224 | 240×240 |
| ViT-B/16 原始 patch grid | 14×14 = 196 tokens | P：15×15 = 225 tokens |
| Pooling grid | paper method 的 2×2、3×3 stride-1 鄰域 | M：14×14 = 196；L：13×13 = 169 |
| 時間軸 | 水平 columns | 水平 columns |
| 幅度軸 | 垂直 rows | 垂直 rows |
| 每個 patch column 的水平涵蓋 | 約 16 像素／論文預設 16 點窗距 | 16 像素；在 240 點／240 像素窗配置中約 16 個原始樣本 |

本輪 ordered matcher 只應先作用於原始 P grid；不可把 M/L pooled grid 誤當同一個 15×15 時間解析度。`few_shot(row_wise=True)` 的程式不是「同時間欄」限制：`side=sqrt(N)`、`row_idx=n//side`，然後只在同一 row 的連續 `side` 個 token 中取最小距離。對 P 的 row-major 15×15 flatten，這是在固定垂直 row 後仍可搜尋全部 15 個水平 columns。因此它保留了時間位置／相位平移容忍度，但限制垂直 row 移動；`row_wise=False` 則跨所有 rows 和 columns 搜尋。論文消融文字把 row-wise 與 “No column-wise comparison” 並列的術語不夠直觀；落地時要以這段 pinned 索引實作界定控制條件，不能把 `row_wise=True` 說成同欄或有序時間匹配。

## 無限制 matching 為何能保留 phase / seasonal shifts

在時間軸上，任意位置 nearest-neighbour 不要求 query 的第 `a` 欄對 reference 的第 `a` 欄。只要相似局部形狀出現在另一個時間欄，query 就能取用該 prototype；row-wise 模式仍保留此自由度。因此，正常週期在視窗內開始時間不同、相位偏移、趨勢位置改變時，局部線形仍可能找到低距離參照。ViT4TS v2 明確以季節位移／趨勢／週期 motif 說明這種彈性，也是其位置對齊消融的重要動機。這會減少 phase shift 對分數的影響，但並非對任何季節偏移都保證不變：它仍受 CLIP 特徵、特徵中位數和其他參照視窗組成限制。

這也是嚴格 `|a−b|≤1` identity-centred band 的代價。Pinned 15 欄視窗中，一個 patch 欄約為 16 個原始樣本；半徑一只允許約一個 patch 寬度的局部錯位。它無法自然保留大於此範圍的全域 phase lag，且可能否定論文 cross-patch 要保留的好處。合法的 banded path 應預先定義容忍範圍，並以允許的全域 lag `δ` 為中心（`|(b−a)−δ|≤w`），或使用足夠寬的帶；再在帶內限制單調局部 warp。若週期移位可從視窗尾端繞回開頭，還需決定是否允許 cyclic/global-offset 候選。對偵測本身定義為 phase shift 的事件，phase-invariant matching 也可能把異常配成正常，所以適用事件類型必須預先說明。

現有 scout 的 cost 同時在 `C_ab` 加入 `λ|a−b|`，又提議對選定路徑的回寫分數加入固定時間偏移成本。兩處都以 identity 對角線懲罰位移，容易雙重收緊 phase tolerance。建議只保留一個、以允許的全域 lag 為中心的 warp regularizer；不能讓 band 看似容許位移，分數卻又將其全額懲罰。

## 背景／白色空 patch 風險

風險高到值得作為獨立控制項，但沒有根據可給出百分比機率。ViT4TS 不是有專用 padding/blank token；每個 patch 都是 line plot 的真實影像 patch，其中很多可能主要是白色背景。論文附錄的 anomaly-map 圖已指出，跨所有視窗都會出現一條低 dissimilarity 的底部 whitespace row。對每個 15-row column 使用均勻 balanced OT 時，這種穩定背景可佔據相當 transport mass；對細線折線，單一時間欄位中線條通常只穿過少數垂直 patch，背景 patch 很可能占多數。結果可能是 column OT 主要比較「白底對白底」，稀釋真正線形所在 row 的異常差異。

這個判斷的確定部分是 paper 對至少一條 whitespace row 的直接觀察；「大多數 row 在多數欄為背景」是由細線 rasterization 幾何得到的風險推論，沒有逐影像 occupancy 或 token cosine 統計支持。本輪未查看圖像 cache，也未計數。建議將 foreground-aware/partial OT 或 background dustbin 作為 banded OT 之後的單獨因子：用 render occupancy 或只從 normal support 建立的權重吸收背景質量，並與相同 band、相同 reference IDs 的 unweighted OT 配對。不要把背景處理和 time path 一次混入同一個候選。

## 修正後的 matched control ladder

原 `DEEP_READ_SYNTHESIS.md` 中「median-map universal NN → per-window universal NN + 第三近鄰 → 同時間位置 NN → 同欄 OT → ±1-band OT」方向正確，但有三個不一致：pinned `few_shot` 沒有第三近鄰；paper all-pairs 的 window aggregator 是 median，而非第三近鄰；“same time position” 與“same column”不是同一個限制。建議改為以下逐階配對，全部使用同一 frozen P features、相同 clean reference window IDs、相同 query split、相同 reference-window 聚合、相同 map/fusion/stitch/threshold：

0. **Source anchor：**逐座標 `torch.median` token prototype + 對 225 個位置做 universal NN，使用同一 clean reference bank，固定 `few_shot` 原算分式。
1. **Paper all-other-window control：**每個 query 對每個 reference window 各自做 universal NN，再對 window 分數取 median。這是 ViT4TS paper 的另一種定義；與第 0 階差別是先匹配再跨 windows median，而不是先形成 median feature prototype。若研究問題需要第三近鄰，將其另列 aggregation sensitivity arm，所有幾何方法都須同用該 aggregator；不能標作 pinned scorer 或 paper all-pairs reproduction。
2. **Exact-position NN：**每個 query `(r,a)` 僅匹配 reference `(r,a)`。這是 paper 所述 position-aligned / no-cross-patch 型控制，可辨識無位置限制 nearest matching 的差別。
3. **Same-column NN：**每個 query `(r,a)` 在 reference 同一時間欄 `a` 的 15 個 rows 搜尋最小距離。它允許垂直幅度位置變化，但不允許時間欄位變化；這是 band/transport 之前缺少的最近鄰基準。
4. **Same-column balanced OT：**每一對同欄垂直 token set 建 15×15 cosine-cost matrix，以均勻兩側 marginals 做 transport。它限制每個 reference row 的總接收質量，分離 capacity/mass 作用；熵正則 OT 是分數質量分配，不等同離散的一對一 assignment。
5. **Lag-centred banded monotone OT：**保留第 4 階完全相同的垂直 OT column cost，只改時間欄路徑：帶寬與全域 lag `δ` 預先指定、reference column 次序單調、warp/reuse 規則固定，且不在 path 以外再加一個同義位移罰項。路徑只在單一 reference window 內求，不可跨 windows 拼接。
6. **Background-aware path（後續因子）：**只在第 5 階可辨識後，比較相同 banded matcher 的 uniform OT 與 foreground-weighted/partial/dustbin OT。

第 2、3 階分別回應 paper position-aligned 對照與同欄最近鄰；它們不能合併。第 0、1 階也不是純粹單因子「memory summary」消融，而是兩種 paper reference 定義（median feature 前置 vs per-window match 後 median）的配對比較。上游 `few_shot` 只實作第 0 階；任何 reference aggregation 的新選擇都須明確記錄。

## 使用者資料夾中的 alignment / set-matching 先例

### TA2N：Two-Stage Action Alignment Network（AAAI 2022）

本地來源：`/Users/kuo/Documents/论文创新点干货/小样本顶会顶刊论文100篇/TA2N Two-stage action alignment network for few-shot action recognition.pdf`；官方論文 [DOI / AAAI-22](https://doi.org/10.1609/aaai.v36i2.20029)。論文把時間錯位分成全域 action duration 與內部 evolution 兩類：TTM 用可學 temporal affine transform 粗略對齊作用區段、壓低 action-irrelevant background；ACM 再用 query/support 時序相關矩陣重排 query temporal features，並預測每一時刻的空間 offset。文中消融的定性結論是兩部分各有作用，先做 TTM 再做 ACM 的 coarse-to-fine 順序更好。對本案可遷移的設計警告是先分清全域 lag 與局部 warp，並把背景處理獨立驗證；不能把 action/video 中學到的可訓練 alignment 當作 frozen CLIP、無標籤 TSAD 的直接證據。該論文是有標籤 episodic video classification，且 alignment 以 query/support 配對、學習分類為目標，跨域只提供機制靈感和 prior art。

### Matching Feature Sets for Few-Shot Image Classification（CVPR 2022）

本地來源：`/Users/kuo/Documents/论文创新点干货/小样本顶会顶刊论文100篇/Matching Feature Sets for Few-Shot Image Classification.pdf`；[CVPR 官方全文](https://openaccess.thecvf.com/content/CVPR2022/papers/Afrasiyabi_Matching_Feature_Sets_for_Few-Shot_Image_Classification_CVPR_2022_paper.pdf)。SetFeat 將影像經不同層的輕量 attention mapper 轉成多組 feature sets，再測 match-sum、min-min、sum-min 等 set-to-set 距離；在其 episodic image-classification 實驗中，sum-min 和分散於多層的 mapper 組合整體表現較好。這支持「feature set 要以明確聚合規則比較」已是成熟先例；但它不是 2-D 時間列/欄 correspondence，沒有單調時間路徑，也以 base-class/meta-training 學習 representation。故 ViT4TS 的 novelty 不能只是“把 token 當 set”或“加入 min/set matching”；可辨識問題須是 frozen line-plot patch grid 上，有序、phase-tolerant correspondence 對逐點定位是否帶來獨立增益。

## 可證偽的整合假說與失敗條件

**候選假說：**對 ViT4TS P-grid 加入「phase-lag-centred、背景可拒配的容量受限單調 column transport」；垂直 row set 以 balanced/partial transport 比較，水平 time columns 以允許正常全域 lag 的窄單調 path 對齊，白底 mass 可送入 dustbin/被 support-only foreground 權重降權。目標只限於正常窗口具有 phase/duration 變異、且異常主要改變熟悉局部形狀的時間順序或連接方式。外部 Matrix Profile/DTW 是必要機制對照，但不是 ViT4TS matched baseline 的替代品。這是整合假說，OT、DTW 與背景遮罩本身已有先例；新意若存在，只能來自它在 frozen ViT4TS 的 patch-time grid、overlapping views 和點位 anomaly map 上的特定交互。

**可推翻條件：**若第 5 階不勝過同欄 balanced OT；若收益只有來自替換 median-reference / 跨窗聚合；若 phase-tolerant band 對允許範圍內的正常 shift 仍增加距離；若結果只在背景 mass 處理後出現而 time path 無增量；或若背景 dustbin 改變結果但穩定性只靠手工前景 mask，則分別否定「順序資訊」、「相位容忍」或「時間路徑」的機制主張。此處不對任何 benchmark 結果作判斷。

## 主要不確定性

- Paper text 確認白色 whitespace row 存在，但沒有報告每欄的背景 patch 比例；uniform OT 的稀釋幅度待視覺 occupancy/token diagnostics 核查。
- ±1 是否足夠不能脫離欲容忍的正常季節 lag 定義；對 pinned 15-column grid，它只有一個 patch column 的解析度。應先指定 `δ,w` 和邊界規則，而不是看結果挑帶寬。
- ArXiv v2 paper 的預設 224/14-token 與 pinned 240/15-token source 不同；本案幾何和 scorer 以 pinned commit 為準，paper 結果只作機制先例。
- TA2N / SetFeat 都是有標籤、學習式 few-shot recognition，不能支持無監督 anomaly-score 改善；只作機制先例與 novelty boundary。

## 精確來源

- ViT4TS/VLM4TS，arXiv v2（2025-11-25）：[HTML 全文](https://arxiv.org/html/2506.06836v2)，特別是 §3.1（line-plot、multi-scale、cross-patch 兩 reference 公式）、§4.3（matching ablations）、Appendix B（all-pairs/reference 與白色 whitespace 圖說）。
- Pinned [`few_shot` / `build_memory`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L940-L1146)。
- Pinned [`multi_scale_aggregation` / `encode_image`](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py#L467-L690)。
- Issue #89 local design notes: [`DEEP_READ_SYNTHESIS.md`](../literature/DEEP_READ_SYNTHESIS.md), [`deep_read_broad_integration_scout.md`](../literature/deep_read_broad_integration_scout.md).
- TA2N official full paper: [AAAI-22 DOI 10.1609/aaai.v36i2.20029](https://doi.org/10.1609/aaai.v36i2.20029).
- SetFeat official full paper: [CVPR 2022 PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Afrasiyabi_Matching_Feature_Sets_for_Few-Shot_Image_Classification_CVPR_2022_paper.pdf).
