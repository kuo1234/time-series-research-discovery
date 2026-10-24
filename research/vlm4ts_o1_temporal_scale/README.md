# VLM4TS 可優化點審查：避開 MLLM4TS 重疊的單一機制候選

> **狀態：`PHASE0_DESIGN_ONLY`**，對應 [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)。docs-only 審查，提議的 Phase 0 判定為 `O1_DESIGN_RESEARCHABLE`，**待 Reviewer 判定**。本目錄沒有任何模型執行結果，也不授權 Phase R/G1/G2；#9、#13/#14、#16 的既有 STOP 不變。
>
> **刻意未提交**：論文全文抽取文字與 PDF（著作權）、Orion 原始 `datasets.csv`/`anomalies.csv`（含 Yahoo Webscope 標籤，只提交彙總統計）、上游 VLM4TS 程式碼副本（repo 無 LICENSE 檔）、Orion 程式碼副本。
>
> **可重跑的 CPU 檢查**：
> - E1 碎片化 TP：`python evidence/vlm4ts_tp_fragmentation_check.py <pinned VLM4TS checkout>`（預期 repo F1 0.857 vs per-truth 0.667）。
> - 標籤層級診斷：`python evidence/vlm4ts_label_diagnostics.py <含 Orion datasets.csv 與 anomalies.csv 的目錄>`（這兩個檔需自行從 Orion S3 取得）。

查核日：2026-10-24。範圍：論文（arXiv 2506.06836 v2 含附錄）、官方程式（ZLHe0/VLM4TS `8ab8c16`，main 未前進；另比對論文時期 `0be0fc5`）、MLLM4TS（arXiv 2510.07513 v1）、42 筆已核對的近期文獻。**沒有執行任何模型推論、GPU、VLM API 或訓練**；所有效能數字皆取自論文表格，或是用 Orion 標籤檔做的標籤層級計算。

## 0. 結論

1. **過去四次失敗的共通點**：#9 G0、dual-stage、#13 P2、#16 A 都是把 VLM4TS 改成「多通道／關係」。這是原方法沒有的新任務，正好落在 MLLM4TS（訓練式、多通道 composite、patch↔時間欄對齊）、VETime、CATCH 已佔據的空間。#16 A1 的「14 欄平均描述子」在機制上就是 MLLM4TS §3.2 的 temporal-aware alignment（欄向 average pooling + 內插）的凍結版。
2. **MLLM4TS 沒有覆蓋的空間**明確存在：training-free/zero-shot AD、reference-memory patch matching、VLM 驗證階段、閾值、單變量 benchmark、串流。所以**安全區＝ViT4TS 內部機制 × 原論文 11 個單變量 benchmark × 維持 training-free**。
3. **最有證據的單一缺陷是 A2「固定時間尺度」**（推薦主線 O1）。論文自己的附錄顯示：只把 window 224 改成 28，A3 的 ViT4TS F1-max 就從 0.614 升到 0.906，A4 從 0.565 升到 0.844。A3+A4 佔全部 2,349 個事件中的 1,774 個（75.5%）。Stage 2 的 VLM 在 A3/A4 所有 α 下都比 Stage 1 更差（A3 α=0.1：0.614→0.497）。也就是說，兩個階段都沒有解決論文自己提出的 resolution–context dilemma。
4. **任何改良都要先處理評估協議問題**：repo 的 TP 規則會讓碎片化偵測加分（toy：F1 0.667→0.857）；F1-max 是對 α 取 oracle；HEAD 預設設定（openai 權重、window 240、算術平均融合）與論文不同。第一個切片必須是「論文時期設定的 ViT4TS 重現 + 修正後的指標」。

## 1. 與 MLLM4TS 的重疊邊界

依 MLLM4TS 審讀（[mllm4ts_read_notes.md](mllm4ts_read_notes.md)、[mllm4ts_axis_coverage.csv](evidence/mllm4ts_axis_coverage.csv)）：

- **MLLM4TS 是什麼**：每通道畫成彩色 strip，再垂直疊成 composite image；凍結 CLIP-ViT-L/14 取 patch tokens，接一層線性投影；§3.2 把同一水平索引的 patch 做欄向池化並內插到數值 token 長度；與 RevIN 數值 embedding 做 early fusion 後進 GPT-2（只調 pos-emb/LN）；AD 用重建 MSE。**每個資料集都要 fine-tune**，只評 TSB-AD-M（VUS-PR 0.349 vs TS-only 0.296）。zero/few-shot 只做 forecasting。
- **已被 MLLM4TS 做掉（不要再提）**：多通道 composite 彩色圖 + frozen CLIP；frozen CLIP + 可學習投影 + 數值分支融合的重建式 AD；視覺 patch↔時間欄對齊；「加影像輸入能提升多變量 AD」這個一般命題。
- **MLLM4TS 完全沒做（A3、A4、A6、A7、A9、training-free、univariate 皆 NOT_COVERED）**：reference memory / patch matching、VLM 驗證、閾值與 interval extraction、串流、training-free AD、單變量 benchmark。v1 也沒有引用或比較 VLM4TS。
- **限制**：MLLM4TS 官方程式碼 NOT_FOUND；TMLR 終稿（OpenReview）被 browser challenge 擋住，只讀了 arXiv v1。

其他直接競品（[vlm4ts_landscape_notes.md](vlm4ts_landscape_notes.md)）：
- **VETime**（arXiv 2602.16681，NeurIPS 2026）：訓練式；以 ACF 決定 folding 週期，在自己的重跑中以 Aff-F1 勝過 VLM4TS，且約快 100 倍。指標與 F1-max 不可直接比較。
- **Ericsson 2608.07427**：唯一擴充 VLM4TS 流程的第三方工作，方向是多通道。
- **VisAnomReasoner、AnomSeer**：以 SFT/RL 訓練小型 VLM，取代 Stage 2。
- 沒有找到作者本人的後續作，也沒有 ViT4TS++ 類工作。

| 軸 | 飽和度（vision-TSAD 內） | 與 MLLM4TS |
|---|---|---|
| A1 渲染/正規化 | HIGH | PARTIAL |
| A2 時間尺度 | MEDIUM（training-free 的時間多尺度未找到） | NOT_COVERED |
| A3 reference memory | MEDIUM（無人修改 ViT4TS memory；影像 AD 很飽和） | NOT_COVERED |
| A4 patch matching | MEDIUM | NOT_COVERED |
| A5 聚合/對齊 | MEDIUM（只在訓練式架構出現） | PARTIAL |
| A6 閾值 | vision 內 LOW、一般 TSAD HIGH | NOT_COVERED |
| A7 Stage-2 VLM | HIGH | NOT_COVERED |
| A8 成本 | MEDIUM | PARTIAL |
| A9 串流 | LOW | NOT_COVERED |
| A10 多通道 | HIGH | COVERED |
| A11 骨幹 | MEDIUM | PARTIAL |

## 2. 先處理：評估協議與重現性（不是貢獻，但不處理任何結果都不可信）

完整清單見 [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)（D1–D17）。

- **E1 TP 計數**：`evaluate.py` 對每個偵測區間累加它重疊到的真實區間數，所以多個碎片重疊同一事件會重複計 TP。Orion contextual F1 則是每個真實區間只計一次。本次用 repo 函式做 toy 驗證：2 個真實事件，其中 1 個被 3 段碎片覆蓋，repo F1 = 0.857，逐真實區間計數仍是 0.667。論文時期程式碼（`0be0fc5 evaluation_utils.py`）的規則相同，因此已發表數字可能含此偏差，大小 UNVERIFIED。這點對 O1 特別重要：小窗口會產生更多碎片。
- **E2 F1-max**：論文 Table 1 是「每資料集 pooled F1 對 α∈{0.1,0.01,0.001} 取 max」（審計以 132 格核對，0 格不符）；HEAD 的 `aggregate_results.py` 則是「每條序列各自對 α 取 max 再平均」。兩者都用了 test labels 選 α，per-dataset oracle 比最佳單一 α 高約 +0.05。VLM4TS 的 F1-max 是 3 次獨立 GPT-4o 呼叫中的最大值。
- **E3 設定不一致**：
  - 論文寫 ViT-B/16 + LAION-400M、224 窗。
  - HEAD 用 `pretrained='openai'`，runner 卻用 `window_size=240`、影像 224，所以 1 點 ≠ 1 像素欄。
  - 論文時期用 ViT-B-16-plus-240 + laion400m_e31。
  - 尺度融合：論文寫 harmonic，程式碼是算術平均 /3。
  - 列聚合：論文寫 quantile，程式碼是 top-25% 平均。
  - 沒有套用 CLIP mean/std 正規化。
  - 論文說信心=1 的區間會丟棄，程式碼沒實作。
  - `run_experiments.sh` 漏掉 Yahoo A1–A4。
  - README 稱 MIT，但 repo 沒有 LICENSE 檔。
- **重現狀態：PARTIAL**。Stage 1 是 deterministic，CPU 可跑，但要手動還原論文時期設定。Stage 2 無法逐位元重現（付費 GPT-4o、無 temperature/seed）。

## 3. 候選優化點總表

| ID | 軸 | 原任務中的缺陷（證據） | 單一開關 | MLLM4TS 重疊 | 其他先例風險 | 判定 |
|---|---|---|---|---|---|---|
| **O1** | A2 時間尺度 | 固定 224/240 點窗；「multi-scale」只是空間 2×2/3×3 池化。A3/A4 有 99.6%/99.8% 是單點事件；window 28 使 F1-max 0.614→0.906、0.565→0.844（附錄，oracle 選窗）；兩階段在 A3/A4 都輸 AER（0.497 vs 0.711、0.474 vs 0.614）| 固定窗 → label-free 時間尺度機制（多尺度融合，或每序列自選尺度）| 無（A2 NOT_COVERED）| 中：多解析度 TSAD、ACF 週期定窗（TSB-AD、VETime 屬訓練式）| **推薦主線** |
| O2 | A3 memory | 逐維 median 把所有窗壓成單一原型（每尺度 N 個合成 token），抹平多模態正常；論文 Table 5 的 all-pairs 相對 default 9 格平均 +0.040（8/9 上升），但 all-pairs 程式碼未釋出。**「異常污染 memory」假說被標籤計算否定**（每位置污染率約 2–12%，遠低於 median 的 50% breakdown；PROVISIONAL）| median → 同記憶預算的多原型（medoid/coreset）| 無 | **高**：PatchCore coreset、MuSc（ICLR 2024，test-set mutual scoring）、AnomalyDINO、ReMem（CVPR 2026 open access，抗污染動態 memory）| 條件備選；容易被視為拼接現成模組 |
| O3 | A7 Stage 2 | 整條序列單圖（1200×342 px），A3/A4 單點事件在圖上只約 0.7 px（PROVISIONAL）；33 格中 9 格 VLM4TS < ViT4TS（A3/A4 全部 6 格）；方法段說「每個候選以更大時間尺度重繪」，但程式碼只畫整條序列 | 每個候選加一張局部放大圖 | 無 | 中高：TAMA、visual zoom；訓練式 VLM 已很擁擠 | 與 O1 同根因；需付費 VLM，放第二階段 |
| O4 | A6 閾值 | μ+zσ 名目 α；最佳 α 跨資料集分散；oracle α 增益約 +0.05 | median/MAD（既有旗標）或 label-free 操作點 | 無 | 高（SPOT/EVT/conformal），審稿人視為後處理 | 只作為所有候選的評估配套 |
| O5 | A5 聚合 | 論文與程式碼不一致（harmonic/算術、quantile/top-mean）| 改成論文宣稱的版本 | 部分 | 低，但等同調參 | 重現性註記，不作題目 |
| O6 | A9 串流 | 全序列 detrend/min-max、全窗 memory、全序列 Gaussian 閾值都是離線 transductive | prefix memory + 因果閾值 | 無 | LOW | 原 benchmark 是離線任務，缺陷不在原任務，且需要多個開關；不推薦當主線 |
| O7 | A11 骨幹/層 | 取最後一層 token（論文寫 penultimate）、無 CLIP 正規化 | 換 DINOv2/SigLIP、改層 | 部分 | 換模組 | 不推薦（審稿人規則） |
| O8 | A8 成本 | memory pass 以 batch=1 再編碼一次 | 快取 embedding | 部分 | — | 純工程 |
| O9 | A10 多通道 | — | — | **COVERED** | HIGH | 停止（四次 STOP + MLLM4TS/VETime/Ericsson）|

逐點證據與 CPU 可否證檢查見 [vlm4ts_optimization_points.csv](evidence/vlm4ts_optimization_points.csv)；42 筆文獻見 [vlm4ts_landscape.csv](evidence/vlm4ts_landscape.csv)。

## 4. 推薦主線 O1：ViT4TS 的時間尺度覆蓋

**問題（先於技術）**：VLM4TS 的核心主張是用兩階段解決 resolution–context dilemma：Stage 1 用小窗看細節，Stage 2 用全序列圖看脈絡。但 Stage 1 的時間解析度固定為 1 點/像素欄、224 點窗；Stage 2 又把整條序列壓進約 1,200 px。對密集的單點異常（A3/A4，佔 75.5% 事件），兩階段都在錯誤的時間尺度上看：224 窗內常含多個事件（240 窗含 ≥2 事件的比例約 A3 39%、A4 34%，window 28 時約 1%；PROVISIONAL），Stage 2 則幾乎看不到這些事件。這個缺陷存在於**原論文、原 benchmark**，有作者自己的 oracle 證據，而且 MLLM4TS 與 VETime 都沒有在 training-free 框架內處理它。

**單一機制（實驗前二擇一並封存）**：
- (a) **時間尺度金字塔融合**：同一序列以 {224, 112, 56, 28} 點映射到 224 px 窗口；每個尺度沿用原本的 cross-patch memory 評分，再以 label-free 規則（例如各尺度先 robust 標準化再取 max）融合到同一時間軸。開關：時間尺度集合 {224} → {224,…,28}。
- (b) **每序列 label-free 選尺度**：用不讀標籤的準則（例如分數分布的集中度，或 memory 自一致性）只選一個尺度。

**必須打贏的對照**：
- 固定 224（論文 default）；
- **ACF 週期定窗**這個簡單 heuristic。若它就能拿到同樣收益，判 STOP，因為代表沒有機制貢獻；
- per-dataset oracle 窗，只作上界、不作宣稱；
- all-pairs memory（O2），用來確認收益不是 memory 帶來的。

**指標**：每個固定 α 的 F1，同時報 repo 計數與「每真實區間只計一次」的修正計數；threshold-free 的 AUC-PR/VUS-PR，用來分離「解析度」與「密集異常抬高 σ」兩種解釋；事件數加權與資料集平均都要報。F1-max 只作為與已發表數字對照。

**成本**（label-free、無訓練，但影像數會增加；用 n = ⌊(T−w)/(w/4)⌋+1 計算）：

| 序列 | w=224 窗數 | w=28 窗數 | 金字塔 {224,112,56,28} 總數 |
|---|---:|---:|---:|
| A3/A4（T=1680） | 27 | 237（8.8×） | 438（16.2×） |
| NAB Art（T≈4032） | 69 | 573 | 1,068（15.5×） |
| SMAP（T≈10619） | 186 | 1,514 | 2,831（15.2×） |

memory pass 另計。效率是 VLM4TS 的賣點，所以成本必須與品質一起報；方案 (b) 的成本較低。

**預先 STOP**：
1. 論文時期設定的重現差距 > 0.05（F1-max，A3 或 NAB），先停在重現；
2. ACF 窗或 per-dataset oracle 以外的簡單規則已達同等收益；
3. 修正 TP 計數後收益消失（代表收益來自碎片化）；
4. 非 A3/A4 資料集 F1 下降 > 0.02；
5. 成本 > 預先宣告的上限而無對應收益。

**已知風險**：
- 審稿人可能把「選窗」視為調參，所以必須是 label-free 機制，並以 ACF heuristic 作為否證對照；
- window 28 的證據只有 A3/A4，對其他資料集的影響 UNVERIFIED；
- A3/A4 的收益有一部分可能來自 Gaussian 閾值，而不是解析度。

**第一個低成本切片（未授權，僅提案）**：
1. 還原論文時期設定（`0be0fc5`、LAION 權重），在 CPU 或 kuo GB10 重跑 ViT4TS 於 Yahoo A3（100 條）與 NAB Art/AdEx；
2. 同時以 repo 計數與修正計數報 F1，並核對 Table 13–15；
3. 重現通過後，才做 w∈{224,28} 的 threshold-free 對照。

全程 0 VLM、0 訓練。

## 5. 若不走 O1 的替代

- **O2**（多原型 memory）的證據來自論文自己的 Table 5，但新穎性最弱，必須表述成「median 壓縮誤差」，並以 all-pairs 作為上界。
- **O3**（候選局部放大驗證）與 O1 同根因（時間↔像素解析度），需要付費 VLM（或改用免費 VLM，但就不能與 GPT-4o 數字比較），且 VLM 重複呼叫變異未知。適合在 O1 成立後當第二階段。

## 6. 證據限制（所有子任務的申報）

- 沒有任何 CLIP/VLM 推論，O1–O3 的「效果」全部來自論文表格或標籤層級計算。
- 依賴序列長度的數字（窗口事件密度、像素寬度、污染率）用 Table 4 總點數 ÷ 訊號數估計，標為 PROVISIONAL。
- 論文以 arXiv v2 文字抽取版閱讀；AAAI 正式版差異 UNVERIFIED。
- 引用覆蓋不完整：OpenAlex 只回 2 筆，改用 Semantic Scholar 補到 18 筆；「沒有人做 X」的陳述屬 provisional。
- MLLM4TS 只讀 v1；TMLR 終稿與程式碼都未取得。
- 審計子任務為讀標籤檔，經使用者核准存取 sintel-orion S3（只下載了 `datasets.csv` 與 `anomalies.csv` 兩個小文字檔）。

## 附件

- [vlm4ts_mechanism_audit.md](vlm4ts_mechanism_audit.md)：論文/程式逐軸審計、D1–D17 不一致清單
- [vlm4ts_optimization_points.csv](evidence/vlm4ts_optimization_points.csv)：11 列候選、證據指標、CPU 否證檢查
- [vlm4ts_paper_f1_per_alpha_parsed.csv](evidence/vlm4ts_paper_f1_per_alpha_parsed.csv)：論文 Tables 1/13–15 解析值
- [vlm4ts_dataset_geometry.csv](evidence/vlm4ts_dataset_geometry.csv)：11 資料集事件幾何（Orion 標籤）
- [mllm4ts_read_notes.md](mllm4ts_read_notes.md)、[mllm4ts_axis_coverage.csv](evidence/mllm4ts_axis_coverage.csv)
- [vlm4ts_landscape_notes.md](vlm4ts_landscape_notes.md)、[vlm4ts_landscape.csv](evidence/vlm4ts_landscape.csv)
- [vlm4ts_paper_precision_recall_parsed.csv](evidence/vlm4ts_paper_precision_recall_parsed.csv)：論文 Tables 7–9 precision/recall（含 Tweets 疑似對調的標註）
- [vlm4ts_yahoo_event_geometry.csv](evidence/vlm4ts_yahoo_event_geometry.csv)、[vlm4ts_yahoo_window_density.csv](evidence/vlm4ts_yahoo_window_density.csv)：Yahoo 事件長度與每窗事件密度（PROVISIONAL）
- [vlm4ts_label_diagnostics.py](evidence/vlm4ts_label_diagnostics.py)：產生上述標籤層級統計的腳本
- [vlm4ts_tp_fragmentation_check.py](evidence/vlm4ts_tp_fragmentation_check.py)：E1 碎片化 TP 檢查
