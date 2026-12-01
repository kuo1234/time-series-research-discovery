# #98 R2 P3｜文獻核對：readout-aligned（可微分多尺度 kNN 讀出）token adapter

查核日期：2026-12-01。範圍：P3 候選＝「在凍結 CLIP layer-12 token 上訓練殘差 adapter，訓練時走與推論同構的可微分 LMP 讀出（L=3×3、M=2×2 平均池化群組＋P 單 patch；各尺度對 window-disjoint 參考 view 取 min cosine，再取第 k=3 小；L/M 以調和平均映回 patch），並保持預訓練幾何」。本檔**不重複** [`LITERATURE.md`](../../LITERATURE.md) 與 [`LITERATURE_P2.md`](../p2/LITERATURE_P2.md)（VETime、Time-RCD、ViT4TS、AA-CLIP、AF-CLIP、InCTRL、CLIP-Adapter、Tip-Adapter、WiSE-FT、L2-SP、LwF、RKD/SPKD、OE、DRAEM 已在 P2），只補其未涵蓋或需更深讀的部分。未跑模型、未訓練、未改任何其他檔、未 commit。

驗證深度：**[FT]** 讀過方法／損失／推論／消融的關鍵段落（以 ar5iv／arXiv HTML 擷取後按關鍵字讀段落，**非逐頁通讀**）；**[ABS]** 只看摘要或搜尋摘錄；**[CODE]** 看過官方／基準程式原始碼片段；**[META]** 僅書目資訊。「未見」僅指本次有限搜尋（約 20 次網頁搜尋＋arXiv API＋逐篇擷取）內沒找到，不代表不存在。**不主張任何新穎性。**

## 0. 一眼結論

1. **「對凍結預訓練特徵訓練一個 head／adapter，讓訓練目標＝推論的 kNN 式分數」在影像 AD 已有直接先例：CAP（IJCAI 2022）**——損失就是推論分數（cosine 到 k 個正常近鄰的平均）本身，並加「對齊預訓練／適配空間」的約束項來避免 collapse。這是 P3「readout-aligned＋保幾何」概念上最近的前例，但它單尺度、影像級、只用正常資料、近鄰在**預訓練空間**固定選取（見 §1.1）。
2. **「記憶庫／kNN 感知的特徵適配」不是新概念**：CFA（K 近鄰 attractive＋第 K+j 近鄰 repulsive）、CAP、PANDA（用 kNN 評估但以 compactness 損失訓練）、MSC（cosine-kNN 評估）、REB（合成缺陷 SSL 後 kNN）皆是。其中 **PANDA／FYD／MSC／REB 的訓練目標≠推論讀出**，與我們 P2（P-only 訓練、LMP 評估）同型的不一致其實是常態；CFA、CAP 較接近一致。
3. **「多尺度（鄰域聚合）＋min 距離＋取最低 X% 平均」的 LMP 類讀出在影像域已有 training-free 先例：MuSc（ICLR 2024）、WinCLIP（CVPR 2023）**。我們沒查到任何「把這種多尺度 kNN 讀出放進訓練迴圈」的工作（§2）。
4. **可微分排序／top-k／連續 kNN 的算子已齊備**（NeuralSort、SoftSort、OT top-k、Blondel 快速排序、N3Net 的 kNN 連續鬆弛），但**未找到把它們用在異常分數訓練**的 AD 論文（搜尋一次無結果，非窮盡）。
5. 時序端：2025–26 的 vision-TSAD 多為「VLM 微調」（ViTs、VisAnomReasoner）或 training-free（ITF-TAD），**未見**「對 ViT4TS 的凍結 CLIP patch token 做 adapter、以 reference-kNN 讀出訓練」的後續（§4）。
6. 頻率簡單對照：TSB-AD 內有 **SR、FFT**（[CODE]）；Time-RCD 以 **MovingVar** 當輕量統計對照（[FT]）。**STFT 能量、spectral centroid、ZCR 並非 TSB-AD／Time-RCD 的標準 baseline**——可當自建 simple frequency control，但不可稱「標準 baseline」（§5）。

## 1. 與 kNN／memory-bank 讀出對齊的訓練目標

### 1.1 比較表（只列最近者）

| 方法與來源｜深度 | 機制（訓練 → 推論） | 訓練／凍結 | 監督 | 訓練目標＝推論讀出？ | 與 P3 重疊與具體差異 |
| --- | --- | --- | --- | --- | --- |
| **CAP**（Gui et al., IJCAI 2022）[FT 關鍵段]｜[arXiv 2112.02597](https://arxiv.org/abs/2112.02597)；[IJCAI](https://www.ijcai.org/proceedings/2022/286)；[程式](https://github.com/TabGuigui/CAP)（未檢視） | 對輸入先在**預訓練空間**用記憶庫找 k 個正常近鄰，再用共享的線性投影 head 映射；損失 `L_S = 1 − cos(ẑ_i, ẑ_i^n)`（`ẑ^n` 為適配後近鄰平均），加約束項 Ω「輕微對齊預訓練與適配空間」；推論分數同為 `1 − cos(ẑ, ẑ^n)`。作者明寫假設「預訓練空間的 k 近鄰在適配空間仍是近鄰」。 | 預訓練網路凍結，僅訓練線性 head（＋reformed self-attention） | 單類、只有正常資料（CIFAR、MVTec，影像級 AUROC） | **是**（同一個 cosine 分數；但近鄰索引固定來自預訓練空間，未隨適配重選） | **高（概念）**：readout-aligned＋保幾何約束已有。消融（Table）顯示 λ=0 時 AUROC 95.1，低於無適配 96.6；λ≥1 約 97.0——即**無幾何約束的 readout-aligned 訓練會比不適配更差**，這是 P3 必須設的對照。差異：多尺度、k-th min（非 mean-of-k）、近鄰重選（可微分）、合成異常負樣本、時序 line-plot、窗口分離參考 view。 |
| **CFA**（Lee et al., IEEE Access 2022）[FT 關鍵段]｜[arXiv 2206.04325](https://arxiv.org/abs/2206.04325)；[程式](https://github.com/sungwool/CFA_for_anomaly_localization)（僅見連結，未檢視） | patch descriptor φ 作用於凍結 CNN 特徵；對每個 patch 以 NN 搜尋記憶庫，`L_att` 把 φ(p) 拉進以 K 個近鄰為中心的超球（hinge `max{0, D−r²}`），`L_rep` 以第 K+j 近鄰作 hard negative 推開；記憶庫以 EMA 更新；推論＝對記憶庫的最近鄰距離 | 凍結 backbone；訓練 φ（記憶庫 EMA 更新，非梯度學習） | 只有正常資料 | **大致是**（訓練與推論都用 patch→記憶庫 NN） | 中高：「kNN 感知的 patch 特徵適配」＋「用第 K+j 近鄰作排序式負樣本」已有。我所讀段落沒看到 soft top-k／可微排序，近鄰以離散索引選取（僅限所讀段）。單尺度、normal-only、影像。 |
| **PANDA**（Reiss et al., 2021）[FT 關鍵段]｜[arXiv 2010.05903](https://arxiv.org/abs/2010.05903) | 全微調 ImageNet 預訓練 ResNet，以 DeepSVDD 式 compactness 損失 `Σ‖ψ(x)−c‖²`；**防 collapse**：(i) sample-wise early stopping（逐樣本決定停止迭代，以泛化準則）；(ii) EWC（以預訓練資料 100 個 mini-batch 估 Fisher 對角，約束對重要權重的位移）。推論用 kNN 或到中心距離 | 微調整個網路（EWC 需預訓練資料） | 單類；另有 OE 設定（外部離群資料） | **否**（compactness 訓練、kNN 評估）。文中 kNN 比到中心距離約 +2%（CIFAR10：96.2 vs 94.2） | 中：collapse 的**現象學**（正常樣本維持緊密、異常先遠離後「collapse」，EWC 可延後）與我們 P1 殘差失控同類。差異：PANDA 的 collapse 來自「只有正常資料＋緊致損失」；我們有合成異常負樣本，機制不同（需自行驗證，不可直接類比）。EWC 需要 CLIP 預訓練資料，不可得 → 只能以特徵／排序保持替代。 |
| **MSC / Mean-Shifted Contrastive**（Reiss & Hoshen, AAAI 2023）[FT 關鍵段]｜[arXiv 2106.03844](https://arxiv.org/abs/2106.03844) | 把預訓練特徵「均值平移」後做角度式對比損失（論文論證：標準 contrastive 在緊致的預訓練特徵上條件不良）；推論用 k 近鄰 cosine 距離和 `Σ(1−sim)` | 微調（含預訓練特徵初始化） | 單類 | **否**（對比訓練、kNN 評估） | 中：與我們「per-view common-mode removal」同族（去除共同分量後再做 cosine）。我讀到的是「mean-shifted」與評分式；中心的精確定義依我對該文的理解為預訓練特徵的訓練集均值，**未逐字核對**。差異：我們是 per-view（view 內）去共模，不是全域均值。需「無訓練的全域均值／per-view 均值置中」做純事後對照以分離「去共模」與「學習」的貢獻。 |
| **REB**（Lyu et al., 2023）[ABS＋目錄]｜[arXiv 2308.12577](https://arxiv.org/abs/2308.12577)；[程式](https://github.com/ShuaiLYU/REB)（未檢視） | DefectMaker 合成缺陷的自監督任務做領域適配，再以 local-density KNN 對記憶庫打分 | 訓練特徵網路 | 合成缺陷（自監督） | **否**（SSL 任務訓練、LDKNN 推論） | 中：「合成異常監督＋kNN 讀出」的組合已有；差異同上（未對讀出本身求導）。 |
| **SimpleNet**（Liu et al., CVPR 2023）[ABS＋摘錄]｜[arXiv 2303.15140](https://arxiv.org/abs/2303.15140) | 凍結特徵抽取＋淺層 feature adapter；訓練時在適配後正常特徵加 Gaussian noise 當合成負樣本，判別器區分；推論丟棄生成器、無記憶庫 | adapter＋判別器 | 特徵空間合成異常 | **否**（判別器讀出，不是 kNN） | 低中：「凍結特徵＋adapter＋特徵空間合成負樣本」已有；無 kNN。 |
| **ReContrast**（Guo et al., NeurIPS 2023）[FT 關鍵段]｜[arXiv 2306.02602](https://arxiv.org/abs/2306.02602) | 微調 encoder 與 decoder，stop-gradient 防 pattern collapse；損失為 3 個特徵層的 regional cosine（`Σ_{k=1..3}` 逐層平均）＋global cosine；異常圖＝各層 enc–dec cosine 距離上採樣後相加 | 微調 encoder／decoder | 只有正常資料 | **是**（訓練最小化的就是推論的多層異常圖；**多尺度和**一致） | 中（僅對「多尺度訓練＝多尺度推論」這一點）：讀出是重建式非 kNN。 |
| **FYD**（Zheng et al., 2021／ICME 2022）[FT 關鍵段]｜[arXiv 2110.04538](https://arxiv.org/abs/2110.04538) | coarse-to-fine 對齊＋non-contrastive（stop-gradient）密集特徵適配；推論用 PaDiM 式逐位置 Gaussian Mahalanobis | 訓練 CNN | 正常資料 | **否**（對齊訓練、Mahalanobis 讀出） | 低：說明「訓練≠讀出」在 patch 級適配文獻亦常見。 |
| **DN2**（Bergman et al., 2020）[ABS]｜[arXiv 2002.10445](https://arxiv.org/abs/2002.10445)；**AnomalyDINO**（Damm et al., WACV 2025）[ABS]｜[arXiv 2405.14529](https://arxiv.org/abs/2405.14529) | 預訓練特徵＋（patch 級）kNN，無訓練 | 全凍結 | 無 | —— | 低：「凍結特徵＋kNN 本身已很強」的基線；P3 的增量必須扣除它。 |

### 1.2 可微分排序／top-k／kNN 算子（皆只見摘要 [ABS]；未讀全文）

- [NeuralSort](https://arxiv.org/abs/1903.08850)（Grover et al., 2019）、[SoftSort](https://arxiv.org/abs/2006.16038)（Prillo & Eisenschlos, 2020）、[OT 式可微分 top-k](https://arxiv.org/abs/2002.06504)（Xie et al., 2020）、[Fast Differentiable Sorting and Ranking](https://arxiv.org/abs/2002.08871)（Blondel et al., 2020）、[Neural Nearest Neighbors Networks](https://arxiv.org/abs/1810.12575)（Plötz & Roth, NeurIPS 2018；kNN 選取的連續確定性鬆弛，溫度→0 還原 kNN；**N3Net 是對 kNN 選取求導的標準前例**）。[NCA](https://cris.biu.ac.il/en/publications/neighbourhood-components-analysis-2/)（Goldberger et al., 2004）[META]：可微 kNN 分類的經典。
- **未見**把上述算子用於「AD 分數／異常圖」的訓練：本次一次搜尋「anomaly detection differentiable top-k / soft sorting」無結果（非窮盡）。CFA、CAP 皆以離散索引取近鄰。
- 工程提醒（**推論，非文獻結論**）：第 k 小與 min 在 PyTorch 為次梯度（梯度只流向被選中的那一對 token），不一定需要 soft sort；是否需要平滑鬆弛應以實驗決定。因此 P3 應把「硬選取＋直通梯度」列為基線，soft top-k 為變體，而不是預設必要。

## 2. 多尺度／多解析度：訓練與推論一致性

| 方法與來源｜深度 | 多尺度機制 | 是否訓練／讀出 | 與 P3 關係 |
| --- | --- | --- | --- |
| **WinCLIP**（Jeong et al., CVPR 2023）[FT 關鍵段]｜[arXiv 2303.14814](https://arxiv.org/abs/2303.14814) | 小／中尺度視窗特徵＋penultimate patch 特徵；重疊視窗分數以**調和平均**聚合（偏向「正常」的預測）；WinCLIP+ 為三個尺度各建 few-shot 參考記憶 | **無訓練**（zero-/few-shot） | LMP 的「多尺度群組＋調和平均」血統。**調和平均映回屬已知手法，不可宣稱**。 |
| **MuSc**（Li et al., ICLR 2024）[FT 關鍵段]｜[arXiv 2401.16753](https://arxiv.org/abs/2401.16753) | LNAMD：對 ViT patch token 做 r×r 鄰域聚合，r∈{1,3,5}、多個 ViT stage；MSM：每個 token 對其他無標籤影像所有 token 取 **min L2**，再取最低 X%（image 層 IA 用最低 30%）平均；各 (stage, r) 的分數**算術平均** | **無訓練、無提示** | **對 LMP 讀出最近的 training-free 影像先例**（鄰域聚合多尺度＋min＋取低端 X%）。差異：MuSc 對其他測試影像互評；LMP 用 window-disjoint 參考 view、第 k 小、調和映回。 |
| **AnomalyCLIP**（Zhou et al., ICLR 2024）[FT 關鍵段]｜[arXiv 2310.18961](https://arxiv.org/abs/2310.18961) | 多個中間層 patch 特徵＋DPAM；以 glocal 損失（全域＋逐像素）優化 prompt；推論用同一組文字相似度圖 | 凍結 CLIP，訓練 prompt | **訓練目標＝推論讀出**（文字提示式讀出，非 kNN）；監督為輔助資料集的真實異常＋mask。 |
| **April-GAN**（Chen et al., VAND 2023）[ABS]｜[arXiv 2305.17382](https://arxiv.org/abs/2305.17382)；**AdaCLIP**（Cao et al., 2024）[ABS]｜[arXiv 2407.15795](https://arxiv.org/abs/2407.15795) | 前者在 CLIP 多階段 patch 特徵後加線性層映到聯合空間，與文字比對；後者學習靜態／動態混合 prompt | 凍結 CLIP＋可訓練層／prompt | 同為「訓練與推論共用文字相似度圖」；皆需輔助真實異常資料。 |
| **ReContrast** | 見 §1.1：三層損失之和＝三層圖之和 | 微調 | 多尺度一致訓練的另一例（重建式）。 |
| **VETime AWCL** [FT 關鍵段，v4 消融敘述]｜[arXiv 2602.16681v4](https://arxiv.org/abs/2602.16681) | 「multi-scale」指**短事件 vs 長事件窗**的對比（local / global anomalies），不是特徵尺度讀出 | 見 P2 | 不是 multi-scale kNN 讀出一致性；輸出為分類頭。 |

- **「train–test readout mismatch」的度量學習文獻**：本次搜尋**未找到**專門討論「訓練損失與 kNN 讀出（含 pooling／第 k 小）不一致」的論文。僅見相近的一般性原則：FLYP（[arXiv 2212.00638](https://arxiv.org/abs/2212.00638) [ABS]，微調時沿用預訓練目標）、LP-FT（[arXiv 2202.10054](https://arxiv.org/abs/2202.10054) [ABS]，微調會扭曲預訓練特徵、損害 OOD）；以及 [A Metric Learning Reality Check](https://arxiv.org/abs/2003.08505) [ABS]（講評估協議，非讀出不一致）。因此「readout-aligned」在我們這裡只能作為**待測假設**，不應寫成「文獻已證明對齊必勝」。
- PaDiM／PatchCore 的聚合（多層串接、局部鄰域感知、coreset）本次未重讀，沿用 [PatchCore 描述](https://anomalib.readthedocs.io/en/v2.0.0/markdown/guides/reference/models/image/patchcore.html) 僅屬 [META]。

## 3. 保持預訓練幾何／避免 collapse（只補 P2 沒有的）

- **PANDA**（§1.1）[FT 關鍵段]：compactness 損失下，正常樣本相對距離維持緊密，異常樣本一開始遠離、之後「collapse」；EWC 可延後 collapse，early stopping 逐樣本。**重要限制**：其 Fisher 需預訓練資料；我們無 CLIP 預訓練資料可用，故只能走特徵空間版本（P2 §3 的 L2-SP 特徵版／SPKD／RKD／LwF 排序蒸餾）。
- **DeepSVDD**（Ruff et al., ICML 2018）[META；頁面已開啟確認書目]｜[PMLR v80](http://proceedings.mlr.press/v80/ruff18a.html)：PANDA 文中的描述是平凡解 ψ=c，並以「移除偏置」等結構限制抑制；PANDA 指出這同時限制適配增益。
- **CAP 約束項 Ω** [FT 關鍵段]：對齊預訓練與適配空間的「輕微」約束；其消融表明移除（λ=0）會**低於不適配**，而 λ 在 1–100 間表現平台狀（約 97.0）。這是最貼近「在 kNN 讀出上保幾何」的直接證據，但為線性 head＋單類＋影像。
- **Mean-shift（MSC）**：把「預訓練特徵集中且共模大」視為最佳化條件問題；對我們的 per-view common-mode removal 提供類比，但屬 [FT 關鍵段＋推論]。
- **EWC**（[arXiv 1612.00796](https://arxiv.org/abs/1612.00796)）[ABS]、**L2-SP**（[arXiv 1802.01483](https://arxiv.org/abs/1802.01483)，標題為 *Explicit Inductive Bias for Transfer Learning with Convolutional Networks*）[ABS]、**WiSE-FT**（[arXiv 2109.01903](https://arxiv.org/abs/2109.01903)）[ABS]、**LP-FT**（[arXiv 2202.10054](https://arxiv.org/abs/2202.10054)）[ABS]：皆是通用前例；P3 若用，只能算必要基線，不可當貢獻。
- **關鍵差別（供設計，非文獻結論）**：CAP／PANDA／MSC 的保幾何對象是「單向量的表徵」；P3 要保的是「kNN 排序結構」（token→參考 view 的近鄰相對順序與距離分佈）。這一層我們未見直接前例（見 §6(b)）。

## 4. 合成監督 TSAD 與 vision-TSAD（只加新的）

- **VETime / Time-RCD**：已在 P2。補充：兩者均**無**以參考 kNN 讀出的訓練；VETime 的「multi-scale」是短／長事件窗（上表）；Time-RCD 全程 zero-shot、以大 context 內部建立相對正常。
- **ViTs**（Wang et al., 2025）[ABS]｜[arXiv 2510.04710](https://arxiv.org/abs/2510.04710)：把 KPI 曲線轉成圖，VLM 以三階段（Chain-of-TS）微調，目標「train once, infer across scenarios」、支援可變長度。與 P3 差異：LLM／VLM 微調、非凍結 CLIP token＋kNN。
- **VisAnomReasoner / VisAnomBench**（Zhou et al.，arXiv 2026-05，v3 2026-11）[ABS]｜[arXiv 2605.30344](https://arxiv.org/abs/2605.30344)：參數高效微調的 VLM，產生有依據的解釋；非 token-kNN。
- **VisualTimeAnomaly**（Xu et al., 2025）[ABS]｜[arXiv 2502.17812](https://arxiv.org/abs/2502.17812)；**TAMA**（[arXiv 2411.02465](https://arxiv.org/abs/2411.02465)）[ABS]：MLLM 看折線圖的評測／few-shot 分析，均不訓練 token 讀出。
- **ITF-TAD**（Namura & Ichikawa, 2024）[ABS]｜[arXiv 2408.14756](https://arxiv.org/abs/2408.14756)：小波圖像化＋影像基礎模型，training-free；與 LITERATURE.md 的 PRISM／小波圖像化相鄰。
- **Time-VLM**（[arXiv 2502.04395](https://arxiv.org/abs/2502.04395)）：預測任務，P2 已列。**「TimeVLM-AD」**：本次搜尋**未找到**該名稱的論文。
- 清單來源 [D2I-Group/awesome-vision-time-series](https://github.com/D2I-Group/awesome-vision-time-series) [META，僅按 anomaly 關鍵字掃描]。
- **未見**：對 ViT4TS（[AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39319)，已確認全程 zero-shot、不微調）的凍結 CLIP patch token 加 adapter，並以參考 kNN 讀出訓練的後續工作（2025–2026 搜尋範圍內）。

## 5. 簡單頻率變化對照：哪些是標準、哪些是自建

| 基線 | 來源／深度 | 機制要點 | 是否適合當「simple frequency control」 |
| --- | --- | --- | --- |
| **SR**（Spectral Residual） | [Ren et al., KDD 2019, arXiv 1906.03821](https://arxiv.org/abs/1906.03821) [ABS]；[TSB-AD `SR.py`](https://github.com/TheDatumOrg/TSB-AD/blob/main/TSB_AD/models/SR.py) [CODE 片段] | 序列 min-max 後取 FFT，log 振幅減去（window_amp=100 的）移動平均得 spectral residual，逆 FFT 得 saliency，再相對移動平均計分 | **標準**，TSB-AD 內建（模型清單另有 [FFT.py](https://github.com/TheDatumOrg/TSB-AD/blob/main/TSB_AD/models/FFT.py)）。但 SR 偏向「整窗頻譜顯著性」（尖峰／突變），對**局部頻率改變**不是設計目標（**推論**）。 |
| **TSB-AD FFT** | [程式 `FFT.py`](https://github.com/TheDatumOrg/TSB-AD/blob/main/TSB_AD/models/FFT.py) [CODE 片段] | 改編自 TimeEval：只保留最低 k 個頻率（預設 5）做 iFFT 重建，殘差 `|f2−data|` 超過均值者再做局部鄰域檢查與區域聚合 | **標準**，但本質是「全域低通重建殘差」，對區間內頻率變化的敏感度要自行驗證（只讀了片段）。 |
| **MovingVar** | [Time-RCD §3 baseline 說明，arXiv 2509.21190v5](https://arxiv.org/abs/2509.21190) [FT 關鍵段] | 「簡單移動視窗變異數偵測器」，用來檢驗輕量統計是否能解釋增益；文中結論是 Time-RCD 不能被簡單變異數解釋，但「簡單統計仍是有意義的競爭者」 | **有先例**（Time-RCD 論文），**不在** TSB-AD 的 models 目錄（我檢視了清單，沒有 MovingVar）；需自行實作並說明視窗長度。 |
| **局部 STFT 帶內能量／spectral centroid／ZCR** | 未在 TSB-AD 模型清單、Time-RCD baseline 中見到 [CODE／FT 範圍內] | —— | **自建控制**，非「標準 TSAD baseline」；可用，但需預先凍結規格（視窗、hop、頻帶、標準化、回投規則）並說明來源為自定。LITERATURE.md 的 Dual-TF 局部 FFT 可作「有論文前例的局部頻譜」引用。 |

另：`TSB-AD`（Liu & Paparrizos, NeurIPS 2024 D&B，[GitHub](https://github.com/TheDatumOrg/TSB-AD)）[META／CODE 目錄] 為標準評估框架。

## 6. 結論

### (a) 明確屬先例（不要主張）

1. 凍結預訓練特徵＋可訓練 head／adapter 做 AD 特徵適配；殘差／約束防 collapse（CAP、AA-CLIP、PANDA、CFA、SimpleNet、ReContrast、FYD）。
2. **訓練目標＝推論 kNN 式分數＋約束預訓練對齊**（CAP）；記憶庫感知／K 近鄰＋第 K+j 近鄰負樣本（CFA）。
3. 合成缺陷／特徵噪聲當負樣本訓練 adapter（REB、SimpleNet、DRAEM；時序端 VETime／Time-RCD）。
4. 多尺度鄰域聚合＋min 距離＋取低端 X% 的 training-free 讀出（MuSc）；多尺度視窗＋調和平均聚合（WinCLIP）；多尺度分數於訓練與推論一致（ReContrast 為重建式、AnomalyCLIP 為文字式）。
5. Mean-shift／中心化以改善預訓練特徵條件（MSC）；對 kNN 選取求導的連續鬆弛與可微分排序算子（N3Net、NeuralSort、SoftSort、OT top-k、Blondel）。
6. 凍結視覺＋時序數值分支、短／長事件分開平均（VETime）。

### (b) 查核範圍內仍「未見」的差異（不是新穎性主張）

1. 對 **LMP 型多尺度、window-disjoint 參考 view、第 k 小、調和映回**的整條讀出求導，並以它當訓練前向路徑：**未見**。
2. 在 kNN 讀出上以**合成事件負樣本**（event-balanced pairwise ranking）訓練，且同時保持 **kNN 排序結構**（非僅表徵）：**未見**。CAP／CFA／PANDA／MSC 僅正常資料；REB／SimpleNet 用合成負樣本但目標非 kNN 讀出。
3. 近鄰在**適配後空間重新選取**（可微分）vs CAP 假設的固定預訓練空間近鄰：**未見**對比。
4. **ViT4TS 式 line-plot CLIP token** 上的 adapter：**未見**（§4）。
5. 「訓練讀出 × 評估讀出」交叉矩陣（P / L / M / LMP）的量化報告：**未見**（§2 末）。
6. per-view common-mode removal 與 MSC mean-shift 部分重疊；per-view 版本本身：**未見**，但很可能只是 MSC 的變體，不宜主張。

### (c) 建議的公平對照／基線

1. **讀出對齊的核心消融**（同容量、同資料、同步數、同 seed）：identity／凍結 LMP；P2（P-only 訓練）；P3（LMP 訓練）；另做 L-only、M-only 訓練；報 **訓練讀出 × 評估讀出**矩陣（P/L/M/LMP）。
2. **近鄰選取對照**：CAP 式固定預訓練空間近鄰（stop-grad 索引）vs 硬選取＋直通梯度 vs soft top-k（NeuralSort／SoftSort／OT，溫度可調）。
3. **保幾何對照**：無約束（CAP 的 λ=0 類，預期可能低於 identity，須報告）；特徵 L2／L2-SP 特徵版；CAP 式「適配—預訓練對齊」Ω；SPKD／RKD；LwF 式非事件點分數蒸餾；WiSE 式殘差縮放 α 掃描。α／λ、early stopping 一律只用**合成驗證＋留一生成器家族**選，不用 DEV 真實資料。
4. **去共模純事後對照**：無訓練的全域均值置中、per-view 均值置中（MSC 類比），分離「去共模」與「學習」。
5. **無合成異常、只有 normal-only 的 kNN 對齊目標**（CFA／CAP 式 attractive 項）與 SimpleNet 式特徵噪聲負樣本，檢驗合成事件監督是否必要。
6. **training-free 多尺度讀出變體**：MuSc 式（r∈{1,3,5}、算術平均、最低 X%）vs LMP（調和映回、第 k 小）——確認增益不是讀出本身。
7. **時序外部對照**：VETime、Time-RCD 公開權重（P2 §4(c)7）；簡單對照用 SR、TSB-AD FFT、MovingVar，並加**自建局部 STFT 帶內能量**（預先凍結規格，標明自建）；spectral centroid／ZCR 為可選。
8. **評估契約**：同窗、同時間軸；VUS-PR／AP 與事件類型分層（弱局部、長事件、頻率／相位）；不用 test-best 門檻、point adjustment 或 POT 結果與本地操作點混比；報 FAR／長事件覆蓋代價。

## 7. 未查核清單

- CAP、CFA、REB 的官方程式未檢視；CAP 的 Ω 具體形式與 reformed self-attention 細節只讀到概述。
- PANDA 的 early stopping 準則細節、MSC 中心的精確定義未逐字核對；FYD 只讀到訓練／推論描述。
- NeuralSort、SoftSort、OT top-k、Blondel、N3Net、LP-FT、FLYP、EWC、L2-SP 僅摘要層級。
- WinCLIP／MuSc／AnomalyCLIP 僅讀關鍵段（未讀附錄、官方程式）；April-GAN、AdaCLIP、AnomalyDINO 只讀摘要。
- TSB-AD `FFT.py`、`SR.py` 只看程式片段，未確認與原 TimeEval／SR 論文逐行一致；STFT／centroid／ZCR 為「未在所查來源中見到」，非「確定不存在」。
- 「train–test readout mismatch」一般度量學習文獻、可微分排序用於 AD 的搜尋都只做 1–2 次，覆蓋度低；可再以 Semantic Scholar 引用鏈補查 CAP／CFA 的後續工作。
