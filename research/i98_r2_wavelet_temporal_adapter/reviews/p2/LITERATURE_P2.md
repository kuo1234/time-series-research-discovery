# #98 R2 P2｜文獻／官方程式核對：凍結 CLIP token adapter 的負遷移修復

查核日期：2026-12-01。範圍：為 P2 候選（event-balanced objective、geometry-preserving residual、獨立 raw guide、更好的 validation）找最近的先例與可驗證的差異。本檔**不重複**既有 [`LITERATURE.md`](../../LITERATURE.md)（PRISM、FE-CLIP、RC-WMRAD、Dual-TF、TFCdetector、LEFT、CATCH 等已在該檔），只補它沒有細讀的部分。本次未跑任何模型、未訓練、未下載權重。

驗證深度標記：**[FT]** 讀過全文關鍵段落；**[ABS]** 只看摘要或搜尋摘錄；**[CODE]** 檢視過官方程式；**[META]** 只有書目資訊。**本檔不主張任何新穎性**；「未見於已查文獻」只代表在下述有限查核範圍內沒找到，不代表不存在。

## 0. 一眼結論

1. **「合成異常監督＋凍結視覺 ViT＋1D 數值分支＋時間對齊」已有完整先例（VETime）**，且與我們 P1 的前提（synthetic-supervised、zero-shot 對真實資料）同類。但 VETime 是端到端訓練約 1.58 億參數（含凍結的 MAE-Base 約 0.86 億），輸出是分類頭，**不是**對凍結 token 做 reference kNN；它沒有「保護原 kNN 幾何」的設計。
2. **「residual adapter＋殘差比例控制」在 CLIP 異常偵測是已知手法**：AA-CLIP 用凸組合 `λ·res + (1−λ)·x`、λ=0.1，並報告非殘差 adapter 會崩壞（見 §2.3）。我們 P1 的 `x + s·D(...)` 相對殘差 1–19，等同沒有這個保護；這比較像「已知失敗模式」，不是新現象。
3. **event-balanced 目標的最近先例是 VETime 的 AWCL**（短事件與長事件分開平均），不是專門的 event-balanced loss 文獻；我沒有查到專門的 TSAD 事件均衡損失論文。
4. 官方 ViT4TS 沒有任何 adapter／微調（論文與程式皆為凍結，見 §1.3）；本次搜尋沒有找到「ViT4TS 加 adapter」的後續工作（搜尋有限）。

## 1. 最近的三個時序工作

### 1.1 VETime（Yang et al.）[FT 正文 §3–4、附錄 B–D；CODE 僅 README／目錄；未讀模型檔]

- 來源：[arXiv 2602.16681v4](https://arxiv.org/abs/2602.16681)（HTML 全文：<https://arxiv.org/html/2602.16681v4>）；官方程式 <https://github.com/yyyangcoder/VETime>（README 稱 NeurIPS 2026 接受；權重指向 HF `yyyang0/VETime-checkpoints`，**未下載**）。
- **視覺端（凍結）**：Traceable Image Conversion 把 {原序列, DLinear 趨勢, 剩餘} 各自 min-max 成 R/G/B，依 autocorrelation 週期折疊成 224×224；凍結 MAE ViT-Base（附錄 B.5）。Table 13 內 CLIP-Base 比 MAE-Base 略差（NAB VUS-PR 32.72 vs 32.98；WSD 30.90 vs 33.85；YAHOO 86.12 vs 88.61），作者推測重建式預訓練保留更多細節（推測，非因果證據）。
- **時序端**：Time-RCD 的 Transformer（附錄 B.5：輸入 patch 16、特徵 512），以 LoRA r=8、α=16 微調。
- **PTA 對齊**：視覺 token 反折疊回 1D、沿時間軸線性插值到時序 patch 數、沿週期軸 average pool，再加可學習 positional encoding、投影與 self-attention。
- **AWCL**：只在合成預訓練期間用。以每個異常段為中心取 `Lw = 2La` 的窗；`La ≤ 1` patch（短事件）用 intra-window 對比（視覺異常 token 為 anchor、對應時序 token 為正例、窗內正常時序 token 為負例）；`La ≥ 2`（長事件）用 inter-window 對比（窗內平均池化）。損失對短／長事件**各自**取 `1/Ws`、`1/Wl` 平均（式 3），即事件層級平均而非逐點平均。patch 標籤採「patch 內任一時間點異常即為 1」。
- **TMF**：softmax 路由三個專家（TS／V／A），並加 load-balancing 負熵；重建為輔助任務（作者稱可緩解對稀疏標籤過擬合；對應消融 D.4 本次未細讀）。
- **總損失**：`BCE + MSE + λaw·Law + λe·Le`（λaw=0.1、λe=0.2、τ=0.1）。
- **訓練資料**：沿用 Time-RCD 的合成語料，正文稱 0.5B 點（Time-RCD v5 稱 2.5B 為完整語料，兩者規模敘述不同，本次未釐清）。AdamW lr 5e-4、batch 32、最多 25 epoch、patience 4；模型選擇只用合成驗證集。
- **參數量**（Table 12）：僅時序基線 37.06M；VETime 157.96M；size-matched 的 Dual-TS 160.49M。
- **評估**：TSB-AD 11 單變量＋15 多變量資料集；Affiliation-F1、F1-T、Standard-F1、VUS-PR；二值指標用無標籤 POT（q=1e-4）；strict zero-shot＝無目標域訓練；5 seed 重訓與 bootstrap CI 見附錄 C.2。Table 2 與 ViT4TS／VLM4TS 比較（NAB、YAHOO、SMAP、MSL）。
- 與我們的差異：輸出是學出來的逐點分類頭，**沒有** reference kNN、min cosine distance、top-25% 行、LMP 讀出；沒有凍結 token 的相對殘差或 kNN 幾何保護；沒有對「合成事件類型 → 負遷移」做逐類型分析（本次所讀範圍內）。

### 1.2 Time-RCD（Lan et al.）[FT 正文 §2–3、附錄 B 目錄；CODE 僅 README]

- 來源：[arXiv 2509.21190v5](https://arxiv.org/abs/2509.21190)（HTML：<https://arxiv.org/html/2509.21190v5>）；官方程式 <https://github.com/thu-sail-lab/Time-RCD>（README 稱 ICML 2026；只含推論 API，訓練／評估在 `tsb-ad-integration` 分支，**未檢視**）。
- 機制：標準 encoder-only Transformer，variate-window tokenization；anomaly head（BCE）＋遮罩重建（15% patch 遮罩，僅訓練時當輔助，推論丟棄）。「RCD」＝以大 context（固定 5000）讓 attention 自行建立「相對於本序列 context 的正常」，反對以固定形態記憶正常。
- 監督：四階段合成語料（趨勢＋季節＋噪聲、DAG／ARX 多變量耦合、超過 20 種異常含頻率偏移／相位跳變／pattern 替換、token 級標籤）。**全程 zero-shot 評估**，16 資料集 × 4 指標。
- 與本任務相關的兩個事實：(a) 消融（§3.4）比較「in-context 注入」與 DADA 式注入：DADA 注入的 VUS-PR 略高但 F1-T 低 6.4 pp、Standard-F1 低 6.1 pp，真實資料＋DADA 增強則大幅更差，即**注入風格改變指標取捨**；(b) 比較了簡單的 MovingVar 基線，在變異數型異常上有競爭力，所以簡單統計對照有意義；(c) 作者承認視窗內異常很多時（如 Stock）異常會被吸收進局部參考。
- 與我們的差異：整個模型從頭預訓練（VETime 的 Table 12 以 37.06M 為其時序基線，是否等同公開 checkpoint 未驗證）；不使用凍結視覺骨幹；沒有 adapter。

### 1.3 ViT4TS／VLM4TS（He et al., AAAI 2026）[FT 方法、消融、附錄目錄；CODE 已檢視 ZLHe0/VLM4TS `8ab8c16`]

- 來源：[arXiv 2506.06836v2](https://arxiv.org/abs/2506.06836)；[AAAI 版](https://ojs.aaai.org/index.php/AAAI/article/view/39319)；程式 <https://github.com/ZLHe0/VLM4TS>（另有鏡像 <https://github.com/ga13234624/VLM4TS_ORI>，未比對）。
- 論文原始評分（逐字讀過）：窗長 `Lw` = 影像寬、stride `⌊Lw/4⌋`，無軸線折線圖、全序列同一 y 軸範圍；凍結 CLIP vision encoder，取 **penultimate** 的完整 patch feature map；用 kernel k、stride 1 的 average pooling 做多尺度；對每個 patch 以 `min_r [1−cos(L_i[p], L_j[r])]` 對其他窗的所有 patch 取最小，再對 `j≠i` 取 **median**；主實驗用 **median-reference 變體**（先對所有窗取 token 中位數建單一參考圖再打分），min-reference 版本在附錄；多尺度以調和平均融合；逐 patch 分數映回時間軸、重疊平均成 `P×T` 圖，再對每個時間點的各列取 **q=0.25 分位數**；門檻為分數的 Gaussian 分位數。
- **確認**：全程 zero-shot、無任何微調或 adapter；消融（Table 3）顯示去掉 patch-level、cross-patch、column-wise、multi-scale 都退步。
- **程式觀察**（[CODE]）：`CLIP_AD` 以 `open_clip` `ViT-B-16`、`pretrained='openai'`、`output_tokens=True` 建模型，`encode_image` 回傳 patch tokens，另有 `kernel_size=48/32` 的 pooling mask；`model_utils.py` 內有對參考做 median 與 `dissim.min()` 的計算。**未追蹤** `output_tokens` 實際對應哪一層，故不能斷言與論文「penultimate」是否一致。
- **對我們的提醒**：官方預設是 OpenAI 權重的 ViT-B-16@224，而我們用 `ViT-B-16-plus-240 / laion400m_e31`、layer-12、window-disjoint reference 的 min cosine；這些與官方契約的逐項對應（參考集構成、median vs min、pooling 尺度）本次**未逐行核對**，應以專案既有的 ORIG／FIXED anchor 為準，不要引用官方數字。

## 2. 與 P2 假說相關的 CLIP 異常偵測 adapter 文獻（影像域）

### 2.1 比較表

| 方法與來源 | 機制 | 凍結／訓練 | 監督 | 時間對齊／融合 | 評估契約 | 程式 | 與 P2 重疊 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **VETime** [FT]｜[arXiv](https://arxiv.org/abs/2602.16681) | MAE 視覺＋Time-RCD 時序，PTA 對齊，AWCL 對比，TMF 路由，分類頭 | 凍結 MAE；訓練 PTA／cross-attn／FFN／router／heads＋時序端 LoRA；約 158M 總參數 | 合成異常（BCE＋MSE＋對比）；稱 zero-shot | 反折疊＋插值對齊至 1D patch；patch 級融合 | TSB-AD，VUS-PR 等，POT 二值化 | README＋目錄，權重在 HF | **獨立 raw guide：中高**（概念上就是獨立數值分支）；**event-balanced：中**（AWCL 短／長分開平均）；**幾何保護：低**（無 kNN 參考） |
| **Time-RCD** [FT]｜[arXiv](https://arxiv.org/abs/2509.21190) | 標準 Transformer，大 context 的相對差異＋token 級 BCE | 全模型預訓練 | 合成語料（20+ 異常類型）；zero-shot | 無視覺 | TSB-AD，固定 5000 context | 推論 API | 作為數值對照／合成風格先例：**低**（無 adapter、無 CLIP） |
| **ViT4TS／VLM4TS** [FT＋CODE]｜[arXiv](https://arxiv.org/abs/2506.06836) | 凍結 CLIP patch、cross-window 最小餘弦＋median、q=0.25 | 全凍結 | 無（label-free） | 重疊窗映回時間軸 | F1-max 等（非 VUS-PR） | 官方程式 | 這是我們的底座，不是對手；**無 adapter 先例** |
| **AA-CLIP**（Ma et al., CVPR 2025）[FT 方法與消融]｜[arXiv 2503.06661](https://arxiv.org/abs/2503.06661) | 兩階段：先適配文字、再適配視覺；淺層 residual adapter `x_enh = λ·Norm(Act(Wx)) + (1−λ)x`，λ=0.1 | CLIP 全凍結；adapter 在前 K 層（視覺 K=6） | 輔助真實異常資料集（影像＋mask；2/16/64 shot 至 full）；BCE＋Dice＋Focal；跨資料集 zero-shot | 無（影像） | 像素／影像 AUROC | [官方庫](https://github.com/Mwxinnn/AA-CLIP)（**未檢視**） | **幾何保護：中高**（residual ratio 直接對應我們的殘差失控）；其他低 |
| **AF-CLIP**（[arXiv 2507.19949](https://arxiv.org/abs/2507.19949)）[ABS＋摘錄] | CLIP 輸出端輕量 attention adapter＋可學提示，使 patch 聚焦局部異常 | CLIP 凍結 | 輔助資料集（MVTec，2 epoch）；zero-shot | 無 | 影像 | 未查 | 低；僅示範「輸出端 adapter」可行，提到 LoRA／prefix 等對照 |
| **Anomaly-Aware VL Adapters**（[arXiv 2605.12069](https://arxiv.org/abs/2605.12069)）[ABS＋摘錄] | 多條專門 pathway 的 bottleneck adapter，凍結 DINOv3＋CLIP | 凍結；約 28M 可訓練（摘錄） | 輔助資料集 | 無 | 影像 | 未查 | 低；其「正常／異常用不同變換」可能與 event-balanced 概念相鄰，**未讀全文，不下結論** |
| **CLIP-FSAC**（[IJCAI 2024](https://ijcai.org/proceedings/2024/0203.pdf)）[ABS＋摘錄] | 影像／文字 adapter＋合成異常，兩階段 | 凍結 CLIP | 合成異常，few-shot | 無 | 影像分類 | 未查 | 低～中：同為「合成異常監督 adapter」，但域不同 |
| **InCTRL**（Zhu & Pang, CVPR 2024）[ABS]｜[arXiv 2403.06495](https://arxiv.org/abs/2403.06495) | 凍結 CLIP，學習 query 與 few-shot 正常 prompt 之間的 patch／影像級殘差 | 凍結編碼器，訓練小型殘差評估模組 | 輔助資料集；目標域 few-shot 正常樣本 | 無 | AUROC/AUPRC | [官方庫](https://github.com/mala-lab/InCTRL)（未檢視） | **中**：「對參考做殘差」的思路與我們的 reference-kNN 相近，但它學的是殘差評分器，不是保護 token 幾何 |

### 2.2 AA-CLIP 對我們最有用的三個具體數字／設計（[FT]）

- 消融 Table 3（VisA 訓練、64-shot）：以 VAND 風格線性投影為基線像素 AUROC 88.9；加**非殘差 adapter 為 48.9（−40.0）、影像級 53.4（−15.9）**；改為 **residual adapter 為 91.3（+2.4）、影像級 80.7（+11.4）**。作者原文：「vanilla linear adapter 造成零樣本效能顯著下降，破壞 CLIP 原有泛化」。
- 殘差比例是凸組合（`λ=0.1`），上限天然受控；我們的加法形式 `x + s·D(...)` 沒有等價的上限，P1 觀測到的 ‖Δ‖²/‖x‖² = 1–19 說明 `s` 或 D 的幅度失控。
- 作者自述在 full-shot 訓練出現過擬合徵兆（Conclusion）；它也把「文字／影像分兩階段」視為降低遺忘的手段。注意：AA-CLIP 的 adapter 在前 6 層，後面還有凍結 block 可吸收偏移；我們的 adapter 作用在最後層 token，輸出直接進 kNN，沒有後續 block 緩衝，故其保護強度不能直接類推。

### 2.3 未查到的

沒有查到「對 ViT4TS 式凍結 CLIP token 加可訓練 adapter、以合成事件監督、再走 reference-kNN 讀出」的論文。這僅代表本次有限搜尋（網頁搜尋＋已知論文引用）的結果。

## 3. 保持特徵／防負遷移的通用手法（以對照基線的角度）

| 手法 | 一句話機制 | 與我們 P2 的對應 | 深度 |
| --- | --- | --- | --- |
| **WiSE-FT**（Wortsman et al., CVPR 2022）[ABS＋§3 摘錄]｜[arXiv 2109.01903](https://arxiv.org/abs/2109.01903) | 微調後在**權重空間**對零樣本與微調模型線性插值 α；另有 output-space 集成對照（附錄 C.3.1） | 初始 adapter 若為恆等映射（D=0），權重插值 ≈ 縮放殘差。**便宜的事後 α 掃描**；output-space 版本＝「底座分數與 adapter 分數融合」 | [ABS] |
| **CLIP-Adapter**（Gao et al.）[ABS＋摘錄]｜[arXiv 2110.04544](https://arxiv.org/abs/2110.04544) | bottleneck＋residual ratio α 混合原特徵與 adapter 特徵；最佳 α 隨域間差距而變（細粒度資料大、通用資料約 0.2，摘錄） | `s` 應視為需調的 α；**不可固定一個值就下結論** | [ABS] |
| **Tip-Adapter**（[arXiv 2111.03930](https://arxiv.org/abs/2111.03930)）[ABS＋摘錄] | 訓練無需，快取（kNN 式）分數與 CLIP 分數以 β 混合 | 與我們 kNN 讀出同族；`(1−β)·s_base + β·s_adapt` 分數級混合是自然基線 | [ABS] |
| **L2-SP**（Li et al., ICML 2018）[ABS]｜[arXiv 1802.01483](https://arxiv.org/abs/1802.01483) | 對權重施加「向預訓練起點」的 L2 | 我們恆等初始化時等價於對 D 的 L2；更有意義的是**特徵空間版**（懲罰 ‖x′−x‖） | [ABS] |
| **LwF**（Li & Hoiem）[ABS]｜[arXiv 1606.09282](https://arxiv.org/abs/1606.09282) | 以原模型輸出當 soft target 蒸餾，保留舊能力 | 以凍結 LMP 分數／token 當教師，對**非事件點**蒸餾 | [ABS] |
| **RKD**（Park et al., CVPR 2019）[ABS]｜[arXiv 1904.05068](https://arxiv.org/abs/1904.05068)；**SPKD**（Tung & Mori, ICCV 2019）[ABS]｜[arXiv 1907.09682](https://arxiv.org/abs/1907.09682) | 傳遞樣本間距離／角度（RKD）或 batch 內成對相似度矩陣（SPKD） | 這是「geometry-preserving」最直接的現成損失：保持 window 內與 window→reference 的餘弦相似結構 | [ABS] |
| **Outlier Exposure**（Hendrycks et al., ICLR 2019）[ABS]｜[arXiv 1812.04606](https://arxiv.org/abs/1812.04606) | 用輔助離群資料訓練偵測器；強調 hold-out 離群分佈、不針對每個測試分佈調參 | 合成事件本質是 OE；其「λ 於早期驗證分佈決定、不對測試分佈調」是我們 validation 設計的參考 | [ABS] |
| **DRAEM**（ICCV 2021）[ABS]｜[arXiv 2108.07610](https://arxiv.org/abs/2108.07610) | 模擬異常訓練判別式分割，Focal Loss；影像域 | 說明「模擬異常→判別器」可行，但與真實異常分佈的偏差沒有被它的摘要處理 | [ABS] |

事件層級／範圍型損失：除 VETime 的 AWCL 外，本次搜尋沒有找到明確的 TSAD「事件均衡損失」論文（有 Range-F1／Affiliation 等**評估**側度量與弱監督分段學習如 WETAS [arXiv 2108.06816]，但屬不同問題，僅 [ABS] 摘錄，不引為先例）。

## 4. 結論

### (a) 哪些 P2 方向最可能與先例重複

- **residual-ratio 受控的 adapter**（AA-CLIP、CLIP-Adapter、Tip-Adapter）：高度重複；把殘差比例或凸組合加進來不能算貢獻，只能算「修好 P1 的實作缺陷」與必要基線。
- **獨立數值分支與視覺融合**（VETime）：概念高度重複；若 P2 只是「raw guide 與 CLIP token 融合」，應直接以 VETime 為端到端外部對照，而不是再宣稱獨立 raw guide 是新機制。
- **短／長事件分開平均**（VETime AWCL）：中度重複；「event-balanced」若只是逐事件平均，已有近似做法（雖然它在對比學習、patch 級標籤，不是 ranking loss）。
- **合成異常監督＋zero-shot 到真實資料**：Time-RCD、VETime、DADA（見 VETime Table 1）、OE、DRAEM、CLIP-FSAC 全有。

### (b) 查核範圍內仍未見先例的具體差異（僅為「未見」，非新穎性主張）

1. **在凍結 CLIP token 之上、以 reference-kNN 讀出的可微分排序損失**，並明確以「不傷害原 kNN 幾何」為約束（例如對 window→reference 的相似度結構做 SPKD/RKD 式保持，或對非事件點的底座分數排序做蒸餾）。已查文獻中的 adapter 都是對文字／分類頭或像素分割頭對齊，沒有一個以「同序列 window-disjoint 參考的 kNN 排序」為訓練目標。
2. **負遷移的量化報告方式**：同一凍結底座、同一 anchor，逐事件類型（弱局部 vs 強事件 vs 頻率／相位）報告 Δ（含 weak local AP −0.336 這種傷害），並用生成器家族 hold-out 當 validation。VETime／Time-RCD 報 zero-shot 的真實資料分數與 seed 標準差，但在本次所讀章節內**沒有**對「相對凍結視覺底座」的逐事件類型退化分析。
3. **adapter 位於最後層 token、輸出即進 kNN（無下游 block 緩衝）時的殘差幅度與 kNN 排序變動關係**：AA-CLIP 的保護論證建立在淺層加後續凍結 block 上，此處的幾何敏感度不同；這點目前只是假設，需自己量測。

### (c) 建議納入的公平對照（來自先例）

1. **恆等／零 adapter**（凍結 LMP）與**分數級混合** `(1−β)·s_base + β·s_adapt`（Tip-Adapter／WiSE-FT output-space 版）。
2. **殘差比例 α 掃描**：加法 `x + α·s·D(·)` 與 AA-CLIP 式凸組合 `λ·res + (1−λ)x`（含 λ=0.1），同時記錄 ‖Δ‖²/‖x‖²；α 在**獨立合成驗證集**選，不在 DEV 選，避免曝光。
3. **WiSE 式權重插值**（θ0＝恆等初始化，θα=(1−α)θ0+αθ1）作為事後、零額外訓練的α 曲線；注意它與 2 在 D 為最後線性層時近似等價，不應當成兩個獨立方法。
4. **特徵／排序保持損失**：‖x′−x‖² 懲罰（L2-SP 特徵版／LwF）、SPKD 或 RKD 式 window 內＋window→reference 相似矩陣保持、非事件點的底座分數排序蒸餾；各自單獨與合併。
5. **事件均衡權重的消融**：逐點平均 vs 逐事件平均 vs VETime 式「短／長事件各自平均」；同容量、同步數。
6. **校正／負控制**：guide-free CLIP-only（已有）、錯位或洗牌 guide、STFT-only＋LMP rank fusion（已有）、MovingVar（Time-RCD 的簡單統計基線）、TSB-AD Matrix Profile。
7. **外部端到端對照**：載入 VETime 與 Time-RCD 公開權重，在同一時間軸、同一 VUS-PR 實作下重算（不可引用其 POT 二值化或發表表值）。
8. **合成注入風格的敏感度**：Time-RCD 的 in-context vs DADA 注入顯示指標取捨會翻轉；至少做 leave-one-event-type-out 或 leave-one-generator-family-out。

## 5. 明確「未查核」清單

- VETime：模型檔與訓練腳本未讀（僅 README、目錄與論文）；HF checkpoint 未下載；附錄 D.3–D.6 與 D.4 目標消融未細讀；「0.5B vs 2.5B 合成語料」的版本差異未釐清；實際可訓練參數數量（除 Table 12 總量外）未計算。
- Time-RCD：只看 README（推論 API），訓練與 TSB-AD 評估分支未檢視；公開 checkpoint 參數量未驗證。
- ViT4TS：`open_clip` 的 `output_tokens` 實際回傳層級、與我們 laion400m / ViT-B-16-plus-240 的契約對應未逐行核對；VLM4TS 的 VLM 階段與我們無關，未讀 prompt。
- AnomalyCLIP、WinCLIP、AdaCLIP、MVFA-AD、VAND 原文**未讀**（僅從 AA-CLIP 與搜尋摘錄得知）；AF-CLIP、CLIP-FSAC、2605.12069、InCTRL 僅摘要／摘錄層級。
- WiSE-FT、CLIP-Adapter、Tip-Adapter、L2-SP、LwF、RKD、SPKD、OE、DRAEM 僅摘要或搜尋摘錄層級，未讀全文實驗細節。
- 未做系統性文獻檢索（無 Semantic Scholar／Google Scholar 引用鏈追蹤）；Time-VLM（[arXiv 2502.04395](https://arxiv.org/abs/2502.04395)，預測任務，凍結 VLM）只看摘要，ViTime、VisionTS、PRISM 重新核對未做（PRISM 見既有 LITERATURE.md）。
- 事件均衡／範圍型訓練損失方面的覆蓋度低，搜尋只找到 VETime 的 AWCL 與弱監督分段文獻；不能排除存在更接近的 TSAD 文獻。
