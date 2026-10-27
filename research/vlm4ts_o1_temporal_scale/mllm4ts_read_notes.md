# MLLM4TS 精讀筆記（arXiv 2510.07513）— 與 VLM4TS 的重疊檢查

> 撰寫日期：2026-10-24。範圍：只讀文獻與程式碼，未跑任何模型、未下載資料集、未 commit／留言。
> 標記規則：**[V]** = 我在原文／程式碼中直接核對；**UNVERIFIED** = 未能核對，不可當事實使用；「近似」= 從圖上肉眼讀值。

## 0. 版本與讀取範圍（先講限制）

| 項目 | 狀態 |
|---|---|
| arXiv | 只有 **v1**（2025-10-08）。abs 頁沒有 comments／journal-ref／程式碼連結；v2 以後回 404 [V] |
| 我讀的全文 | alphaXiv `get_paper_content(fullText=True)` 取得的 v1 全文（28 頁，含附錄 A–E、Algorithm 1–3、Table 5–17、Fig. 1–12）＋把 PDF 第 3、9、25 頁轉圖直接看 Fig. 2、Fig. 6、Fig. 9 [V] |
| ICLR 2026 投稿 | OpenReview id JVGlkCQ1BO，狀態 *Withdrawn*（搜尋摘要顯示 modified 14 Nov 2025）；內容（含評審意見）未能讀取 |
| TMLR 2026 終稿 | 作者頁列為 TMLR 2026，連到 OpenReview `bhd6naKDoL`；TMLR accepted-papers 索引（搜尋摘要）列為 2026-08。**終稿全文未能讀取**：openreview.net 的 forum／pdf 回傳 browser-challenge 頁（HTTP 403），`api2.openreview.net` 不在 allowlist；我不繞過驗證頁，也未為此申請網域（jmlr.org 同理，只能看到列表，看不到全文）。**因此 v1 與 TMLR 終稿是否一致＝UNVERIFIED** |

結論性提醒：以下所有機制與數字都來自 **v1**。

## 1. 一段話摘要

MLLM4TS 是「CLIP 影像分支 + 數值分支 + 部分微調的 GPT-2 + 任務頭」的**訓練式**通用框架：每個通道畫成一條整張寬度的彩色折線 strip，多通道垂直疊成一張 composite image，經 **frozen CLIP-ViT-L/14** 得到 patch tokens，再過一層線性 *plot projection*；§3.2 的 temporal-aware visual patch alignment 把同一水平索引的 patch（q=H/P 個）做 average pooling 得到逐時間欄向量，再以 1-D 線性內插對齊數值 token 長度；與 RevIN＋patch＋線性投影的數值 embedding **相加（early fusion）**後餵 GPT-2（attention/FFN 凍結，只調 positional embedding 與 LayerNorm）。AD 頭把整個視窗重建回去，**異常分數 = 重建 MSE**；每個資料集各自 fine-tune（最多 10 epoch、patience 3、5 seeds、A100）。主評測是 TSB-AD-M（180 條多變量序列）上的 VUS-PR：MLLM4TS 0.349、其 TS-only 對照（OFA 重現）0.296。它**不是** training-free／zero-shot AD，**沒有** reference memory、patch matching、VLM verification、閾值設計、串流或 cost-aware cascade。

## 2. 機制抽取（含指標）

| 面向 | 內容 | 出處 |
|---|---|---|
| 渲染 | 每通道獨立顏色折線；Fig. 9a「Horizontal」＝每通道一個橫跨整寬的 strip、垂直排列（Alg.1：grid=(C,1)，colormap(C)）；Fig. 9b「Grid」＝每通道一小格。通道太多時自適應影像大小＋**丟棄高相關通道**（完整序列仍保留在數值分支）；僅在 forecasting 驗證（ECL/Traffic 降到 50 通道，Table 17）。影像解析度、線寬、y 軸縮放／正規化、有無座標軸：**未說明＝UNVERIFIED** | §3.1(I)；Alg.1；Fig. 9；Table 17 |
| 視覺編碼器 | **CLIP-ViT-L/14，凍結**（§3.1(II)「kept frozen」；§4.1「CLIP-ViT-L-14」）；僅訓練一層線性 *plot projection*（Alg.2 line 3）。取哪一層特徵未寫＝UNVERIFIED。ResNet 對照：AD 0.348、CLS 72.6 | §3.1(II)；§4.1；Table 3 |
| Temporal-aware visual patch alignment（精確定義） | 影像 I∈R^{H×W×C_I} 切成 P×P patch，N=HW/P²；每列 r=W/P 個 patch、共 q=H/P 列。同一水平索引 t∈{0..r−1} 的 patch 視為同一時間：S_t={Z_p[t+kr] \| k=0..q−1}，v_t=Agg(S_t)（例：average pooling）→ 序列 {v_t}_{t=0}^{r−1}。數值 patch size 設為 L/r。再做 1-D 內插（上／下採樣）使長度＝數值 token 數。Alg.2 實作：reshape 成 (B,d,H,W) with H=W=⌊√N_vis⌋ → mean over H → interp(N_ts) | §3.2；Alg.2 lines 14–17 |
| 數值分支 | RevIN（mean/std）→ padding → unfold（patch size P_ts=L/r）→ **所有通道攤平成一個 token**（Alg.2 line 11：reshape (B,N_ts,P_ts·C)）→ 線性 W_tok。→ 數值分支本身是 channel-mixing | §3.1(II)；Alg.2 lines 5–12 |
| 融合 | **Early fusion**（預設）：Z = Ṽ + T'（逐元素相加）後才進 LLM；Late fusion：兩者各自進 LLM 後再合併（較慢、較差：AD 0.343 vs 0.349） | §3.1(II)；Alg.2 line 19；Table 3；Fig. 2(b) |
| LLM 骨幹 | GPT-2（124M）。attention／FFN 凍結；positional embedding 與 LayerNorm 微調（沿用 OFA 的 frozen-pretrained-transformer 配方）。Qwen3-1.7B 無額外增益（Fig. 8）。LLM2Attn（單層 attention）對照見 Table 4 | §3.1(III)；§4.1；§4.3；Fig. 8 |
| 任務頭 | CLS：pooling→LN→線性→softmax＋CE；**AD：LN→線性→重建 R∈R^{B×L×C}，×σ+μ 還原；forecasting：channel-independent 權重共享頭** | §3.1(IV)；Alg.3 |
| AD 分數 | 原序列與重建之間的 **MSE 重建誤差**（L_ad=‖Y_ad−X‖²，分數=重建 loss）。無閾值、無 interval extraction | §4.1.2；App. A.2 |
| 訓練／資料 | 每資料集 fine-tune；「trained to accurately reconstruct normal time series patterns」；最多 10 epoch、patience 3；AdamW＋cosine＋warm-up 自 1e-6；5 seeds；A100。學習率值、視窗長度、train/valid 切分、batch size（Fig. 6 標題給 64 只用於計時）：多數**未寫＝UNVERIFIED** | §4.1.2；App. A.2 |
| Zero/few-shot | 只做 **forecasting**：few-shot=10% 訓練資料（Weather、ETTh1，對 OFA）；zero-shot=ETTh2→ETTh1（對 OFA/LLMTime/Chronos/Moirai/MOMENT）。**AD 沒有 zero/few-shot** | §4.1.4；Table 12–13 |
| 基準／指標 | AD：TSB-AD-M（200 條中 180 條評估）、**VUS-PR（主）**；補充 Table 10 = point-adjusted F（SMD/MSL/SMAP/SWaT/PSM，對 TimesNet 等 TSLib 基線）。CLS：UEA 10 個資料集。Forecast：Weather/Solar/ETTh1/ECL/Traffic（AutoTimes 協議、L=672） | §4.1；Table 5–7, 9–11 |
| 基線 | AD：PCA/KMeansAD/CBLOF/MCD/OCSVM/CNN/OmniAnomaly/LSTMAD/USAD/AutoEncoder/OFA（Table 1 為各類前五名；完整 Table 9）。**不含 VLM4TS、ViT4TS、VETime、AnomLLM、TAMA**。Forecast 含 VisionTS、AutoTimes、TimeLLM 等 | Table 1, 9, 11 |
| 消融 | layout（horizontal vs grid）、visual encoder（CLIP vs ResNet）、fusion（early vs late）、patch-size 敏感度（CLS only）、LLM vs LLM2Attn、Freeze/TuneVis/TuneAll、通道去色（CLS only）、forecasting 通道降維、AutoReg | Table 3, 4, 14–17；Fig. 6, 8, 12 |
| 計算 | 視覺分支增加時間；Fig. 6(b)（batch 64，訓練 s/iter／VUS-PR）：MLLM4TS 0.955／0.349、Late 1.101／0.343、LLM2Attn 0.654／0.340、Freeze 0.916／0.338、TuneVis 1.651／0.335、TuneAll 1.784／0.347 [V，圖上標註數字]；Fig. 6(a) 推論：OFA≈0.08、MLLM4TS≈0.66 s/iter（近似，肉眼讀圖） | §4.3；Fig. 6；§E |

## 3. 數字檢視（對判斷「重疊多大」有用）

1. **增益來源是『有影像輸入』，不是對齊或 CLIP 的細節。** AD（VUS-PR）：Plot-TS 0.349 vs TS-only 0.296（+0.053）；LLM2Attn 版本 0.340 vs 0.286（+0.054）。換掉 layout（0.344）、換成 ResNet（0.348）、late fusion（0.343）各只差 0.001–0.006，且論文未報這些差距的顯著性（Table 3/15）。論文自己的 AD 消融沒有隔離出 temporal-aware alignment 的貢獻（grid 與 horizontal 差 0.005）。
2. **per-dataset 並不普遍領先。** 依 Table 9（我自己解析）：16 個資料集中 MLLM4TS 僅在 GECCO、SMD、TAO（與他法平手）為最佳或並列最佳；勝 OFA 13/16。Table 1 的 6 個 domain 中，名義最佳只有 Facility（0.679 vs PCA 0.678）與 Environment（並列 1.000）。Sensor 0.194 < KMeansAD 0.255；Medical 0.131 < OmniAnomaly 0.300；HumanActivity 0.122 < PCA 0.278。
3. **相對 OFA 的 +0.053 集中在少數資料集。** 以 Table 6 的序列數為權重，重現平均 0.295（OFA）／0.349（MLLM4TS）（與論文 0.296／0.349 相符；權重用 200 條而非 180 條評估集，為**暫時性**分解）：SMAP ≈35%、SMD ≈12%、TAO ≈11%、MITDB ≈10%、LTDB ≈7%、GECCO ≈7%。MLLM4TS 在 SWaT 為 0.183，遠低於 AutoEncoder 0.575、MCD 0.538、PCA 0.449；SMAP 0.348／MSL 0.237 低於 KMeansAD 0.380／0.435。
4. **OFA 數字在論文內不一致（內部矛盾，原因＝UNVERIFIED）。** Table 1/9/15 的 OFA 平均為 0.296（§4.1 稱為自己 5-seed 重現的 TS-only 對照），但 Fig. 6(a) 把 OFA 畫在 VUS-PR≈0.21。TSB-AD 官方 repo 的 `benchmark_eval_results/multi_mergedTable_VUS-PR.csv`（TheDatumOrg/TSB-AD @ 303dffbfc116，180 列）中 OFA 平均 = 0.2105，其他基線（CNN 0.313、PCA 0.310、KMeansAD 0.295…）與 MLLM4TS Table 1 相符。故 Table 1 的 OFA（0.296）≠ 官方 benchmark 的 OFA（0.2105）。
5. **TSB-AD-M 排行榜上並非最高。** 同一 repo 的 leaderboard_results（同 SHA）含明確 `VUS-PR` 欄者：xLSTMAD 0.392、MMPAD 0.354、Time_RCD 0.317（皆為 180 列平均，我自行計算）；MLLM4TS 0.349 低於前二者。這些結果由各自論文提交，協議是否與 MLLM4TS 完全一致＝UNVERIFIED。
6. 輕微不一致：Table 1 的 CNN 平均 0.313、Table 9 為 0.312。

## 4. 程式碼可得性：**NOT_FOUND**（截至 2026-10-24）

已搜尋（皆未找到作者認證的 MLLM4TS 實作）：
- GitHub repo search：`MLLM4TS`（名稱精確匹配 0 筆；全文匹配 3 筆都是 awesome list／survey）、`qhliu26`、描述關鍵字組合。
- GitHub code search `MLLM4TS`（33 筆，皆為 awesome list、arXiv 日報、他人論文／筆記；無實作）。
- 作者 qhliu26（12 個 repo：qhliu26.github.io、TSB-AD、TSB_AutoAD_Demo、awesome-time-series-analysis… 無）；TheDatumOrg（25 個 repo：TSB-AD、HYDRA、VUS、TSB-AutoAD… 無）；Zheda-Mai（AVA-Bench、PEFT_Vision_CVPR25… 無）；boschresearch（列表前 40 個 repo 無；`bosch-research` 組織不存在 404）。
- TSB-AD repo @ `303dffbfc11612995b17b06633f8c9d0ea0e38e5`（2026-10-20）：README、`TSB_AD/`、`benchmark_exp/leaderboard_results/` 沒有 MLLM4TS（只有 OFA 的 `TSB_AD/models/OFA.py`）。
- 作者頁 qhliu26.github.io @ `90a500fbbfd7344fa4a1fe73d3839a8136abf152`（2026-09-18）`index.html`：MLLM4TS 條目只有 **[Paper]→OpenReview bhd6naKDoL**，標 TMLR 2026，**沒有 [Code]**；同頁 HYDRA、TSB-AutoAD 有 [Code]。
- Hugging Face hub（model/dataset/space）搜尋 `MLLM4TS`：0 筆。
- arXiv v1：abs 頁無程式碼連結；全文 grep `github`、`code`、`anonymous`、`released` = 0 筆相關。
- TMLR accepted-papers 索引（僅見搜尋摘要）：條目只有 [openreview][pdf][bib]，無 [code]。
- OpenReview 補充材料：被 browser challenge 擋住，未讀取（UNVERIFIED 是否有 supplementary code）。

後果：**AD 路徑無法在程式碼層驗證**；視窗長度、stride、拼接、閾值、train/valid 切分、影像解析度皆不能驗證。唯一的間接線索是 TSB-AD 對 OFA 的包裝（`model_wrapper.py::run_OFA` win_size=100 預設；`HP_list.py:137` 的 `Optimal_Multi_algo_HP_dict['OFA']={'win_size':50}`；`Run_Detector_M.py:62-71` 以檔名 `_tr_` 取訓練前綴、半監督訓練後對全序列打分；`OFA.py` 的 `decision_function` 對重疊視窗分數平均），MLLM4TS 是否沿用＝**UNVERIFIED（推測）**。

## 5. 對照 A1–A11（細節見 CSV）

| 軸 | 狀態 | 一句話 |
|---|---|---|
| A1 rendering/normalization | PARTIAL | 有 line-plot 渲染（彩色 strip composite），無 ViT4TS 的全域 detrend＋min-max＋固定 y-limits＋1 point=1 pixel column |
| A2 window/temporal scale | NOT_COVERED | AD 為固定視窗（長度未寫）；無 multi-scale，patch-size 研究僅 CLS |
| A3 reference memory | NOT_COVERED | 參數化重建，無記憶庫 |
| A4 patch matching/distance | NOT_COVERED | 分數是重建 MSE，不是 patch 相似度 |
| A5 map aggregation & time alignment | PARTIAL | 有「特徵層」視覺-時間對齊（欄向 average pooling＋內插），無 anomaly-map 聚合／stitching |
| A6 thresholding/interval extraction | NOT_COVERED | 主指標 threshold-free；PA-F 的閾值未說明 |
| A7 Stage-2 VLM verification | NOT_COVERED | 無 prompt、無 VLM；GPT-2 是序列骨幹 |
| A8 cost/efficiency | PARTIAL | 有計時與消融，無 cost-aware 設計；需訓練 |
| A9 streaming/online/causal | NOT_COVERED | 全文未討論 |
| A10 multivariate/cross-channel | COVERED（粗粒度） | 核心主張；但數值分支已 channel-mixing，且無 relation-specific 實驗 |
| A11 backbone/feature choice | PARTIAL | CLIP vs ResNet、GPT-2 vs Qwen3、LLM vs Attn；無 LAION/DINO/層位 |
| X1 training-free/zero-shot AD | NOT_COVERED | zero/few-shot 只有 forecasting |
| X2 univariate-only AD | NOT_COVERED | 只評 TSB-AD-M |
| X3 與 VLM4TS 比較 | NOT_COVERED | v1 未引用也未比較 |

## 6. 相關工作

**MLLM4TS 自己點名的最近鄰（§2「Multimodal Time-Series Analysis」與基線）**
- ViTST（Li et al., NeurIPS 2023/24）：不規則取樣序列→影像→預訓練 ViT，做分類（image-as-input）。
- VisionTS（Chen et al., 2025）：影像 MAE 零樣本 forecasting（forecasting-only）；Table 11 的基線。
- Time-VLM（Zhong et al., ICML 2025）：VLM 增強 forecasting（forecasting-only）。
- **TAMA（Zhuang et al., arXiv 2411.02465）：GPT-4o few-shot 影像式 AD＋解釋**——MLLM4TS 唯一點名的 VLM-AD，未做實驗比較。
- OFA（Zhou et al., 2023）：GPT-2 frozen-transformer 通用骨幹（MLLM4TS 的 TS-only 對照與配方來源）；AutoTimes／Time-LLM／UniTime／LLMTime：LLM forecasting 基線；Chronos／Moirai／MOMENT：TSFM 零樣本基線。
- Ni et al. 2025（2502.08869 視覺模型 survey）、Kong et al. 2025（position）、Jiang et al. 2025（multimodal TS tutorial）。
- TSB-AD（Liu & Paparrizos, NeurIPS 2024）、VUS（Paparrizos 2022；Boniol 2025）：評測。
- **未被引用（v1）**：VLM4TS／ViT4TS（2506.06836）、AnomLLM／Xu et al.（2502.17812）。

**引用 MLLM4TS 的工作（Semantic Scholar 2026-10-24 共 6 筆；OpenAlex 對此論文的引用資料為 0，不可用）**
- ViSTA（2609.31448）：臨床 TS 的 MLLM；把 MLLM4TS 重新實作為基線（layer-norm 更新，0.884M 可訓參數）。
- TSRouter（2607.08940，COLM 2026）：§1 將 MLLM4TS 與 Time-VLM 並列為 VLM 式方法（轉成圖像，擅長全域型態，但解析度限制使細部數值遺失）；只是一般性引用，無 AD 比較。
- VETime（2602.16681）：zero-shot TSAD，視覺-時間對齊＋融合；在 TSB-AD 26 個資料集上評測，並與 VLM4TS／ViT4TS 比較（Table 2：NAB/Yahoo/SMAP/MSL）。S2 列為引用 MLLM4TS；我讀到的 arXiv 文字中找不到內文引用，GitHub 的 markdown 副本（Mondy110/VETime @ dcdcba2aea2e）僅在參考文獻有此條目（內文使用＝UNVERIFIED）。我讀到的表格**沒有** MLLM4TS 一列。
- 2502.01477（time-series reasoning position paper）：順帶提到 MLLM4TS 與 VisionTS++。
- 無關：2511.11912（graph FM 抽取攻擊）、一篇 IEEE GSEACT 2026 生態學論文（S2 誤配，僅供完整性）。
- 搜尋到但未見引用文字：TS-MLLM（2603.07572）。

## 7. 判斷

**會被視為「MLLM4TS 已做過」的 VLM4TS 延伸（高重疊風險）**
1. 把多通道畫進同一張（彩色／分格）影像，再由 CLIP 取特徵——MLLM4TS 已有彩色 strip composite、橫向對齊與通道去相關裁減。
2. 為 frozen CLIP 加一層可學習投影／adapter 並與數值分支相加（early fusion），以重建式 AD 打分——就是 MLLM4TS 的 plot-projection + early fusion。
3. 「視覺 patch↔時間欄」的對齊（欄向池化＋內插）作為特徵對齊機制；以及 early vs late fusion、LLM vs Attn、CLIP vs ResNet 這類骨幹／融合消融。
4. 「加視覺輸入能提升 TSB-AD-M 多變量重建式 AD 的 VUS-PR」這個一般性命題（+0.053 vs TS-only）。

**仍明確不同（MLLM4TS 沒做）的方向**
1. Training-free／zero-shot AD：reference-memory patch matching（A3、A4）、memory 污染（transductive）議題。
2. Stage-2 VLM 驗證與區間編修（A7）、cost-aware cascade／選擇性二次編碼（A8）。
3. 閾值校準與 interval extraction（A6）。
4. 逐像素對齊的渲染／正規化設計（A1）、視窗／stride／multi-scale 設計（A2）、串流／因果（A9）。
5. 單變量 11 資料集、F1-max 協議下的改進（X2）。

警示（對你的歷史嘗試）：#13 P2（兩通道 joint image）與 #16 A（成對 reference）在『多通道影像＋CLIP』這個 **表徵層** 與 MLLM4TS 概念重疊；可區分之處只剩 **training-free reference-memory 匹配** 與 **關係可辨識性的對照實驗**。#16 C（normal-only adapter/LoRA）與 MLLM4TS 的「frozen CLIP＋可學習投影」非常接近，除非與 memory matching 的**機制**綁定並能對單一開關做 A/B，否則容易被判為 bolt-on。MLLM4TS 自己的 AD 消融沒有隔離出『對齊』或『跨通道』效應，所以它**不能**作為「多通道關係已被證實有益」的證據，也不能作為「已被否證」的證據。

## 8. 與 VLM4TS 數字是否可比：**否**

| | MLLM4TS（v1） | VLM4TS（AAAI 2026；arXiv 2506.06836） |
|---|---|---|
| 設定 | 每資料集訓練（TSB-AD 半監督協議為推測） | zero-shot，無任何 TS 訓練 |
| 變量 | 多變量（TSB-AD-M，180 條） | 單變量，11 個資料集（NAB×5：Art/AWS/AdEx/Traf/Tweets；NASA MSL、SMAP；Yahoo A1–A4）；多變量只在附錄 MSL 的初步結果（Max-F1 0.619→0.660） |
| 主指標 | VUS-PR（threshold-free）；補充 PA-F | F1-max（最佳閾值）等 Orion 協議 |
| 資料重疊 | SMAP／MSL 在 TSB-AD-M 為多變量（avg dim 25／55，Table 6） | SMAP／MSL 為單變量目標通道 |
| 彼此引用／比較 | 未引用 VLM4TS | 我讀到的全文未出現 MLLM4TS（grep 0） |

→ 兩者的資料子集、通道設定、指標、訓練體制都不同，沒有可對齊的共同數字。若要比較，必須在同一協議下自行重跑（MLLM4TS 無程式碼，無法重現）。VETime 是目前唯一同時含 TSB-AD 評測與 VLM4TS/ViT4TS 基線的論文（但未含 MLLM4TS 欄）。

## 9. UNVERIFIED／限制清單

1. TMLR 終稿全文與 v1 是否一致；ICLR 2026 撤稿版的審稿意見。
2. MLLM4TS 官方程式碼（未找到）；AD 視窗長度、stride、分數拼接、train/valid 切分、影像解析度、y 軸縮放、閾值（Table 10）、取用的 CLIP 層。
3. Table 1 與 Fig. 6(a) 的 OFA 差異（0.296 vs ≈0.21）之原因。
4. 通道降維是否也用於 AD（只在 forecasting 驗證）。
5. Fig. 6(a) 的推論時間為肉眼讀圖（近似）；Fig. 6(b) 為圖上標註數字。
6. 第 3 節第 3 點的分解以 Table 6 的 200 條序列數為權重（評估集為 180 條）→ 暫時性。
7. OpenAlex 對此論文沒有引用連結；引用清單來自 Semantic Scholar（可能不完整）。
8. 排行榜均值（xLSTMAD／MMPAD／Time_RCD）取自 TSB-AD repo CSV 的 `VUS-PR` 欄，協議一致性未核對。

## 10. 來源與釘選

- MLLM4TS：arXiv 2510.07513v1（alphaXiv 全文＋PDF 圖）。作者頁：qhliu26/qhliu26.github.io @ 90a500fbbfd7344fa4a1fe73d3839a8136abf152。
- TSB-AD：TheDatumOrg/TSB-AD @ 303dffbfc11612995b17b06633f8c9d0ea0e38e5。
- VLM4TS：arXiv 2506.06836（全文）；repo ZLHe0/VLM4TS main 仍在 8ab8c16414eb（pushed 2026-02-13，與你已釘的 SHA 相同，未移動）。
- VETime：arXiv 2602.16681；Mondy110/VETime @ dcdcba2aea2e。
- 引用資料：Semantic Scholar Graph API（citations/references of arXiv:2510.07513）；OpenAlex W4416394485（無引用資料）。
