# AUDIT D — 先前技術檢查（readout／定位側），檢索日 2026-11-14

## 0. 範圍與偏離（請先讀）
- 方法：web_search（約 14 次）＋ 讀上游原始碼（raw.githubusercontent / GitHub API）＋ 讀 repo 內既有 LITERATURE_REVIEW / COUNTERFACTUAL_NOVELTY / LIT_A / LIT_B（未重複其已列項目）。
- **arXiv API 批次驗證失敗**（第 2 次請求起回傳非 XML，疑似限流），因此沒有做系統性 arXiv 掃描；所有「NO_DIRECT_PRIOR_FOUND」只代表「下列查詢未找到」，不是不存在證明。
- 只讀搜尋結果摘要/片段，未逐篇讀全文；標示 [V] = 在本次搜尋結果中見到標題＋arXiv/會議資訊；[V-ID] = 只見到 arXiv 編號（在他篇參考文獻中）；[U] = 來自我的記憶、本次未能開啟，**未驗證**。
- 上游程式碼：`vit4ts.py` 在釘選 commit 0be0fc5 **不存在**（404；該 commit 的 `src/models/` 只有 clip_vision.py、model_utils.py、vision_inference*.py、VLM_inference.py）。`model_utils.py`、`preprocess.py`、`vision_inference.py` 讀的是釘選 commit；`clip_vision.py` 讀的是 HEAD 8ab8c16（2026-02-13），**未與釘選版逐行 diff**。open_clip 行為以 v2.24.0 原始碼確認；repo 既有 ARCH 報告引用 3.2.0，兩者在此點一致，但版本間差異未全面確認。
- 所有數字均為本次實際讀取或計算；未執行任何 GPU/遠端工作，未碰合成 seed 7201–7220。

## 1. 免訓練 dense-CLIP 修補：改了什麼、是否已用於 anomaly

| 方法 | 改動（皆為最後一個（幾）block，免訓練） | 驗證狀態 | 已用於 anomaly？ |
|---|---|---|---|
| MaskCLIP（Zhou, Loy, Dai；ECCV'22；arXiv 2112.01071） | 最後一層 attention 退化為近似 identity（只過 value/out 投影） | [V] | 無直接 AD 用途；是 DPAM 這條線的祖先 |
| CLIP Surgery（Li et al.；arXiv 2304.05653） | v-v attention、去掉最後 FFN、減去跨類別冗餘特徵 | [V-ID]（作者 [U]） | AnomalyCLIP 的 V-V DPAM 受其啟發（AnomalyCLIP 文中 ablation Q-Q/K-K/V-V） |
| SCLIP（Wang, Mei, Yuille；ECCV'24；2312.01597） | 最後層以 Correlative Self-Attention（q-q + k-k）取代 q-k，重用預訓練投影 | [V] | 間接 |
| NACLIP（Hajimiri 等 [U]；2404.08181） | k-k attention + 高斯空間鄰域偏置；去 residual 與 FFN | [V-ID]/部分 [U] | 無 |
| ClearCLIP（Lan et al.；ECCV'24） | 去 residual、q-q self-self、去 FFN | [V]（arXiv 號 [U]） | 無；Sparse-Attention 文（2607.07135）顯示真正起作用的是**去 residual**，不是去 FFN |
| GEM（Bousselham et al.；CVPR'24；2312.00878） | 平行路徑的迭代、溫度正則 self-self attention，q/k/v ensemble | [V] | 無 |
| ProxyCLIP（Lan et al.；ECCV'24；2408.04883） | 用 DINO 等 VFM 的 patch 相似度當最後層 attention | [V] | 無 |
| ResCLIP（Yang et al.；CVPR'25；2411.15851） | RCS：把中間層的 cross-correlation self-attention 以殘差方式併入最後層 attention | [V] | 無 |
| SC-CLIP（2411.15869） | 以 SCLIP 為底，去 residual/FFN，處理「anomaly tokens」（深層高範數 token 吸走注意力），用中層特徵 | [V] | 無（此處 "anomaly token" 與 AD 無關） |

**已用於 anomaly 的 locality / 多層 / 窗口機制（皆為影像 AD）**
- AnomalyCLIP（Zhou, Pang, Tian, He, Chen；ICLR'24；2310.18961）：DPAM，預設 V-V attention，使 attention 呈「對角突出」[V]。
- MRAD（ICLR'26；2602.00522）：**對所有 ViT 層用 V-V attention，用凍結 CLIP 建 patch memory bank**，cls 路徑保留 Q-K [V]——這是 (i) 的最近影像類比。
- Dual-Image Enhanced CLIP（2405.04782）、SOWA（2407.03634，frozen window self-attention＋V-V）、HeadCLIP（2505.22259，只用 value 投影的 CSA）[V]。
- WinCLIP（Jeong et al.；CVPR'23）：多尺度滑窗 + 窗口級特徵；APRIL-GAN（2305.17382）：把 ViT 分四個 stage，各接一個**訓練過**的線性層，各 stage 的 anomaly map 直接相加 [V]；AdaptCLIP（2505.09926；層 6/12/18/24）、VisualAD（2603.07952，CVPR'26）[V]。
- 免訓練 patch memory + 多層：「Towards Training-free AD with Vision and Language Foundation Models」（2503.18325）取 ViT-L/14 四個階層特徵，各階層分數圖**平均**後做 patch matching [V]；PatchCore（2106.08265）兩層中階特徵 + 3×3 鄰域聚合並串接 [V]；MuSc（ICLR'24）LNAMD：多個聚合度 r∈{1,3,5}、多個 ViT stage，分數合併 [V]。
- AdaCLIP（Cao et al.；ECCV'24）僅在他篇參考文獻中見到 [V-ID]；FiLo 以 Grounding DINO 過濾 CLIP 異常圖 [V，二手描述]；AA-CLIP 見既有 LITERATURE_REVIEW；**Crane、SPADE 本次未檢索 → UNVERIFIED**。

## 2. 這些是否已用於「渲染成影像的時間序列」？
查詢（web_search）：「CLIP ViT rendered time series plot anomaly training-free patch features 2026」「value-value / self-self attention frozen CLIP time series plot images anomaly localization」「time series as images anomaly detection shifted rendering test-time augmentation …」「time series anomaly detection multimodal LLM vision plots point anomalies … resolution」「VLM4TS follow-up ViT4TS cites …」。

找到的相關 TS-渲染工作（皆**未**使用 dense-CLIP 修補、shift 集成、ink 遮罩、多層記憶）：
- ViT4TS/VLM4TS（He, Alnegheimish, Reimherr；arXiv 2506.06836；AAAI'26 Oral）；code github.com/ZLHe0/VLM4TS [V]。
- VETime（Yang et al.；2602.16681）：Traceable Image Conversion＋Patch-level Temporal Alignment，MAE ViT-B，**需訓練**（contrastive）[V]。已見於既有審查。
- 「Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models」（2408.14756）：把 TS 轉成影像後直接跑 **PatchCore（WideResNet-50）**；多張影像覆蓋同一 t 時取**最大**分數；明說可達時間解析度＝分類器輸入影像解析度 [V；作者 [U]]。→ 這是「影像基礎模型 patch memory + 渲染 TS」的最近 prior art；已被 repo 的 LIT_A / ADVERSARIAL_REVIEW / EVIDENCE_AUDIT_matrix 收錄（grep 確認），**不是新發現**。FeatUp（LIT_A）與 MRAD（LIT_B）亦已在舊報告出現，但舊報告 grep 不到 MaskCLIP / CLIP Surgery / GEM / ProxyCLIP / ResCLIP / DPAM / FiLo / Crane，即 dense-CLIP 修補家族與 DPAM 的對照是本軌新增。
- TiViT（2506.08641，frozen ViT 分類）、PRISM（2608.03926，TS2I，多變量）、Can Multimodal LLMs Perform TSAD（2502.17812）、VisAnomReasoner（2605.30344）[V]。

結論：我在上述查詢下**沒有**找到把 attention surgery/self-self、多層(淺+深) patch memory、sub-patch shift 集成、ink 前景遮罩、column-wise 讀出的 coarse-to-fine 用於渲染 TS 的論文。（有界搜尋，非窮盡。）

## 3. 上游 VLM4TS 的 readout（以原始碼為準）
- 渲染：每個 time step = 1 像素欄（論文）；L_w×L_w 畫布；窗口步幅 `window_step_ratio=4.0` → step=int(224/4)=56 px。
- patch 特徵：論文文字寫「penultimate feature map」；**釋出程式碼**用 `open_clip` 的 `model.encode_image(image)` 回傳 `(pooled, tokens)`（`output_tokens=True`），open_clip 預設路徑是 `x = ln_post(x)` 後取 token——即**最後一個 block 之後**的 token，沒有任何 hidden-state 擷取或 block 修改（`clip_vision.py` 的 `encode_image`；open_clip v2.24.0 `VisionTransformer.forward`）。→ 論文與程式碼對「penultimate」的說法不一致，且最後一個 block 的原始 q-k attention 完整保留。這正是 dense-CLIP 修補所針對的位置。
- 多尺度：以 `patch_scale.make_mask` 對 patch token 做 kernel 32/48 px（2×2、3×3 patch）平均池化；論文以 harmonic mean 融合各尺度。
- 記憶／比較：`few_shot(...)`：對每個 token 取 median 參考後做 `0.5*min(1-cos)`；另有 `row_wise=True` 選項，只與**同一列**的記憶 patch 比較（需 N 為完全平方）。
- 讀出：`aggregate_anomaly_map` 對每個 column 取**由大到小前 `agg_percent`（預設 0.25）列分數的平均**，再由 `stitch_anomaly_maps` 對重疊窗口逐欄平均。（`--agg_percent` 的 help 文字寫 default 0.10，與 default=0.25 不一致，小瑕疵。）
- 後續：GitHub issues #1–#10 皆為環境/資料夾結構問題，無一討論 readout；8 個 fork，僅 mehrdad-bhm/VLM4TS 在 2026-05-14 有 push，但與上游**無共同祖先**，我未檢視其內容 → UNVERIFIED。引用論文 VETime 把 ViT4TS 當 baseline 並以訓練式 PTA 取代之；2605.30344 僅做質性批評。**未發現任何改變 ViT4TS readout 的後續工作**（有界）。

## 4. 候選想法逐項判定

| 項 | 判定 | 依據／備註 |
|---|---|---|
| (i) 最後 block self-self / identity attention 以保持深層特徵局部 | **DONE_IN_IMAGE_AD_NOT_IN_TS** | MaskCLIP、CLIP Surgery、SCLIP、ClearCLIP、NACLIP、GEM、ResCLIP；AD：AnomalyCLIP(DPAM V-V)、**MRAD(V-V + frozen CLIP patch memory)**、SOWA、HeadCLIP。TS 側未找到。新穎性僅「transfer + 受控分析」。 |
| (ii) shallow-local × deep-context 閘控／乘積讀出 | **NO_DIRECT_PRIOR_FOUND（精確的乘積/閘控形式）**，但多層融合 = DONE_IN_IMAGE_AD | 最近：PatchCore/MuSc/2503.18325 的多層分數融合、ResCLIP 的跨層殘差、既有審查的 L2BT / Fault-Guided（2611.08140）/ PaDiM。查詢：「shallow deep product gating anomaly patch CLIP」類（含於上列 AD 查詢）。 |
| (iii) sub-patch 水平位移渲染集成 + 欄交錯 | **DONE_IN_IMAGE_AD_NOT_IN_TS（機制類比）＋上游已隱含** | 影像：FeatUp（Fu et al.[U]；ICLR'24；2403.10516）用小 jitter（pad/scale/flip）的多視角一致性還原子 patch 解析度，但是**訓練式**。**上游本身已含 sub-patch 相位多樣性**：預設 step=56 → 窗口起點 mod 16 = 0,8,0,8…（我以 `int(224/4)` 計算：2 種相位；ratio=2 → 1 種；ratio=8 → 4 種）；每個 column 被 4 個窗口覆蓋並平均。故「顯式相位集成」的增量要與此隱含效應分離。 |
| (iv) ink／前景遮罩或 max-over-rows 欄讀出 | **max-over-rows：ALREADY_DONE_SAME（上游 agg_percent 的特例，p→1/H）**；**ink 遮罩：NO_DIRECT_PRIOR_FOUND** | 上游已是 top-25% rows 平均；2408.14756 亦用跨影像 max。ink 遮罩僅經上述 TS/AD 查詢，搜尋較淺。 |
| (v) 每層獨立 patch memory ＋ 逐層 z-score 校準再融合 | **DONE_IN_IMAGE_AD（多層記憶／分數融合）；z-score 校準本身 NO_DIRECT_PRIOR_FOUND（但屬標準 ensembling 做法，不可宣稱新）** | APRIL-GAN 直接相加；2503.18325 平均；MuSc 多階段合併（細節 [U]）；PatchCore 串接。 |
| (vi) 影像渲染法的點／短事件極限（pixels-per-point 分析） | **NO_DIRECT_PRIOR_FOUND（受控的 px/point 分析）；有間接證據** | 2502.17812：MLLM 對 point 異常最高 F1 僅 4.09 vs range 50.33，改用影像輸入時 point 表現下降；ViT4TS 論文 ablation：ViT-B/32 在 NAB −14.89%、Yahoo −8.99%（粗 patch 傷定位）；2408.14756：時間解析度受限於影像解析度；VETime 宣稱先前視覺法缺乏時間對齊。皆非受控 px/point 實驗。 |

## 5. 論文價值評估（誠實版）
1. **最適合「一個小機制改動＋可驗證增量」：(i)。** 免訓練、數行程式、與既有 E-CTX 的「注意力外洩距離解析測量」直接銜接（上游正好在未修改的最後 block 取 token）。措辭：「檢驗影像 AD／dense-CLIP 已知的最後 block 局部化修補，能否轉移到渲染 TS 的 patch-memory 上，並量測其對 point vs contextual 異常的取捨」；**不得**說 first/novel mechanism。必要對照：identity(MaskCLIP)、q-q、k-k、v-v、只去 residual、只去 FFN（Sparse-Attention 文指出 residual 才是關鍵）、以及「取 hidden_states[-2]」的 penultimate 對照（因上游文字與程式不一致）。
2. **(vi) 可作為分析型貢獻**（px/point × 事件長度的受控因子實驗），與 #74 的修正一致；措辭為「controlled measurement」，並承認與 resolution/phase/readout 混淆。
3. **(iii)** 可當 ablation：先把「上游隱含的 2 相位」當 baseline（ratio=2 → 1 相位對照），再比 4/8 相位；增量必須扣除「更多重疊窗口＝更多平均」。不可宣稱解析度提升機制新穎（FeatUp 先例）。
4. **(iv)**：max-over-rows 只是上游 agg_percent 掃描；ink 遮罩可當小 ablation，不足以獨立成貢獻。
5. **(v)**：工程選項，僅作 ablation。
6. **(ii)**：風險最高（混淆多、先例鄰近：L2BT、Fault-Guided、PaDiM 的 Schur 分解），除非有 conditional-interaction 的預註冊對照，否則不建議作主張。

## 6. 無法反駁／與既有結論一致處
- 既有審查「#71 不可宣稱新穎」「#74 為最佳剩餘候選」與我的檢索一致；E-CTX 記憶中的「locality operators 為 prior art」被本次原文（ClearCLIP/SCLIP/NACLIP/ResCLIP/AnomalyCLIP/MRAD）進一步確認。
- 未發現推翻 repo 現有實驗結論的先前技術；本軌不評估實驗正確性。

## 7. 建議的判別實驗（本地 CPU 可預備）
- 在固定記憶／窗口設定下，把最後 block 換成 {原始, identity, q-q, k-k, v-v, ±residual, ±FFN}，並加 hidden_states[-2] 對照；以距離解析的 leakage 曲線與 point/contextual 分層指標報告。
- 相位對照：window_step_ratio ∈ {2,4,8}（相位數 1/2/4）並固定「每欄被覆蓋的窗口數」（以調整 stride 與窗口數配對）以分離「相位多樣性」與「平均次數」。
- 以 agg_percent ∈ {0.04, 0.10, 0.25, 1/H(max)} 掃描，確認 (iv) 的增量是否只落在上游已有的參數軸上。
