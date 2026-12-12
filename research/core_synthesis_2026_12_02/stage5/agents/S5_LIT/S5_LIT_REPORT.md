# S5_LIT｜可訓練視覺／時序異常偵測機制與 ViT4TS 移植判斷

核查日期：2026-12-08  
交付範圍：補充 2023–2026 可訓練或可改架構的視覺／時序 AD 機制；依 Stage 4 失效機制、資料與算力可行性、新穎性排序五個移植候選。  
本輪只讀論文、正式會議頁、補充資料、作者程式碼說明及 Stage 4–5 本地報告；**沒有執行模型、訓練、影像編碼或資料評分**。  
分級：【事實】一手來源或本地報告直接支持；【推論】跨來源適用性判斷；【假說】移植效益尚待測試。作者報告結果不是本研究複現。

## 0. 結論摘要

1. **最值得先做的是 VisualAD 式的視覺 normal/anomaly prototype tokens，加上沿時間軸定向的 patch evidence readout。**它直接利用 ViT4TS 的局部 token，而非再調 kNN 或白化；不過論文的強結果來自異常影像及像素遮罩監督，移植時只能用 DEV-A 訓練，並須把 point labels 映成時間欄 soft targets。不是 training-free，也不能把影像分割成績當作時序增益。
2. **第二順位是 AF-CLIP 式的局部 attention adapter＋多尺度鄰域聚合。**相較只改分數讀出，它直接把視覺 token 改成較局部的異常特徵，對應 ViT4TS 缺少可訓練局部證據的問題；但其原始設定依賴輔助影像異常標籤與 pixel masks，移植需以 DEV-A 真實標註另行設計，且不能假設合成監督 adapter 的 Stage 4 結果會轉移。
3. **第三順位是 AA-CLIP 式的分階段 residual adapter 與 patch alignment。**其 two-stage 訓練提供控制 CLIP 適配、避免直接 joint tuning 的先例；然而原方法先訓 anomaly-aware text anchors，而 Stage 4 的 CLIP text path 已有明確負結果。時序移植應只測視覺 adapter／局部 alignment 分支，不照搬文字分支；並以同樣 head 的 frozen-token 對照隔離收益。
4. **第四順位是 ALoRa-T 式的低秩 self-attention 正則與 attention-rank anomaly score。**它有直接 TSAD 論文先例且算力看來可控，但原方法是多變量數值 Transformer，不是圖像 patch ViT；需要先把 15×15 tokens 轉成時間軸表徵再檢驗。其主結果以 best-achievable affiliation-F1 報告；VUS-PR 在附錄，不能把主表當作本研究合法操作點證據。
5. **第五順位是 One-to-Normal 式的少樣本 normal personalization。**它以正常 shot 個人化 diffusion，將 query 轉成 normal-like counterfactual，再做對比評分；概念上可對照尖峰／形態是否可被正常化，但原方法是照片／物件域，需每個目標適應，使用 Stable Diffusion 1.5、DreamBooth 和 RTX 4090。直接把折線圖交給影像生成器可能改壞數值／時間拓樸；除非先有小型 1D 生成器和嚴格的保真測試，不建議列為近期 pilot。

| 排名 | 移植機制 | 最對準的 ViT4TS 問題 | 契約／移植可行度 | 機制新穎性（限本研究情境） |
|---:|---|---|---|---|
| 1 | VisualAD：normal/anomaly tokens＋spatial-aware cross-attention＋patch recalibration | 局部證據沒有可學的異常語義；15 欄時間讀出可能稀釋短事件 | 中高：凍結 backbone 可行，但要真實標註與重新前向多層 tokens | 中高：通用 token 已有先例，時間軸化及 point-supervised readout 尚待檢索／驗證 |
| 2 | AF-CLIP：attention adapter＋多尺度鄰域聚合＋patch alignment | CLIP 局部異常線索不足、不同尺度事件的上下文不足 | 中：可用 DEV-A 真實標註；mask 不足需改欄級監督；需增加 adapter 前向 | 中：視覺 AD 已有近鄰；時序欄向聚合與 point labels 是移植差異 |
| 3 | AA-CLIP：two-stage residual adapter＋patch alignment | 視覺 token 對異常不敏感，直接 joint tuning 易破壞既有表徵 | 中：視覺分支可用 DEV-A 真實標註；text anchor 分支不建議直接移植 | 中低：CLIP AD adapter 先例密集，時序監督與 text-free 改造提供有限差異 |
| 4 | ALoRa-T：低秩時間 attention 與 rank-derived score | 長事件上下文、異常動態改變注意力結構 | 低中：原方法假設多變量時間注意力；ViT token 幾何需重構 | 高：若能定義可辨識的時間軸 attention rank 機制 |
| 5 | One-to-Normal：normal-personalized diffusion＋counterfactual comparison | 異常與正常外觀／型態差異，建立 query 對應的正常反事實 | 低：目標 shot、每目標微調、生成器成本及時間保真風險 | 中高：生成式正常化新穎，但移至折線圖並不直接 |

此排序是**研究優先序，不是效果預測**。評分以機制貼合（最高權重）、現有資料／算力前提、相對新穎性共同判斷；不把來源論文的跨資料集排名當作 ViT4TS 增益先驗。

## 1. 比較基準、資料契約與去重

### 1.1 ViT4TS／Stage 4 的待解機制

- 【事實】ViT4TS 將 240 點視窗渲染成 240×240 折線圖，凍結 OpenCLIP ViT-B/16-plus-240 產生 15×15 patch tokens；視窗 stride 60，高度重疊。原始參照由同一測試序列提供，因此參照也可能含異常。[S4 §3、§7]
- 【事實】PCW 在 DEV-A UCR-linked 序列提升 +.226 VUS-PR；在多事件序列降低 −.085。外部 INCART 的主要比較為 −.043 [−.128,+.039]，MCM 為 −.078 [−.124,−.028]。現有證據顯示效應具有族群依賴性，不是 PCW 普遍有益。[S4 §0、§8–9]
- 【推論】 shortlist 分別回答不同瓶頸：**局部 patch 可否學得異常證據**（VisualAD）；**視覺局部／尺度特徵能否藉 adapter 改善**（AF-CLIP、AA-CLIP）；**時間 attention 結構是否有異常訊號**（ALoRa-T）；**正常 counterfactual 能否揭露形態差異**（One-to-Normal）。外部正常參照與污染處理由既有 S5_IDEA_A/B 的 PACTA／E-MEM 分支追蹤，不在此重複排名。
- 【事實】S4_ADAPT 的 P3 adapter 在真實 DEV-A 組級整體 ΔVUS-PR 為 +.006 [−.007,+.019]；S4_LEARN 跨序列 token 投影也未支持普遍轉移。這些只否定已測訓練目標／實作，不排除真實點標註、局部證據讀出、條件式正常參照或低秩 attention 等不同機制。[S4 §0、§8.3；S5_IDEA_A]

### 1.2 必須遵守的資料／算力條件

- 【事實】所有訓練、模型選擇與早停只能用 DEV-A（可在 DEV-A 內按 `group_id` 做 nested/group-wise CV）。DEV-B 已曝光且部分組進過選模；INCART、MCM 已解封，均不可當新確認資料。合成資料不能作主要效能證據。[Stage 5 Brief §20–30]
- 【推論】監督式候選的正確描述是「用 DEV-A 來源組的已知異常標註訓練，對 held-out group 做 OOF 評估」，而不是「zero-shot／training-free」。UCR 中含人工修改案例、TSB-AD-U 的來源標註也不全一致；primary training 需先稽核來源型態，人工植入／混合／來源不明者另列或排除。
- 【事實】遠端 kuo 的 GPU 有 slot、memory fraction、20GB available、每次 ≤1 小時與 ledger 規定；本輪未取得 GPU 名額，也未估算實際訓練時間。[Stage 5 Brief §27–32]
- 【要求】pilot 若獲准：先凍結來源組、模型與評估腳本；以官方 TSB-AD VUS-PR 為主要排序指標，AUC-PR 為次要；合法操作點只以正常前綴校準。確認有效性須另由 S5_DATA 準備來源互斥、未曝光 cohort。

### 1.3 文獻去重與邊界

- **不重述 Stage 4 已核查的 TS-native 直接近鄰。**PaAno（patch representation＋normal-patch memory）、COMET／TENET（normal prototype／one-class point state）、TimeFT／EntroPE（時間 tokenization）已在 S4_LIT 或 S4_NIPS_B 整理；本報告只把 PaAno 視為「局部 patch＋獨立正常參照」的既有對照，不再把其結果當新發現。[S4_LIT §2.4、S4_NIPS_B §2–4]
- **InCTRL 原版與正常 shot 參照已在 S5_IDEA_A/B 作為 PACTA／E-MEM 先例。**本報告補查 2026 InCTRLv2 的新變體供條件比較，但不把它重複列為 shortlist 候選。
- Stage 4 的 NeurIPS 2026 論文摘要已涵蓋 ViRe、RAMSAD、RR-MoA、COMET、TENET、TimeFT、EntroPE、VACE、CAPS 等；本 shortlist 不將它們重新包裝成新增機制。[S4_NIPS_A–C]
- 下文新增重點為 VisualAD、AA-CLIP、AF-CLIP、AdaptCLIP、InCTRLv2、One-to-Normal、ALoRa-T；是否已存在更接近「折線圖時間欄 evidence token」的論文，仍非系統性回顧，不能主張不存在。

## 2. 候選一：VisualAD——視覺 normal/anomaly tokens 與空間引導局部證據

### 文獻機制與作者實驗

- 【事實】VisualAD（CVPR 2026）不使用 text tower；在凍結 ViT token sequence 中插入 learnable anomaly token 與 normal token，讓它們跨層與 patch tokens 互動。Spatial-Aware Cross-Attention（SCA）把位置化 patch evidence 聚合至 anchors；Self-Alignment Function（SAF）重校準 patch features；每個 patch 以對 anomaly token 與 normal token 的相對相似度產生分數。訓練含 image-level BCE、pixel-level Focal＋Dice、token contrastive separation。[V01]
- 【事實】主要模型使用凍結 CLIP ViT-L/14@336、輸入 resize 至 518，抽取 layers {6,12,18,24}，預設 4 anchors；補充資料列 VisA／MVTec 輔助訓練 epoch 為 1／2，batch 8、AdamW、lr 1e−3。正文寫 Adam，補充資料寫 AdamW，本文保留此註記，不合併成單一確定設定。當 VisA 是 target 時改以 MVTec 作 auxiliary data。
- 【事實】評估 13 個工業／醫療影像 benchmark，報 image/pixel AUROC、AP、F1-max、PRO。作者報告 CLIP 版 MVTec image AUROC 92.2、pixel AUROC 90.8；VisA 分別為 84.7、95.8。這些是影像 benchmark 的作者結果，threshold-swept metrics 也不同於 Stage 4 VUS-PR／合法操作點。
- 【事實】學習的是 tokens、SCA、SAF，不解凍 ViT backbone；但 tokens 會在多層參與 self-attention，因此**不能只讀 Stage 4 已快取的最終 layer-12 patch tokens**來忠實複現。新的 token 路徑要重新執行 frozen ViT，且需要標籤監督。

### 移植判斷

- 【假說】首輪保留 CLIP 12 層 frozen，以 cached final-layer tokens 接一對 `t_normal/t_anomaly` readout queries，透過 token-to-column cross-attention 選擇 15 個時間欄，再輸出逐點 logit；這是受 VisualAD 啟發的輕量變體，不是把 VisualAD tokens 插入每層 ViT 的忠實複現。將真實 point labels 投影到 chart 的 x-axis patch 欄，使用欄內異常比例作 soft target；避免把整個 15×15 image mask 當作真實時間遮罩，因 ViT4TS 的 y 軸是振幅／圖像位置，不是時間。
- 主要對準：時間欄局部證據稀釋與 patch novelty 不一定等於異常；若將 query-token score 作替代輸出，可避免異常分數必須由 self-reference memory 產生。
- **不直接解決**：若仍保留同序列 kNN 作主要分數，normal/anomaly tokens 不會自動移除被污染的記憶，也不保證重複異常不互為近鄰。
- 最接近先例是 VisualAD 本身（視覺 prototype token + local alignment）及 AnomalyCLIP（learnable normal/anomaly text anchors）；本研究新差異若成立，只能限縮於**折線圖時間欄、逐點標註、時間回投影／overlap stitching**，不能主張首創 normal/anomaly prototypes。
- 前提：DEV-A 有可稽核的真實時間標註；按 group CV 隔離；先做 15 欄 label-mapping 與 OOF 資料 shape audit。若短事件短於一 patch 欄，soft target 仍會被稀釋，需與固定 CLIP column head 比較，不以 synthetic spike train 作主要選型。

## 3. 候選二、三：AF-CLIP／AA-CLIP——局部視覺 adapter 與 patch alignment

### 文獻機制與作者實驗

- 【事實】AA-CLIP（CVPR 2025）先學 normal/anomaly text anchors，再於 CLIP 視覺編碼器前幾層加入 residual adapters，使用多層 patch feature projector 對齊 anomaly-aware anchors。採兩階段訓練：先分離異常語義 anchors，再對 patch features 做 global/local alignment。所有 CLIP 參數凍結。[V02]
- 【事實】AA-CLIP 使用 VisA 為 auxiliary training set、MVTec 作為 VisA target 的訓練來源；資料量測試為每類 2、16、64 shots 與 full-shot，正常／異常樣本維持 1:1。資料有 image-level label 及 pixel mask；backbone 是 OpenCLIP ViT-L/14、resize 518、layer 6/12/18/24，第一階段 5 epochs、第二階段 20 epochs、RTX 3090。作者報告 2-shot 時 pixel AUROC 已有改善，full-shot 平均 pixel AUROC 93.4%；image-level 在 64-shot 報 83.1%。指標為影像／pixel AUROC，非 VUS-PR。
- 【推論】AA-CLIP 最有用的移植點是**controlled residual adapter 與逐層 patch alignment**，而不是其文字錨點。兩階段的視覺 text-free 改造與原文 method 不同，故不稱為 faithful reproduction。作者數字只作訓練協定佐證，不作時序增益依據。

### AF-CLIP：文獻機制與作者實驗

- 【事實】AF-CLIP（ACM MM 2025）增加 attention adapter 讓 CLS／patch 特徵聚焦局部異常，先做多尺度 spatial aggregation，再用 patch alignment loss 拉開 normal–anomaly patch 關係；另學一般 normal/abnormal text prompts。以 image classification、segmentation、patch alignment 等 loss 訓練。Zero-shot 跨域主結果以 MVTec 或 VisA 為 auxiliary dataset；作者報告 MVTec image/pixel AUROC 92.9/92.3、VisA 88.5/96.2。其 paper 一處稱 10 datasets，但列舉 5 industrial＋6 medical，數量文字不一致。[V03]
- 【事實】AF-CLIP 的 CLIP frozen、ViT-L/14@336、圖像 resize 518、batch 8、lr 1e−4、訓練 2 epochs；few-shot AF-CLIP+ 以正常 shot patch feature 建 memory。作者報告 few-shot 數字仍採影像 AUROC/AP、pixel AUROC/AUPRO。

### AA-CLIP 移植判斷

- 【推論】保留 AA-CLIP 的**視覺 residual adapter＋局部 patch alignment**，不要照搬文字 prompts。Stage 4 對兩個凍結 text tower 代理的結果是明確負向（約 −.36／−.37 VUS-PR）；這不否定 adapter 本身，但表示 text anchor 不能當作無成本語義監督。[S4 §0、S4_NIPS_C §3]
- 把 CLIP 的 15×15 token 特徵轉成時間欄分數，可用實際異常 point labels 形成正／負欄或 soft label；同時用正常／異常欄 feature pair ranking 替代 image pixel mask。這會是「真實標註下的 time-local adapter」而非 AA-CLIP 的 faithful reproduction。
- 【假說】adapter 可保留／調整不同層局部特徵，時間欄 alignment 可直接學局部異常證據；但不預設它能同時保留細微形態與尖峰。
- 主要風險：點標註不是 pixel mask，15 欄粗定位可能無法提供足夠監督；跨來源異常語義未必可遷移；完整 loss/adapters 可能只學 benchmark/source identity。應先做「凍結 tokens＋同一簡單 point head」控制，將訓練增益與新 adapter 結構分開。

### AF-CLIP 移植判斷

- 【推論】AF-CLIP 相較 AA-CLIP 更直接提供**視覺側 attention 與鄰域 context**機制；初始 pilot 可將 15×15 patch map 先沿振幅軸聚合成 15 個時間欄，再用可學局部 adapter 建多尺度時間鄰域，不把 y 軸鄰接直接視為時間鄰接。
- 局部 alignment 可由 DEV-A 真實異常點標註映成欄級 soft targets；mask 不存在時，不可聲稱重現原 paper 的 segmentation objective。建議先凍結 backbone，只訓練小型 column adapter/head；若同參數 frozen-token head 已獲得全部增益，即停止加深 adapter。
- 最貼近「短尖峰 vs 長形態」的是時間尺度化鄰域，但如果窗口/aggregation 對不同來源效應方向相反，應以來源組 OOF 分層呈現，不以一個平均數掩蓋折衷。

## 4. 交叉核查但不另排名：InCTRLv2——few-shot residual 的 2026 延伸

**不列入前五的理由：**其核心「以目標 normal prompts 作外部參照」已由 S5_IDEA_A 的 PACTA、S5_IDEA_B 的 E-MEM 明確提出；若再將 InCTRLv2 排成獨立候選，會把既有構想改名重複推薦。此處僅記錄 v2 的監督／資料協定，作為既有構想的最近視覺先例與可行性邊界。

### 文獻機制與作者實驗

- 【事實】原版 InCTRL（CVPR 2024）以 query 與 few-shot normal image prompts 的多層 patch/image residual 訓練 generalist AD；目標域提供的 normal prompts 僅供推論。它已在 S5_IDEA_A/B 說明，故此處不重複原版細節。[V05、IDEA-A §PACTA、IDEA-B §E-MEM]
- 【事實】InCTRLv2 是 2026 arXiv 預印本（本次未確認正式會議收錄）。它增加兩條監督：DASL 用 normal＋abnormal auxiliary examples 學 discriminative anomaly score；OASL 只用 normal data 學 one-class anomaly score，再融合 normality guidance。Patch-level in-context residual 仍由 query 對 few-shot normal prompts 的多層 token 差異構成。[V04]
- 【事實】作者在 10 個工業、醫療、語義影像資料集測 1/2/4-shot；MVTec test split 用作 DASL auxiliary、MVTec train split 用於 OASL，評估其他資料集；MVTec 目標改用 VisA source。模型採 OpenCLIP ViT-B/16+（240×240）或 ViT-L/14（518×518），10 epochs、batch 48、RTX 3090。影像層報 AUROC/AP，pixel 報 AUROC/PRO；作者宣稱相較 baseline 在工業 anomaly detection 平均最多提升 3.9% AUROC／4.5% AP。不是直接時序實驗，也不是 target training-free 的全流程。

### 移植判斷

- 【推論】它是與 PACTA／E-MEM 最直接相關的**外部正常參照視覺先例**：query 對照明確提供的 normal support，而非把所有 test windows 都默認為正常。可供既有時序構想參考，但不構成新的獨立建議。
- ViT-B/16+、240×240 與 Stage 4 backbone/輸入尺寸一致，降低 renderer 改動；但 InCTRLv2 使用來自 target dataset training split 的隨機正常圖片 prompts，不是按時間排序的同序列 prefix；它也使用輔助 abnormal labels、mask supervision 與 image-domain prompts，故不等於只加一組 normal cache 的直接複現。
- 資料前提比 VisualAD 更強：target 要有可辯護的 clean shot。Stage 4 記錄 22/59 個多事件序列的訓練前綴含 anomaly labels，且標註本身不保證 train-prefix 一定乾淨；所以不能用 test labels 事後淨化 support。等 E22 的獨立前綴結果，並由 S5_DATA 建立 shot eligibility 規則。
- 若未來有 clean support，需另設 0/1/4-shot、支持窗數匹配、靜態 normal bank、同序列自參照與 RAW-x30 對照；否則只是在變更 reference source，不能宣稱 few-shot residual 成功。

## 5. 候選四：ALoRa-T——低秩 attention 與 attention-rank anomaly signal

### 文獻機制與作者實驗

- 【事實】ALoRa-T（ICLR 2026）在 MTS Transformer 中加入 self-attention low-rank regularization，使用 truncated Geman nuclear norm 壓低次要 singular values；作者觀察 anomaly windows 的 attention rank 上升。其逐點 ALoRa-T score 是「重建平方誤差 × 最後層 attention 中高於 \(h_1\) 的 singular-value 數」，不是單獨以 rank 當分數；LightSMTS-Embed 依 training data 上 Spearman correlation 稀疏保留變量對，常見 top-K=512。[V06]
- 【事實】實驗包含 SMD、PSM、MSL、SWaT、HAI 五個 detection datasets，另有 SMD／SWaT／MSDS localization；每項 detection 結果五次 run。主要表格以 affiliation-based F1／precision／recall 為主，正文稱 ALoRa-Det 在五個 detection datasets 中四個第一、SWaT 第二；range-F1、VUS-ROC、VUS-PR 列於附錄。\(h_1\) 依正常 training sequence 的 singular-value 分布選取；用於二值化的 \(h_2\) 則按每個方法的 best-achievable threshold 選擇，屬 oracle 操作點，不能等同本研究以正常前綴校準的合法操作點。
- 【事實】3 層、8-head ALoRa；作者報 ALoRa-Det 3.2M parameters，SMD／SWaT／HAI 訓練時間分別 75／45／36 秒（作者環境，不能直接外推到 CLIP）。窗口 20 或 100，正常訓練統計也用於 threshold/regularization selection。

### 移植判斷

- 【假說】先將 15 列振幅 patch 沿 y 軸聚合成每時間欄一個 token，讓新增 1D temporal attention 對 15 個時間欄建 attention matrix；只在末端一至數層加入低秩 regularizer，測正常與異常片段的 effective-rank／singular-value gap，並報連續 score，不使用 best-F1 門檻。
- 這與 Stage 4 E18「token covariance spectral split」不是同一操作：ALoRa 正則的是**輸入依賴 self-attention matrix**，並把有效 rank 作為最終分數的一個乘數；E18 是 feature covariance spectrum 分割。E18 負結果不直接否決 ALoRa，但降低以「spectral mechanism 一定有效」作先驗的理由。
- 主要限制：原論文依多變量 channels 關係設計 embedding；ViT4TS 單變量折線圖的 2D patch rank 會混合時間位置、振幅位置與線條渲染幾何。需要先證明 pooling 定義可辨識；全模型 rank/attention 的訓練也不會是零 extra-forward。
- 故排第 4：新穎性高，但直接可移植性與資料／模型前提低於前三項。只建議在 tokenized time-axis representation 清楚後做小型 ablation。

## 6. 候選五：One-to-Normal——normal-personalized diffusion counterfactual

### 文獻機制與作者實驗

- 【事實】One-to-Normal 為 NeurIPS 2024 主會論文。它以目標域少量正常圖片與類別文字個人化 diffusion model，再把每個 query 轉為其 anomaly-free counterpart；最終使用 query–normal references、query–personalized output、text prompt 三路對比推論。[V07]
- 【事實】測 11 個工業、醫療、語義影像資料集，使用 2/4/8 正常 shots；Stable Diffusion 1.5、DreamBooth 微調、CLIP ViT-L/14 feature、NVIDIA RTX 4090。主要指標 image AUROC/AUPRC，五個 run 報平均與標準差。作者報告 8-shot 下 MVTec 為 96.2 AUROC／98.9 AUPRC、VisA 為 89.9／91.0；這是影像域作者結果，不代表折線圖時序增益。論文正文對跨資料集「相對次佳法」的 8-shot 百分點敘述有重複資料名稱，故不沿用該彙總差值。論文沒有提供可核實的官方程式碼 repo。

### 移植判斷

- 【推論】概念新意是把「同一 anomaly query」轉成條件化 normal counterfactual，而非再找任意正常近鄰；如果有少量乾淨正常前綴，理論上可問短尖峰或形態變化在 normal trajectory 下應如何呈現。
- 直接移植影像 diffusion 不合適：折線圖不是自然圖片，生成器可能平滑／移位尖峰、改變振幅或時間索引，生成影像相似度未必代表數值 counterfactual。1D diffusion 或可微訊號重建則是另一套模型／研究主題，成本高，且生成結果不能作主要確認證據。
- 因本研究禁止合成資料作主要證據，生成樣本只能作機制診斷／增強消融；主要 score 必須在來源互斥真實資料驗證。排序最後，暫不建議消耗 Stage 5 GPU 名額。

## 7. 相關但未列入前五名

### AdaptCLIP（AAAI 2026）

【事實】AdaptCLIP 加 visual、textual、prompt-query 三個 adapter；以 alternating learning 取代 visual/text joint training，並在 few-shot 比較中同時保留 contextual feature 與 aligned residual feature。作者以 MVTec／VisA 的 test partitions 作 source training，跨 12 個工業／醫療 benchmark 評估；對 target 提供 1/2/4 normal image prompts。使用 image AUROC、pixel AUPR；效率表以單張 V100、batch 32 比較，ViT-L 設定可訓練參數約 0.6M。作者主張在小 auxiliary data 下 alternating learning 較 joint learning 不易 overfit。[V08]

【事實】作者在 12 個工業／醫療 benchmark 報 image-level AUROC、pixel-level AUPR；其 1-shot ViT-L 設定在工業平均 image AUROC／pixel AUPR 為 90.1／49.8，在醫療為 92.8／50.8。這些是作者跨域視覺結果。[V08]

【推論】它提供「context 與 residual 不要只留一者」的訓練教訓，可作既有 PACTA／E-MEM 與 AA-CLIP 消融設計參考。但 normal-prompt residual 已在 S5_IDEA_A/B 覆蓋，且 Stage 4 的 CLIP text path 已是明確負結果，故不另列排名。若用於時序圖表，應先移除 text branch，避免把 AdaptCLIP 整套照搬。

### PaAno（已由 Stage 4 文獻報告涵蓋）

【事實】PaAno 是 ICLR 2026 TS-native patch representation：normal training patches 上訓練 1D-CNN、triplet＋相鄰 patch pretext objective，再用 normal patch memory 做局部近鄰；以 TSB-AD tuning/eval split 報 VUS-PR、VUS-ROC、AUC-PR 等，作者在 U/M 都報各六指標排名第一。[V09、S4_LIT §2.4、S4_NIPS_C §2]

【推論】它很貼近「短 patch 表徵＋獨立 normal bank」，但不是 visual ViT4TS 內部改架構；其 normal-only train split 先決條件也不保證 Stage 4 prefix 成立。由於前階段已有細節，本報告不重複推薦或重算其結果。

## 8. 建議決策與最小後續檢驗（僅設計，未執行）

1. **優先探索 #1 的最小形態，不先重訓大 backbone。**先在 DEV-A 以 group-wise folds 固定 renderer／240×240／CLIP，對比 frozen final-token column head 與兩個 learnable normal/anomaly tokens＋時間欄 readout。逐點 labels 映成 15 欄 soft occupancy；控制組和模型共享相同 windows、stitch、評估。
2. **若 token-only head 有可重現 OOF 增量，再分開測 #2 AF-CLIP 式局部聚合、#3 AA-CLIP 式視覺 adapter。**兩個 pilot 不同時改架構，監督只用來源可稽核的 DEV-A 真實點標註；不使用合成事件 supervision，不以 DEV-B、INCART 或 MCM 調整 loss、早停或選方法。
3. **自參照污染分支沿用 S5_IDEA_A/B 的 PACTA／E-MEM，不另複製 InCTRLv2。**先以 E22 結果及 S5_DATA 的資料稽核決定是否存在合法 normal support；沒有可辯護的 clean/presumed-normal prefix 時不訓練、不用 anomaly label 事後篩 shot。
4. **ALoRa-T (#4) 先做表示診斷、再考慮訓練。**從 frozen CLIP tokens 池化出時間欄 latent，檢查 normal／anomaly attention effective rank 的來源組 OOF 可分性；若只在一個來源或與振幅／窗口長度共變，停止。這是低成本篩選，不可稱作 ALoRa 複現。
5. **One-to-Normal (#5) 不進首輪。**只有在時間索引／振幅保真可量化、乾淨 shot eligibility 已成立、且小型 1D counterfactual 對照不破壞真實異常的條件下，才另立研究計畫。
6. 任何候選通過 DEV-A pilot 只獲得「申請新確認」資格，不構成方法效益已確認。完成模型與腳本 hash、group split、primary VUS-PR、normal-prefix threshold rule 與 Go/Stop 之前，不解封新確認資料。

### 可否證的核心假說

> 【假說】若 ViT4TS 的主要剩餘瓶頸有一部分來自固定 patch readout 無法將 token novelty 轉成局部事件證據，那麼真實標註訓練的時間軸 normal/anomaly token head 應在 DEV-A group-held-out 上勝過同樣容量的 frozen-token column head；增益須由 source-group 配對 VUS-PR 支持，且短事件／多事件分層、AUC-PR 與正常前綴操作點沒有隱藏的大幅代價。若只提升 image/window-level classification、attention map 不對齊異常時間，或增益在來源組切分後消失，即停止，不改用標註調 threshold 挽救。

## 9. 來源索引

論文來源、程式碼狀態、每個主張可支持的範圍與核查限制詳列於同目錄 [`sources.csv`](sources.csv)。重要一手來源：

- [V01] VisualAD：CVPR 2026 Open Access／arXiv／supplement／official code。
- [V02] AA-CLIP：CVPR 2025 paper、arXiv、official code。
- [V03] AF-CLIP：ACM MM 2025 paper（arXiv）、official code。
- [V04] InCTRLv2：2026 arXiv preprint、official code。
- [V05] InCTRL：CVPR 2024／arXiv；本報告引用原版僅供 InCTRLv2 脈絡。
- [V06] ALoRa-T：ICLR 2026 proceedings／arXiv；未確認公開官方 code。
- [V07] One-to-Normal：NeurIPS 2024 official proceedings／arXiv。
- [V08] AdaptCLIP：AAAI 2026 proceedings／arXiv／official code。
- [V09] PaAno：ICLR 2026／arXiv／official code；用作去重與相鄰方法。
- [P00–P04] Stage 5 brief、Stage 4 主報告／文獻報告／NeurIPS 2026 報告、S5_IDEA_A/B，均為唯讀本地研究材料。

## 10. 最終判斷

【推論】Stage 5 可訓練方向已經不應限於距離函式。最有辨識力的第一步不是複製一套 zero-shot 視覺 AD 系統，而是用 DEV-A 真實標註測試 **ViT4TS 的局部 token evidence 是否能由時間軸 prototype/readout 學得更好**。若成功，再分別測 AF-CLIP 式局部聚合或 AA-CLIP 式視覺 adapter；若核心問題其實是自參照污染，則依既有 PACTA／E-MEM 設計並等待 E22 與 S5_DATA normal-support eligibility。ALoRa-T、One-to-Normal 分別代表較高架構風險與生成風險，暫列後順位。

【事實】所有列出的「zero-shot」視覺論文至少在 auxiliary data 上訓練；其中多篇還使用 image-level anomaly labels、pixel masks，或目標推論時的 normal shots。因此文中「跨域 zero-shot」只表示不對目標類別／資料集再訓練，不等於本研究的無監督、training-free 或無標註條件。
