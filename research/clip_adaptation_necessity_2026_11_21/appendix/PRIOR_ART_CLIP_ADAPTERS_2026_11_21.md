# 視覺側先例審查：frozen CLIP 時序折線圖 token 上的 in-backbone adapter / LoRA（normal-only）的新穎性風險（2026-11-21）

審查立場：懷疑式。全文繁體中文，技術名詞保留英文。「未明示」＝我讀過的來源沒有該資訊，不以推測填補；「僅摘要」＝沒有取得全文。所有結論都是有界搜尋下的 absence-of-evidence，不是不存在證明。我沒有跑任何實驗；程式碼結論皆為靜態閱讀。

## 0. 先讀：結論

1. **指名線索全部真實存在**：AA-CLIP（CVPR 2025）、AdaptCLIP（官方 repo/HF 卡標 AAAI 2026，AAAI 頁未開）、AnomalyCLIP（ICLR 2024）、AdaCLIP（ECCV 2024）、VisualAD（CVPR 2026）皆以 arXiv 元資料＋官方 repo 核實，AA-CLIP 與 VisualAD 另以 CVF proceedings 頁核實。另外核實 22 篇（逐篇 12 欄表共 27 篇），其中 2026 年新作 9 篇：AnomalyVFM、MoECLIP、AVA-DINO、FoundAD、InCTRLv2、Orthogonal-LoRA-Banks、VETime、PaAno、VisAnomReasoner（與本候選最相關：AnomalyVFM、MoECLIP、VETime、PaAno、VisAnomReasoner）。
2. **「層內（in-backbone）殘差 adapter / LoRA 改善局部性」這個機制，在自然影像 CLIP-AD 已被佔據**：AA-CLIP（前 6 層殘差 adapter）、MoECLIP（4 個位置的 MoE-LoRA）、ACD-CLIP（Conv-LoRA）、AnomalyVFM（全層 LoRA，rank 64）、AdaCLIP/VisualAD（層內 prompt/token）。**作為貢獻，機制本身應判 SUBSUMED。**
3. **但這些幾乎都靠「帶真實異常 mask 的輔助資料」或「合成異常」監督**（AA-CLIP、AdaCLIP、AnomalyCLIP、VisualAD、MoECLIP、ACD-CLIP、AF-CLIP 為真實 mask；AnomalyVFM 為 FLUX 合成；FoundAD/SimpleNet/COFT-AD 為正常＋合成負樣本）。真正「normal-only、不合成異常」的視覺端訓練只見 PaAno（時序，從頭訓練的 0.3M 1D-CNN）、ReConPatch 與 Patch SVDD（影像，CNN 特徵）、PromptAD（文字端）。
4. **時序折線圖這一側**：VETime（NeurIPS 2026）、VisAnomReasoner（NeurIPS 2026）、ViTs（WWW 2026）已證明「適配視覺端」有人做，且 VETime 有 Point/Context/Mixed 的事件類型分層；但全部有標籤（合成標籤或真實標註），沒有一篇是 normal-only、也沒有一篇以 CLIP 折線圖 patch token＋同序列 memory kNN 為讀出。
5. **實證警訊（對候選不利）**：AF-CLIP Table 5 直接比較，外接 Adaptor（MVTec I/P 92.9/92.3）優於 in-backbone LoRA（90.5/91.5），Prompt/Prefix 更差（MVTec I-AUROC 65.3/72.4）；AA-CLIP Table 3 顯示非殘差的層內 adapter 讓 pixel AUROC 從 CLIP 的 50.3 掉到 48.9（相對 linear projection 88.9 為 −40.0）；AnomalyVFM 不過濾合成資料就掉 14.6 pp 的 pixel AUROC。層內修改**不保證**更好，且對小 λ 殘差混合與資料品質高度敏感。
6. **判定**：整體**不應判 PRIOR_ART_SUBSUMED**（沒有單篇涵蓋「CLIP 折線圖 token＋normal-only/transductive＋層內適配＋短事件分層」的合取），但應標 **PARTIAL_PRIOR_ART，貢獻型別 (ii)＋(iii)**：既有層內機制（AA-CLIP/AnomalyVFM）＋既有 normal-only 目標（PaAno/FoundAD/ReConPatch 一族）移植到時序影像域。只有當**訓練目標本身**（例如利用 OEWK 的同序列 memory 結構、處理 transductive 污染、針對短事件的 locality 目標）被證明必要且勝過這些先例的目標，才可能升為 (i)。詳見 §5。
7. 我另外發現數個先前審查的小錯誤與四個「程式與論文不一致」的點（AnomalyCLIP、AdaptCLIP、AdaCLIP、VETime），見 §6。

## 1. 方法、範圍與偏離

- **第一手來源**：arXiv abs 元資料（API）＋arXiv PDF（pypdf 抽字，表格會走樣，引用的數字都回到原文行核對）；CVF proceedings 頁（AA-CLIP、VisualAD、AnomalyVFM 解析題名與作者）；Crossref（AULoRA 書目）；ICLR 2026 proceedings PDF（FoundAD；`proceedings.iclr.cc` 經使用者授權後開通）；GitHub API 與 raw 檔案（官方 repo 的訓練腳本）。
- **web_search**：10 次，只用於發現候選（2025–2026 LoRA/adapter-AD、時序影像 AD、locality/contrastive），所有進表的論文另以上述來源核對。
- **未開啟**：AAAI（AdaptCLIP、VLM4TS DOI 頁）、OpenReview（AnomalyCLIP）、Springer（AdaCLIP DOI）、IEEE（AULoRA 全文）、TIP（COFT-AD）。這些的場域資訊來自 arXiv 評註、官方 repo/HF 卡或搜尋頁，已在各表「核實」欄標明。
- **深度標記**：全文＝方法/設定/消融直讀；全文片段＝關鍵章節直讀＋關鍵字檢索（非逐頁）；僅摘要。**多數論文屬「全文片段」**，不是逐頁讀完。
- **程式碼**：實際開啟並讀訓練腳本/模型前向：AA-CLIP、AdaptCLIP、AnomalyCLIP、AdaCLIP、VisualAD、AnomalyVFM、AF-CLIP、MoECLIP、PaAno、VETime、FoundAD（部分）、VLM4TS（部分）、ACD-CLIP（僅 adapter.py 掃描）。AULoRA、InCTRLv2 的 repo 只有 README；其餘背景論文未核對。
- **類別定義**：(i) 新的訓練機制；(ii) 既有訓練機制的跨領域應用；(iii) 單純更換 Backbone/Adapter/LoRA。另依使用者要求區分「**外接**（frozen encoder＋輸出端 adapter，只改輸出特徵）」與「**層內**（in-backbone adapter/LoRA/token，改變中間層資訊傳遞）」，並記錄是否用輔助資料集的真實異常 mask。

## 2. 總覽矩陣

| 論文 | 適配位置 | 訓練監督 | 用真實異常 mask？ | 骨幹 | 官方程式支持論文？ |
|---|---|---|---|---|---|
| AA-CLIP (CVPR'25) | **層內**：前 6 層殘差 adapter（λ=0.1） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 是 |
| AdaptCLIP (AAAI'26) | **外接**（輸入/輸出端，≤1.4M） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 部分（見 §6） |
| AnomalyCLIP (ICLR'24) | 視覺端無可訓練參數；DPAM 無參數改寫最後 20 層注意力；文字 prompt | 輔助資料 mask | 是 | CLIP ViT-L/14 | 大致 |
| AdaCLIP (ECCV'24) | **層內** prompt token（前 4 層） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 有 checkpoint 選擇問題 |
| VisualAD (CVPR'26) | **層內** 可學 token（多層自注意力） | 輔助資料 mask | 是 | CLIP-L / DINOv2-L | 大致 |
| AnomalyVFM (CVPR'26) | **層內** 全層 LoRA（rank 64，35.4M） | FLUX 合成異常（＋few-normal 50 iter） | 否（合成 mask） | RADIO/DINO（CLIP 可選） | 是 |
| AF-CLIP (MM'25) | **外接** Adaptor（對照：LoRA 層內） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 大致 |
| AULoRA (Access'25) | 層內 LoRA（僅摘要） | 未明示 | 未明示 | CLIP | **無碼** |
| MoECLIP (CVPR'26) | **層內** MoE-LoRA（4 處） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 部分 |
| ACD-CLIP (arXiv) | 層內 Conv-LoRA（分組） | 輔助資料 mask | 是 | CLIP ViT-L/14 | 未核對 |
| AVA-DINO (ICIP'26) | 外接雙分支 adapter（28M） | 輔助資料 mask | 是 | DINOv3-L | 未核對 |
| FoundAD (ICLR'26) | 外接 projector（11.8M） | 正常＋CutPaste 合成 | 否 | DINOv3-B | 大致 |
| Orthogonal-LoRA-Banks (arXiv'26) | 層內 LoRA（擴散 U-Net） | **normal-only** | 否 | SD1.5 | 未核對 |
| PromptAD / COFT-AD / SimpleNet / AnoVL-TTA | 文字 prompt／微調／外接 adaptor／外接 TTA adapter | few-normal 或自監督（含合成負樣本） | 否 | CLIP 或 CNN | 未核對 |
| MuSc (ICLR'24) | 無訓練 | 無（transductive 互評） | 否 | CLIP ViT-L/14 | 未核對 |
| Patch SVDD / ReConPatch / **PaAno** | 從頭訓練或 CNN 特徵之上的外接層 | **normal-only** | 否 | CNN 或 1D-CNN | PaAno 是 |
| VLM4TS (ViT4TS) | 無訓練 | 無 | 否 | CLIP ViT-B/16 | 是 |
| **VETime (NeurIPS'26)** | 外接對齊/融合；程式含 MAE LayerNorm 調整 | 合成標籤預訓練 | 合成 | MAE ViT-B | 部分（§6） |
| ViTs (WWW'26) | 全參數微調 VLM（含視覺編碼器） | 合成＋標註 | 是（標註） | Qwen2.5-VL | 未核對 |
| VisAnomReasoner (NeurIPS'26) | **層內 LoRA，含視覺編碼器** | VisAnomBench 標註 | 是（標註） | Qwen2.5-VL | 未核對 |

## 3. 逐篇 12 欄表

欄位對應：(1) Backbone (2) 是否 Freeze Encoder (3) 修改哪些 Transformer layers (4) 可訓練參數量 (5) Training objective (6) 正常/合成異常/真實異常標籤 (7) patch-level localization (8) 短時/局部異常改善與分層證據 (9) 依賴文字 prompt (10) 與 ViT4TS/OEWK 實質差異 (11) 主要消融與失敗條件 (12) 官方程式碼是否存在且支持論文主張。

### AA-CLIP (CVPR 2025)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋CVF proceedings 頁解析標題/9 位作者＋官方 GitHub） |
| 書目 | Ma W., Zhang X., Yao Q., Tang F., Wu C., Li Y., Yan R., Jiang Z., Zhou S.K. AA-CLIP: Enhancing Zero-shot Anomaly Detection via Anomaly-Aware CLIP. CVPR 2025. |
| ID / URL | arXiv:2503.06661；https://openaccess.thecvf.com/content/CVPR2025/html/Ma_AA-CLIP_Enhancing_Zero-Shot_Anomaly_Detection_via_Anomaly-Aware_CLIP_CVPR_2025_paper.html；https://github.com/Mwxinnn/AA-CLIP |
| 核實深度 | 全文（PDF 抽字：方法 3.1–3.2、實作細節、消融 Table 3 直讀）＋官方 repo（adapter.py、train.py、scripts.sh 直讀） |
| (1) Backbone | OpenCLIP ViT-L/14，輸入 518×518；層特徵取 6/12/18/24 |
| (2) Freeze Encoder | CLIP 原參數全凍結；殘差 adapter 與 projector 可訓練（兩階段：先文字端、後視覺端） |
| (3) 修改的層 | 【in-backbone】視覺端前 K_I=6 層、文字端前 K_T=3 層：每層輸出經 Linear→LeakyReLU→L2 範數重標，再以 λ=0.1 與原特徵混合後送入下一層（adapter.py 實作與論文式(1)(2)一致）——改變中間層資訊傳遞，不只改輸出特徵 |
| (4) 可訓練參數量 | 論文未明示；依 adapter.py 維度推算約 12.6M（視覺 6×1024²＋projector＋文字 4×768²；為我的推算值，未實例化模型驗證） |
| (5) Objective / loss | L_cls(BCE)＋L_seg(Dice＋Focal)；階段一加 Disentangle Loss γ／<T_N,T_A>／²（γ=0.1）；階段一 5 epoch lr 1e-5、階段二 20 epoch lr 5e-4 |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask（輔助資料 VisA→測其他、MVTec→測 VisA）；few-shot 版 2/16/64/全量並維持 normal:anomaly=1:1。非 normal-only |
| (7) Patch-level 定位 | 是（patch 與文字錨點的餘弦相似度圖，4 層 projector 相加） |
| (8) 短時/局部異常改善 | 無小/短異常分層證據（全文檢索 small/tiny/size 無命中）；僅整體 pixel/image AUROC |
| (9) 依賴文字 prompt | 是（文字 adapter＋正常/異常文字錨點為核心） |
| (10) 與 ViT4TS/OEWK 差異 | 同為凍結 CLIP 但在層內插入殘差 adapter、以有 mask 的輔助異常資料與文字錨點訓練並做零樣本遷移；ViT4TS/OEWK 無訓練、無文字、以同序列其他窗口為 memory 的 kNN。 |
| (11) 消融與失敗條件 | Table 3（VisA 64-shot）：一般（非殘差）adapter 插入 Transformer 層 → pixel AUROC 48.9（−40.0）、image 53.4（−15.9），殘差混合版 91.3/80.7；一階段同時訓練文字＋影像 → 類別資訊崩塌（MVTec P/I −1.8/−1.9）。重點：in-backbone adapter 必須以小 λ 殘差混合，否則毀掉 CLIP 預訓練 |
| (12) 程式碼是否支持論文 | 是：adapter.py 的 K_I=6、K_T=3、λ=0.1、levels[6,12,18,24]、Linear+LeakyReLU+範數重標皆與論文一致；train.py 以 mask 計 seg loss、text/image 兩階段。小差異：train.py 預設 --shot 32（論文報 2/16/64/全量），scripts.sh 用 full_shot |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（於 CLIP-AD 域）：兩階段殘差 adapter＋disentangle loss；對本候選而言，其核心「層內殘差 adapter」是直接機制先例 |

### AdaptCLIP (AAAI 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料；官方 GitHub/HF 卡標示 AAAI 2026，AAAI proceedings 頁未開） |
| 書目 | Gao B.-B., Zhou Y., Yan J., Cai Y., Zhang W., Wang M., Liu J., Liu Y., Wang L., Wang C. AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection. AAAI 2026（依官方 repo/HF 卡）；arXiv 2025-05-15。 |
| ID / URL | arXiv:2505.09926；https://github.com/gaobb/AdaptCLIP；https://huggingface.co/csgaobb/AdaptCLIP |
| 核實深度 | 全文（PDF 抽字：摘要、實作細節、Table 5/6 消融直讀）＋官方 repo（train.py、train_adaptclip.sh、README 直讀） |
| (1) Backbone | CLIP ViT-L/14@336（預設，518×518，層 6/12/18/24）；亦測 ViT-B-16+240 |
| (2) Freeze Encoder | CLIP 全凍結；三個 adapter（visual、textual、prompt-query）可訓練 |
| (3) 修改的層 | 【frozen encoder＋外接 adapter】adapter 位於 CLIP 輸入/輸出端；visual/textual adapter 只用最後層(24)特徵，prompt-query adapter 用 4 層特徵；不改變中間層 |
| (4) 可訓練參數量 | README 表：zero-shot 0.4M、few-shot 版 1.4M（ViT-B-16+240 約 208.4M 凍結＋0.4/1.4M）；ViT-L/14 為 0.6M/1.8M（皆為官方 README 表值） |
| (5) Objective / loss | 全域 cross-entropy＋局部 Focal＋Dice（與 AnomalyCLIP 相同） |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 的輔助資料（在 MVTec 或 VisA 上訓練，跨資料集測試）；推論時用 0–4 張正常 image prompt（training-free）。非 normal-only 訓練 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無小/短異常分層證據（檢索無命中） |
| (9) 依賴文字 prompt | 是（textual adapter＋可學習 prompt，長度 12）；few-shot 另用 image prompt |
| (10) 與 ViT4TS/OEWK 差異 | 其 prompt-query adapter 以「query 與正常 prompt 影像的對齊殘差＋上下文特徵」比較，概念上近 OEWK 的「與正常記憶比對」，但比較模組是需 mask 監督訓練的網路，而非 cosine kNN；且為外接而非層內。 |
| (11) 消融與失敗條件 | Table 5：視覺/文字 adapter「交替」訓練 MVTec 93.5/38.3 vs 聯合 89.3/36.2（0-shot）；prompt-query 無上下文特徵時 MVTec 退化至 62.6/7.0（有上下文 88.1/50.2）。限制：以含異常的影像當「正常 prompt」會使效能下降 |
| (12) 程式碼是否支持論文 | 部分一致：repo 有 train.py＋腳本且 15 epoch/518/層[6,12,18,24] 與論文吻合；但 train.py 以「單一 Adam、同一步加總三個 adapter 的 loss」更新，視覺路徑對靜態文字特徵、文字路徑用未適配視覺特徵，兩路梯度互不相依（等價於解耦），並非可見的「交替排程」，論文「alternately」字面不能由腳本獨立證實 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（交替/解耦學習＋prompt-query adapter）；對本候選：證明「外接輕量 adapter（≤1.4M）」即可，不需動層內 |

### AnomalyCLIP (ICLR 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋官方 GitHub；OpenReview 未開） |
| 書目 | Zhou Q., Pang G., Tian Y., He S., Chen J. AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection. ICLR 2024（arXiv 評註）。 |
| ID / URL | arXiv:2310.18961；https://github.com/zqhang/AnomalyCLIP |
| 核實深度 | 全文片段（實作細節、方法段落直讀）＋官方 repo（train.py、train.sh、test.sh、test.py 直讀） |
| (1) Backbone | CLIP ViT-L/14@336px，518×518 |
| (2) Freeze Encoder | CLIP 全凍結；只訓練文字 prompt（train.py 的 optimizer 只含 prompt_learner.parameters()） |
| (3) 修改的層 | 視覺端無可訓練參數；但以 DPAM（diagonally-prominent attention）取代最後 20 層的注意力（DAPM_replace(DPAM_layer=20)）——為無參數的 in-backbone 注意力改寫；文字端在前 9 層附加可學 token |
| (4) 可訓練參數量 | 未明示（論文正文未給；VisualAD 圖 1 疑似引用其參數量，圖內數字未核對） |
| (5) Objective / loss | global（圖像級）＋local（Focal＋Dice 像素級）context optimization |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（在 VisA 測試集上訓練以評 MVTec，在 MVTec 測試集上訓練以評其他）；非 normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無分層證據；DPAM 動機為局部細節 |
| (9) 依賴文字 prompt | 是（object-agnostic 文字 prompt 是核心） |
| (10) 與 ViT4TS/OEWK 差異 | 無視覺端可訓練模組；與 ViT4TS 共通點只在「局部 patch 特徵」。其 DPAM 顯示：不加參數也能改寫層內注意力以強化局部性——這是與「LoRA/adapter 改層內資訊傳遞」不同的第三種路線。 |
| (11) 消融與失敗條件 | 未針對本候選相關條件；限制：需輔助異常資料，目標域偏離輔助域時失效（AdaCLIP 同類說法） |
| (12) 程式碼是否支持論文 | 大致一致：train.sh/test.sh 均傳 --features_list 24（僅頂層，符合論文腳註 1），DPAM_layer=20 硬編碼。注意 argparse 預設 features_list 為 [6,12,18,24]，但發佈腳本覆寫為 24——先前報告稱「官方程式與論文不一致」過度（見更正） |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（object-agnostic prompt learning）；對本候選僅為背景 |

### AdaCLIP (ECCV 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料含 ECCV 書目與 DOI＋官方 GitHub；Springer 頁未開） |
| 書目 | Cao Y., Zhang J., Frittoli L., Cheng Y., Shen W., Boracchi G. AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection. ECCV 2024, DOI 10.1007/978-3-031-72761-0_4。 |
| ID / URL | arXiv:2407.15795；doi:10.1007/978-3-031-72761-0_4；https://github.com/caoyunkang/AdaCLIP |
| 核實深度 | 全文片段（摘要、方法 4.2–4.3、實作細節、限制直讀）＋官方 repo（train.py、train.sh、trainer.py 掃描） |
| (1) Backbone | CLIP ViT-L/14@336px（518×518，層 6/12/18/24）；另比較 DINOv2 |
| (2) Freeze Encoder | CLIP 凍結；可訓練的是 static/dynamic prompt、visual/text prompter、patch/cls projection、動態 prompt 產生器 |
| (3) 修改的層 | 【in-backbone（token 層面）】於文字與視覺端的前 J=4 層，把長度 M=5 的 prompt token 與該層輸入拼接（VPT 式）；J 之後的 prompt 由前饋產生 |
| (4) 可訓練參數量 | 論文正文未給；AdaptCLIP 官方 README 比較表列 AdaCLIP 428.8M 總量＋10.7M 可學（第三方轉述值） |
| (5) Objective / loss | Focal＋Dice 分割損失＋分類損失（沿 AnomalyCLIP）；AdamW lr 0.01、5 epoch |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（MVTec＋ColonDB 訓練→測 VisA 等；VisA＋ClinicDB→測 MVTec）；非 normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無分層證據（文中僅提「異常大小在類別間變異大」） |
| (9) 依賴文字 prompt | 是 |
| (10) 與 ViT4TS/OEWK 差異 | 層內 prompt token 改寫注意力流，需輔助異常資料；無記憶庫/kNN。 |
| (11) 消融與失敗條件 | 論文稱 J 過大會對輔助資料過擬合；附錄 7.1 顯示測試資料與輔助資料差距大時失效（只讀到正文陳述） |
| (12) 程式碼是否支持論文 | 大致一致，但發現問題：train.py 預設 depth=4/length=5/lr=0.01/epoch=5/SD/VL 與論文吻合；而「best checkpoint」以 --testing_data（目標測試集）的 pixel F1 每個 epoch 評估並存檔（train.py: f1_px>best_f1），即以目標測試標註做 checkpoint 選擇；腳本註解稱為 validation。零樣本宣稱應附此保留 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（hybrid 靜態＋動態 prompt、HSF） |

### VisualAD (CVPR 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋CVF proceedings 頁解析標題/7 位作者＋官方 GitHub） |
| 書目 | Hou Y., Li P., Liu Z., Wang Y., Ruan Y., Qiu J., Xu K. VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer. CVPR 2026。 |
| ID / URL | arXiv:2603.07952；https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VisualAD_Language-Free_Zero-Shot_Anomaly_Detection_via_Vision_Transformer_CVPR_2026_paper.html；https://github.com/7HHHHH/VisualAD |
| 核實深度 | 全文片段（摘要、3.4 訓練目標、實作細節直讀）＋官方 repo（train.py、scripts/CLIP.sh 掃描） |
| (1) Backbone | CLIP ViT-L/14@336（及 DINOv2 ViT-L/14），518×518，層 6/12/18/24 |
| (2) Freeze Encoder | 骨幹凍結；更新量＝正常/異常兩個可學 token、SCA（cross-attention，m=4 anchors）、逐層 SAF 轉換 |
| (3) 修改的層 | 【in-backbone（token 層面）】兩個可學全域 token 插入 ViT token 序列，經多層自注意力與 patch token 互動（改變 patch 特徵的演化）；SCA/SAF 在輸出端 |
| (4) 可訓練參數量 | 總量未明示；圖 1 稱純視覺 prototype 變體為 2×768 參數（僅該探索性變體，非完整模型） |
| (5) Objective / loss | L_cls(BCE)＋像素 Focal＋Dice（逐層）＋token 對比分離（ContrastiveLoss τ=0.1, margin 0.5）；Adam lr 1e-3、batch 8 |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（腳本：MVTec→VisA 2 epoch、VisA→MVTec 1 epoch）；非 normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無分層證據（檢索無命中）；僅有層級注意力視覺化（中層偏細粒度缺陷、深層偏整體） |
| (9) 依賴文字 prompt | 否（language-free） |
| (10) 與 ViT4TS/OEWK 差異 | 同為「純視覺、無文字」，但以有 mask 的輔助資料訓練 token；ViT4TS/OEWK 無訓練。證明「無文字路線」可行，與本候選的 normal-only 無關。 |
| (11) 消融與失敗條件 | SCA 位置編碼消融（1D 絕對優於其他）；其餘未讀。限制：未見 |
| (12) 程式碼是否支持論文 | 大致一致：train.py 讀 gt mask、per-layer transform、cross-attn(num_anchors=4)、cosine LR、ContrastiveLoss；CLIP.sh epoch 設定如上。setup_model_training 內的凍結細節未展開閱讀 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（language-free 雙 token＋SCA/SAF）；對本候選為「token 層內互動」類先例 |

### [額外] AnomalyVFM (CVPR 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋CVF 頁解析＋官方 GitHub） |
| 書目 | Fučka M., Zavrtanik V., Skočaj D. AnomalyVFM — Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors. CVPR 2026。 |
| ID / URL | arXiv:2601.20524；https://github.com/MaticFuc/AnomalyVFM（CVF 頁面已解析） |
| 核實深度 | 全文（PDF 抽字：方法、實作、Table 1/5 與補充消融直讀）＋官方 repo（train.py、peft_local、models 掃描） |
| (1) Backbone | 主力 RADIO/DINOv2/DINOv3（ViT-L 級）；repo 另支援 clip、siglip2；論文 Table 1 為跨 VFM 通用性（CLIP 列未核對） |
| (2) Freeze Encoder | 骨幹權重凍結（train.py freeze_parameters），LoRA/解碼器/分數預測器可訓練 |
| (3) 修改的層 | 【in-backbone】每個 transformer block 的注意力 query、value、output projection 注入 LoRA（rank 64），改變所有層的資訊傳遞 |
| (4) 可訓練參數量 | 345.8M 總量中 35.4M 可訓練（論文）；A100 訓練約 2 小時 |
| (5) Objective / loss | 影像級 Focal＋像素級 L1＋β·Focal（β=5），再以解碼器輸出的信心圖 C 加權（−α log C，α=0.1） |
| (6) 監督（正常/合成/真實異常） | 完全合成：FLUX 生成 10,000 張含合成異常的影像＋合成 mask（三階段生成、過濾 T=0.3、前景選取）；無真實異常標註。few-shot 版另以少量正常樣本微調 50 iterations |
| (7) Patch-level 定位 | 是（卷積解碼器像素圖） |
| (8) 短時/局部異常改善 | 僅質化（圖 5 稱可偵測小缺陷）；無分層量化 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 直接先例：凍結主幹＋全層 LoRA＋合成異常監督，且有「few-normal 微調 50 iter」；但為自然影像、合成異常 mask 而非時序折線圖，且為 ZSAD 與 few-shot 而非同序列 transductive OEWK。 |
| (11) 消融與失敗條件 | Table 5：LoRA→AdaLN −0.7/−1.0(I)、−2.9/−1.9(P)；LoRA→VPT −1.0/+1.2、−0.5/+4.0；不過濾合成資料 I-AUROC −3.8、P-AUROC −14.6；rank 32/128 幾乎無差；位置「All Linear」略劣；ViT-L→ViT-B −1.8。生成管線約需 1 天 A100 為主要瓶頸 |
| (12) 程式碼是否支持論文 | 是：train.py 預設 peft-rank 64、sigmoid focal＋L1、信心加權、foundation 皆可選 clip/dinov2…；README 提供訓練指令與合成資料下載腳本 |
| 貢獻類型 (i)/(ii)/(iii) | (i)+(ii)：合成資料管線與信心加權損失為新；LoRA 本身為既有機制的 AD 應用（(ii)/(iii)）。對本候選：最接近「in-backbone LoRA＋合成異常」的 2026 先例 |

### [額外] AF-CLIP (ACM MM 2025)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋官方 GitHub） |
| 書目 | Fang Q., Lv W., Su Q. AF-CLIP: Zero-Shot Anomaly Detection via Anomaly-Focused CLIP Adaptation. ACM MM 2025（arXiv 評註）。 |
| ID / URL | arXiv:2507.19949；https://github.com/Faustinaqq/AF-CLIP |
| 核實深度 | 全文（PDF 抽字：方法 4、Table 5/6、few-shot 段直讀）＋官方 repo（main.py、clip/model.py、clip/adaptor.py、train.sh 掃描） |
| (1) Backbone | CLIP ViT-L/14@336，518×518；記憶庫層 [6,12,18,24] |
| (2) Freeze Encoder | CLIP 全凍結（main.py 對所有 clip 參數 requires_grad_(False)）；可訓練＝state prompt embedding＋單一共享 Adaptor |
| (3) 修改的層 | 【frozen encoder＋外接 adapter（輸出端）】程式 encode_image：先取多層 token、聚合鄰域，再 ln_post(adaptor(token))@proj；不改變中間層。對照組 LoRA 則插入四個 block 的末層（in-backbone） |
| (4) 可訓練參數量 | Table 5：Adaptor 2,109,440；LoRA(rank 64) 2,106,368；Prompt 21,504；Prefix 70,656 |
| (5) Objective / loss | L_cls＋λ1·L_seg（Focal＋Dice）＋λ2·patch alignment loss（L_pal）；Adam lr 1e-4 |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（MVTec→測 VisA 等）；非 normal-only。few-shot 版 AF-CLIP+ 用 4 張正常樣本建立 patch 記憶庫（cosine NN） |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無分層證據（僅提小異常 mask 稀疏故用 Focal） |
| (9) 依賴文字 prompt | 是（可學 state prompt） |
| (10) 與 ViT4TS/OEWK 差異 | 其 few-shot 讀出（多層、多尺度鄰域聚合 token 的記憶庫 NN）與 ViT4TS/OEWK 的 L/M/P 池化＋kNN 相似；差別在 token 先經需 mask 監督的 Adaptor。 |
| (11) 消融與失敗條件 | Table 5（直接比較四種視覺微調，MVTec I/P、VisA I/P）：Prompt 65.3/83.9、67.8/94.0；Prefix 72.4/87.5、75.9/94.2；LoRA 90.5/91.5、85.7/96.1；Adaptor 92.9/92.3、88.5/96.2（外接 Adaptor 最佳、訓練記憶體 3.9 GiB vs LoRA 8.1 GiB、Prompt/Prefix 因深層反傳耗記憶）。結論對本候選：in-backbone LoRA 並未優於外接 adapter |
| (12) 程式碼是否支持論文 | 大致一致：凍結 CLIP、可訓練參數＝prompt＋adaptor、memory_layers 預設 [6,12,18,24]；LoRA/Prefix 對照分支未在釋出 repo 中核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i)/(iii)：adaptor＋空間聚合＋patch alignment loss（輕度新）；Table 5 是區分外接 vs 層內最直接的實證 |

### [額外] AULoRA (IEEE Access 2025)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（Crossref 書目；IEEE Xplore 摘要經搜尋工具取得，未直接開啟；官方 repo 存在但無程式） |
| 書目 | Oh、Lee、Chae、Ro 等 4 位（Crossref 僅回姓氏）. AULoRA: Anomaly Understanding With Low-Rank Adaptation for Zero-Shot Anomaly Detection. IEEE Access 13:170095–170105, 2025, DOI 10.1109/ACCESS.2025.3614713。 |
| ID / URL | doi:10.1109/ACCESS.2025.3614713；https://ieeexplore.ieee.org/document/11180910/；https://github.com/SeungHyun99/AULoRA |
| 核實深度 | 僅摘要（IEEE 摘要＋ResearchGate 片段；全文未取得）；repo 只含 LICENSE 與 README |
| (1) Backbone | CLIP（版本未明示） |
| (2) Freeze Encoder | 未明示（摘要稱「將 LoRA 整合進 CLIP 視覺編碼器」，故視覺端至少含 LoRA 可訓練） |
| (3) 修改的層 | 摘要：LoRA 加在 CLIP 視覺編碼器（哪些層/矩陣未明示）；並把視覺上下文注入文字表示 |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | 未明示 |
| (6) 監督（正常/合成/真實異常） | 未明示（摘要稱 zero-shot，輔助資料標註未明示） |
| (7) Patch-level 定位 | 摘要稱 image 與 pixel level 皆評估 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 是（視覺上下文調適的文字表示） |
| (10) 與 ViT4TS/OEWK 差異 | 依摘要為「CLIP 視覺端 LoRA」的 ZSAD 先例（機制層面最直接的名稱重疊），但細節不可得。 |
| (11) 消融與失敗條件 | 未明示 |
| (12) 程式碼是否支持論文 | 無法驗證：GitHub README 寫「Code will be released soon」，倉庫僅 LICENSE＋README（2025-10-13 最後推送） |
| 貢獻類型 (i)/(ii)/(iii) | (iii) 以 LoRA 取代既有視覺端微調的 CLIP-ZSAD 工作（僅摘要，暫判） |

### [額外] MoECLIP (CVPR 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs 元資料＋官方 GitHub） |
| 書目 | Park J.Y., Seo J., Kang M., Park Y.R. MoECLIP: Patch-Specialized Experts for Zero-shot Anomaly Detection. CVPR 2026（arXiv 評註）。 |
| ID / URL | arXiv:2603.03101；https://github.com/CoCoRessa/MoECLIP |
| 核實深度 | 全文片段（摘要、實作、方法 3.1–3.2、消融標題直讀）＋官方 repo（moe_adapter.py 前向迴圈直讀） |
| (1) Backbone | OpenAI CLIP ViT-L/14-336，518×518 |
| (2) Freeze Encoder | CLIP 全凍結；MoE-LoRA 專家可訓練 |
| (3) 修改的層 | 【in-backbone】於第 6/12/18/24 層輸出處接 MoE-LoRA（K=4 專家、Top-2 路由、rank 8、λ_MoE=0.1）；moe_adapter.py 前向在 resblocks[i] 之後以範數重標後混回 x 並傳入下一層（論文僅說「輸出被用來算最終輸出」，程式顯示同時回饋後續層） |
| (4) 可訓練參數量 | 未明示（論文正文未給總量） |
| (5) Objective / loss | Focal/Dice 類分割＋影像級損失＋simplex ETF loss＋load-balance loss（λ_etf=λ_bal=0.01）；Adam lr 5e-4、20 epoch |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（MVTec 或 VisA）；非 normal-only |
| (7) Patch-level 定位 | 是（patch 級路由到專家） |
| (8) 短時/局部異常改善 | 無分層量化；動機為 patch-agnostic 的缺點 |
| (9) 依賴文字 prompt | 是（延續 AA-CLIP 的文字端框架） |
| (10) 與 ViT4TS/OEWK 差異 | 以 patch 為單位路由 LoRA 專家——是「對不同 patch 做不同適配」的先例，與本候選「只對短事件 patch」的想法概念相近；仍需 mask 監督。 |
| (11) 消融與失敗條件 | Table 2 元件消融（MVTec/DTD-Synthetic/HeadCT/ColonDB）；具體數值未讀 |
| (12) 程式碼是否支持論文 | 部分：程式結構沿用 AA-CLIP（model/adapter 模組、forward_utils 等同名），MoE 在層後插入；論文敘述與程式的差異如上（是否回饋後續層） |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新機制（MoE-LoRA＋FOFS＋ETF loss），建立在 AA-CLIP 的層內殘差插入之上 |

### [額外] ACD-CLIP (arXiv 2025，v6 2026-03)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv PDF＋官方 GitHub；會議場域未核實） |
| 書目 | Ma K., Long J., Fei H., Hua L., Dai Z., Luo Y. ACD-CLIP: Decoupling Representation and Dynamic Fusion for Zero-Shot Anomaly Detection. arXiv:2508.07819（v6, 2026-03-27）。 |
| ID / URL | arXiv:2508.07819；https://github.com/cockmake/ACD-CLIP |
| 核實深度 | 全文片段（PDF 僅 5 頁；摘要、實作細節直讀）＋repo（adapter.py 掃描） |
| (1) Backbone | CLIP ViT-L/14@336 |
| (2) Freeze Encoder | CLIP 預訓練權重凍結；Conv-LoRA 與 DFG 可訓練（細節片段級） |
| (3) 修改的層 | 【in-backbone（分組）】視覺編碼器切成 N=3 個序列 group，每組以 Conv-LoRA adapter 注入局部歸納偏置；文字端每組標準 LoRA（adapter.py 於 24 層迴圈中處理分組） |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | 未明示（片段級未讀到完整式子） |
| (6) 監督（正常/合成/真實異常） | 真實異常 mask 輔助資料（VisA→其他，MVTec→VisA）；非 normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 是（DFG 以視覺脈絡調制文字描述） |
| (10) 與 ViT4TS/OEWK 差異 | Conv-LoRA 顯式注入「局部性」歸納偏置，是 locality-preserving 與 LoRA 結合的先例（自然影像）。 |
| (11) 消融與失敗條件 | 未明示 |
| (12) 程式碼是否支持論文 | 未核對（僅確認 adapter.py 含 ConvLoraAdapter/TextLoraAdapter） |
| 貢獻類型 (i)/(ii)/(iii) | (iii)/(i)：Conv-LoRA 為 PEFT 變體在 CLIP-ZSAD 的套用＋融合閘門 |

### [額外] Anomaly-Aware Vision-Language Adapters / AVA-DINO (ICIP 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；6 頁） |
| 書目 | Aqeel M., Nazir M., Khan U., Cristani M., Setti F. Anomaly-Aware Vision-Language Adapters for Zero-Shot Anomaly Detection. ICIP 2026（arXiv 評註）。 |
| ID / URL | arXiv:2605.12069（論文內 GitHub 連結未解析） |
| 核實深度 | 全文（6 頁短文，方法、實作、損失段直讀） |
| (1) Backbone | 凍結 DINOv3 ViT-L/16（視覺）＋CLIP ViT-L/14-336 文字編碼器 |
| (2) Freeze Encoder | 兩編碼器皆凍結；雙分支 adapter 可訓練 |
| (3) 修改的層 | 【frozen encoder＋外接 adapter】雙分支（normal/anomaly）瓶頸 adapter（256 維）作用於多層 patch token，輸出端 |
| (4) 可訓練參數量 | 約 28M |
| (5) Objective / loss | Focal＋Dice（像素）＋跨模態對齊＋routing regularization |
| (6) 監督（正常/合成/真實異常） | 標註輔助資料（含異常 mask）；非 normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無 |
| (9) 依賴文字 prompt | 是（固定文字描述用於路由） |
| (10) 與 ViT4TS/OEWK 差異 | 骨幹換成 DINOv3 並外接 adapter；與本候選的「層內」無關。 |
| (11) 消融與失敗條件 | 單一 adapter 基線 vs 雙分支（Table 2，數值未讀） |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (iii) 更換骨幹/adapter 結構（輕度新：路由正則） |

### [額外] FoundAD (ICLR 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（ICLR 2026 proceedings PDF 全文；arXiv ID 未取得） |
| 書目 | Zhai G., Zhou Y., Deng X., Heckler-Kram L., Navab N., Busam B. Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors. ICLR 2026。 |
| ID / URL | https://proceedings.iclr.cc/paper_files/paper/2026/file/9e47a0bc530cc88b09b7670d2c130a29-Paper-Conference.pdf；https://github.com/ymxlzgy/FoundAD |
| 核實深度 | 全文片段（摘要、方法 2.3–2.4、實作段直讀）＋repo（AD.py 掃描） |
| (1) Backbone | 主 DINOv3 ViT-B（另測 DINO 系列與 VLM 視覺分支，Fig.1 含 SigLIP），512×512 |
| (2) Freeze Encoder | 編碼器凍結；外接非線性 projector 可訓練 |
| (3) 修改的層 | 【frozen encoder＋外接 projector】projector 將「合成異常影像的特徵」映回「乾淨影像特徵」（manifold projection），不改層內 |
| (4) 可訓練參數量 | projector 約 11.8M（論文 Fig.5 旁文） |
| (5) Objective / loss | L2：‖φ(f_synthetic) − f_clean‖²；推論時以 ‖φ(f)−f‖² 為 patch 分數，Top-K 聚合 |
| (6) 監督（正常/合成/真實異常） | 少量（可至 1 張）正常樣本＋以 CutPaste 合成結構性異常（特徵空間 pair）；無真實異常標註 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 無分層證據（檢索無命中） |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 正常樣本＋合成異常訓練外接 projector 以殘差評分，是「凍結 ViT token＋normal(+合成)的外接映射」的 2026 直接先例；差別是殘差分數而非 kNN。 |
| (11) 消融與失敗條件 | 多編碼器通用性；細部消融未讀 |
| (12) 程式碼是否支持論文 | 大致一致：AD.py 載入 projector/predictor，分數＝MSE(enc, pred) 後 Top-K 平均；訓練腳本設定未逐行核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i)（manifold projection 訓練目標）＋(ii)（CutPaste 合成異常為既有機制） |

### [額外] InCTRLv2 (arXiv 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；官方 repo 只有 README） |
| 書目 | Zhu J., Niu M., Pang G. InCTRLv2: Generalist Residual Models for Few-Shot Anomaly Detection and Segmentation. arXiv:2604.04632（2026-04-06）。 |
| ID / URL | arXiv:2604.04632；https://github.com/mala-lab/InCTRLv2 |
| 核實深度 | 全文片段（摘要、實作段 grep；方法細節未逐段讀） |
| (1) Backbone | OpenCLIP ViT-B/16+ 或 ViT-L/14 |
| (2) Freeze Encoder | 未明示（圖示標 Trainable/Frozen 兩類，哪些模組可訓練未逐項核對） |
| (3) 修改的層 | 未明示 |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | 未明示（in-context 殘差學習；損失式未讀） |
| (6) 監督（正常/合成/真實異常） | 輔助資料集訓練的 generalist；推論用 few-shot 正常 prompt；訓練標註細節未明示 |
| (7) Patch-level 定位 | 是（含 segmentation） |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 是（正/異常文字特徵） |
| (10) 與 ViT4TS/OEWK 差異 | few-shot 正常樣本的殘差比對（與 OEWK 的記憶比對相近）；細節未讀，不作機制結論。 |
| (11) 消融與失敗條件 | 未明示 |
| (12) 程式碼是否支持論文 | 無法驗證：官方 repo 僅 README |
| 貢獻類型 (i)/(ii)/(iii) | (i)（僅依摘要/片段，暫判） |

### [額外] Normality-Preserving Continual IAD via Orthogonal LoRA Banks (arXiv 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋HTML 全文） |
| 書目 | Fang W., Che H., Ren F., +1（arXiv 列 4 位作者）. Normality-Preserving Continual Industrial Anomaly Detection via Orthogonal LoRA Banks. arXiv:2606.02042（2026-06-01；投稿 Advanced Engineering Informatics）。 |
| ID / URL | arXiv:2606.02042 |
| 核實深度 | 全文片段（HTML：目錄、方法 3.2 摘要、相關工作直讀） |
| (1) Backbone | Stable Diffusion v1.5 潛空間擴散 U-Net（非 CLIP/ViT） |
| (2) Freeze Encoder | 主幹凍結，LoRA bank 隨任務成長；歷史 LoRA 凍結（hard orthogonal projection） |
| (3) 修改的層 | 【in-backbone】U-Net 的注意力/層中注入 LoRA，並以分層新穎度決定在哪些層增長容量 |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | 重建式（擴散）＋正交投影防遺忘 |
| (6) 監督（正常/合成/真實異常） | normal-only（持續學習各類別正常樣本） |
| (7) Patch-level 定位 | 是（重建差異圖） |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 證明「normal-only 的層內 LoRA」在重建式擴散 AD 已有，但骨幹與讀出完全不同；僅作 normal-only LoRA 的背景先例。 |
| (11) 消融與失敗條件 | 含 hard orthogonal projection 消融（數值未讀） |
| (12) 程式碼是否支持論文 | 未核對（未見程式連結） |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 既有 LoRA 於持續式擴散 AD 的新應用（背景） |

### [背景] PromptAD (CVPR 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF） |
| 書目 | Li X., Zhang Z., Tan X., Chen C., Qu Y., Xie Y., Ma L. PromptAD: Learning Prompts with only Normal Samples for Few-Shot Anomaly Detection. CVPR 2024。 |
| ID / URL | arXiv:2404.05231 |
| 核實深度 | 全文片段（摘要、框架圖、凍結標示 grep） |
| (1) Backbone | CLIP（OpenCLIP；具體 ViT 版本本次未讀出） |
| (2) Freeze Encoder | 圖示標 Frozen parameters（編碼器凍結），僅學 prompt |
| (3) 修改的層 | 無（只有文字 prompt） |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | semantic concatenation（SC）＋explicit anomaly margin（EAM）的 prompt 學習 |
| (6) 監督（正常/合成/真實異常） | normal-only（few-shot 正常樣本），無異常影像；以 EAM 在特徵空間人為設定正/異常 prompt 邊界 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 是 |
| (10) 與 ViT4TS/OEWK 差異 | normal-only 微調的是文字端；本候選調的是視覺端。證明「無異常標註、只用正常樣本」的 CLIP 適配在文字端已成立。 |
| (11) 消融與失敗條件 | 多類（many-class）式 prompt learning 在 one-class 失效（摘要） |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（正常樣本 prompt 學習） |

### [背景] COFT-AD (IEEE TIP 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；TIP 書目取自 Semantic Scholar/Scholar 搜尋片段，TIP 頁未開） |
| 書目 | Liao J., Xu X., Nguyen M.C., Goodge A., Foo C.S. COFT-AD: COntrastive Fine-Tuning for Few-Shot Anomaly Detection. IEEE Trans. Image Process. 33:2090–2103, 2024（DOI 10.1109/TIP.2024.3374048，來源為搜尋片段，未第一手核對）。 |
| ID / URL | arXiv:2402.18998 |
| 核實深度 | 全文片段（摘要、Fig.1 說明、實驗段 grep） |
| (1) Backbone | ImageNet 監督預訓練網路（圖 1 稱 backbone 以 ImageNet supervised 權重初始化；架構未讀） |
| (2) Freeze Encoder | 否：以對比損失對 few-shot 目標資料微調（哪些層可訓練未明示） |
| (3) 修改的層 | 微調網路本體（細節未明示） |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | contrastive：正樣本＝增強視圖＋cross-instance 正對（拉緊正常叢集）；負樣本＝合成異常（CutPaste 類）；再做密度式（高斯）AD |
| (6) 監督（正常/合成/真實異常） | few-shot 正常樣本＋合成負樣本；無真實異常標註 |
| (7) Patch-level 定位 | 未明示（本次讀到的段落以影像級 AD 為主） |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 「對少量正常目標樣本做對比式微調＋合成負樣本」是 normal-only/few-normal 視覺端適配的標準先例（CNN、影像級）。 |
| (11) 消融與失敗條件 | 有/無負樣本比較（w/ np 更佳）；細節未讀 |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 轉移學習＋對比微調在 FSAD 的應用（含 cross-instance 正對的輕度新） |

### [背景] SimpleNet (CVPR 2023)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF） |
| 書目 | Liu Z., Zhou Y., Xu Y., Wang Z. SimpleNet: A Simple Network for Image Anomaly Detection and Localization. CVPR 2023。 |
| ID / URL | arXiv:2303.15140；https://github.com/DonaldRR/SimpleNet（連結取自論文，repo 未開） |
| 核實深度 | 全文片段（摘要、方法 grep） |
| (1) Backbone | 預訓練 CNN 特徵抽取器（WideResNet 系；具體層未讀） |
| (2) Freeze Encoder | 未明示是否凍結（摘要僅稱 pre-trained Feature Extractor）；feature adaptor（淺層）與 discriminator 為訓練模組 |
| (3) 修改的層 | 【外接 feature adaptor（淺層）】於特徵上轉換，不改骨幹 |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | 特徵空間加高斯雜訊生成異常特徵；判別器二分類 |
| (6) 監督（正常/合成/真實異常） | normal-only＋特徵空間合成異常 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 「正常特徵＋雜訊作合成異常、外接 adaptor」的原型；對本候選屬背景（synthetic anomaly supervision）。 |
| (11) 消融與失敗條件 | 未明示 |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（特徵級異常合成） |

### [背景] AnoVL/AnoCLIP＋TTA (arXiv 2023，v2 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv PDF；v1 題名 AnoVL，v2 改名 Bootstrap Fine-Grained Vision-Language Alignment…，作者/題名取自 PDF 首頁與搜尋片段；arXiv API 逾時，書目欄未完整核對） |
| 書目 | Deng H., Zhang Z., Bao J., Li X. Bootstrap Fine-Grained Vision-Language Alignment for Unified Zero-Shot Anomaly Localization（v1: AnoVL: Adapting Vision-Language Models for Unified Zero-shot Anomaly Localization）. arXiv:2308.15939（v2 2024-02-27）；發表場域未明示。 |
| ID / URL | arXiv:2308.15939 |
| 核實深度 | 全文片段（摘要、TTA 段直讀） |
| (1) Backbone | CLIP |
| (2) Freeze Encoder | CLIP 凍結；TTA 只優化一層輕量殘差式 adapter |
| (3) 修改的層 | 【外接 adapter（最後層 patch token 上的注意力式殘差 adapter）】在視覺編碼器輸出端，不改中間層 |
| (4) 可訓練參數量 | 未明示（「lightweight」） |
| (5) Objective / loss | TTA：以 AnoCLIP 偽標籤＋「加雜訊破壞的 token」自監督優化 adapter |
| (6) 監督（正常/合成/真實異常） | 完全無標註、逐張測試影像（test-time）；偽標籤＋token 雜訊 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 是 |
| (10) 與 ViT4TS/OEWK 差異 | 最接近「無異常標註、在 CLIP patch token 上做自監督 adapter 調整」的直接先例，且為 transductive（逐測試樣本）——與 OEWK 的 transductive/normal-only 性質重疊。 |
| (11) 消融與失敗條件 | 指出傳統 TTA 的資料增強不適合 AD、需特殊代理任務（文內動機） |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制（AD 專用 TTA 代理任務） |

### [背景] MuSc (ICLR 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF） |
| 書目 | Li X., Huang Z., Xue F., Zhou Y. MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images. ICLR 2024（arXiv 評註）。 |
| ID / URL | arXiv:2401.16753；https://github.com/xrli-U/MuSc（連結取自論文，未開） |
| 核實深度 | 全文片段（摘要、實作細節、表格 grep） |
| (1) Backbone | OpenAI CLIP ViT-L/14-336（亦測 DINO/DINOv2 等），518×518，取 4 個 stage 的 patch token |
| (2) Freeze Encoder | 是（無任何訓練） |
| (3) 修改的層 | 無（training-free）；LNAMD 以多尺度鄰域聚合 patch 特徵 |
| (4) 可訓練參數量 | 0 |
| (5) Objective / loss | 無；mutual scoring：每個 patch 在「其他未標註測試影像」中找相似 patch，異常 patch 的相似者少 |
| (6) 監督（正常/合成/真實異常） | 完全無標註（transductive：使用測試集本身） |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 文稱多尺度聚合以應對不同大小異常，無分層量化 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 與 OEWK 同構的 transductive 互評（同批資料作記憶）＋多尺度鄰域聚合（≈L/M/P 池化）：說明「無訓練 transductive kNN」在影像域早有先例；任何「再加訓練」的增益必須相對 MuSc 式基線衡量。 |
| (11) 消融與失敗條件 | MSM 取最低 30% 分數等；前提假設：異常 patch 在其他影像中的相似者少（故測試集中異常需為少數） |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新方法（零訓練互評） |

### [局部對比] Patch SVDD (ACCV 2020)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；ACCV 場域由 ReConPatch 參考文獻 [42] 確認） |
| 書目 | Yi J., Yoon S. Patch SVDD: Patch-level SVDD for Anomaly Detection and Segmentation. ACCV 2020。 |
| ID / URL | arXiv:2006.16067 |
| 核實深度 | 全文片段（摘要、自監督段 grep） |
| (1) Backbone | 小型 CNN 編碼器（感受野＝patch 大小；從頭訓練） |
| (2) Freeze Encoder | 否（全部從頭訓練） |
| (3) 修改的層 | 不適用（無預訓練骨幹） |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | patch 級 SVDD（拉近鄰近 patch）＋自監督相對位置預測（8 鄰域分類，含 RGB 擾動防捷徑） |
| (6) 監督（正常/合成/真實異常） | normal-only |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | locality-preserving 的 patch 級表徵學習原型：用「空間鄰近＝正對」＋位置預測；為 PaAno 等時序版的概念祖先。 |
| (11) 消融與失敗條件 | 討論隨機初始化編碼器本身已可分離異常（文內段落） |
| (12) 程式碼是否支持論文 | 未核對（論文引用第三方 PyTorch 重現） |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練機制 |

### [局部對比] ReConPatch (WACV 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF） |
| 書目 | Hyun J., Kim S., Jeon G., Kim S.H., Bae K., Kang B.J. ReConPatch: Contrastive Patch Representation Learning for Industrial Anomaly Detection. WACV 2024（arXiv 評註）。 |
| ID / URL | arXiv:2305.16713 |
| 核實深度 | 全文片段（框架、消融表 grep） |
| (1) Backbone | WideResNet-50（PatchCore 式特徵） |
| (2) Freeze Encoder | 未明示（骨幹是否凍結未見明示；f、g 為訓練層） |
| (3) 修改的層 | 【外接表徵層 f 與投影層 g，作用於 patch 特徵之上】 |
| (4) 可訓練參數量 | 未明示（f 層維度 1024→64 的消融） |
| (5) Objective / loss | relaxed contrastive loss：成對相似度＋上下文（kNN）相似度作為軟標籤（margin m=1、α=0.5） |
| (6) 監督（正常/合成/真實異常） | normal-only（無合成異常） |
| (7) Patch-level 定位 | 是（記憶庫 coreset＋最近鄰評分） |
| (8) 短時/局部異常改善 | 未明示 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 「patch 級對比表徵學習 → 記憶庫 kNN 評分」的完整先例（normal-only，影像域），與 OEWK 的讀出同型，差別在表徵是否被訓練。 |
| (11) 消融與失敗條件 | f 層維度/coreset 比例/k 值消融（皆小幅差異） |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (i) 新訓練目標（relaxed contrastive） |

### [局部對比/時序] PaAno (ICLR 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF＋官方 GitHub；ICLR proceedings 頁本次未取用） |
| 書目 | Park J., Kang S. PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection. ICLR 2026（arXiv 評註）。 |
| ID / URL | arXiv:2602.01359；https://github.com/jinnnju/PaAno |
| 核實深度 | 全文片段（摘要、方法、實作、Table 2 直讀）＋repo（train.py、model.py、run_uni.sh 掃描） |
| (1) Backbone | 4 層 1D-CNN patch encoder（輸出 64 維）＋projection head、classification head；從頭訓練 |
| (2) Freeze Encoder | 否（全部從頭訓練） |
| (3) 修改的層 | 不適用（無預訓練骨幹） |
| (4) 可訓練參數量 | 0.3M（論文 Table 2） |
| (5) Objective / loss | triplet loss（以時間鄰近 patch 為正、hard negative）＋pretext 二分類（BCE）；AdamW，100 iterations（腳本） |
| (6) 監督（正常/合成/真實異常） | normal-only（訓練切分前段） |
| (7) Patch-level 定位 | 是（時間步級分數＝周圍 patch 與記憶庫的距離） |
| (8) 短時/局部異常改善 | Table 2 整體 TSB-AD-U：VUS-PR 0.53 對 KAN-AD 0.40；摘要稱涵蓋點異常到情境異常；無依事件長度分層表 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 時序域的「normal-only patch 級度量學習＋記憶庫」；輸入是原始值，不是折線圖/CLIP；與 OEWK 的「記憶庫比對」相同、與本候選的「normal-only 對比目標」相近，但表徵從頭訓練而非調整 CLIP。 |
| (11) 消融與失敗條件 | 未逐項讀 |
| (12) 程式碼是否支持論文 | 是：run_uni.sh 為 patch 96、100 iters、batch 512、lr 1e-4；train.py 含 triplet（hard negative, margin 0.1）與 pretext BCE，與論文敘述吻合 |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 將視覺 AD 的 patch 級表徵學習移植到時序（作者自述動機） |

### [時序視覺] VLM4TS / ViT4TS (AAAI 2026 Oral)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF＋官方 GitHub；ACM DL 搜尋頁顯示 AAAI vol.40 no.26 DOI 10.1609/aaai.v40i26.39319） |
| 書目 | He Z., Alnegheimish S., Reimherr M. Harnessing Vision-Language Models for Time Series Anomaly Detection. AAAI 2026 (Oral), doi:10.1609/aaai.v40i26.39319（DOI 來自搜尋頁，未第一手開啟）。 |
| ID / URL | arXiv:2506.06836；https://github.com/ZLHe0/VLM4TS |
| 核實深度 | 全文片段（方法、zero-shot 聲明、限制、短異常段 grep）＋repo（clip_vision.py 掃描） |
| (1) Backbone | CLIP ViT-B/16（預設）；窗長 224、stride ⌊L_w/4⌋ 的折線圖（本專案用 240/60） |
| (2) Freeze Encoder | 是（兩階段皆零樣本、不在時序資料上微調） |
| (3) 修改的層 | 無 |
| (4) 可訓練參數量 | 0 |
| (5) Objective / loss | 無訓練；多尺度（L/M/P）patch 池化後與其他窗口比對 |
| (6) 監督（正常/合成/真實異常） | 無（ViT4TS 為 unsupervised/training-free） |
| (7) Patch-level 定位 | 是（patch 欄→時間軸） |
| (8) 短時/局部異常改善 | 論文自述：預設 224 窗下多個點異常落入同一窗，anomaly map 變成合併的寬峰、定位粗（動機段）；無分層量化修復 |
| (9) 依賴文字 prompt | ViT4TS 階段否；VLM4TS 階段用 VLM prompt |
| (10) 與 ViT4TS/OEWK 差異 | 即基線本身。其自述的「短/點異常定位粗糙」是本候選的動機，但論文並未嘗試微調視覺編碼器。 |
| (11) 消融與失敗條件 | Table 3/Fig.4：骨幹與 patch 解析度消融；未含任何訓練式適配 |
| (12) 程式碼是否支持論文 | 是（clip_vision.py 以 patch 平均池化形成多尺度 token）；與專案記憶一致 |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 影像域 WinCLIP/MuSc 式零樣本管線移植到時序折線圖 |

### [時序視覺] VETime (NeurIPS 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF v4＋官方 GitHub yyyangcoder/VETime，README 標 NeurIPS 2026） |
| 書目 | Yang Y., Lan T., Gao Y. 等 9 位. VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection. NeurIPS 2026（依官方 README；arXiv:2602.16681 v4 2026-11-09）。 |
| ID / URL | arXiv:2602.16681；https://github.com/yyyangcoder/VETime |
| 核實深度 | 全文片段（方法、B.5 實作、Table 2/3/9 直讀）＋repo（train.py、V_encoder.py、train_config.yaml、model_config.yaml 直讀） |
| (1) Backbone | 視覺：預訓練 MAE ViT-B（16×16 patch）；時序：Time-RCD 初始化的 8 層 Transformer（d=512） |
| (2) Freeze Encoder | 論文 B.5 稱視覺 MAE「frozen」；時序編碼器以 LoRA（r=8, α=16，所有線性層）微調。釋出程式不同：V_encoder.py 預設 finetune_type="ln"，model_config.yaml 亦設 "ln"——名稱含 norm 的參數 requires_grad=True（靜態閱讀，未執行） |
| (3) 修改的層 | 視覺：外接 Patch-level Temporal Alignment（把 2D patch 對回 1D 時間序）＋融合；依程式可能含 MAE 的 LayerNorm 調整（in-backbone 的極小量調整）；LoRA 在時序編碼器而非視覺編碼器 |
| (4) 可訓練參數量 | 未明示 |
| (5) Objective / loss | anomaly detection loss＋reconstruction loss＋Anomaly Window Contrastive Learning（intra-window：針對 ≤1 patch 的點異常；inter-window：對含單一連續異常的窗）＋load-balance；論文：AdamW lr 5e-4；程式：Adam lr 1e-4、wd 1e-2 |
| (6) 監督（正常/合成/真實異常） | 有標籤：合成資料（約 0.5B 點，含趨勢移位、點離群等異常類型，沿用 Time-RCD 生成器）預訓練；目標域零訓練。非 normal-only |
| (7) Patch-level 定位 | 是（patch 對齊回時間步） |
| (8) 短時/局部異常改善 | 有分層證據：Table 3 以 NAB/Yahoo 重分為 Point/Context/Mixed，Affiliation-F1 VETime 93.20/91.79/87.78 對 VLM4TS 67.11/61.94/60.79；Table 2 VUS-PR 例：NAB 32.98 vs ViT4TS 25.78、Yahoo 88.61 vs 31.63。但增益來自多模態融合＋合成監督，無「僅調視覺編碼器」的對照 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 最近的時序域先例：折線圖/影像→預訓練 ViT→patch 級對齊與對比學習，且明確針對點/短異常；差別：有標籤合成監督＋與時序編碼器融合，骨幹為 MAE 非 CLIP；視覺編碼器大致凍結（程式為 LN 調整）。 |
| (11) 消融與失敗條件 | Table 9：同一合成資料重訓的 TimeRCD/DADA 對照，VETime 並非逐資料集全勝（如 Power、MGAB 的 VUS-PR 低於 TimeRCD/DADA）；限制段承認視覺骨幹增加開銷 |
| (12) 程式碼是否支持論文 | 部分不一致：論文「frozen MAE」vs 程式 finetune_type="ln"；優化器/學習率與論文不同（Adam 1e-4 vs AdamW 5e-4）；train.py 於訓練中以 TSB_test(…PASS_LIST) 驗證並 early-stop，PASS_LIST 的語意（跳過或使用）本次未能確認，故不能排除以 TSB 資料做 checkpoint 選擇 |
| 貢獻類型 (i)/(ii)/(iii) | (i)+(ii)：新模組組合（TIC/PTA/AWCL/TMF）；對本候選為「同域＋短事件分層＋局部對比」最近先例 |

### [時序視覺] ViTs (WWW 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；PDF 頁尾標 WWW ’26） |
| 書目 | Wang Z., Pei C., Liu Y. 等 11 位. ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts. WWW ’26, Dubai（PDF 頁尾）；arXiv:2510.04710。 |
| ID / URL | arXiv:2510.04710；資料連結 github.com/anotransfer/AnoTransfer-data（僅資料） |
| 核實深度 | 全文片段（摘要、3.2、4.2–4.3、表 1 說明直讀） |
| (1) Backbone | Qwen2.5-VL-7B-Instruct（含其視覺編碼器） |
| (2) Freeze Encoder | 否：Stage 1 全參數（含視覺編碼器）SFT；Stage 2、3 的訓練方式本次未讀 |
| (3) 修改的層 | 全參數微調（in-backbone，且是全模型） |
| (4) 可訓練參數量 | 全模型（實驗用 Qwen2.5-VL-7B；ViTs 最終模型規模未核對） |
| (5) Objective / loss | 三階段 Chain-of-TS：時序知識注入 SFT → 異常偵測強化 → 異常推理精煉 |
| (6) 監督（正常/合成/真實異常） | 合成時序影像＋圖文 QA（演化演算法/STL 屬性生成）＋真實標註；非 normal-only |
| (7) Patch-level 定位 | 否（輸出為文字/區間） |
| (8) 短時/局部異常改善 | 無分層證據（僅事件類型定義如短暫尖峰） |
| (9) 依賴文字 prompt | 是（VLM 對話/QA） |
| (10) 與 ViT4TS/OEWK 差異 | 直接證據：作者診斷「VLM 視覺編碼器無法擷取週期/趨勢等 TSAD 相關資訊」，並以微調視覺編碼器補強——支持「需適配視覺端」的動機，但規模與監督完全不同。 |
| (11) 消融與失敗條件 | SFT 前 TS-LLM 幾乎無 TSAD 能力（表 1）；細節未讀 |
| (12) 程式碼是否支持論文 | 未核對（僅資料倉庫連結） |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 既有 VLM 微調流程套用到時序影像 |

### [時序視覺] VisAnomReasoner (NeurIPS 2026)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF；arXiv 評註 NeurIPS 2026） |
| 書目 | Zhou X., Wahed M., Yu T., Brif C., Lourentzou I. Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection (VisAnomReasoner). NeurIPS 2026（arXiv 評註）；arXiv:2605.30344。 |
| ID / URL | arXiv:2605.30344；plan-lab.github.io/VisAnom（專案頁，未開） |
| 核實深度 | 全文片段（實作/效率、方法、實驗 grep） |
| (1) Backbone | Qwen2.5-VL-3B / 7B |
| (2) Freeze Encoder | 僅 LoRA 計入可訓練參數（其餘權重是否凍結未明示） |
| (3) 修改的層 | 【in-backbone LoRA，含視覺編碼器】q/k/v/o/gate/up/down projection 皆加 LoRA（論文明述 vision encoder 以 LoRA 調整） |
| (4) 可訓練參數量 | 95,178,752 個 LoRA 參數（佔主幹 1.13%，論文） |
| (5) Objective / loss | 結構化輸出的 next-token SFT（<anomaly>/<index> 標籤） |
| (6) 監督（正常/合成/真實異常） | VisAnomBench：由四個公開 TSAD 基準重建的影像＋區間標註＋推理軌跡（真實標註；非 normal-only） |
| (7) Patch-level 定位 | 區間級（文字輸出的 index） |
| (8) 短時/局部異常改善 | 未見事件長度分層（僅統計平均異常長度 305/261 點） |
| (9) 依賴文字 prompt | 是 |
| (10) 與 ViT4TS/OEWK 差異 | 是「折線圖影像＋視覺編碼器 LoRA」的 2026 直接實例，但為生成式 VLM、全監督；無 patch token kNN。 |
| (11) 消融與失敗條件 | 多模型監督優於單模型；其餘未讀 |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (ii)/(iii) LoRA SFT 套用到時序圖像 VLM（新的是資料集與推理軌跡） |

### [時序視覺] ITF-TAD (arXiv 2024)

| 欄位 | 內容 |
|---|---|
| 核實存在 | 已核實存在（arXiv abs＋PDF） |
| 書目 | Namura N., Ichikawa Y. Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models. arXiv:2408.14756（2024-08-27）。 |
| ID / URL | arXiv:2408.14756 |
| 核實深度 | 全文片段（摘要、方法 grep） |
| (1) Backbone | 小波尺度圖（scalogram）→ 影像基礎模型（PatchCore 類；先前報告核對為 Anomalib PatchCore＋WRN-50） |
| (2) Freeze Encoder | 訓練-free |
| (3) 修改的層 | 無 |
| (4) 可訓練參數量 | 0 |
| (5) Objective / loss | 無 |
| (6) 監督（正常/合成/真實異常） | 無 |
| (7) Patch-level 定位 | 是 |
| (8) 短時/局部異常改善 | 文稱含長/短異常混合，無分層量化 |
| (9) 依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 差異 | 尺度圖而非折線圖；training-free；背景。 |
| (11) 消融與失敗條件 | 未明示 |
| (12) 程式碼是否支持論文 | 未核對 |
| 貢獻類型 (i)/(ii)/(iii) | (ii) 影像基礎模型 AD 管線移植到時序 |

## 4. 對候選「frozen CLIP 時序折線圖 token 上做 normal-only 的 in-backbone adapter / LoRA，以改善短事件可分性」最接近的 5 篇

| 排序 | 先例 | 重疊 | 差異（本候選仍開放的部分） |
|---|---|---|---|
| 1 | **AA-CLIP**（CVPR 2025） | 凍結 CLIP＋層內殘差 adapter（前 6 層、λ=0.1、範數重標）——與候選的機制幾乎同型；Table 3 同時給出「非殘差插入會崩潰」的失敗條件 | 需帶 mask 的輔助異常資料與文字錨點；無 normal-only；自然影像 |
| 2 | **AnomalyVFM**（CVPR 2026） | 凍結主幹＋全層 LoRA（q/v/out，rank 64）；repo 支援 CLIP；有「few-normal 微調 50 iterations」；LoRA 勝過 AdaLN/VPT | 監督為 FLUX 合成異常＋合成 mask（不是 normal-only）；ZSAD/few-shot，非同序列 transductive；自然影像 |
| 3 | **VETime**（NeurIPS 2026） | 同域（時序→影像→預訓練 ViT）、patch 級對齊、**針對點/短異常的 intra-window 對比**，且有 Point/Context/Mixed 分層（Affiliation-F1 93.20/91.79/87.78 對 VLM4TS 67.11/61.94/60.79） | 有標籤合成監督、與時序編碼器融合、MAE 非 CLIP；視覺端大致凍結（程式為 LayerNorm 調整），非層內 LoRA；增益無法歸因於「視覺端適配」 |
| 4 | **PaAno**（ICLR 2026） | normal-only、patch 級 triplet＋pretext、記憶庫比對（與 OEWK 讀出同型）；TSB-AD-U VUS-PR 0.53 對 KAN-AD 0.40 | 輸入為原始值、從頭訓練 1D-CNN（0.3M）；不是凍結 CLIP 折線圖 token；無層內適配 |
| 5 | **VisAnomReasoner**（NeurIPS 2026） | 折線圖影像＋**視覺編碼器 LoRA**（q/k/v/o/gate/up/down，95.2M，1.13%） | 生成式 VLM、全監督（VisAnomBench 標註）、區間輸出；無 patch kNN、無 normal-only |

次近：**AF-CLIP**（Table 5 直接比較 Adaptor／LoRA／Prompt／Prefix，外接 Adaptor 最佳；AF-CLIP+ 以多層鄰域聚合 token 做記憶庫 NN）、**FoundAD**（凍結編碼器＋外接 projector＋CutPaste，2026）、**AnoVL-TTA**（CLIP patch token 上的自監督 adapter，逐測試樣本）、**MuSc**（無訓練 transductive 互評＋多尺度鄰域聚合）、**ViTs**（診斷「VLM 視覺編碼器抓不到 TSAD 相關的週期/趨勢資訊」並全參數微調）。

## 5. 是否應判 PRIOR_ART_SUBSUMED？

**判定：否（整體）；機制層為 SUBSUMED；建議標籤 PARTIAL_PRIOR_ART，貢獻型別 (ii)＋(iii)。**

1. **機制層（層內 adapter/LoRA 改變中間層資訊傳遞以強化局部性）→ SUBSUMED。** AA-CLIP、MoECLIP、ACD-CLIP、AnomalyVFM、AdaCLIP、VisualAD 在 CLIP/ViT 上已完成；ACD-CLIP 的 Conv-LoRA 與 MoECLIP 的 patch 級路由甚至已涵蓋「顯式注入局部性」的想法。單獨宣稱此機制為貢獻不成立。
2. **訓練信號層（normal-only，不用異常標註）→ 部分被佔據。** 視覺端 normal-only/few-normal 的適配有 SimpleNet（特徵雜訊）、FoundAD（CutPaste）、COFT-AD（對比＋合成負樣本）、AnoVL-TTA（自監督 token 雜訊）、ReConPatch/Patch SVDD（patch 對比）；時序端有 PaAno（normal-only patch 度量學習＋記憶庫）。未被佔據的是：**在凍結 CLIP 折線圖 token 上、以層內適配、用「同序列 transductive、無合成異常」的目標**這個合取，但每個因子都有先例，因此屬 (ii)/(iii)。
3. **域層（CLIP 折線圖＋OEWK 讀出＋短事件）→ 未見單篇涵蓋。** VETime、ViTs、VisAnomReasoner 做了時序影像的視覺端適配，但都有標籤、骨幹與讀出不同。這是新穎性風險最低、但也最容易被「僅是換域」批評的一層。
4. **要升為 (i)，需要訓練目標本身有新意**，例如：利用 OEWK 的同序列 memory 與重疊排除結構來定義正樣本/負樣本；處理 transductive 污染（同序列含異常窗被當成「正常」訓練）；針對 ≤1–4 個 patch 欄的短事件設計 locality-preserving 目標。這些必須勝過 PaAno 式（triplet＋pretext）、FoundAD 式（合成異常映射）與 AnoVL 式（自監督 token 雜訊）的目標才有說服力。

### 設計與評估上必備的對照（由先例直接推出）
1. **外接 vs 層內**：照 AF-CLIP Table 5 的方式比較外接 Adaptor、層內 LoRA、Prompt/Prefix，等參數量（約 2.1M 級）並報訓練記憶體。AF-CLIP 的結果預期層內不占優，必須自己證明。
2. **殘差混合與範數重標**：AA-CLIP 顯示非殘差插入會崩潰；λ（0.1）與 `adapt_out * ‖x‖/‖adapt_out‖` 的範數重標是必要配方，應消融。
3. **零/隨機初始化 adapter 對照**，以排除「只是多了參數/訓練步數」。
4. **以事件長度分層**（點、≤1 patch 欄、數欄、長事件）報告，模板可用 VETime Table 3；VLM4TS 自述短/點異常在 224 窗下定位粗，可作為動機但不是已解決的證據。
5. **transductive 污染實驗**：訓練窗中混入已知異常比例的敏感度（文獻中只有 AdaptCLIP 的限制段提到「把異常影像當正常 prompt 會退化」，時序域無對應研究；此為我的推論，不是文獻結論）。
6. **強基線**：未訓練的 OEWK（類 MuSc 式 transductive 互評）、PaAno（原始值、同樣 normal-only 記憶庫）、VETime（若可取得其合成預訓練權重）。

## 6. 對先前審查的更正與新發現

### 6.1 對先前報告的更正（視覺側報告 `REPORT_vision_side_prior_art_AD.md`）
1. **AnomalyCLIP「官方程式預設 features_list=[6,12,18,24]，與論文腳註不一致」過度。** argparse 預設確為 [6,12,18,24]，但官方 `train.sh` 與 `test.sh`（可見部分）皆傳 `--features_list 24`（僅頂層，符合論文腳註 1）。此外 `DPAM_layer=20` 為硬編碼，視覺端沒有可訓練參數。應改為：預設值與發佈腳本不同，發佈腳本與論文一致。
2. **AA-CLIP 欄位補正**：先前「使用層：未核對」「CLIP 版本未核對」「adapter 非層殘差」——現已核實：OpenCLIP ViT-L/14@518，**層內**殘差 adapter 位於視覺前 K_I=6、文字前 K_T=3 層，混合比 λ=0.1，輸出層 6/12/18/24；監督為帶 mask 的輔助資料（含 2/16/64-shot、normal:anomaly=1:1），不是 normal-only。先前說「非層殘差訊號」指的是異常訊號，仍然正確，但容易被誤讀為「非層內」。
3. **AnomalyCLIP 的「視覺編碼器凍結」**需補充：視覺端以 DPAM 做無參數的 in-backbone 注意力改寫（最後 20 層），所以不是「完全沒動層內」。
4. **VisualAD**：先前「無分層證據」正確；補充其更新量只有兩個 token＋SCA＋逐層 SAF，且兩個 token 透過多層自注意力改變 patch 特徵演化，歸類為層內（token 層面）。
5. **AdaptCLIP、AdaCLIP 在先前報告未列**；本報告補入。

### 6.2 對先前報告（`REVIEW_TSAD_KAN_CFC_PRIOR_ART.md`）的補充
1. VETime 先前只確認 repo 存在、並標「有標籤」。現已讀程式：視覺 MAE 在論文 B.5 稱 frozen，但釋出程式 `finetune_type="ln"`（名稱含 norm 的參數可訓練）；LoRA（r=8, α=16）是加在時序編碼器而非視覺編碼器；詳見 §3 VETime。
2. PaAno「從頭訓練、0.3M 參數」與 Table 2 一致；VUS-PR 0.53（PaAno）對 0.40（KAN-AD）已回原表核對無誤。
3. 該報告稱 ICLR proceedings 被擋；本次經授權後可讀（FoundAD 為例）。

### 6.3 論文與官方程式不一致處（新發現，均為靜態閱讀）
1. **AdaptCLIP**：論文主張視覺/文字 adapter「交替而非聯合」學習；`train.py` 以單一 Adam、同一步加總三個 adapter 的 loss 更新。視覺路徑對靜態文字特徵、文字路徑用未適配視覺特徵，兩路梯度互不相依，可理解為解耦，但「交替排程」不能由腳本獨立證實。
2. **AdaCLIP**：`train.py` 每個 epoch 在 `--testing_data`（目標測試集）評估並以 pixel F1 存最佳 checkpoint，腳本註解稱為 validation；零樣本結果隱含以目標標註選模。
3. **VETime**：「frozen MAE」vs `finetune_type="ln"`；論文 AdamW lr 5e-4 vs 程式 Adam lr 1e-4、wd 1e-2；訓練中以 `TSB_test(…PASS_LIST)` 驗證並 early-stop，PASS_LIST 語意未能確認。
4. **AULoRA**：README 寫「Code will be released soon」，倉庫只有 LICENSE＋README，無法驗證任何主張。

## 7. 限制與偏離（請連同結論一起讀）

1. 多數論文為「關鍵章節直讀＋關鍵字檢索」，並非逐頁；AULoRA 僅摘要；ACD-CLIP（PDF 僅 5 頁）、InCTRLv2、AVA-DINO、Orthogonal-LoRA-Banks 為片段級。
2. 背景論文（PromptAD、COFT-AD、SimpleNet、AnoVL-TTA、MuSc、Patch SVDD、ReConPatch、ITF-TAD、ViTs、VisAnomReasoner、Orthogonal-LoRA-Banks）的程式碼未核對；InCTRLv2 與 AULoRA 的 repo 無程式。
3. 未開啟 AAAI、OpenReview、Springer、IEEE、TIP 出版頁；AdaptCLIP 的 AAAI 2026、AdaCLIP 的 ECCV DOI、COFT-AD 的 TIP 書目、VLM4TS 的 DOI 來自 arXiv 評註/官方 repo/搜尋頁，未第一手開啟。FoundAD 的 arXiv ID 未取得。
4. arXiv API 對 ACD-CLIP 與 AnoVL 逾時，其書目取自 PDF 首頁與搜尋片段，ACD-CLIP 的會議場域與 AnoVL 的發表場域未核實。
5. 參數量中「AA-CLIP ≈12.6M」是我依 `adapter.py` 維度的推算，未實例化模型；AdaCLIP 的 10.7M 與 AdaptCLIP 的 0.4/1.4M 來自 AdaptCLIP 官方 README 的比較表，屬轉述值。
6. 未執行任何實驗或程式；所有「程式碼支持」結論皆為靜態閱讀。搜尋有界（未使用 OpenAlex／引用圖追蹤），「未找到」不等於不存在。
7. 第二份先前報告僅以關鍵字掃描與我的發現交叉，未逐段重核。

## 8. 可存為 skill 的流程（若要重複使用）
「arXiv 元資料＋PDF 抽字＋官方 repo 訓練腳本比對」的核實流程，與 12 欄表模板，可存為文獻審查 skill；需要時告知。
