# 02 — PRIOR_ART_AND_NOVELTY：CLIP 表徵適配的先例與新穎性風險（Gate 2）

日期：2026-11-21。由兩個獨立文獻子代理核實，主審抽查整合。完整逐篇 12 欄表、核實來源與程式碼閱讀紀錄：

* `appendix/PRIOR_ART_CLIP_ADAPTERS_2026_11_21.md`（27 篇；視覺側 CLIP adapter／prompt／LoRA，2026 年新作 9 篇）
* `appendix/PRIOR_ART_TS_AS_IMAGE_2026_11_21.md`（28 篇；時序影像化、視覺時序表徵、合成異常監督、時序 TTA）

**核實深度限制（隨結論一起保留）：** 多數論文為關鍵章節直讀加關鍵字檢索，不是逐頁精讀；AULoRA 只有摘要；ACD-CLIP、InCTRLv2 為片段級；
AAAI／OpenReview／IEEE／Springer 出版頁未開，部分場域依 arXiv 評註；官方程式碼只做靜態閱讀，沒有執行。
AA-CLIP 的 12.6M 可訓練參數是子代理依 `adapter.py` 維度推算；AdaCLIP 10.7M、AdaptCLIP 0.4M／1.4M 轉述自 AdaptCLIP README。
**「SPIRAL」未能核實為時序影像化或 TSAD 論文**（只找到兩篇同名但無關的論文）。GAF／RP／scalogram 加微調 CNN／ViT 的 TSAD 子類因 arXiv API 429 未能補齊。

## 1. 指名論文的關鍵欄位

| 論文 | Backbone | 凍結？ | 改哪些層 | 可訓練參數 | 監督 | Patch 定位 | 短事件分層證據 | 文字 prompt | 貢獻類別 |
|---|---|---|---|---|---|---|---|---|---|
| ViT4TS／VLM4TS（AAAI 2026；arXiv 2506.06836） | 論文：OpenCLIP ViT-B/16 LAION-400M、224 px、step 56 | 是 | 無 | 0 | 無 | 是 | 無（只有 ViT-B/32 退步與 window 28 oracle） | Stage 2 用 VLM | 基線 |
| AA-CLIP（CVPR 2025） | OpenCLIP ViT-L/14@518 | 原參數凍結 | **層內殘差 adapter：視覺前 6 層、文字前 3 層**，λ = 0.1 | ≈12.6M（推算） | **真實異常 mask**（輔助資料） | 是 | 未見 | 是 | (i)（CLIP-AD 域） |
| AdaptCLIP（AAAI 2026） | CLIP | 凍結；visual／textual／prompt-query 三個 adapter | 輸出端 | 0.4M／1.4M（轉述） | 真實異常 mask | 是 | 未見 | 是 | (i) |
| AnomalyCLIP（ICLR 2024） | CLIP | 凍結；只學文字 prompt | 視覺端無可訓練參數；DPAM 改寫第 20 層後注意力 | 未明示 | 真實異常 mask | 是 | 未見 | 是 | (i) |
| AdaCLIP（ECCV 2024） | CLIP | 凍結；hybrid 靜態／動態 prompt | 層內 prompt | 10.7M（轉述） | 真實異常 mask；**train.py 以目標測試集 pixel F1 選 checkpoint** | 是 | 未見 | 是 | (i) |
| VisualAD（CVPR 2026） | CLIP ViT-L/14@336、DINOv2 | 凍結；可學 normal／anomaly token、SCA、逐層 SAF | 層 6/12/18/24 | 未明示 | 真實異常 mask | 是 | 未見 | 否 | (i) |
| VETime（NeurIPS 2026；arXiv 2602.16681） | MAE ViT-B ＋ TimeRCD 時序編碼器 | 論文稱視覺凍結；**程式 `finetune_type="ln"`（LayerNorm 可訓練）**；LoRA 在時序端 | 視覺 LN | 未明示 | **合成異常標籤** | 是（patch 對齊） | **有**：Point／Context／Mixed；Point 的 Affiliation-F1 93.20 vs VLM4TS 67.11，但 VUS-PR 59.33 低於 TimeRCD | 否 | (i)＋(ii) |
| VisionTS／VisionTS++（ICML 2025） | MAE | VisionTS：只調 LN 最佳，調 MLP／attention 退步 | LN | 小 | 預測（無異常） | — | — | 否 | (ii) |
| PaAno（ICLR 2026） | 從頭訓練 1D-CNN | — | — | **0.3M** | **normal-only** patch triplet＋pretext；memory kNN | patch | 未見；TSB-AD-U VUS-PR 0.53 | 否 | (ii) |

## 2. 2025–2026 額外先例（摘要；細節見附錄）

| 論文 | 重點 | 與本候選的關係 |
|---|---|---|
| AnomalyVFM（CVPR 2026） | 凍結主幹＋**全層 LoRA**（q/v/out、rank 64、35.4M）；FLUX 合成異常＋合成 mask；repo 支援 CLIP | 層內 LoRA＋合成監督的直接先例；不過濾合成資料時 pixel AUROC 掉 14.6 pp |
| MoECLIP（CVPR 2026） | patch 專家的 MoE-LoRA | 層內 LoRA 強化 patch 局部性 |
| ACD-CLIP（arXiv 2025） | Conv-LoRA | 層內局部性 |
| AF-CLIP（ACM MM 2025） | **Table 5：外接 Adaptor（MVTec I/P 92.9／92.3）優於 in-backbone LoRA（90.5／91.5）**；prompt／prefix 更差 | 對「層內適配必要」的直接反證 |
| FoundAD（ICLR 2026） | 凍結編碼器＋外接 manifold projector（約 11.8M）；正常樣本＋CutPaste 特徵級合成 | normal＋合成、**外接**而非層內 |
| AnoVL／AnoCLIP＋TTA | 凍結 CLIP、test-time 只優化一層輕量殘差 adapter、無標註 | 無標註適配的先例 |
| TiViT（arXiv 2506.08641，GCPR 2026） | OpenCLIP ViT 以 LoRA（r = 8，q/v＋LN）在合成時序上持續預訓；**中間層凍結特徵已最佳（40–70% 深度）** | CLIP-LoRA 用在時序影像；選層比訓練便宜 |
| VisAnomReasoner（NeurIPS 2026） | 折線圖＋VLM，視覺編碼器 LoRA（95.2M，1.13%），全監督 | 折線圖上做視覺 LoRA 的 TSAD 先例；無視覺 LoRA 開／關消融 |
| ViTs（WWW 2026） | 時序影像上全參數 SFT | 監督式 |
| CANDI（AAAI 2026）、M2N2（AAAI 2024） | 時序 TTA，凍結骨幹＋輕量殘差模組 | normal 適應的時序先例 |
| When Normal-Only Updates Are Not Enough（arXiv 2611.23761） | 只用正常樣本更新並不可靠地改善排序 | 對 normal-only 適配的負面證據 |
| NCAD（IJCAI 2022）、TSAP、TimeRCD Table 2 | 注入型態與測試異常不匹配時的失敗／注入器依賴 | 「只學到注入器」的已知風險 |

## 3. 三種貢獻的分類

| 類別 | 本領域的佔據情況 |
|---|---|
| (i) 新訓練機制 | 自然影像 CLIP-AD 已有大量（AA-CLIP、AdaptCLIP、AdaCLIP、VisualAD、MoECLIP、AnomalyVFM、FoundAD），**幾乎全部依賴真實異常 mask 或合成異常**；normal-only 的視覺端訓練只見 PaAno（時序、從頭訓練）、ReConPatch、Patch SVDD、PromptAD（文字端） |
| (ii) 已有機制的跨領域應用 | 時序影像側已有 VETime、TiViT、VisAnomReasoner、ViTs、ITF-TAD、ViT4TS 本身 |
| (iii) 換 Backbone／Adapter／LoRA | AF-CLIP 的 adapter vs LoRA 比較、各種 PEFT 替換 |

## 4. 候選「凍結 CLIP 折線圖 token＋normal-only 層內 adapter／LoRA＋OEWK，以改善短事件」的判定

兩位子代理獨立得到一致的結論：

* **機制層 `PRIOR_ART_SUBSUMED`**：在 CLIP 層內加殘差 adapter／LoRA 以強化局部性（AA-CLIP、MoECLIP、ACD-CLIP、AnomalyVFM），以及在時序影像上對視覺編碼器做 LN／LoRA（VisionTS、TiViT、VETime、VisAnomReasoner），都已存在。
* **完整合取未見單篇涵蓋**：「normal-only 或 transductive＋凍結 CLIP 折線圖 patch token＋層內適配＋OEWK 式同序列 kNN＋短事件分層」沒有找到完全同構的先例；但這是 (ii)＋(iii) 的組合移植，**不攜帶方法層級新穎性**。
* 唯一可能升到 (i) 的路徑：訓練目標本身利用 OEWK 的同序列記憶／重疊排除結構，處理 transductive 汙染，並針對短事件的局部性；而且要勝過 PaAno、FoundAD、AnoVL-TTA 式目標與原生數值基線。目前**沒有任何證據**支持這樣的目標存在（見 03、05）。

## 5. 對候選不利的實證警訊（來自文獻）

1. **層內不優於外接**：AF-CLIP Table 5，外接 Adaptor > in-backbone LoRA。
2. **層內 adapter 很脆弱**：AA-CLIP Table 3，非殘差層內 adapter 使 pixel AUROC 從 50.3 掉到 48.9（linear projection 為 88.9）。
3. **VisionTS**：在時序影像上調 MLP／attention 退步，只有 LN 有利。
4. **TiViT**：中間層的凍結特徵已最佳，選層比訓練便宜。
5. **找不到「微調視覺編碼器 vs 凍結」對短事件的分層證據**（VETime 有事件分層，但不是微調 vs 凍結的對照）。
6. **原生模型更便宜**：PaAno 0.3M 參數 TSB-AD-U VUS-PR 0.53；MMPAD（零參數 Matrix Profile）0.4399（兩者各自報告、子集不同，不可直接橫比）。
7. **normal-only 更新不可靠**：arXiv 2611.23761。
8. **注入器依賴**：NCAD §4.7、TSAP、TimeRCD 的注入來源消融。

## 6. 對先前 repo 文獻審查的更正

1. **ViT4TS 論文設定**：論文寫 OpenCLIP ViT-B/16、LAION-400M、224×224、step 56；本專案用的 ViT-B-16-plus-240／240 px／15×15 token 來自論文時期程式碼 `0be0fc5`，論文全文沒有「plus」或「240」。官方 HEAD 則是 openai 權重、224 px。三者互不一致。
2. **ViT4TS token 層**：open_clip v3.2.0 `_pool` 在 `ln_post` 之後取 tokens，所以程式取最終層；論文寫 penultimate。已確認，非推斷（與 Errata E-b 一致）。
3. **AnomalyCLIP**：PR #81 文獻報告稱「論文腳註與官方程式預設 [6,12,18,24] 不一致」說得過度。argparse 預設如此，但官方 `train.sh`／`test.sh` 傳 `--features_list 24`，與腳註一致。
4. **VETime**：arXiv v4 頁尾與 README 標 NeurIPS 2026；LoRA 在時序編碼器，視覺端論文稱凍結，但程式讓 LN 可訓練；論文 AdamW 5e-4 vs 程式 Adam 1e-4。
5. **AdaptCLIP「交替訓練」**：`train.py` 是單一 Adam 同步更新三個 adapter，交替排程無法由腳本證實。
6. **AdaCLIP**：`train.py` 以目標測試集 pixel F1 選最佳 checkpoint（評估洩漏風險，引用其數字時要註明）。
