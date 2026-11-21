# 時序側先例核實：在 frozen CLIP 折線圖 token 內加 Adapter／LoRA 的新穎性風險審查（ViT4TS/OEWK 底座）

審查日：2026-11-21。語言：繁體中文。角色：獨立文獻審查員（時序側）。

## 0. 先讀：結論、範圍與偏離

**一句話結論**：『凍結視覺編碼器 + 少量可訓練參數（LN／LoRA／殘差模組）』在時序影像上已有多個一手可核實先例，作為方法新穎性應判 **PRIOR_ART_SUBSUMED（機制層級，類別 iii／ii）**；但『normal-only／transductive、凍結 CLIP、折線圖 patch token、OEWK 評分、以短事件可分性為目標』的完全同構組合，在本次有界搜尋中未找到——它可作為受控實驗，不能攜帶方法級新穎性。『微調視覺編碼器對短事件有分層證據』本次**未找到**；『原生時序模型以更低成本達同等效果』則**有**證據（PaAno 0.3M 參數、MMPAD 零參數、Quo Vadis／TSB-AD）。

**核實深度標記**：每篇皆在『核實深度』欄註明讀到哪裡。深度分四級：全文＋官方碼；全文關鍵段（grep，非逐節精讀）；僅摘要（arXiv abs／搜尋結果片段）；僅元資料。未明示欄位一律填『未明示』，不推斷。

**偏離與限制（請連同結論一起讀）**

1. arXiv API 於中途開始回 429，之後的主題搜尋改用 web_search 與 arXiv abs 頁／PDF。因此『GAF／RP／scalogram + 微調 CNN/ViT 的 TSAD』這一類**未能第一手核實到合格論文**（只在搜尋結果看到一篇 RP + ViT-MAE 的 ResearchGate 條目，僅摘要，未取得一手來源，不列入表格）。此類以 ITF-TAD（CWT + 凍結 PatchCore）、ViTST、TiViT、VisionTS、MLLM4TS、VisAnomReasoner 代表，共 6 篇『時序影像 + 視覺編碼器』研究，滿足至少 4 篇，但並不涵蓋 GAF／RP 微調 CNN 的 TSAD 子類。
2. 官方程式碼只做**靜態閱讀**（檔案樹、設定、訓練腳本 grep、open_clip 原始碼），**沒有執行任何程式**，因此『程式是否支持論文主張』是讀碼判斷，不是重現。
3. 沙盒限制：AAAI／NeurIPS／PMLR proceedings 頁未開；場域依 arXiv 評註、PDF 頁尾、官方 README 或搜尋結果頁面判定，已在各篇標明。
4. 『近鄰五篇』與判定屬於有界搜尋下的結果，『未找到』不是『不存在』的證明。
5. 專案內部結果（記憶中的 E-CAUSE、CLP-0/1 等）只作旁證引用並標明為記憶來源，**本次未重驗**。

## 1. 名稱線索核實總表

| 線索 | 結果 | 備註 |
|---|---|---|
| ViT4TS / VLM4TS（arXiv 2506.06836，AAAI 2026） | 存在 | 全文 + 官方碼；論文與碼有三處不一致（見 §6） |
| SPIRAL | **未能核實為時序影像化／TSAD 論文** | 只找到兩篇同名無關論文：時序聚類表徵 SPIRAL（Lei et al., arXiv 1702.03584）與語音預訓 SPIRAL（ICLR 2022, arXiv 2201.10207）；查詢見 §7 |
| VETime（arXiv 2602.16681） | 存在 | NeurIPS 2026（v4 頁尾、README）；LoRA 在時序編碼器、視覺端碼為 LN 可訓練 |
| VisionTS | 存在 | ICML 2025；LN-only 微調為最佳 |
| ViTST / ITF-TAD / TiViT / MLLM4TS / VisAnomReasoner / VisualTimeAnomaly / TimesNet | 皆存在 | TimesNet 僅元資料（背景） |
| PatchTST / TS2Vec / PaAno | 存在 | PaAno 官方碼與論文一致 |
| TimeRCD / DADA | 存在 | TimeRCD 有合成來源消融（§4.3） |
| 時序 TTA（M2N2、CANDI、2611.23761） | 存在 | CANDI 為輸出端殘差模組 |
| 2026 年額外直接先例（要求至少 3 篇） | 找到 7 篇 | VisAnomReasoner、CANDI、2611.23761、2601.00446、PaAno+、PAI、MMPAD |

## 2. 貢獻類別速覽

| 論文 | 類別 | 理由 |
|---|---|---|
| ViT4TS / VLM4TS (He et al., arXiv 2506.06836, AAAI 2026) | 基線（(ii) 將 WinCLIP/PatchCore 式 patch 比對跨域套用到折線圖；無訓練機制） | 見逐篇表 |
| SPIRAL（名稱線索） | 不適用（名稱線索未對應到相關論文） | 見逐篇表 |
| VETime（arXiv 2602.16681） | (i) 新訓練機制為主（AWCL + PTA + 任務自適應融合）；其中視覺端 LN/LoRA 屬 (iii) | 見逐篇表 |
| VisionTS（ViT/MAE 做時序預測） | (ii) 跨域套用（MAE→時序預測）+ 沿用 Lu et al. 的 LN 微調（(iii)） | 見逐篇表 |
| VisionTS++（VisionTS 後續） | (ii)/(iii)：視覺骨幹 + 持續預訓的跨域應用 | 見逐篇表 |
| ViTST（Time Series as Images） | (ii) 跨域應用（影像分類模型→不規則時序分類） | 見逐篇表 |
| TiViT（凍結 ViT 於時序；含 LoRA 持續預訓） | (ii) 跨域套用（OpenCLIP→時序分類；LoRA/對比預訓沿用 Mantis、CauKer 配方） | 見逐篇表 |
| MLLM4TS（視覺 + 多模態 LLM 做時序分析，含異常偵測） | (i) 架構（temporal-aware patch alignment）+ (iii) 凍結 CLIP | 見逐篇表 |
| VisAnomReasoner（2026 直接先例；Tiny but Trusted） | (ii) 跨域套用（VLM SFT/LoRA→TSAD 折線圖）+ (i) 監督資料構造 | 見逐篇表 |
| VisualTimeAnomaly / TSAD-Agents（Can MLLMs Perform TSAD?） | 基準/證據（非訓練機制） | 見逐篇表 |
| ITF-TAD（影像基礎模型 + PatchCore；前報告已列） | (ii) 跨域套用（PatchCore→時序 scalogram） | 見逐篇表 |
| TimesNet（2D 變換，僅作背景） | 背景（不歸類） | 見逐篇表 |
| PatchTST（temporal patch representation） | 背景 / (i)（對預測） | 見逐篇表 |
| TS2Vec（timestamp-level 對比表徵） | (i) 表徵學習（背景） | 見逐篇表 |
| PaAno（ICLR 2026；patch 表徵 + memory kNN） | (ii) 跨域套用（視覺 patch 表徵學習 Yi & Yoon 2020 → TSAD；論文自述 pretext 靈感） | 見逐篇表 |
| PaAno+（2026 擴充） | (iii) 原生模型擴充 | 見逐篇表 |
| TimeRCD（ICML 2026；合成異常監督） | (i) 新訓練機制（RCD + 合成語料） | 見逐篇表 |
| DADA（ICLR 2025；注入式雙解碼器） | (i) 新訓練機制（注入 + 雙解碼器對抗） | 見逐篇表 |
| NCAD（注入式對比/超球；『注入器不匹配』的早期檢驗） | (ii) 跨域套用（HSC/Outlier Exposure→TS）+ (i) 情境化 | 見逐篇表 |
| TSAP（注入型態自調；類型錯配證據） | (i) 自調注入機制 | 見逐篇表 |
| M2N2（AAAI 2024；時序 TTA） | (ii) 跨域套用（TTA 自影像→TSAD） | 見逐篇表 |
| CANDI（AAAI 2026；殘差模組式正常性適應） | (i)/(ii)：FPM 樣本策展 + 殘差適應模組 | 見逐篇表 |
| When Normal-Only Updates Are Not Enough（2026-11 TTA 負面證據） | 分析/負面證據 | 見逐篇表 |
| Adaptation Strategies for TSFMs in AD（LoRA/OFT/HRA/IA3 比較） | (iii) 純更換 Backbone/PEFT 的實證比較 | 見逐篇表 |
| Quo Vadis, Unsupervised TSAD?（ICML 2024 position） | 證據（非方法） | 見逐篇表 |
| TSB-AD（The Elephant in the Room） | 證據（基準） | 見逐篇表 |
| MMPAD（Matrix Profile 於 TSB-AD，2026） | (iii) 無訓練原生基線（對『同等效果更低成本』的證據） | 見逐篇表 |
| PAI（2026；表徵式 TSAD 的振幅遺失） | (i)（小）評分端修正 | 見逐篇表 |

## 3. 逐篇 12 欄表

### P1. ViT4TS / VLM4TS (He et al., arXiv 2506.06836, AAAI 2026)

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs 元資料 + 全文 PDF + 官方 GitHub 原始碼） |
| 正式書目 | He, Z.; Alnegheimish, S.; Reimherr, M. Harnessing Vision-Language Models for Time Series Anomaly Detection. AAAI 2026 (Oral), AAAI-26 vol.40 no.26；arXiv 2025-06-07（v2 2025-11-25，評註 'Accepted at AAAI 2026 (Oral)'）。AAAI 條目 DOI 10.1609/aaai.v40i26.39319 僅見於搜尋結果的 ACM 頁摘要，AAAI proceedings 頁本次未開。 |
| ID／連結 | https://arxiv.org/abs/2506.06836 ；https://github.com/ZLHe0/VLM4TS（pushed 2026-02-13） |
| 核實深度 | 全文（方法、Model Setup、Fig.4 backbone 消融、A3/A4 窗長分析）＋官方碼 clip_vision.py / vit4ts.py / run_experiment.py / README / requirements 逐檔讀取＋open_clip v3.2.0 transformer.py。程式碼未重跑。AAAI 頁：僅摘要。 |
| (1) Backbone | 論文：OpenCLIP ViT-B/16、LAION-400M 預訓；官方碼 HEAD：model_name='ViT-B-16'、pretrained='openai'、image_size 224×224（run_experiment 以 window=240 取窗，README 預設 window 224、step ratio 4）。本專案設定（ViT-B-16-plus-240、240 px、15×15 tokens）既非論文也非官方碼預設。 |
| (2) 是否 Freeze Encoder | 是（完全不訓練）；VLM4TS 階段為 GPT-4o API 推論。 |
| (3) 修改哪些 Transformer layers | 0 層。官方碼 patch tokens 來自 open_clip v3.2.0 VisionTransformer.forward 的 tokens：所有 block 之後再 ln_post（最終層），不是論文所稱 penultimate；L/M 尺度為對已含全窗注意力的 token 後處理平均（kernel 48/32 px）。 |
| (4) 可訓練參數量 | 0 |
| (5) Training objective／loss | 無訓練目標；以同序列其他窗口的 patch 為參考，cross-patch 距離（論文：median normal reference）→ 多尺度融合 → 縫合。 |
| (6) 正常資料／合成異常／真實異常標籤 | 無標籤、無訓練、transductive（論文明言無 ground-truth 正常參考）。 |
| (7) patch-level localization | 是（patch 級異常圖；官方 224 px 為 14×14）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 無『訓練』增益可談。間接證據：換 ViT-B/32 使 NAB F1-max −14.89%、Yahoo −8.99%；window 28 的 oracle 設定使 Yahoo A3 0.614→0.906、A4 0.565→0.844（論文稱 A3/A4 為短而密集的異常）。皆為解析度/窗長，不是微調。 |
| (9) 是否依賴文字 prompt | ViT4TS 否；VLM4TS 驗證階段用文字 prompt。 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 本身即基線。 |
| (11) 主要消融與失敗條件 | Fig.4：B/32 粗 patch 大幅退步；ViT-H/14 在 Yahoo 較佳但 CPU 推論 >50 s。論文自述 resolution–context 取捨。 |
| (12) 官方碼是否支持論文主張 | repo 存在且可跑出主張的管線；但與論文有三處不一致：預訓權重（openai vs LAION-400M）、視窗預設（README 224 vs run_experiment 240）、token 層（論文 penultimate vs 程式最終層 ln_post）。 |
| 貢獻類別 (i)/(ii)/(iii) | 基線（(ii) 將 WinCLIP/PatchCore 式 patch 比對跨域套用到折線圖；無訓練機制） |

### P2. SPIRAL（名稱線索）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 未能核實存在為『時序影像化 / TSAD / 視覺編碼器』論文。找到兩篇同名但無關的論文（見 citation）。 |
| 正式書目 | (a) Lei, Yi, Vaculin, Wu, Dhillon. Similarity Preserving Representation Learning for Time Series Clustering（簡稱 SPIRAL），arXiv 1702.03584（v3 2019-06-02）；TimesURL 與 TimeAutoML 將其引為 'SPIRAL (Lei et al. 2019)'，正式場域未在一手頁面核實。(b) Huang et al. SPIRAL: Self-supervised Perturbation-Invariant Representation Learning for Speech Pre-Training，ICLR 2022，arXiv 2201.10207。 |
| ID／連結 | https://arxiv.org/abs/1702.03584 ；https://arxiv.org/abs/2201.10207 |
| 核實深度 | 兩者皆僅 arXiv 摘要（metadata + 摘要）；(a) 的場域取自第三方論文引文。 |
| (1) Backbone | (a) 非深度視覺模型：以時序相似度保持的線性/特徵表徵做聚類；(b) 語音 teacher-student（非影像）。 |
| (2) 是否 Freeze Encoder | N/A |
| (3) 修改哪些 Transformer layers | N/A |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | (a) 保持成對相似度的表徵學習（聚類）；(b) 擾動不變的 teacher-student + in-utterance contrastive。 |
| (6) 正常資料／合成異常／真實異常標籤 | (a) 無標籤聚類；(b) 無標籤語音預訓。 |
| (7) patch-level localization | 否 |
| (8) 短時間事件／局部異常改善（分層證據） | N/A |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 與 ViT4TS 無關：兩者都不是『折線圖→影像編碼器』，也不做 TSAD。 |
| (11) 主要消融與失敗條件 | N/A |
| (12) 官方碼是否支持論文主張 | 未查（與本問題無關）。查詢紀錄：arXiv API ti:SPIRAL AND abs:'time series' / abs:anomaly / abs:vision（無相關）；依日期排序 ti:SPIRAL（2025-12 至 2026-11 皆為 LLM 規劃、天文、影像生成等，非時序 TSAD）；web 搜尋 'SPIRAL time series anomaly detection vision encoder' 僅回 VETime/ViT4TS（兩者文中不含此名）。 |
| 貢獻類別 (i)/(ii)/(iii) | 不適用（名稱線索未對應到相關論文） |

### P3. VETime（arXiv 2602.16681）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v1–v4、全文、官方 GitHub）；場域：v4 PDF 頁尾與 repo README 皆標 NeurIPS 2026 |
| 正式書目 | Yang, Y.; Lan, T.; Gao, Y.; Lu, Y.; An, X.; He, W.; Wang, M.; Liu, C.; Zhang, C. VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection. NeurIPS 2026；arXiv 2026-02-18（v4 2026-11-09）。NeurIPS proceedings 頁本次未開（以 PDF 頁尾與 README 為準）。 |
| ID／連結 | https://arxiv.org/abs/2602.16681 ；https://github.com/yyyangcoder/VETime（pushed 2026-11-06） |
| 核實深度 | 全文 v4（§3.2–3.4、Table 3/4/13/16、實作附錄）＋官方 repo：config/*.yaml、V_encoder.py、Vit4AD.py、VETime.py、train.py（grep）。未執行。 |
| (1) Backbone | 視覺：MAE ViT-Base（權重檔 mae_visualize_base.pth，768 維，12 層；V_encoder.py 的 finetune_type 篩選邏輯與 VisionTS 的 visionts/model.py 逐行相同）；時序：8 層、512 維 Transformer，由 TimeRCD 預訓權重初始化；另有融合/對齊/MoE 模組。 |
| (2) 是否 Freeze Encoder | 論文：視覺編碼器凍結；時序編碼器以 LoRA（r=8, α=16，加在所有線性層：attention+FFN）微調。程式碼：V_model 預設 finetune_type='ln'，train.py 以 V_model(args.vision_name, unpatch=True) 實例化 → MAE 內名稱含 'norm' 的參數 requires_grad=True；repo 內未找到 LoRA 的實際套用（V_encoder.py 匯入 peft.LoraConfig，但檔案 grep 未見使用；GitHub code search 對 LoraConfig 回 0 筆）。以上為讀碼判斷，未執行。 |
| (3) 修改哪些 Transformer layers | 視覺：LayerNorm 參數（碼）／無（論文）；時序：8 層 attention+FFN 的 LoRA（論文）；PTA/融合/MoE 為新增可訓練模組。 |
| (4) 可訓練參數量 | 未明示（論文與 config 皆未給總數；LoRA rank=8）。 |
| (5) Training objective／loss | L_BCE（異常分類）+ L_MSE（重建）+ AWCL 異常窗口對比（intra-window 專對 ≤1 patch 的短異常、inter-window 對長異常）+ routing 熵正則；權重 contrastive 0.1 / load-balance 0.2 / recon 1.0 / AD 1.0（train_config.yaml）。 |
| (6) 正常資料／合成異常／真實異常標籤 | 合成異常語料的 patch 級標籤（非 normal-only）；於 TSB-AD 等做 zero-shot 評估。訓練語料未隨 repo 釋出（只見 TSB-AD 範例檔），未能核對。 |
| (7) patch-level localization | 是：視覺 token 反折疊回時間軸（interpolate+平均）再與 patch 級時序特徵融合，輸出逐點分數。 |
| (8) 短時間事件／局部異常改善（分層證據） | 有部分分層：Table 3 依 Point / Context / Mixed 報告。Point：VETime Affiliation-F1 93.20 vs TimeRCD 74.84，但 VUS-PR 59.33 < TimeRCD 61.85；Context VUS-PR 57.59 vs 44.93。Table 4 消融以資料集為單位，未依事件長度分層，也沒有『視覺編碼器凍結 vs 微調』的消融。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 監督式（合成標籤）、雙分支（時序+視覺）、MAE 非 CLIP、非折線圖而是折疊的可追溯影像、訓練參數含 LN／LoRA／融合；ViT4TS/OEWK 為免訓練 transductive kNN。 |
| (11) 主要消融與失敗條件 | Table 4：只有 TS encoder 的 Base 已很強（NAB 82.48/24.32、WSD 90.33/21.77、YAHOO 96.65/84.41，Affiliation-F1/VUS-PR）；僅加 TIC（V1）在 YAHOO 反而退步（94.97/80.33）；去除 TIC（V6/V7）WSD VUS-PR 由 33.85 跌至 20.20。Table 13：MAE-Base ≥ CLIP-Base > ConvNeXt/ResNet（YAHOO VUS-PR 88.61 vs 86.12）。Table 16：L_MSE 與 L_BCE 互相衝突。 |
| (12) 官方碼是否支持論文主張 | 部分不支持：(1) 論文『視覺編碼器凍結』但碼預設 LN 可訓練；(2) 論文『LoRA』在 repo 中找不到實際套用；(3) 合成訓練語料未釋出。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 新訓練機制為主（AWCL + PTA + 任務自適應融合）；其中視覺端 LN/LoRA 屬 (iii) |

### P4. VisionTS（ViT/MAE 做時序預測）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v4、全文、官方 GitHub）；ICML 2025（arXiv v4 評註） |
| 正式書目 | Chen, M.; Shen, L.; et al. VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters. ICML 2025；arXiv 2024-08-30（v4）。 |
| ID／連結 | https://arxiv.org/abs/2408.17253 ；https://github.com/Keytoyze/VisionTS |
| 核實深度 | 全文（§3、§4.1–4.2 full-shot、Fine-tuning strategies 分析）＋官方 visionts/model.py 與 fullshot 腳本。ICML 頁未開。 |
| (1) Backbone | MAE ViT-Base（112M；Table 2 另有 Large 330M、Huge 657M）；影像為灰階三通道複製的『週期折疊』矩陣，預測=遮罩 patch 重建。 |
| (2) 是否 Freeze Encoder | zero-shot 全凍結；full-shot 只微調 LayerNorm，其餘凍結（約 1 epoch，Illness 例外）。 |
| (3) 修改哪些 Transformer layers | LN（參數名含 'norm'）。論文比較 LN / bias / MLP / attn / full / freeze：LN 最佳，改 MLP 或 attention 造成『顯著退步』。 |
| (4) 可訓練參數量 | 未明示（論文只稱 LN-only；官方碼以參數名過濾，未印參數量）。 |
| (5) Training objective／loss | 預測誤差（MSE/MAE），影像重建式。 |
| (6) 正常資料／合成異常／真實異常標籤 | 目標資料集的歷史序列（預測任務，無異常標籤）。 |
| (7) patch-level localization | 否（預測任務，N/A）。 |
| (8) 短時間事件／局部異常改善（分層證據） | N/A（預測，無異常分層）。 |
| (9) 是否依賴文字 prompt | 否（論文另做『文字知識是否必要』的對照）。 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 任務為預測；視覺折疊方式不同；但提供『凍結視覺骨幹 + 極少量 LN 微調』在時序影像上的可行性與『MLP/attn 微調有害』的證據。 |
| (11) 主要消融與失敗條件 | 微調部位消融：LN 最佳；MLP/attn 微調顯著退步（論文解釋為知識存在於這些元件）。 |
| (12) 官方碼是否支持論文主張 | 支持：model.py 預設 finetune_type='ln'，參數過濾與論文敘述一致；full-shot 腳本 train_epochs 1。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（MAE→時序預測）+ 沿用 Lu et al. 的 LN 微調（(iii)） |

### P5. VisionTS++（VisionTS 後續）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v3；repo HALF111/VisionTSpp 檔案樹） |
| 正式書目 | Shen, L.; Chen, M.; et al. VisionTS++: Cross-Modal Time Series Foundation Model with Continual Pre-trained Vision Backbones. arXiv 2025-08-06（v3 2025-10-10；評註僅 '19 pages'，未見場域）。 |
| ID／連結 | https://arxiv.org/abs/2508.04379 ；https://github.com/HALF111/VisionTSpp |
| 核實深度 | 摘要與方法/圖 1 關鍵段（非精讀）；repo 僅確認檔案存在（cli/conf 為 eval/finetune 設定），未讀訓練碼。 |
| (1) Backbone | MAE（視覺骨幹）+ 大規模時序持續預訓。 |
| (2) 是否 Freeze Encoder | 否（持續預訓，非凍結）。 |
| (3) 修改哪些 Transformer layers | 未明示（逐層設定未讀）。 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 影像重建式預測 + 機率預測（多變量/分位數），細節未讀。 |
| (6) 正常資料／合成異常／真實異常標籤 | 大規模時序語料（經視覺模型過濾）；無異常標籤。 |
| (7) patch-level localization | 否 |
| (8) 短時間事件／局部異常改善（分層證據） | N/A |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 預測基礎模型；提供『視覺骨幹可被時序持續預訓而不必只靠凍結』的路線。 |
| (11) 主要消融與失敗條件 | 未讀全。 |
| (12) 官方碼是否支持論文主張 | 未核（僅確認 repo 存在）。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii)/(iii)：視覺骨幹 + 持續預訓的跨域應用 |

### P6. ViTST（Time Series as Images）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v2、全文、官方 GitHub）；NeurIPS 2023（arXiv 評註與 PDF 頁首） |
| 正式書目 | Li, Z.; Li, S.; et al. Time Series as Images: Vision Transformer for Irregularly Sampled Time Series. NeurIPS 2023；arXiv 2023-03-01（v2）。 |
| ID／連結 | https://arxiv.org/abs/2303.12799 ；https://github.com/Leezekun/ViTST |
| 核實深度 | 全文 grep（方法、Fig.4 預訓消融、影像尺寸）＋repo 檔案樹（code/Vision/run_ImgCLS.py）。未讀訓練碼。 |
| (1) Backbone | 預設 Swin Transformer（脚註指 swin-base-patch4-window7-224-in22k）；可換 ViT 等。每變數折線圖排成格狀影像（如 384×384）。 |
| (2) 是否 Freeze Encoder | 否：以標籤對預訓視覺 Transformer 微調。 |
| (3) 修改哪些 Transformer layers | 未明示（敘述為整體微調）。 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 交叉熵分類。 |
| (6) 正常資料／合成異常／真實異常標籤 | 有標籤分類（P19/P12/PAM 等）。 |
| (7) patch-level localization | 否（序列級分類）。 |
| (8) 短時間事件／局部異常改善（分層證據） | N/A（分類）。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 監督式分類、全微調；證明預訓視覺骨幹能遷移到折線圖影像。 |
| (11) 主要消融與失敗條件 | Swin 從頭訓練顯著退步（預訓有用）；去顏色、去順序皆退步。 |
| (12) 官方碼是否支持論文主張 | repo 存在；未逐行核。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域應用（影像分類模型→不規則時序分類） |

### P7. TiViT（凍結 ViT 於時序；含 LoRA 持續預訓）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v3、全文、官方 GitHub）；評註 GCPR 2026 Oral |
| 正式書目 | Roschmann, S.; Bouniot, Q.; et al. Unlocking Pretrained Vision Transformers for Time Series Classification (TiViT). arXiv 2025-06-10（v3）；GCPR 2026 Oral（arXiv 評註）。 |
| ID／連結 | https://arxiv.org/abs/2506.08641 ；https://github.com/ExplainableML/TiViT（pushed 2026-09-21） |
| 核實深度 | 全文 grep（§3.2–3.3、§4.4、附錄 A 異常偵測、Table 21）＋repo 檔案樹。 |
| (1) Backbone | OpenCLIP ViT（分類最佳為 ViT-H 取到第 14 層；持續預訓用 ViT-B；異常偵測用 OpenCLIP ViT-B 的 6 層）。 |
| (2) 是否 Freeze Encoder | 主結果：凍結 ViT + 線性探測。持續預訓/對齊：解凍，用 LoRA。 |
| (3) 修改哪些 Transformer layers | LoRA（rank 8、α 16、dropout 0.1）主要加在 query/value 投影（無則加 output projection），另調 LN；是否所有層：未明示。 |
| (4) 可訓練參數量 | 未明示（僅給 rank）。 |
| (5) Training objective／loss | Mantis 式自監督對比（RandomCropResize 增強）於 2M 條 CauKer 合成時序，至多 5 epochs；另有與 TSFM 的對比對齊（MLP head）。異常偵測：每資料集只學一個線性重建頭。 |
| (6) 正常資料／合成異常／真實異常標籤 | 持續預訓：合成時序、無標籤；分類評估：線性探測使用類別標籤；異常偵測是否僅用正常訓練段：未明示。 |
| (7) patch-level localization | 未明示（AD 為展平後序列表徵接線性重建頭，輸出粒度未讀）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 未見分層（UCR Anomaly Archive，每序列單一異常；無依長度/類型分析）。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 最像『CLIP ViT + 少量 LoRA 於時序影像』的機制先例，但任務是分類、監督探測、無異常定位、無 transductive kNN。 |
| (11) 主要消融與失敗條件 | 中間層（40–70% 深度）最佳 → 選層比訓練便宜；1D vs 2D patching 比較；僅輕量變體受益於持續預訓。論文內部不一致：AD 段落寫 248 個 UCR 資料集，Table 21 標題為 41 個。 |
| (12) 官方碼是否支持論文主張 | 部分不支持：repo 只含凍結線性探測管線（main.py、embedding.py、classifier.py、tivit.py 等）；未見 LoRA 持續預訓與異常偵測腳本（以檔案樹判斷）。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（OpenCLIP→時序分類；LoRA/對比預訓沿用 Mantis、CauKer 配方） |

### P8. MLLM4TS（視覺 + 多模態 LLM 做時序分析，含異常偵測）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文）；場域未見標註 |
| 正式書目 | Liu, Q.; Heshmati, S.; Mai, Z.; Abraham, Z.; Paparrizos, J.; Ren, L. MLLM4TS: Leveraging Vision and Multimodal Language Models for General Time-Series Analysis. arXiv 2025-10-08（預印本）。 |
| ID／連結 | https://arxiv.org/abs/2510.07513 |
| 核實深度 | 全文 grep（§3.1–3.2 架構與可訓練設定、§4 設定）。AD 的損失與資料切分細節未讀。 |
| (1) Backbone | CLIP-ViT-L/14（凍結）+ GPT-2（語言骨幹）+ 時序 patch tokenizer。 |
| (2) 是否 Freeze Encoder | 視覺編碼器凍結；GPT-2 的 self-attention 與 FFN 凍結，位置嵌入與 LayerNorm 微調。 |
| (3) 修改哪些 Transformer layers | GPT-2 的 LN 與 positional embeddings（視覺端 0）。 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 任務專屬頭；異常偵測列為生成式任務（重建式），損失細節未讀 → 未明示。 |
| (6) 正常資料／合成異常／真實異常標籤 | 未明示（AD 沿用 OFA 式協定；是否 normal-only 未核）。 |
| (7) patch-level localization | 視覺 patch 與時間段對齊（temporal-aware visual patch alignment），輸出由 GPT-2 頭產生；逐點定位未明示。 |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示（未見依異常長度分層）。 |
| (9) 是否依賴文字 prompt | 未明示（未見文字 prompt）。 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 凍結 CLIP 視覺特徵作輔助分支，主要預測/重建由時序 + GPT-2 完成；調整的是語言骨幹而非 CLIP。論文自述『未經適配的視覺編碼器可能不佳』，故設計 patch 對齊而非微調 CLIP。 |
| (11) 主要消融與失敗條件 | 未讀全。 |
| (12) 官方碼是否支持論文主張 | 未能核實 repo（GitHub 搜尋 'MLLM4TS' 無結果；未檢查論文是否附連結）。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 架構（temporal-aware patch alignment）+ (iii) 凍結 CLIP |

### P9. VisAnomReasoner（2026 直接先例；Tiny but Trusted）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文）；評註 'Accepted at NeurIPS 2026' |
| 正式書目 | Zhou, X.; Wahed, M.; Yu, T.; Brif, C.; Lourentzou, I. Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection (VisAnomReasoner). NeurIPS 2026；arXiv 2026-05-28。 |
| ID／連結 | https://arxiv.org/abs/2605.30344 |
| 核實深度 | 全文 grep（訓練效率段、消融、貢獻列表、檢核表）。 |
| (1) Backbone | Qwen2.5-VL-3B 與 7B（含其視覺編碼器）。 |
| (2) 是否 Freeze Encoder | 否：LoRA 微調。 |
| (3) 修改哪些 Transformer layers | LoRA 加在 q/k/v/o/gate/up/down projection；論文明言視覺編碼器參數也以 LoRA 調整。 |
| (4) 可訓練參數量 | 95,178,752（佔骨幹 1.13%；論文明示）。 |
| (5) Training objective／loss | 監督式 next-token prediction（結構化輸出：區間 + 推理）。 |
| (6) 正常資料／合成異常／真實異常標籤 | 真實異常區間標籤（VisAnomBench）+ 多 LLM 產生並經獎勵篩選的推理說明（合成文字）。 |
| (7) patch-level localization | 否（區間級輸出，繪圖座標）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 未見依長度/點異常分層；也未找到『視覺端 LoRA 開/關』消融。 |
| (9) 是否依賴文字 prompt | 是（圖 + 文字情境與提示）。 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 監督式 VLM 微調，輸出區間文字；與 ViT4TS 的免訓練 patch 級 kNN 差異大，但是『在折線圖上用 LoRA 調視覺編碼器做 TSAD』的直接先例。 |
| (11) 主要消融與失敗條件 | 推理監督使 F1 由 61.87%→73.94%；多模型獎勵篩選再 +9.13；與 VLM4TS 比較（TSB-AD-U 泛化）。 |
| (12) 官方碼是否支持論文主張 | 未能核實：論文稱程式與權重『屆時公開』，GitHub 搜尋無對應 repo。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（VLM SFT/LoRA→TSAD 折線圖）+ (i) 監督資料構造 |

### P10. VisualTimeAnomaly / TSAD-Agents（Can MLLMs Perform TSAD?）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文開頭、官方 GitHub）；WWW 2026 |
| 正式書目 | Xu, X.; Wang, H.; Liang, Y.; Yu, P. S.; Zhao, Y.; Shu, K. Can Multimodal LLMs Perform Time Series Anomaly Detection? WWW '26，DOI 10.1145/3774904.3792376；arXiv 2025-02-25。 |
| ID／連結 | https://arxiv.org/abs/2502.17812 ；https://github.com/mllm-ts/VisualTimeAnomaly |
| 核實深度 | 摘要與引言原文；repo 僅確認存在（src/ 18 檔，未讀）。 |
| (1) Backbone | 多種 MLLM（逐一型號未核）zero-shot；折線圖或文字輸入。 |
| (2) 是否 Freeze Encoder | 是（zero-shot） |
| (3) 修改哪些 Transformer layers | 0 |
| (4) 可訓練參數量 | 0 |
| (5) Training objective／loss | 無訓練 |
| (6) 正常資料／合成異常／真實異常標籤 | 無 |
| (7) patch-level localization | 否（座標區間/點） |
| (8) 短時間事件／局部異常改善（分層證據） | 有分層（point-/range-/variate-wise）：論文結論為 MLLM 擅長粗粒度異常、傳統方法擅長細粒度異常（二者互補）。 |
| (9) 是否依賴文字 prompt | 是 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 評測基準；提供『影像模態偏向定性型態、細粒度/點異常仍由傳統數值方法較強』的分層證據。 |
| (11) 主要消融與失敗條件 | 文字→影像模態切換降低幻覺；細粒度弱。 |
| (12) 官方碼是否支持論文主張 | repo 存在，未讀。 |
| 貢獻類別 (i)/(ii)/(iii) | 基準/證據（非訓練機制） |

### P11. ITF-TAD（影像基礎模型 + PatchCore；前報告已列）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文）；預印本 |
| 正式書目 | Namura, N.; Ichikawa, Y. Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models. arXiv 2024-08-27。 |
| ID／連結 | https://arxiv.org/abs/2408.14756 |
| 核實深度 | 全文 grep（CWT 影像化、PatchCore、ResNet 型分類器）；未讀 repo。 |
| (1) Backbone | 預訓 ResNet 型影像分類器（PatchCore）；時序經 CWT scalogram，再壓成低通道影像（PCA/隨機映射）——不是折線圖。具體型號本次未重核。 |
| (2) 是否 Freeze Encoder | 是（無神經網路訓練） |
| (3) 修改哪些 Transformer layers | 0（PatchCore 取中間層特徵，細節未重核） |
| (4) 可訓練參數量 | 0 |
| (5) Training objective／loss | 到正常訓練資料 memory（coreset）的最近鄰距離。 |
| (6) 正常資料／合成異常／真實異常標籤 | 正常訓練資料（semi-supervised）。 |
| (7) patch-level localization | 受影像解析度限制（前報告所述，本次未重讀）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 未見分層。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 與 OEWK 同族（凍結影像模型 + 正常 memory kNN），但 CNN + CWT、需外部正常訓練資料、無 ViT。 |
| (11) 主要消融與失敗條件 | 未讀全。 |
| (12) 官方碼是否支持論文主張 | 未查 repo。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（PatchCore→時序 scalogram） |

### P12. TimesNet（2D 變換，僅作背景）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs 元資料）；僅摘要等級 |
| 正式書目 | Wu, H.; Hu, T.; et al. TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. ICLR 2023；arXiv 2210.02186（v3）。 |
| ID／連結 | https://arxiv.org/abs/2210.02186 |
| 核實深度 | 僅 arXiv 元資料（本次未讀內文）。 |
| (1) Backbone | 未明示（背景：從頭訓練的 2D 卷積塊，非預訓視覺模型） |
| (2) 是否 Freeze Encoder | N/A |
| (3) 修改哪些 Transformer layers | N/A |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 未明示 |
| (6) 正常資料／合成異常／真實異常標籤 | 未明示 |
| (7) patch-level localization | 未明示 |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 2D 變換是摺疊週期而非折線圖，且非預訓。僅作背景。 |
| (11) 主要消融與失敗條件 | 未讀。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | 背景（不歸類） |

### P13. PatchTST（temporal patch representation）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文關鍵段）；ICLR 2023（arXiv 評註） |
| 正式書目 | Nie, Y.; Nguyen, N. H.; et al. A Time Series is Worth 64 Words: Long-term Forecasting with Transformers. ICLR 2023；arXiv 2022-11-27。 |
| ID／連結 | https://arxiv.org/abs/2211.14730 ；https://github.com/yuqinie98/PatchTST（搜尋回傳官方 repo，未讀碼） |
| 核實深度 | 摘要/引言/方法關鍵段 grep。 |
| (1) Backbone | 從頭訓練的 Transformer encoder；時序切成 subseries patch、channel-independent 共享權重。 |
| (2) 是否 Freeze Encoder | 否（監督或 masked-patch 自監督預訓後微調）。 |
| (3) 修改哪些 Transformer layers | 全部（從頭訓練） |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 預測 MSE / masked patch 重建 |
| (6) 正常資料／合成異常／真實異常標籤 | 無異常標籤（預測/表徵） |
| (7) patch-level localization | 否（預測任務） |
| (8) 短時間事件／局部異常改善（分層證據） | N/A |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生時序的 patch token 概念：一個 token 涵蓋固定時間點數，與 ViT4TS 每欄 16 時間點對應，但 token 直接來自數值。 |
| (11) 主要消融與失敗條件 | 未涉 TSAD。 |
| (12) 官方碼是否支持論文主張 | 未讀。 |
| 貢獻類別 (i)/(ii)/(iii) | 背景 / (i)（對預測） |

### P14. TS2Vec（timestamp-level 對比表徵）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文關鍵段、官方 GitHub 檔案樹）；AAAI 2022（arXiv 評註） |
| 正式書目 | Yue, Z.; Wang, Y.; et al. TS2Vec: Towards Universal Representation of Time Series. AAAI 2022；arXiv 2021-06-19。 |
| ID／連結 | https://arxiv.org/abs/2106.10466 ；https://github.com/yuezhihan/ts2vec |
| 核實深度 | 摘要/引言 grep（TSAD 協定細節未讀）。 |
| (1) Backbone | 膨脹卷積 encoder，階層式對比 + timestamp masking。 |
| (2) 是否 Freeze Encoder | 否（從頭訓練） |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 階層式 instance/temporal 對比 |
| (6) 正常資料／合成異常／真實異常標籤 | 無標籤 |
| (7) patch-level localization | 是（timestamp 級表徵） |
| (8) 短時間事件／局部異常改善（分層證據） | 未讀（有 Yahoo/KPI 結果，無依長度分層） |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生時序、時間戳級表徵可直接 kNN；PAI 指出此類表徵對振幅不敏感。 |
| (11) 主要消融與失敗條件 | 未讀。 |
| (12) 官方碼是否支持論文主張 | repo 存在（models/losses.py、yahoo/kpi 前處理），未核對。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 表徵學習（背景） |

### P15. PaAno（ICLR 2026；patch 表徵 + memory kNN）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v3、全文、官方 GitHub）；ICLR 2026（arXiv 評註） |
| 正式書目 | Park, J.; Kang, S. PaAno: Patch-Based Representation Learning for Time-Series Anomaly Detection. ICLR 2026；arXiv 2026-02-01（v3）。 |
| ID／連結 | https://arxiv.org/abs/2602.01359 ；https://github.com/jinnnju/PaAno（pushed 2026-05-15） |
| 核實深度 | 全文 grep（方法、Table 2/3/4、附錄）＋官方 train.py / model.py / run_uni.sh grep。 |
| (1) Backbone | 緊湊 1D-CNN patch 編碼器（patch=96 點），0.3M 參數（論文 Table 2/3）。 |
| (2) 是否 Freeze Encoder | 否（從頭訓練） |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 約 0.3M（論文表列） |
| (5) Training objective／loss | triplet（hard negative，margin 0.1 於碼）+ patch 相對位置 pretext（僅訓練初期，λ 於前 1/5 iteration 線性衰減為 0）。 |
| (6) 正常資料／合成異常／真實異常標籤 | 僅正常訓練資料（normal-only），無合成異常。 |
| (7) patch-level localization | 是（逐時間點：周圍 patch 對 memory bank 的 k=3 最近鄰距離）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 未見依事件長度分層；整體：TSB-AD-U VUS-PR 0.53（排名 1）、TSB-AD-M 0.43，推論約 5.4 s（單機）。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 同為『patch 嵌入 + 正常 memory 最近鄰』，但嵌入在數值上用 0.3M 參數從頭訓練、需正常訓練切分；非 transductive、非預訓視覺模型。是『小參數 normal-only patch 表徵』的原生對照組。 |
| (11) 主要消融與失敗條件 | Table 4：去 InstanceNorm 45.3、去雙損失 48.0（TSB-AD-U VUS-PR×100，全模型 53）；pretext 只在早期使用，後期使用變差。 |
| (12) 官方碼是否支持論文主張 | 支持：train.py 為 triplet（hard negative）+ BCE pretext，pretext 權重隨 num_iter/5 衰減；run_uni.sh patch_size 96、lr 1e-4，與論文一致。（未重跑） |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（視覺 patch 表徵學習 Yi & Yoon 2020 → TSAD；論文自述 pretext 靈感） |

### P16. PaAno+（2026 擴充）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 首頁摘要）；預印本 |
| 正式書目 | Zhu, Y.; Wang, H.; Liu, W.; Liu, X.; Xiong, X. PaAno+: Multiscale Encoding and Cross-Variable Attention for Time Series Anomaly Detection. arXiv 2026-06-18。 |
| ID／連結 | https://arxiv.org/abs/2606.20055 |
| 核實深度 | 僅摘要（首頁）。 |
| (1) Backbone | 多尺度卷積 + 跨變數注意力（摘要） |
| (2) 是否 Freeze Encoder | 未明示 |
| (3) 修改哪些 Transformer layers | 未明示 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | triplet + patch-window sorting pretext（摘要） |
| (6) 正常資料／合成異常／真實異常標籤 | 未明示（延續 PaAno 為 normal-only，但本次未核） |
| (7) patch-level localization | 未明示 |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生輕量路線的後續。 |
| (11) 主要消融與失敗條件 | 未讀。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | (iii) 原生模型擴充 |

### P17. TimeRCD（ICML 2026；合成異常監督）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v6、全文、官方 GitHub）；ICML 2026（官方 README 與前報告所讀 PMLR v306；PMLR 頁本次未重開） |
| 正式書目 | Lan, T.; Le, H. D.; Li, J.; He, W.; Wang, M.; Liu, C.; Zhang, C. Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy. ICML 2026；arXiv 2025-09-25（v6）。 |
| ID／連結 | https://arxiv.org/abs/2509.21190 ；https://github.com/thu-sail-lab/Time-RCD（pushed 2026-11-09） |
| 核實深度 | 全文（§2–3.5、Table 2、附錄參數量）＋官方 repo 結構/README；訓練腳本 TimeRCD_pretrain_multi.py 存在但未逐行讀。 |
| (1) Backbone | 標準 Transformer encoder，35.5M 參數（附錄 Table 15），從頭預訓。 |
| (2) 是否 Freeze Encoder | 否 |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 35.5M（論文附錄） |
| (5) Training objective／loss | RCD：query pattern 與其上下文比較的異常頭 + 重建頭（X_rec、X_ano）。 |
| (6) 正常資料／合成異常／真實異常標籤 | 2.5B 點合成語料，含 context-dependent 異常標籤（非 normal-only；zero-shot 評估）。 |
| (7) patch-level localization | 是（逐時間步異常頭）。 |
| (8) 短時間事件／局部異常改善（分層證據） | 有分層圖（Fig.6：僅點異常 / 僅情境異常資料集），數值本次未讀；注入來源消融見下。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生時序基礎模型、合成監督、需大量預訓；ViT4TS/OEWK 免訓練。是 VETime 的時序分支來源。 |
| (11) 主要消融與失敗條件 | Table 2（同架構同 350M 點）：本文合成資料 F1-T 0.569/Std-F1 0.523/VUS-PR 0.478；改用 DADA 注入：F1-T 0.505、Std-F1 0.462、VUS-PR 0.487（細粒度指標掉 6.4/6.1 pp）；真實資料 + DADA 注入：F1-T 0.073、VUS-PR 0.102（崩潰）。→ 注入品質/真實度決定可遷移性，是『只學到注入器』風險的直接旁證（作者未用此措辭）。 |
| (12) 官方碼是否支持論文主張 | 大致支持：repo 含預訓腳本與配套資料生成 repo（README 指向 TSAD_dataset_gen_public）；README 稱 2026-04 以新資料/新 checkpoint 重訓，univariate VUS-PR 0.52，與論文版數字可能不同（未核對）。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 新訓練機制（RCD + 合成語料） |

### P18. DADA（ICLR 2025；注入式雙解碼器）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv v4、全文關鍵段、官方 GitHub 檔案樹）；ICLR 2025 |
| 正式書目 | Shentu, Q.; Li, B.; et al. Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders. ICLR 2025；arXiv 2024-05-24（v4）。作者僅前兩位經 arXiv 元資料確認，其餘以 et al. 省略。 |
| ID／連結 | https://arxiv.org/abs/2405.15273 ；https://github.com/iambowen/DADA（pushed 2025-03-05） |
| 核實深度 | 摘要與方法關鍵段 grep；repo 檔案樹確認含 anomaly_inject_Monash 與 DADA 模型檔，未讀訓練碼。 |
| (1) Backbone | Transformer encoder + 自適應 bottleneck + 兩個解碼器（正常 / 異常）；1.8M 參數（取自 TimeRCD 附錄 Table 15，二手）。 |
| (2) 是否 Freeze Encoder | 否 |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 1.8M（二手，TimeRCD 附錄） |
| (5) Training objective／loss | 正常序列重建 + 對異常序列的對抗式訓練（encoder vs anomaly decoder）。 |
| (6) 正常資料／合成異常／真實異常標籤 | 多領域正常資料 + 注入異常（Monash+）；不依賴人工異常標籤。 |
| (7) patch-level localization | 逐點重建誤差 |
| (8) 短時間事件／局部異常改善（分層證據） | 未讀分層。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生、需預訓；注入『較通用的異常型態』以避免過擬合特定領域型態（作者動機）。 |
| (11) 主要消融與失敗條件 | 單一解碼器處理正常+異常時 zero-shot 退步（論文）。 |
| (12) 官方碼是否支持論文主張 | repo 含注入與模型檔；未讀訓練腳本。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 新訓練機制（注入 + 雙解碼器對抗） |

### P19. NCAD（注入式對比/超球；『注入器不匹配』的早期檢驗）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv PDF 關鍵段 + IJCAI 頁搜尋摘要）；IJCAI 2022 |
| 正式書目 | Carmona, C. U.; Aubet, F.-X.; et al. Neural Contextual Anomaly Detection for Time Series. IJCAI 2022（ijcai.org/proceedings/2022/394）；arXiv 2021-07-16（v1）。作者全名未核。 |
| ID／連結 | https://arxiv.org/abs/2107.07702 ；https://www.ijcai.org/proceedings/2022/394 |
| 核實深度 | PDF 關鍵段 grep（§1、§4.7）；IJCAI 頁僅搜尋摘要；repo 未查。 |
| (1) Backbone | TCN 編碼 context window 與 suspect window；contextual hypersphere 損失。 |
| (2) 是否 Freeze Encoder | 否 |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | Hypersphere Classifier / Outlier Exposure 的情境化版本 + 注入異常（COE、point outlier）+ MIXUP。 |
| (6) 正常資料／合成異常／真實異常標籤 | 注入的合成異常（無監督）；可擴到有標籤。 |
| (7) patch-level localization | 否（window 級分數） |
| (8) 短時間事件／局部異常改善（分層證據） | §4.7：訓練只用單點離群注入，測試於較寬異常，F1 隨 MIXUP 比例升高而改善（依寬度分層，但為合成資料）。 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生；顯示注入型態與真實異常有落差，需靠 MIXUP 才能泛化。 |
| (11) 主要消融與失敗條件 | 作者承認人工異常必與真實異常有差距（§4.7）。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（HSC/Outlier Exposure→TS）+ (i) 情境化 |

### P20. TSAP（注入型態自調；類型錯配證據）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + PDF 關鍵段）；SDM 2025（arXiv 評註） |
| 正式書目 | Deforce, B.; Lee, M.-C.; Baesens, B.; Serral Asensio, E.; Yoo, J.; Akoglu, L. End-To-End Self-Tuning Self-Supervised Time Series Anomaly Detection（v2 標題 TSA on AutoPilot）。SDM 2025；arXiv 2024-04-03。 |
| ID／連結 | https://arxiv.org/abs/2404.02865 |
| 核實深度 | PDF 關鍵段 grep（引言、§3–4 圖 3 說明）。 |
| (1) Backbone | 自監督 TSAD 框架（細節未讀） |
| (2) 是否 Freeze Encoder | 否 |
| (3) 修改哪些 Transformer layers | 未明示 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 以驗證損失對齊選擇增強（注入）型態與連續超參數。 |
| (6) 正常資料／合成異常／真實異常標籤 | 自監督（注入） |
| (7) patch-level localization | 未明示 |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 證據用：論文明確指出增強型態『選錯（錯配）會導致對齊差、效能差』，並用驗證損失挑型態（Trend/Mean-shift 有效、Platform 差等）。 |
| (11) 主要消融與失敗條件 | 離散型態錯配無法靠連續超參數補救（引言以影像 CutOut 為例）。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | (i) 自調注入機制 |

### P21. M2N2（AAAI 2024；時序 TTA）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + PDF 關鍵段）；AAAI 2024（arXiv 評註） |
| 正式書目 | Kim, D.; Park, S.; Choo, J. When Model Meets New Normals: Test-time Adaptation for Unsupervised Time-series Anomaly Detection. AAAI 2024；arXiv 2023-12-19。 |
| ID／連結 | https://arxiv.org/abs/2312.11976 |
| 核實深度 | PDF 關鍵段 grep；repo 連結在 arXiv 評註中，未開。 |
| (1) Backbone | 多種重建式偵測器（LSTM、USAD、THOC、官方 Anomaly Transformer）先在訓練集訓練。 |
| (2) 是否 Freeze Encoder | 否（測試時更新全部可訓練參數，據 CANDI 對其描述） |
| (3) 修改哪些 Transformer layers | 全部 |
| (4) 可訓練參數量 | 全部 |
| (5) Training objective／loss | 對去趨勢（EMA 趨勢）的輸入序列做重建更新；僅用被判為正常的樣本。 |
| (6) 正常資料／合成異常／真實異常標籤 | 無標籤測試串流（自選正常樣本）。 |
| (7) patch-level localization | 否（window/點分數） |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | TTA 先例（全參數更新）；ViT4TS/OEWK 的 transductive memory 是無參數的『測試時適應』。 |
| (11) 主要消融與失敗條件 | CANDI 指出其忽略假陽性、全參數更新可能覆蓋預訓知識。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | (ii) 跨域套用（TTA 自影像→TSAD） |

### P22. CANDI（AAAI 2026；殘差模組式正常性適應）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文關鍵段 + 官方 GitHub 檔案樹）；AAAI 2026（arXiv 評註） |
| 正式書目 | Kim, H.; Mok, J.; Lee, H.; Shin, J.; Yoon, S. CANDI: Curated Test-Time Adaptation for Multivariate Time-Series Anomaly Detection Under Distribution Shift. AAAI 2026；arXiv 2026-04-02。 |
| ID／連結 | https://arxiv.org/abs/2604.01845 ；https://github.com/kimanki/CANDI（pushed 2026-03-22） |
| 核實深度 | PDF 關鍵段（SANA 公式 (14)–(18)、適應目標）＋repo 檔案樹（含 TSB-AD）；訓練腳本未讀。 |
| (1) Backbone | 預訓 MTSAD 偵測器（凍結）+ 外掛 SANA（時間卷積 + 注意力 + tanh 門控殘差）。 |
| (2) 是否 Freeze Encoder | 是（骨幹凍結，只更新 SANA） |
| (3) 修改哪些 Transformer layers | 不改 Transformer 內部層：SANA 作用於重建輸出（Eq.17：X̂ + tanh(g)·A）。 |
| (4) 可訓練參數量 | 未明示（輕量殘差模組） |
| (5) Training objective／loss | 對選出的候選樣本最小化重建 L2（Eq.18）；FPM 以異常分數與潛在相似度挑『假陽性』樣本。 |
| (6) 正常資料／合成異常／真實異常標籤 | 未標記測試串流 + 正常驗證潛在表示；無異常標籤。 |
| (7) patch-level localization | 否（window 重建） |
| (8) 短時間事件／局部異常改善（分層證據） | 未見分層 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 正常性適應 + 凍結骨幹 + 殘差模組的 TS 先例；但在輸出端而非視覺 token 內層，且重建式。 |
| (11) 主要消融與失敗條件 | 全參數更新（M2N2）可能覆蓋預訓知識，故改用殘差模組。 |
| (12) 官方碼是否支持論文主張 | repo 存在，未讀訓練碼。 |
| 貢獻類別 (i)/(ii)/(iii) | (i)/(ii)：FPM 樣本策展 + 殘差適應模組 |

### P23. When Normal-Only Updates Are Not Enough（2026-11 TTA 負面證據）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 摘要/引言原文）；預印本 |
| 正式書目 | Mao, J.; Zhu, M.; Pei, Y.; Li, L.; Zhu, H. When Normal-Only Updates Are Not Enough: Test-Time Adaptation in Reconstruction-Based Time-Series Anomaly Detection. arXiv 2026-11-18。 |
| ID／連結 | https://arxiv.org/abs/2611.23761 |
| 核實深度 | 摘要與引言（三項主要發現）。 |
| (1) Backbone | 重建式 TSAD（M2N2、CANDI 等） |
| (2) 是否 Freeze Encoder | 視方法而定 |
| (3) 修改哪些 Transformer layers | 未明示 |
| (4) 可訓練參數量 | 未明示 |
| (5) Training objective／loss | 受控介入：只用基準標為正常的樣本更新 |
| (6) 正常資料／合成異常／真實異常標籤 | 用到基準正常標籤作『理想選樣』 |
| (7) patch-level localization | 否 |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 警告：即使完美只用正常樣本，TTA 也不保證改善偵測。 |
| (11) 主要消融與失敗條件 | 9 個基準族、4 組優化器、5 個種子：僅用正常樣本不可靠地改善；180 設定中 63 個恢復明顯增益、90 個仍無增益；更新確實降低重建目標，卻不一致地改善異常排序。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | 分析/負面證據 |

### P24. Adaptation Strategies for TSFMs in AD（LoRA/OFT/HRA/IA3 比較）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 方法/表格片段）；預印本 |
| 正式書目 | Park, M.; Yoon, K. A Comparative Study of Adaptation Strategies for Time Series Foundation Models in Anomaly Detection. arXiv 2026-01-01。 |
| ID／連結 | https://arxiv.org/abs/2601.00446 |
| 核實深度 | 摘要、§方法（PEFT 設定）、Table 4 片段；約 43k 字全文未逐節精讀。 |
| (1) Backbone | Moirai-base、Chronos-t5-base、Time-MoE-base。 |
| (2) 是否 Freeze Encoder | zero-shot / 全微調 / PEFT 三種並比。 |
| (3) 修改哪些 Transformer layers | LoRA/OFT/HRA 加在 attention 的 q/k/v/o；IA3 加在 k/v 與 FFN。 |
| (4) 可訓練參數量 | Table 4：IA3 於 Moirai-base 約 43K（0.05%）；其他列未讀全。 |
| (5) Training objective／loss | 未明示（固定 10 epochs、context 150） |
| (6) 正常資料／合成異常／真實異常標籤 | 未明示 |
| (7) patch-level localization | 否（未明示） |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 原生 TSFM 上的 PEFT：摘要稱 PEFT 多數情況匹配或超越全微調，且 TSFM 優於任務專屬基線。 |
| (11) 主要消融與失敗條件 | 未讀全。 |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | (iii) 純更換 Backbone/PEFT 的實證比較 |

### P25. Quo Vadis, Unsupervised TSAD?（ICML 2024 position）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 摘要/引言原文）；ICML 2024（arXiv 評註） |
| 正式書目 | Sarfraz, M. S.; Chen, M.-Y.; Layer, L.; Peng, K.; Koulakis, M. Position: Quo Vadis, Unsupervised Time Series Anomaly Detection? ICML 2024；arXiv 2024-05-04。 |
| ID／連結 | https://arxiv.org/abs/2405.02678 |
| 核實深度 | 摘要與引言。 |
| (1) Backbone | N/A（立場/評測） |
| (2) 是否 Freeze Encoder | N/A |
| (3) 修改哪些 Transformer layers | N/A |
| (4) 可訓練參數量 | N/A |
| (5) Training objective／loss | N/A |
| (6) 正常資料／合成異常／真實異常標籤 | N/A |
| (7) patch-level localization | N/A |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | N/A |
| (10) 與 ViT4TS/OEWK 的實質差異 | 證據：SOTA 深度 TSAD 模型實際上學到線性映射、複雜度增加幾乎無增益，主張以簡單基線檢驗。 |
| (11) 主要消融與失敗條件 | N/A |
| (12) 官方碼是否支持論文主張 | 未查。 |
| 貢獻類別 (i)/(ii)/(iii) | 證據（非方法） |

### P26. TSB-AD（The Elephant in the Room）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（NeurIPS 官方海報頁 + GitHub，皆為搜尋結果片段）；NeurIPS 2024 D&B |
| 正式書目 | Liu, Q.; Paparrizos, J. The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark. NeurIPS 2024 Datasets & Benchmarks。arXiv ID 本次未取得。 |
| ID／連結 | https://neurips.cc/virtual/2024/poster/97690 ；https://github.com/TheDatumOrg/TSB-AD |
| 核實深度 | 僅搜尋摘要（官方海報頁、GitHub README、投影片片段）；全文未讀。 |
| (1) Backbone | N/A（基準） |
| (2) 是否 Freeze Encoder | N/A |
| (3) 修改哪些 Transformer layers | N/A |
| (4) 可訓練參數量 | N/A |
| (5) Training objective／loss | N/A |
| (6) 正常資料／合成異常／真實異常標籤 | N/A |
| (7) patch-level localization | N/A |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | N/A |
| (10) 與 ViT4TS/OEWK 的實質差異 | 投影片片段顯示 TSB-AD-U VUS-PR 前三名為 Sub-PCA、KShapeAD、POLY（簡單/統計方法）。本次僅摘要等級，不推斷細節。 |
| (11) 主要消融與失敗條件 | N/A |
| (12) 官方碼是否支持論文主張 | repo 存在（搜尋結果）。 |
| 貢獻類別 (i)/(ii)/(iii) | 證據（基準） |

### P27. MMPAD（Matrix Profile 於 TSB-AD，2026）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 全文關鍵段）；技術報告 |
| 正式書目 | Yeh, C.-C. M. Matrix Profile for Time-Series Anomaly Detection: A Reproducible Open-Source Benchmark on TSB-AD. arXiv 2026-04-02。 |
| ID／連結 | https://arxiv.org/abs/2604.02445（repo 連結 github.com/mcyeh/mmpad_tsb 取自摘要，本次未開） |
| 核實深度 | 摘要、§3.2–3.3 與 Table 1/2 開頭。 |
| (1) Backbone | 無學習：exclusion-zone-aware kNN（Matrix Profile）+ moving-average 後處理 |
| (2) 是否 Freeze Encoder | N/A |
| (3) 修改哪些 Transformer layers | 0 |
| (4) 可訓練參數量 | 0 |
| (5) Training objective／loss | 子序列最近鄰距離（discord），k=5（單變量，調參集選） |
| (6) 正常資料／合成異常／真實異常標籤 | 無（transductive 自連接） |
| (7) patch-level localization | 是（子序列→逐點） |
| (8) 短時間事件／局部異常改善（分層證據） | 未明示 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 與 OEWK 同構（排除重疊的同序列 kNN）但在數值子序列上、零參數。報告 TSB-AD-U 平均 VUS-PR 0.4399（領先 Sub-PCA 0.4234；作者自行加入重算，評估檔子集）。 |
| (11) 主要消融與失敗條件 | k=5 vs k=10 取捨；『強表現不來自 vanilla 1-NN』。 |
| (12) 官方碼是否支持論文主張 | 未開 repo。 |
| 貢獻類別 (i)/(ii)/(iii) | (iii) 無訓練原生基線（對『同等效果更低成本』的證據） |

### P28. PAI（2026；表徵式 TSAD 的振幅遺失）

| 欄位 | 內容 |
|---|---|
| 核實狀態 | 已核實存在（arXiv abs + 摘要原文 + repo 檔案樹）；預印本 |
| 正式書目 | Zhang, K.; Lau, W. J.; Ren, S.; Lin, D.; Chung, J. S.; Sun, C. PAI: Preserving Amplitude Information in Representation-Based Time-Series Anomaly Detection. arXiv 2026-06-08。 |
| ID／連結 | https://arxiv.org/abs/2606.08935 ；https://github.com/pantheon5100/PAI（pushed 2026-06-11） |
| 核實深度 | 摘要與 §1、Table 3 說明段；repo 僅確認檔案存在。 |
| (1) Backbone | 評估 4 種表徵式方法（含 TS2Vec、PaAno、DCdetector 等） |
| (2) 是否 Freeze Encoder | N/A（為評分方案） |
| (3) 修改哪些 Transformer layers | 0 |
| (4) 可訓練參數量 | 0（後處理） |
| (5) Training objective／loss | cosine vs Euclid 診斷 + median/MAD 逐點偏離 + 局部均值位移，與表徵分數融合。 |
| (6) 正常資料／合成異常／真實異常標籤 | 無額外訓練 |
| (7) patch-level localization | 是（逐點分數） |
| (8) 短時間事件／局部異常改善（分層證據） | 摘要稱有 anomaly-type breakdown，數值未讀 |
| (9) 是否依賴文字 prompt | 否 |
| (10) 與 ViT4TS/OEWK 的實質差異 | 警示：基於 cosine 的表徵 kNN 常為振幅無感；修復在『評分端』而非重訓骨幹。與 OEWK 的 cosine kNN 直接相關。 |
| (11) 主要消融與失敗條件 | TSB-AD-U-Eva 平均 VUS-PR 增益 98.4%、TAB UV 36.8%（作者報告）。 |
| (12) 官方碼是否支持論文主張 | 未讀。 |
| 貢獻類別 (i)/(ii)/(iii) | (i)（小）評分端修正 |

## 4. 針對性證據專節

### 4.1 『微調視覺編碼器是否改善短時／局部異常』的分層證據

**結論：未找到『微調 vs 凍結視覺編碼器』×『事件長度/點異常』的直接分層對照。** 與之最接近的證據如下（皆非直接對照）：

1. VETime Table 3：依 Point／Context／Mixed 分層，但比較對象是不同模型（VETime vs TimeRCD vs VLM4TS），不是視覺端微調與否。Point 的 Affiliation-F1 為 93.20 對 74.84，但 VUS-PR 為 59.33 對 61.85，即在 VUS-PR 上 Point 並未領先。Table 4 消融以資料集為單位，未按事件長度分層。
2. VETime Table 4：只有時序編碼器的 Base 已很強；僅加影像轉換（V1）在 YAHOO 反而退步（96.65/84.41 → 94.97/80.33，Affiliation-F1/VUS-PR）。視覺價值來自對齊、對比與融合，不是單純加影像分支。
3. VisualTimeAnomaly（WWW 2026）：依 point／range／variate 分層，結論為 MLLM 擅長粗粒度、傳統方法擅長細粒度，二者互補。
4. ViT4TS 論文：粗 patch（B/32）使 NAB −14.89%、Yahoo −8.99%；window 28 的 oracle 設定使 Yahoo A3 0.614→0.906、A4 0.565→0.844。這是解析度/窗長效應，不是微調。
5. VisionTS：微調 MLP/attention 顯著退步，只調 LN 最佳（預測任務）。TiViT：中間層凍結特徵最佳（分類）。兩者都指向『少動 attention/MLP、先選層』。
6. PAI（2026）：表徵式方法（含 cosine kNN）的嵌入常對振幅不敏感，損及振幅相關異常；修復在評分端。
7. NCAD §4.7：只用單點注入訓練、測試於較寬異常，MIXUP 比例越高泛化越好（合成資料）。

### 4.2 『原生時序模型以更低成本達同等效果』

1. PaAno（ICLR 2026）：0.3M 參數 1D-CNN、normal-only，自報 TSB-AD-U VUS-PR 0.53（排名 1）、單機約 5.4 s；官方碼與論文一致。
2. MMPAD（2026-04）：零參數、排除重疊的 kNN Matrix Profile 加移動平均，自報 TSB-AD-U 平均 VUS-PR 0.4399（領先 Sub-PCA 0.4234）。與 OEWK 同構（排除重疊同序列 kNN），但在數值子序列上。
3. Quo Vadis（ICML 2024）：SOTA 深度模型實際上學到線性映射，複雜度增加增益極小；TSB-AD（NeurIPS 2024）投影片片段顯示前三名為 Sub-PCA、KShapeAD、POLY（僅搜尋摘要等級）。
4. VETime Table 4：時序編碼器 Base 在 NAB/WSD/YAHOO 已強於多數單獨視覺變體。
5. 反方證據：2601.00446 指出 TSFM（Moirai／Chronos／Time-MoE）以 LoRA 等 PEFT 適應後優於任務專屬基線，且 PEFT 多數匹配或超越全微調——『原生基礎模型 + PEFT』是對手，但那是時序 token，不是折線圖 CLIP。
6. 各論文數值為自報，評估子集與重算方式不同，**不可直接橫比**。本專案內部（記憶，未重驗）：numeric subsequence kNN 在 E-CAUSE 合成短尖峰上勝過全部 ViT 臂；Chronos/DIFF 在 Yahoo A1–A4 的 VUS-PR 高於 ViT 臂。

### 4.3 合成異常監督與『只學到注入器』

**未找到以『只學到注入器』為題的專文批評**；以下為間接但一手可核實的證據：
1. TimeRCD Table 2（同架構、同 350M 點）：本文情境注入 F1-T 0.569／Std-F1 0.523／VUS-PR 0.478；換成 DADA 注入：F1-T 0.505、Std-F1 0.462（細粒度指標掉約 6 個百分點）、VUS-PR 0.487；真實資料 + DADA 注入：F1-T 0.073、VUS-PR 0.102。注入的真實度決定遷移，作者未使用『注入器』措辭。
2. TSAP（SDM 2025）：離散的注入型態若選錯，驗證對齊差、效能差；因此以驗證損失選型態。
3. NCAD（IJCAI 2022）§4.7：作者自承人工異常與真實異常必有差距，需以 MIXUP 縮小；實驗為合成資料。
4. DADA（ICLR 2025）：動機即避免過擬合特定領域的異常型態，故注入較通用的型態。
5. 2611.23761：即使只用標為正常的樣本更新，重建式 TSAD 的 TTA 也不可靠地提升排序（180 設定中 63 個有明顯增益、90 個無）；更新確實降低重建目標，但不一致地改善異常排序。這對『normal-only 目標訓練 adapter』是直接警訊：目標下降不等於可分性提升。

## 5. 最接近的 5 篇先例與 PRIOR_ART_SUBSUMED 判定

候選：**在 frozen CLIP 時序折線圖 token 上做 normal-only 的 in-backbone adapter／LoRA，以改善短事件可分性。**

1. TiViT（arXiv 2506.08641，GCPR 2026 Oral）— 機制最近：OpenCLIP ViT 以 LoRA（r=8、q/v+LN）在合成時序上做對比式持續預訓；另有凍結 6 層 OpenCLIP + 線性重建頭做異常偵測。重疊：『CLIP ViT 內加少量可訓練參數於時序影像』與『選中間層』。差異：分類任務、無異常定位、無 normal-only/OEWK；官方 repo 不含 LoRA 與 AD 腳本。證據方向：中間層凍結特徵已最佳（40–70% 深度）→ 選層比訓練便宜。
2. VETime（arXiv 2602.16681，NeurIPS 2026）— TSAD 最近：MAE 視覺 token + TimeRCD 時序編碼器，視覺端程式碼為 LN 可訓練、時序端論文稱 LoRA r=8，合成標籤監督，逐 patch 定位並有 point/context 分層。重疊：視覺編碼器上極少量參數 + 折線/影像 token 的 patch 級定位 + 短異常專用對比項。差異：非 normal-only（合成標籤）、非 CLIP、含時序分支。證據方向：僅加影像分支（V1）在 YAHOO 退步；Point 的 VUS-PR 未超過 TimeRCD。
3. VisionTS（arXiv 2408.17253，ICML 2025）+ VisionTS++（2508.04379）— 『凍結視覺骨幹 + LN-only』先例：LN 微調最佳，MLP/attention 微調顯著退步；VisionTS++ 則走全持續預訓。重疊：LN/少量參數調視覺骨幹於時序影像。差異：預測任務。證據方向：對 attention/MLP 內插 adapter/LoRA 的預期風險。
4. VisAnomReasoner（arXiv 2605.30344，NeurIPS 2026）— 折線圖 + VLM（含視覺編碼器 LoRA，95.2M 參數，1.13%）做 TSAD 的直接先例。重疊：在折線圖上對視覺編碼器做 LoRA。差異：監督式、區間級文字輸出、依賴 prompt、無 patch 級定位、程式未釋出；未見視覺端 LoRA 消融。
5. CANDI（arXiv 2604.01845，AAAI 2026）+ M2N2（2312.11976）— 『無標籤/正常性適應 + 凍結骨幹 + 輕量殘差模組』的 TSAD 先例（SANA 殘差於重建輸出端）。重疊：正常性適應與殘差 adapter 的訓練邏輯（只更新輕量模組）。差異：位於輸出端而非 CLIP token 內層、重建式、多變量；且 2611.23761 顯示僅用正常樣本更新並不可靠地改善排序。

**判定**：判定（機制層級）：PRIOR_ART_SUBSUMED，貢獻類別 (iii)/(ii)。理由：『在凍結視覺編碼器內加少量可訓練參數（LN／LoRA／殘差模組）以適應時序影像』已有至少 5 個一手可核實先例（TiViT 的 CLIP-LoRA、VisionTS 的 LN-only、VETime 的視覺 LN 與時序 LoRA、VisAnomReasoner 的視覺端 LoRA、CANDI 的殘差適應），因此以『adapter/LoRA/patch projection 微調』為方法新穎性主張不成立；跨域套用（類別 ii）或換 Backbone/PEFT（類別 iii）而已。但須保留的限定：在本次有界搜尋範圍內，未找到『normal-only 或 transductive、凍結 CLIP、折線圖 patch token、OEWK 式同序列 kNN 評分、並以短事件可分性為目標』的完全同構先例；因此它不是『整個實驗已被他人做過』，而是『可以作為受控實驗執行，但不能攜帶方法級新穎性』（與專案既有標準一致：普通技術/融合須標為 novelty-insufficient）。若要抬升到類別 (i)，需要新的 normal-only 訓練訊號（目前文獻中的候選：PaAno 式 hard-negative triplet 與 patch 順序 pretext，或 TimeRCD 式合成情境監督，兩者都已是先例），且必須通過兩個反證：(a) 原生 numeric kNN／PaAno（0.3M 參數）／MMPAD 的更低成本基線；(b) 『只學到注入器』與『重建目標改善不等於排序改善』（TimeRCD Table 2、TSAP、NCAD §4.7、2611.23761）。證據強度：『微調視覺編碼器對短事件有分層證據』——未找到。VETime 有 Point/Context 分層但不是微調 vs 凍結的對照；TiViT/VisionTS 無異常分層；VisAnomReasoner 無分層。『原生模型以更低成本達同等』——有：PaAno 0.3M 參數 TSB-AD-U VUS-PR 0.53、MMPAD 零參數 0.4399（各自報告、子集不同，不可直接橫比）、Quo Vadis 與 TSB-AD 的簡單基線結論；本專案內部記錄（記憶，未於本次重驗）亦顯示 numeric subsequence kNN 在 E-CAUSE 合成短尖峰上勝過所有 ViT 臂。

**分類對照（候選成分 → 類別）**

| 成分 | 已有先例 | 類別 |
|---|---|---|
| 凍結 CLIP + LN／LoRA 於時序影像 | TiViT、VisionTS、VETime、VisAnomReasoner | (ii)/(iii) |
| 殘差 adapter 的正常性適應 | CANDI、M2N2 | (ii) |
| patch 嵌入 + normal-only triplet／memory kNN | PaAno（原生）、PatchCore 類 | (ii) |
| 合成異常監督 | TimeRCD、DADA、NCAD、VETime | (i)（他人已佔） |
| 同序列排除重疊 kNN | Matrix Profile／MMPAD | 既有 |
| 以短事件可分性為目標的 in-backbone 訓練 + 分層評估 | 未找到 | 若做，須自證分層優勢；仍屬 (iii)，除非有新訓練訊號 |

## 6. 對先前報告的更正

- 更正 1（時序側報告 P21，ViT4TS 權重）：前報告寫『預設 ViT-B/16、open_clip openai 權重』並未區分論文與程式。實況：論文 Model Setup 寫 OpenCLIP ViT-B/16、LAION-400M；官方 HEAD 的 clip_vision.py 為 pretrained='openai'（ViT-B-16）、image_size 224×224。兩者互不一致，本專案的 ViT-B-16-plus-240 / 240 px / 15×15 tokens 兩者都不是。
- 更正 2（專案記憶 mem_4387dc5c3aaf 的敘述）：『paper says ... ViT-B-16-plus-240』與論文不符：論文全文 grep 'plus' 與 '240' 皆 0 筆；論文寫的是 ViT-B/16（LAION-400M）、224×224、step 56。
- 更正 3（時序側報告 P21 第 6 欄）：前報告『token 位置依 open_clip 預設路徑，判定為最後 block 之後——未重新追原始碼』。本次已讀 open_clip v3.2.0 transformer.py：forward → _pool 於 ln_post(x) 之後取 tokens（全部 block 之後），因此程式為最終層 tokens，論文寫 penultimate patch-level feature map → 論文與程式碼不一致（已確認，非推斷）。
- 更正 4（時序側報告 P22 VETime）：(a) 『場域未能確認』→ arXiv v4（2026-11-09）頁尾與官方 README 均標 NeurIPS 2026；(b) 『LoRA 加在哪個編碼器未明示』→ 附錄明寫加在時序編碼器（r=8、α=16、attention+FFN 全線性層），視覺編碼器論文稱凍結；(c) 前報告未開 repo → 本次開啟：V_model 預設 finetune_type='ln'，train.py 未覆寫，故視覺端 LayerNorm 參數實際可訓練；repo 內未見 LoRA 實際套用。論文與碼不一致。
- 更正 5（時序側報告 P23 ITF-TAD）：前報告寫 WideResNet-50-2；本次只能從論文確認『預訓 ResNet 型分類器 + PatchCore』，具體型號未重核，標為未明示。
- 補充（非錯誤）：前報告『ViT-B/32 使 F1-max NAB −14.89%、Yahoo −8.99%』已回原文核對無誤；ViT4TS 論文預設為 224×224、step 56，專案 240/60 為等比例的自訂設定。
- 補充：TimeRCD 的 PMLR 頁本次未重開（沙盒限制，前報告曾讀）；ICML 2026 之說本次僅由官方 README 佐證。

## 7. 搜尋與失敗紀錄

- arXiv API：`ti:SPIRAL AND abs:"time series"`、`ti:SPIRAL AND abs:anomaly`、`ti:SPIRAL AND abs:vision AND abs:series`、依提交日期排序的 `ti:SPIRAL` 限 cs.LG/CV/AI/stat.ML、`abs:SPIRAL AND abs:"time series" AND abs:"anomaly detection"`：皆無 TS 影像化／TSAD 的 SPIRAL。
- web_search：`SPIRAL time series anomaly detection vision encoder`、`SPIRAL arXiv time series representation learning self-supervised anomaly`：僅得 Lei et al. 2019（由 TimesURL／TimeAutoML 引用）與語音 SPIRAL。
- arXiv API 429 後無法完成的查詢：`GAF/gramian angular + fine-tun + anomaly`、`line plot + CLIP + anomaly`、`recurrence plot + vision transformer + anomaly` 等；改以 web_search 補查，只得到一篇 RP + ViT-MAE 的 ResearchGate 條目（僅摘要、未取得一手來源，未列入）。
- web_search：synthetic anomaly injection 的失敗/批評研究 → 得 NCAD、CARLA、GenIAS、TSAP 等；GenIAS 與 CARLA 僅讀搜尋摘要，未進表格。
- GitHub 搜尋無對應 repo：MLLM4TS、VisAnomReasoner（後者論文稱屆時公開）。
- 未開頁面：AAAI、NeurIPS、ICML(PMLR)、ICLR proceedings（沙盒）；TSB-AD 的 arXiv ID 未取得。

## 8. 若要繼續這個候選，文獻面的最低要求（僅就文獻而言）

1. 以 PaAno 式（原值 patch、0.3M 參數）與 MMPAD／numeric kNN 作為成本對照，並報告每事件長度層的結果；
2. 僅動 LN／偏置或選中間層（TiViT、VisionTS 已示範）為最低風險的對照臂，attention/MLP 內插視為高風險臂（VisionTS 退步證據）；
3. normal-only 目標須同時報告排序指標，不能只報重建/目標損失（2611.23761）；
4. 避免注入型態與評估異常同源（TimeRCD、TSAP、NCAD）；
5. 評分端先檢查 cosine 振幅遺失（PAI）。