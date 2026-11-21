# 視覺異常偵測側先例核實：跨層預測／殘差／shared-private 與候選 A–D 的重疊（2026-11-21）

審查立場：懷疑式。全文以繁體中文撰寫，技術名詞保留英文。所有「核實」均標明第一手來源與深度；「未明示／未核對」表示我沒有讀到該資訊，未以摘要推測填補。

## 0. 結論（先讀）

1. **名稱線索全部真實存在**：AWAD、TunCLIP、Qiu et al.、Costanzino（arXiv 2407.04092）、Wang（arXiv 2611.08140）皆可由 Crossref/arXiv/CVF 等解析。但 AWAD 與 TunCLIP 只讀到摘要，不能下機制結論。
2. **候選 A 的基礎機制已有兩個直接先例**：L2BT（IEEE Access 2025）的後向 Student 是「layer 12 → layer 8」的 normal-only MLP 映射、殘差範數計分；FATE（arXiv 2611.08140）是「deep 21–23 → mid 7/14」MLP＋線性捷徑、殘差 1−cos 計分，且 backward-only 僅比全集低 0.28pp。兩篇都沒有「殘差向量 memory + kNN」。
3. **沒有任何單一論文使 A/B/C/D 達到 PRIOR_ART_SUBSUMED**。A＝PARTIAL（機制被涵蓋、讀出未見先例）；B、C、D＝NOT_SUBSUMED，但 B 對 A 的增量小、C 只是 L2BT/FATE 中 g 的函數族替換。
4. 候選 D 的最近視覺側先例是 GATE-AD（masked 特徵預測，空間 patch 圖）與 NFAD（MAE 學生），皆非單視窗 1-D 欄序列＋CfC/GRU。
5. 先前 repo 審查有若干需更正處，見 §5（AWAD 讀取深度矛盾、TunCLIP 被低估、Qiu 已可讀、AnomalyCLIP 論文與程式不一致、L2BT 舊題名）。

## 1. 方法與搜尋紀錄

- 第一手取得方式：arXiv abs 頁（版本史與題名）＋ arXiv PDF 以 pypdf 抽文字；CVF proceedings 頁（AA-CLIP、RD4AD、VisualAD）；Crossref API（DOI 書目）；PMC/Springer 全文（HKT、CFF、Qiu）；GitHub raw（AnomalyCLIP、AnomalyDINO 程式）。MDPI（AWAD）回 403、IEEE（TunCLIP）封閉、AAAI（IDIF）回 520、OpenReview 回 403。
- web_search 查詢（9 次成功）：跨層預測殘差（兩種措辭）、shared/private 表徵分解（多模態/多視角）、跨層 teacher-student 蒸餾、KAN×異常偵測（兩次）、masked patch 特徵預測、CfC/LNN 異常偵測、Dinomaly。搜尋摘要只用來發現候選，所有進入 12 欄表的論文都另行以上述第一手來源核對。
- 深度標記：全文＝方法/損失/消融均讀；全文片段 grep＝只讀關鍵字附近段落；僅摘要；僅搜尋片段。

## 2. 逐篇 12 欄表

### Costanzino et al. arXiv 2407.04092

| 欄位 | 內容 |
|---|---|
| 線索 | Costanzino et al. arXiv 2407.04092 |
| 存在核實 | 已核實存在（題名在 v3 更改） |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Costanzino A., Zama Ramirez P., Lisanti G., Di Stefano L. 「Learning to Be a Transformer to Pinpoint Anomalies」, IEEE Access 13, 2025（DOI 10.1109/ACCESS.2025.3582900；arXiv 2407.04092，v1 2024-07-04、v3 2025-06-26）。v1/v2 原題為「Looking for Tiny Defects via Forward-Backward Feature Transfer」。 |
| 核實來源 URL | https://arxiv.org/abs/2407.04092 ; https://doi.org/10.1109/ACCESS.2025.3582900 (Crossref 核對) |
| 核實深度 | 全文（Sec.III 方法、訓練、推論、實作細節、附錄 H–J 消融均讀；Table 7 的數值未能由文字擷取） |
| 2. Backbone | DINOv2 ViT-B/14（教師），輸入 1036×1036，輸出 74×74×768 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 教師凍結；兩個 Student（各為 3 層 Linear、768 單元、GeLU 的 MLP）從頭訓練 |
| 4. 異常標籤或輔助異常資料 | 訓練不用異常標註（僅 nominal 影像）；GT 僅用於評估 |
| 5. Normal-only training | 是 |
| 6. 使用層 | 預設 j=8, k=12（12 層 ViT-B）；附錄 H 比較多組層對，相鄰 (11,12) 明顯變差 |
| 7. 跨層轉換（一層映射到另一層） | 是，雙向：S_F: j→k（前向）與 S_B: k→j（後向，即「最終層→中層」）；逐 patch 獨立處理 |
| 8. 學習正常的層間關係 | 是（作者明述以 nominal 學 contextualization / decontextualization 的層間映射） |
| 9. 直接建模 layer residual | 是：Δ=‖f−f̂‖₂（Euclidean），兩向相乘 Δ=Δ_j·Δ_k 融合；以殘差「範數」為分數，無殘差向量記憶庫、無 kNN |
| 10. 時序異常偵測 | 否（工業影像 MVTec AD / VisA） |
| 11. 短時/局部異常明確改善 | 對影像中的微小瑕疵有明確訴求與評估（提出 defect-size 穩健度指標），但非時序短事件 |
| 12. 與候選 A/B/C/D 最實質差異 | 其 S_B（12→8）就是候選 A 的方向（Final→中層）、MLP 當 g、殘差當異常訊號；候選 A 差異僅在：殘差以向量存入「正常殘差 memory」並做 kNN（本文只用範數）、g 可用 Ridge/線性、CLIP+渲染時序域。與候選 D 相反：本文明確逐 patch 獨立、不建模 patch 間關係。 |

### Wang 2026 arXiv 2611.08140

| 欄位 | 內容 |
|---|---|
| 線索 | Wang 2026 arXiv 2611.08140 |
| 存在核實 | 已核實存在（v1/v2 題名不同） |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Wang T. 「FATE: Fault-Aware Transfer Error for Unsupervised Anomaly Detection」，arXiv 2611.08140 v2（2026-11-08；v1 2026-11-05 題名「Fault-Guided Cross-Layer Prediction for Unsupervised Anomaly Detection」）。Preprint，22 頁。 |
| 核實來源 URL | https://arxiv.org/abs/2611.08140 ; https://arxiv.org/abs/2611.08140v1 |
| 核實深度 | 全文（Sec.3.1–3.5、4.3 消融、圖 1–3 讀過；附錄只讀部分） |
| 2. Backbone | DINOv2 ViT-L/14 with registers（另測 ViT-B/14、RADIO-B），448²，stride 8 重疊 56×56 token |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 骨幹凍結；8 個方向預測器（3 層 MLP，hidden 512，加可學習 source shortcut α·f_s）訓練 |
| 4. 異常標籤或輔助異常資料 | 預測器訓練不用異常標註；但層角色診斷 V_ℓ 用測試 mask 做一次診斷（不入推論），前景 prior 以 SAM-2 pseudo-mask 訓練（非異常標註） |
| 5. Normal-only training | 是（single-class，僅正常影像） |
| 6. 使用層 | ViT-L 取 blocks {1,7,14,21,22,23}：來源 1 與 21–23 → 目標 7、14（共 8 通道）；ViT-B/RADIO-B 取 {1,3,7,10,11} |
| 7. 跨層轉換（一層映射到另一層） | 是：forward 1→{7,14}，backward {21,22,23}→{7,14}；ĝ_t = MLP(f_s)+α·f_s（含線性捷徑） |
| 8. 學習正常的層間關係 | 是（逐 token 的有向層間轉移） |
| 9. 直接建模 layer residual | 是：r=1−cos(g(f_s), f_t) 的 56×56 殘差圖，經 prior 加權、z-score、8 通道平均；無殘差記憶庫/kNN。消融：backward-only 僅降 0.28pp、forward-only 降 2.39pp、移除 L7 目標降 2.76pp、blind target 降 5.17pp |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未明示專門的小/局部異常指標；以「深層缺局部細節、敏感層補回」為動機，結論以整體 AUROC/AUPRO 表達 |
| 12. 與候選 A/B/C/D 最實質差異 | 深層→中層（21–23→14/7）的 backward 通道與候選 A 幾乎同構（含線性捷徑，近似 Ridge+MLP）。本文以殘差純量分數直接計分；候選 A 的「殘差向量 memory + kNN」、CLIP/ViT4TS 域、normal-only transductive OEWK 在本文沒有。 |

### AWAD (Applied Sciences 2026, 16(21):10499)

| 欄位 | 內容 |
|---|---|
| 線索 | AWAD (Applied Sciences 2026, 16(21):10499) |
| 存在核實 | 已核實存在（僅摘要） |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Li F., Wang Y., Tao X., Wei M., Yang Q., Li J., Yuan Z., Yang Y. 「CLIP-Based Adaptive Weighted Anomaly Detection with Cross-Layer Semantic Decoupling」, Applied Sciences 16(21), 2026-10-23, DOI 10.3390/app162110499（作者/日期取自 Crossref） |
| 核實來源 URL | https://doi.org/10.3390/app162110499 ; https://www.mdpi.com/2076-3417/16/21/10499 |
| 核實深度 | 僅摘要（出版社摘要經 DOI 工具取得；mdpi.com 全文對程式化請求回 HTTP 403，我未繞過，故方法/損失/訓練資料未能核對） |
| 2. Backbone | CLIP（摘要稱 CLIP-based；版本 未明示） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 未明示 |
| 4. 異常標籤或輔助異常資料 | 未明示（摘要僅稱 cross-domain zero-shot，未述輔助訓練資料標註） |
| 5. Normal-only training | 未明示 |
| 6. 使用層 | 未明示（摘要提到 hierarchical visual–text alignment、stage-specific textual representations） |
| 7. 跨層轉換（一層映射到另一層） | 摘要中的 CLSD 是「建構 stage-specific 文字表徵、降低過度的跨層語意相似」→ 文字端的跨層去相關；是否有視覺層→層映射：未明示 |
| 8. 學習正常的層間關係 | 未明示 |
| 9. 直接建模 layer residual | 未明示 |
| 10. 時序異常偵測 | 否（工業/醫療影像） |
| 11. 短時/局部異常明確改善 | 摘要稱 VisA 像素級 AUROC 95.8%、PRO 89.6%；對短/局部異常專門改善：未明示 |
| 12. 與候選 A/B/C/D 最實質差異 | 依摘要，「cross-layer」指各 stage 文字語意去冗餘，與候選 A/B 的「視覺層間預測/殘差/shared-private」機制不同；但因僅讀摘要，不能排除方法節有視覺端層間操作。 |

### TunCLIP (IEEE TMM 2026, DOI 10.1109/TMM.2026.3684998)

| 欄位 | 內容 |
|---|---|
| 線索 | TunCLIP (IEEE TMM 2026, DOI 10.1109/TMM.2026.3684998) |
| 存在核實 | 已核實存在（僅摘要） |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Zhang T., Pang W., Lu X. 「TunCLIP: Adaptive Multi-Scale Zero-Shot Anomaly Detection via Vision-Language Feature Infiltration and Semantic Enhancement」, IEEE Trans. Multimedia 28, 2026, DOI 10.1109/TMM.2026.3684998（作者/卷取自 Crossref） |
| 核實來源 URL | https://doi.org/10.1109/TMM.2026.3684998 ; https://ieeexplore.ieee.org/abstract/document/11482881/ |
| 核實深度 | 僅摘要（全文非開放；DOI 工具只回摘要） |
| 2. Backbone | CLIP（摘要稱 CLIP-based；版本 未明示） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 未明示（摘要提到 AAFI「注入 learnable tokens」） |
| 4. 異常標籤或輔助異常資料 | 未明示 |
| 5. Normal-only training | 未明示 |
| 6. 使用層 | 摘要只稱「multi-layer features」，哪幾層 未明示 |
| 7. 跨層轉換（一層映射到另一層） | 未明示（摘要稱 H-LASD 捕捉 cross-scale anomaly signals） |
| 8. 學習正常的層間關係 | 未明示 |
| 9. 直接建模 layer residual | 摘要稱 H-LASD 「modeling residual deviations against estimated normal baselines across multi-layer features」；baseline 如何估計（是否由他層預測）未明示 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未明示 |
| 12. 與候選 A/B/C/D 最實質差異 | 名稱線索中最接近「層殘差」字面的一篇，但 baseline 的來源未知，無法判斷是否為「他層預測本層」。在取得全文前不得宣稱與候選 A/B 有無重疊。 |

### Qiu et al. (Complex & Intelligent Systems 2026, 10.1007/s40747-026-02462-6)

| 欄位 | 內容 |
|---|---|
| 線索 | Qiu et al. (Complex & Intelligent Systems 2026, 10.1007/s40747-026-02462-6) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Qiu J., Li J., Xie J., Ma X., Xu K. 「Multi-level visual-language models feature learning for generalizable anomaly detection」, Complex & Intelligent Systems 13(1):6（線上 2026-08-17；收稿 2026-03-30、接受 2026-07-22），DOI 10.1007/s40747-026-02462-6 |
| 核實來源 URL | https://doi.org/10.1007/s40747-026-02462-6 ; https://link.springer.com/content/pdf/10.1007/s40747-026-02462-6.pdf |
| 核實深度 | 全文（實作細節、MLTP/MLFA/DFA、損失式 (1)(2)、演算法摘要讀過） |
| 2. Backbone | CLIP ViT-L/14@336px，輸入 518×518 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | CLIP 全部凍結；可訓練的是文字 prompt（前 8 個文字 block、長 4）、線性對齊層 L1–L3、block 4 的 DFA（MLP） |
| 4. 異常標籤或輔助異常資料 | 是：以 MVTec-AD 或 VisA 為輔助訓練集，損失含 Focal+Dice（以 GT 異常 mask 為監督） |
| 5. Normal-only training | 否 |
| 6. 使用層 | blocks 6、12、18、24（淺層 1–3 級用線性對齊，深層 4 級用 DFA） |
| 7. 跨層轉換（一層映射到另一層） | 否：映射的是「視覺特徵→文字/共享嵌入空間」，不是層→層 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否（無殘差；以文字相似度出圖） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未明示專門的小/局部異常評估 |
| 12. 與候選 A/B/C/D 最實質差異 | 多層 CLIP 特徵讀出的背景文獻；唯一相關點是消融顯示深層特徵需非線性映射優於線性（針對文字對齊，不是跨層預測）。與 A/B/C/D 實質不重疊。 |

### AA-CLIP (CVPR 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | AA-CLIP (CVPR 2025) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Ma W. 等 9 人 「AA-CLIP: Enhancing Zero-shot Anomaly Detection via Anomaly-Aware CLIP」, CVPR 2025（CVF 頁面可解析）；arXiv 2503.06661 |
| 核實來源 URL | https://arxiv.org/abs/2503.06661 ; https://openaccess.thecvf.com/content/CVPR2025/html/Ma_AA-CLIP_Enhancing_Zero-Shot_Anomaly_Detection_via_Anomaly-Aware_CLIP_CVPR_2025_paper.html |
| 核實深度 | 全文片段 grep（僅讀凍結/adapter/兩階段描述；未逐行讀完方法與消融） |
| 2. Backbone | CLIP（具體版本未核對） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | CLIP 原參數凍結；殘差 adapter 可訓練（第一階段文字端淺層、第二階段視覺端） |
| 4. 異常標籤或輔助異常資料 | 未逐行核對（文中以「trained class」與 Disentangle Loss 區分 normal/anomaly 嵌入，屬需異常相關監督的設定，細節未核對） |
| 5. Normal-only training | 否（零樣本設定，非 normal-only） |
| 6. 使用層 | 未核對 |
| 7. 跨層轉換（一層映射到另一層） | 未見 |
| 8. 學習正常的層間關係 | 否（未見） |
| 9. 直接建模 layer residual | 否（未見；adapter 為 residual adapter 結構，非層殘差訊號） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 背景：CLIP 零樣本 AD 的 adapter 路線，與 A–D 無機制重疊。 |

### AnomalyCLIP (ICLR 2024)

| 欄位 | 內容 |
|---|---|
| 線索 | AnomalyCLIP (ICLR 2024) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Zhou Q., Pang G., Tian Y., He S., Chen J. 「AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection」, ICLR 2024；arXiv 2310.18961 |
| 核實來源 URL | https://arxiv.org/abs/2310.18961 ; https://github.com/zqhang/AnomalyCLIP |
| 核實深度 | 全文片段 grep ＋官方程式（train.py/test.py） |
| 2. Backbone | CLIP（官方 repo；版本未在本次核對） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 視覺編碼器凍結（以 DPAM 取代 Q-K 注意力）；prompt 可訓練 |
| 4. 異常標籤或輔助異常資料 | 是：以含異常 GT 的輔助資料學 prompt |
| 5. Normal-only training | 否 |
| 6. 使用層 | 論文腳註 1：程式實作只用頂層特徵圖，但可整合多個中間層；官方程式預設 features_list=[6,12,18,24]（與腳註不一致） |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否（各層圖相加） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | DPAM 目的為局部細節；未做時序/短事件評估 |
| 12. 與候選 A/B/C/D 最實質差異 | 多層 readout 背景；層間為相加，無層間預測或殘差。 |

### VisualAD (CVPR 2026)

| 欄位 | 內容 |
|---|---|
| 線索 | VisualAD (CVPR 2026) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Hou Y. 等 7 人 「VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer」, CVPR 2026；arXiv 2603.07952 |
| 核實來源 URL | https://arxiv.org/abs/2603.07952 ; https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VisualAD_Language-Free_Zero-Shot_Anomaly_Detection_via_Vision_Transformer_CVPR_2026_paper.html |
| 核實深度 | 全文片段（Sec.3.1、3.4 訓練目標、實作細節） |
| 2. Backbone | CLIP ViT-L/14@336 與 DINOv2 ViT-L/14 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 骨幹凍結；兩個 learnable token、SCA、逐層 SAF（小 MLP）可訓練 |
| 4. 異常標籤或輔助異常資料 | 是：BCE 影像級＋逐層 Focal+Dice 像素級（GT mask） |
| 5. Normal-only training | 否 |
| 6. 使用層 | {6,12,18,24} |
| 7. 跨層轉換（一層映射到另一層） | 否（SAF 是逐層自對齊，非層→層） |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否（逐層 cosine 對比圖，多層相加） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 多層融合背景；有監督，與 normal-only 的 A–D 設定不同。 |

### WinCLIP

| 欄位 | 內容 |
|---|---|
| 線索 | WinCLIP |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Jeong J. 等 「WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation」, CVPR 2023；arXiv 2303.14814 |
| 核實來源 URL | https://arxiv.org/abs/2303.14814 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | OpenCLIP LAION-400M ViT-B/16+（即 ViT4TS 的底座） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是（無訓練） |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 零樣本/少樣本（few-normal-shot 的 WinCLIP+ 用正常影像做 memory） |
| 6. 使用層 | patch-token 基線取最後層；其餘層設定未逐行核對 |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 多尺度視窗聚合 |
| 12. 與候選 A/B/C/D 最實質差異 | ViT4TS 的祖先；無層間機制。 |

### APRIL-GAN

| 欄位 | 內容 |
|---|---|
| 線索 | APRIL-GAN |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Chen X., Han Y., Zhang J. 「APRIL-GAN: A Zero-/Few-Shot Anomaly Classification and Segmentation Method for CVPR 2023 VAND Workshop Challenge Tracks 1&2」, arXiv 2305.17382（CVPR 2023 VAND workshop 報告） |
| 核實來源 URL | https://arxiv.org/abs/2305.17382 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | CLIP（版本未核對） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | CLIP 凍結＋額外線性層可訓練 |
| 4. 異常標籤或輔助異常資料 | 未核對（需訓練線性層，輔助資料標註細節未核對） |
| 5. Normal-only training | 否（零樣本）；少樣本用多個 memory bank |
| 6. 使用層 | 多個 stage 的特徵（文中稱利用淺層與深層，確切層號未核對） |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 多層 readout 背景（各 stage 圖直接相加）。 |

### Reverse Distillation (RD4AD, CVPR 2022)

| 欄位 | 內容 |
|---|---|
| 線索 | Reverse Distillation (RD4AD, CVPR 2022) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Deng H., Li X. 「Anomaly Detection via Reverse Distillation from One-Class Embedding」, CVPR 2022；arXiv 2201.10703 |
| 核實來源 URL | https://arxiv.org/abs/2201.10703 ; https://openaccess.thecvf.com/content/CVPR2022/html/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.html |
| 核實深度 | 全文片段 grep（摘要、系統概述、骨幹） |
| 2. Backbone | ResNet/WideResNet（ImageNet 預訓練） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 教師凍結；OCBE 與學生解碼器訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是 |
| 6. 使用層 | 教師多尺度表徵（OCBE 的 MFF 融合低/高層，解碼器重建多尺度） |
| 7. 跨層轉換（一層映射到另一層） | 有：由一個「高層壓縮嵌入」解碼回各尺度（知識由深層往淺層蒸餾），但解碼器是獨立網路 |
| 8. 學習正常的層間關係 | 間接（透過 one-class bottleneck 學正常的高→低層重建） |
| 9. 直接建模 layer residual | 多尺度 cosine 相似圖（教師 vs 學生） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 概念祖先：深層→淺層重建；但它是外加 decoder+bottleneck，與「凍結同一骨幹內 Final→B6 的輕量映射＋殘差 memory」不同。 |

### PatchCore (CVPR 2022)

| 欄位 | 內容 |
|---|---|
| 線索 | PatchCore (CVPR 2022) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Roth K. 等 「Towards Total Recall in Industrial Anomaly Detection」, CVPR 2022；arXiv 2106.08265 |
| 核實來源 URL | https://arxiv.org/abs/2106.08265 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | WideResNet50（預設） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（記憶庫＋coreset） |
| 6. 使用層 | blocks 2 與 3 的輸出經局部鄰域聚合後合併（原文：2+3 為預設） |
| 7. 跨層轉換（一層映射到另一層） | 否（僅合併） |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 簡單多層融合基線：層間只做拼接/聚合，不建模層間關係。 |

### AnomalyDINO (WACV 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | AnomalyDINO (WACV 2025) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Damm S., Laszkiewicz M., Lederer J., Fischer A. 「AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2」, WACV 2025（Oral）；arXiv 2405.14529 |
| 核實來源 URL | https://arxiv.org/abs/2405.14529 ; https://github.com/dammsi/AnomalyDINO |
| 核實深度 | 全文片段 grep ＋官方程式 backbones.py |
| 2. Backbone | DINOv2（預設 ViT-S） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 少樣本正常 patch 記憶庫＋kNN |
| 6. 使用層 | 官方程式預設「最後一個 block」（layers=None），可選 layers 參數；論文強調免去選層與聚合的工程 |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 以較高解析度作為旋鈕 |
| 12. 與候選 A/B/C/D 最實質差異 | 單層 patch-kNN 基線；說明候選 A/B 的比較基線應同時包含「單層 kNN」與「多層拼接 kNN」。 |

### Dinomaly (CVPR 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | Dinomaly (CVPR 2025) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Guo J., Lu S., Zhang W., Chen F., Li H., Liao H. 「Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection」, CVPR 2025；arXiv 2405.14325 |
| 核實來源 URL | https://arxiv.org/abs/2405.14325 |
| 核實深度 | 全文片段 grep（方法概述、Loose Reconstruction） |
| 2. Backbone | DINOv2 ViT（base 版 12 層為例） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 編碼器凍結；MLP bottleneck 與 8 層 Transformer 解碼器訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（多類別混合正常資料） |
| 6. 使用層 | bottleneck 收集編碼器 8 個中間層（確切索引未核對） |
| 7. 跨層轉換（一層映射到另一層） | 有（多層→bottleneck→解碼器重建中間層，group-to-group 鬆散重建） |
| 8. 學習正常的層間關係 | 間接 |
| 9. 直接建模 layer residual | 編碼器與解碼器特徵的 cosine 距離 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 重建式、需訓練完整 Transformer 解碼器；FATE 指其「重建已被 decoder 看到的特徵」有 copying shortcut，與逐層有向預測不同。 |

### (主動搜尋) Hierarchical Knowledge Transfer: Cross-Layer Distillation (HKT)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) Hierarchical Knowledge Transfer: Cross-Layer Distillation (HKT) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Xu J., Jiang S. 「Hierarchical Knowledge Transfer: Cross-Layer Distillation for Industrial Anomaly Detection」, J. Imaging 11(4):102, 2025-03-28, DOI 10.3390/jimaging11040102 |
| 核實來源 URL | https://doi.org/10.3390/jimaging11040102 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12027715/ |
| 核實深度 | 全文（PMC 版本；方法 2.1–2.4 與消融節 grep） |
| 2. Backbone | CNN：教師為 WideResNet-101 預訓練的 PDN；學生 4-stage CNN（隨機初始化） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 教師固定；學生訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是 |
| 6. 使用層 | 學生 stage 1–3 經 1×1 投影後與教師最深 stage 4 對齊 |
| 7. 跨層轉換（一層映射到另一層） | 是（學生淺層對齊教師最高層特徵，師生為兩個獨立網路） |
| 8. 學習正常的層間關係 | 間接 |
| 9. 直接建模 layer residual | 師生特徵差異圖（FFM 融合） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 跨層「蒸餾」而非同一凍結骨幹內的層間預測；CNN 學生需完整訓練；是「深層引導淺層」概念的 2025 先例。 |

### (主動搜尋) Calibrated Feature Fusion (CFF)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) Calibrated Feature Fusion (CFF) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Zheng S. 等 7 人 「Calibrated Feature Fusion: Enhancing Few-Shot Industrial Anomaly Detection via Cross-Stage Representation Alignment」, Sensors 26(7), 2026-03-31, DOI 10.3390/s26072164 |
| 核實來源 URL | https://doi.org/10.3390/s26072164 ; https://www.mdpi.com/1424-8220/26/7/2164 |
| 核實深度 | 全文（PMC 文字版；Sec.3.2 與損失讀過） |
| 2. Backbone | ViT-L-14-336（沿用 APRIL-GAN 類框架） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | ViT 凍結；線性投影與逐 stage 仿射校準 C_n 可訓練 |
| 4. 異常標籤或輔助異常資料 | 目標式含 Focal+Dice 像素分割損失 → 用到異常像素標註（來源未明示） |
| 5. Normal-only training | 否 |
| 6. 使用層 | stages {6,12,18,24} |
| 7. 跨層轉換（一層映射到另一層） | 僅逐 stage 仿射校準，並以相鄰 stage (n 與 n+6) 及最淺/最深 stage 的 cosine 一致性損失對齊；不是一層預測另一層 |
| 8. 學習正常的層間關係 | 弱（一致性正則，非預測） |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 像素級 AP +4.1%（少樣本），非短事件 |
| 12. 與候選 A/B/C/D 最實質差異 | 證明「多層直接融合有跨 stage 表徵錯位」這個動機；但解法是對齊正則，不是預測殘差。 |

### (主動搜尋) Crossmodal Feature Mapping (CFM, CVPR 2024)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) Crossmodal Feature Mapping (CFM, CVPR 2024) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Costanzino A., Zama Ramirez P., Lisanti G., Di Stefano L. 「Multimodal Industrial Anomaly Detection by Crossmodal Feature Mapping」, CVPR 2024；arXiv 2312.04521 |
| 核實來源 URL | https://arxiv.org/abs/2312.04521 |
| 核實深度 | 全文片段 grep（Sec.1–3、損失式 (2)、消融清單） |
| 2. Backbone | 2D：DINO ViT-B/8；3D：Point-MAE |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 兩個特徵萃取器凍結；兩個 per-pixel 淺層 MLP 訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是 |
| 6. 使用層 | 特徵萃取器各層（另提供層剪枝的 Small/Tiny 版本，確切層號未核對） |
| 7. 跨層轉換（一層映射到另一層） | 否（跨「模態」映射 2D→3D 與 3D→2D，非跨層） |
| 8. 學習正常的層間關係 | 學正常的跨模態關係 |
| 9. 直接建模 layer residual | 預測特徵與實際特徵的差異函數 D（cosine/L2 類）；無 kNN |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 與 L2BT 同團隊，是「條件預測殘差」範式的跨模態版；對候選 B 的 shared（可由另一表徵預測的部分）/private（殘差）語意最接近，但沒有顯式分解。 |

### (主動搜尋) IDIF: Unveiling Multi-View AD: Intra-view Decoupling and Inter-view Fusion (AAAI 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) IDIF: Unveiling Multi-View AD: Intra-view Decoupling and Inter-view Fusion (AAAI 2025) |
| 存在核實 | 存在（僅搜尋片段；全文未能取得） |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | 「Unveiling Multi-View Anomaly Detection: Intra-view Decoupling and Inter-view Fusion」, AAAI 2025（作者未核對） |
| 核實來源 URL | https://ojs.aaai.org/index.php/AAAI/article/view/33349（本次連線回 HTTP 520）；https://openreview.net/pdf?id=iFOO7DGw3V（HTTP 403） |
| 核實深度 | 僅搜尋片段（AAAI/OpenReview 兩處第一手頁面都連不到，無法達到「摘要」以上；以下欄位皆不得視為已核實） |
| 2. Backbone | 未明示 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 未明示 |
| 4. 異常標籤或輔助異常資料 | 未明示 |
| 5. Normal-only training | 未明示（片段稱 unsupervised AD 的多視角框架） |
| 6. 使用層 | 未明示 |
| 7. 跨層轉換（一層映射到另一層） | 否（片段描述的是「視角內」分解，非跨層） |
| 8. 學習正常的層間關係 | 未明示 |
| 9. 直接建模 layer residual | 未明示 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未明示 |
| 12. 與候選 A/B/C/D 最實質差異 | 片段稱以 Consistency Bottleneck 把單視角特徵拆成 view-common 與 view-specific，並以 common 為參考取出 specific——是最接近候選 B 的「shared/private 用於 AD」先例，但屬多視角、需全文才能比對損失與評分。 |

### (主動搜尋) GATE-AD (NeurIPS 2026 主軌)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) GATE-AD (NeurIPS 2026 主軌) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Psiris A., Panagakis Y., Vakalopoulou M., Papadopoulos G.Th. 「GATE-AD: Graph Attention Network Encoding For Few-Shot Industrial Visual Anomaly Detection」, arXiv 2603.15300（2026-03-16；arXiv 註記 Accepted at NeurIPS 2026 Main Track） |
| 核實來源 URL | https://arxiv.org/abs/2603.15300 |
| 核實深度 | 全文（方法 3.1–3.4、評分、實作細節讀過） |
| 2. Backbone | DINOv3 / DINOv2（取最後 ζ=8 層平均），輸入 512 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 骨幹凍結；3 層 GAT 編碼器＋表徵對齊 MLP 訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（few-shot 正常樣本） |
| 6. 使用層 | 最後 8 層 patch token 的平均（單一表徵，無層間建模） |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否（學的是「patch 與空間鄰域」的關係） |
| 9. 直接建模 layer residual | 否（分數為 masked token 的 SCE 重建誤差） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 對候選 D 最近的視覺側先例：以 mask token 做 masked feature prediction，假設正常 patch 可由局部上下文預測；但上下文是 2-D 空間圖（GAT），不是單一視窗內 1-D patch-column 序列的 CfC/GRU。 |

### (主動搜尋) NFAD

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) NFAD |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Cao D., Nghiem S., Nguyen P., Rekimoto J., Wu J.-C. 「NFAD: Nuisance-Filtered Anomaly Detection Under Distribution Shift」, arXiv 2608.29112（2026-08-29；未標註發表場域） |
| 核實來源 URL | https://arxiv.org/abs/2608.29112 |
| 核實深度 | 全文（方法 4.1–4.4 讀過） |
| 2. Backbone | DINOv3 ViT-B/16 教師；MAE ViT-B 學生 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 教師凍結；學生訓練 |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（另需對正常影像做 content-preserving 擾動） |
| 6. 使用層 | 教師 blocks {2,4,6,8}（前景 prior 用 {9,11}）；學生對「同一層」重建（非跨層） |
| 7. 跨層轉換（一層映射到另一層） | 否（同層重建，學生看 40% token-mask 視圖） |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 是（同層：r_ℓ=z_T−z_S，cosine 距離按 block 加權）；並以投影移除 nuisance 子空間（每族取前 16 個特徵向量） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 以「保留局部證據」為設計目標；未核對專門指標 |
| 12. 與候選 A/B/C/D 最實質差異 | 對候選 B 的「從殘差中投影移除一個線性子空間」與對候選 D 的「masked 特徵預測」各有部分類比；但子空間來自擾動響應，不是層間共享；預測也非跨層。 |

### (主動搜尋) ProCon

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) ProCon |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Chae J. 等 7 人 「ProCon: Projection-Consistency Memory for Training-Free Anomaly Detection」, arXiv 2607.04894（2026-07-06） |
| 核實來源 URL | https://arxiv.org/abs/2607.04894 |
| 核實深度 | 全文片段（摘要、概述、補充材料實作細節） |
| 2. Backbone | DINOv2 ViT-B/14 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是（training-free） |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（逐層 coreset memory） |
| 6. 使用層 | 層池 {-3,-6,-8,-9}（自最終 block 往回數） |
| 7. 跨層轉換（一層映射到另一層） | 否（各層獨立 memory，層間只做 consensus 平均） |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 層內：把測試 patch 軟投影到 k=5 個正常 memory 向量，取投影殘差；多 bank 取中位數、多層取均值 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 與候選 A 的共同點是「以殘差（對 memory 的）作異常證據、逐層獨立 memory 後再融合」；差別在殘差是對 memory 鄰居而非由他層預測。可作為「A 的殘差 memory 讀出」的對照基線。 |

### (主動搜尋) MVMCAD Cross-Feature Loss

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) MVMCAD Cross-Feature Loss |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Yu Q., Cao Y., Kang Y. 「Learning Multi-view Multi-class Anomaly Detection」, arXiv 2504.21294（2025-04-30） |
| 核實來源 URL | https://arxiv.org/abs/2504.21294 |
| 核實深度 | 全文片段 grep（摘要、Cross-Feature Loss、骨幹） |
| 2. Backbone | 未核對（凍結 encoder 前加可訓練 pre-encoder prior；encoder-decoder 結構） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 半凍結（凍結骨幹＋可訓練 pre-encoder） |
| 4. 異常標籤或輔助異常資料 | 未核對 |
| 5. Normal-only training | 未核對（多視角多類別 UAD） |
| 6. 使用層 | 淺層 encoder 特徵 ↔ 深層 decoder 特徵（交叉對齊） |
| 7. 跨層轉換（一層映射到另一層） | 有（以 loss 交換淺/深層做對齊，非預測映射） |
| 8. 學習正常的層間關係 | 弱 |
| 9. 直接建模 layer residual | Score=1−cos(z1,z2) 的對齊相似度（取 top-10%） |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | cross-feature loss 屬重建式 encoder-decoder 內的淺深交換對齊；層次關係用於損失，不是獨立的層間預測殘差記憶。 |

### (主動搜尋) Dual-Modeling Decouple Distillation (DMDD, ACM MM 2024)

| 欄位 | 內容 |
|---|---|
| 線索 | (主動搜尋) Dual-Modeling Decouple Distillation (DMDD, ACM MM 2024) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Liu X., Wang J., Leng B., Zhang S. 「Dual-Modeling Decouple Distillation for Unsupervised Anomaly Detection」, ACM MM 2024；arXiv 2408.03888 |
| 核實來源 URL | https://arxiv.org/abs/2408.03888 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | 同一個預訓練網路同時當學生與教師（CNN stage 結構） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 教師固定；學生分支訓練 |
| 4. 異常標籤或輔助異常資料 | 用 normal-anomalous 影像對（合成異常） |
| 5. Normal-only training | 否（需偽異常） |
| 6. 使用層 | 多 stage |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 師生特徵相似度圖 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 強調異常中心/邊緣 |
| 12. 與候選 A/B/C/D 最實質差異 | 「decouple」指把學生輸出拆成 normality / abnormality 特徵，語意與「層間 shared/private」不同，且需偽異常。 |

### (背景) LogSAD / Training-free AD with Vision and Language FMs (CVPR 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | (背景) LogSAD / Training-free AD with Vision and Language FMs (CVPR 2025) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Zhang J., Wang G., Jin Y., Huang D. 「Towards Training-free Anomaly Detection with Vision and Language Foundation Models」, CVPR 2025；arXiv 2503.18325 |
| 核實來源 URL | https://arxiv.org/abs/2503.18325 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | CLIP ViT-L/14、DINOv2 ViT-L/14、SAM ViT-H/16 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是（training-free） |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是（無異常樣本之 memory bank） |
| 6. 使用層 | ViT-L/14 的 4 個 hierarchical stages（上採樣至 64×64） |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 否 |
| 11. 短時/局部異常明確改善 | 未核對 |
| 12. 與候選 A/B/C/D 最實質差異 | 免訓練多層 patch memory 基線（cosine 最近鄰）；各層分數如何合併本次未逐行核對。 |

### (背景) ITF-TAD: Training-Free TS Anomaly Detection via Image Foundation Models

| 欄位 | 內容 |
|---|---|
| 線索 | (背景) ITF-TAD: Training-Free TS Anomaly Detection via Image Foundation Models |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Namura N., Ichikawa Y. 「Training-Free Time-Series Anomaly Detection: Leveraging Image Foundation Models」, arXiv 2408.14756（2024-08-27） |
| 核實來源 URL | https://arxiv.org/abs/2408.14756 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | PatchCore（Anomalib），預訓練 Wide ResNet-50-2，解析度 256 |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 是（training-free） |
| 4. 異常標籤或輔助異常資料 | 否 |
| 5. Normal-only training | 是 |
| 6. 使用層 | 彙整基礎模型的中間層 |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 否 |
| 10. 時序異常偵測 | 是（CWT scalogram 影像） |
| 11. 短時/局部異常明確改善 | 未核對（時間解析度受影像解析度限制） |
| 12. 與候選 A/B/C/D 最實質差異 | 渲染時序＋影像 patch memory 的最近先例；與 A–D 的跨層機制無關。 |

### (背景) KAN-AD (ICML 2025)

| 欄位 | 內容 |
|---|---|
| 線索 | (背景) KAN-AD (ICML 2025) |
| 存在核實 | 已核實存在 |
| 1. 正式標題/作者/年份/來源/DOI 或 arXiv | Zhou Q. 等 9 人 「KAN-AD: Time Series Anomaly Detection with Kolmogorov–Arnold Networks」, ICML 2025；arXiv 2411.00278 |
| 核實來源 URL | https://arxiv.org/abs/2411.00278 |
| 核實深度 | 全文片段 grep |
| 2. Backbone | 無（時序預測網路：以平滑單變量傅立葉基函數近似視窗） |
| 3. Frozen / Fine-tuned（含 adapter/prompt） | 否（從頭訓練） |
| 4. 異常標籤或輔助異常資料 | 訓練可含異常污染之魯棒性實驗；是否使用標註訓練：未逐行核對 |
| 5. Normal-only training | 未明示 |
| 6. 使用層 | 不適用 |
| 7. 跨層轉換（一層映射到另一層） | 否 |
| 8. 學習正常的層間關係 | 否 |
| 9. 直接建模 layer residual | 預測殘差（時序預測 vs 觀測） |
| 10. 時序異常偵測 | 是（單變量） |
| 11. 短時/局部異常明確改善 | 針對局部峰/谷擾動的魯棒性設計 |
| 12. 與候選 A/B/C/D 最實質差異 | 目前唯一確認的「KAN×異常偵測（時序）」例子，但 KAN 用於時序基函數，不是 ViT 跨層特徵映射。對候選 C 僅是旁證。 |

## 3. 各候選最接近的三篇先例

### 候選 A：Cross-layer Conditional Residual

| # | 先例 | 具體重疊 | 具體差異 | 核實深度 |
|---|---|---|---|---|
| 1 | Wang 2611.08140 (FATE) | 凍結 DINOv2；以正常資料訓練 MLP(+線性捷徑) 由深層 21–23 預測中層 7/14；殘差 1−cos 當異常訊號；backward-only 僅比 8 通道全集低 0.28pp。 | 殘差為純量 token 分數、無「正常殘差 memory + kNN」；ViT-L/DINOv2 影像 AD；非 CLIP、非渲染時序。 | 全文 |
| 2 | Costanzino 2407.04092 (L2BT) | 後向 Student S_B（layer 12→8，3 層 MLP）即 Final→中層預測；cosine 損失、殘差 L2 範數計分；附錄有單向 [k←j] 與層對消融。 | 殘差只取範數、以乘積融合；無殘差向量 memory/kNN；逐 patch 獨立；影像 AD。 | 全文 |
| 3 | ProCon 2607.04894（讀出端對照）／CFM 2312.04521（跨模態版條件預測） | ProCon：frozen DINOv2、逐層獨立 memory、以對 memory 的殘差當證據；CFM：與 L2BT 同範式的 per-pixel MLP 條件預測殘差。 | ProCon 的殘差是對 memory 鄰居而非「他層預測」；CFM 為跨模態。兩者合起來也沒有「他層預測殘差 → 殘差 memory → kNN」這條鏈。 | ProCon 全文片段；CFM 全文片段 |
| 4 | （未能判定）TunCLIP H-LASD | 摘要稱在多層特徵上建模「對估計正常基線的殘差偏離」，字面最接近。 | 僅摘要，baseline 來源未明示；不得判定。 | 僅摘要 |

### 候選 B：Shared/Private 分解

| # | 先例 | 具體重疊 | 具體差異 | 核實深度 |
|---|---|---|---|---|
| 1 | L2BT / FATE（條件預測殘差） | 若 W 為線性，U−WV（再加 P6/PF 投影）等價於「由 V 迴歸 U 的殘差」；L2BT/FATE 已把「可由深層預測的部分」去除、只留不可預測殘差（FATE 另有 α·f_s 線性捷徑）。此等價為本報告的推演，不是兩篇論文的明述。 | 兩篇都不顯式學 P6/PF 投影、也不稱 shared/private；皆直接用殘差分數。 | 全文 |
| 2 | IDIF（AAAI 2025，僅搜尋片段） | 片段稱把特徵拆成 view-common 與 view-specific，並以 common 為參考取出 specific 用於無監督 AD——最接近「shared/private 用於 AD」的先例。 | 多視角（非多層）；需訓練的 student/bottleneck；全文未能取得，細節（損失、評分）未明示。 | 僅搜尋片段 |
| 3 | NFAD 2608.29112 | 在殘差/特徵上投影移除一個學得的線性子空間（nuisance），用剩餘部分計分。 | 子空間來自擾動響應，不是層間共享；同層重建。 | 全文 |

### 候選 C：KAN 作為 g

| # | 先例 | 具體重疊 | 具體差異 | 核實深度 |
|---|---|---|---|---|
| 1 | L2BT（3 層 GeLU MLP）與 FATE（3 層 MLP+捷徑） | g 的位置與損失完全一樣，KAN 只是替換函數族。 | 兩篇都沒有 KAN；也都沒有做「函數族」比較（FATE 只在表 17 做 matched-capacity 的預測 vs 重建對照）。 | 全文 |
| 2 | KAN-AD 2411.00278（時序） | KAN 概念用於異常偵測；時序視窗上的平滑單變量函數。 | 不是 ViT 特徵跨層映射，而是時序預測基函數。 | 全文片段 |
| 3 | Qiu et al. DFA（非線性 vs 線性對齊） | 證據性旁證：深層特徵的對齊需非線性映射優於單一線性。 | 映射目標是文字空間，非跨層；且有異常 mask 監督。 | 全文 |

### 候選 D：單視窗內 patch-column 序列（CfC/LNN/GRU/1D-CNN）

| # | 先例 | 具體重疊 | 具體差異 | 核實深度 |
|---|---|---|---|---|
| 1 | GATE-AD 2603.15300 | frozen ViT 特徵上的 masked feature prediction，前提是正常 patch 可由局部上下文預測；normal-only（few-shot）。 | 上下文為 2-D 空間 patch 圖（GAT），非單視窗 1-D 欄序列；沒有 CfC/GRU/1D-CNN；影像域。 | 全文 |
| 2 | NFAD 2608.29112 | MAE 學生在 40% token-mask 視圖上重建教師特徵（masked 特徵預測的 normal-only 形式）。 | 無序列建模、同層重建、需擾動資料以估 nuisance 子空間。 | 全文 |
| 3 | L2BT 2407.04092（反例） | 同為 frozen ViT patch 特徵上的正常性學習。 | 作者明確讓每個 patch 獨立處理，與 D 的「patch 間關係」相反；CfC/LNN 在 AD 的先例本次只找到搜尋片段（影片 I3D+MIL，弱標註），未核實。 | 全文 |

### 簡單融合基線背景（PatchCore／AnomalyDINO／其他）

- PatchCore：WideResNet50 的 block 2＋3 經局部聚合後合併（全文片段）。AnomalyDINO：官方程式預設最後 block 單層 kNN。ProCon（2026）：frozen DINOv2 逐層獨立 memory，再做 layer consensus（層池 {-3,-6,-8,-9}）。LogSAD：ViT-L/14 四個階層特徵的 memory 最近鄰。CFF（Sensors 2026）直接指出多 stage 直接融合有「跨 stage 表徵錯位」。對候選 A/B 的公平比較應至少包含：單層 kNN、多層拼接 kNN、逐層獨立 memory 後融合（ProCon 式）三條基線。

## 4. PRIOR_ART_SUBSUMED 判定與逐條理由

1. 結論：沒有任何單一論文使我判定候選 A/B/C/D 為 PRIOR_ART_SUBSUMED（完全涵蓋）。但 A 的「基礎機制」已被兩篇共同涵蓋，宣稱新穎性的範圍必須縮到「殘差向量 memory + kNN」與「CLIP/渲染時序域」。
2. 候選 A —— 判定 PARTIAL（機制層級被涵蓋；讀出層級未見先例）。理由 1：L2BT（IEEE Access 2025）以 frozen DINOv2 的後向 Student 做 layer12→layer8 的 normal-only MLP 預測並以殘差範數計分；理由 2：FATE（arXiv 2611.08140）以 deep(21–23)→mid(7/14) 的 normal-only MLP+線性捷徑預測，殘差 1−cos 計分，backward-only 就已接近全集（−0.28pp）；理由 3：兩篇都只用殘差「大小」，我在兩篇全文中都沒有看到殘差向量記憶庫或 kNN（L2BT 全文 grep 無 kNN/residual；FATE 全文 grep 無 kNN/memory-bank 計分）。因此 A 若退化為「g(MLP) → 殘差範數」即被 L2BT/FATE 涵蓋；只有「正常殘差 memory + OEWK kNN」與 Ridge/線性 g 的組合在已讀文獻中未見。此結論限於已讀文獻，屬有界搜尋，不是不存在證明。
3. 候選 B —— 判定 NOT_SUBSUMED，但相對 A 的增量很小。理由：當 W 線性時，U_private=U−WV 與 A 的條件預測殘差在數學上同型（我的推演，非論文明述）；顯式 shared/private 分解用於 AD 的先例只見 IDIF（多視角、僅搜尋片段，無法判斷損失與評分），以及 NFAD 的子空間投影移除。需 IDIF 全文才能判定其與 B 的重疊程度。
4. 候選 C —— 判定 NOT_SUBSUMED（未找到先例），但屬「在 L2BT/FATE 的 g 位置替換函數族」。理由：搜尋 KAN × 異常偵測只找到 KAN-AD（時序）與 hyperspectral KACNet（搜尋片段，未讀），沒有 KAN 作為 ViT 跨層映射；absence-of-evidence，且 g 的函數族在 FATE 表 17 之外未見系統比較。
5. 候選 D —— 判定 NOT_SUBSUMED（時序單視窗內 patch-column 序列的 CfC/GRU 預測未見先例），但「frozen ViT 特徵上做 masked 特徵預測以學正常上下文」在影像側已有 GATE-AD（NeurIPS 2026）與 NFAD。CfC/LNN 在 AD 的文獻本次僅見搜尋片段，未核實；ViT4TS 域與時序域的文獻（ITF-TAD、KAN-AD）本次只做背景核對。
6. TunCLIP 與 AWAD 為「無法判定」而非「未重疊」：兩篇僅讀到摘要；TunCLIP 的 H-LASD 摘要字面（對估計正常基線的多層殘差偏離）必須讀全文才能排除與 A 的重疊，在此之前任何新穎性聲明都應附上這條保留。

## 5. 對先前 repo 審查的更正

1. LITERATURE_REVIEW 稱 AWAD「已讀 methods 與 training protocol：source domain 有影像標註與像素 mask、CLIP 凍結」；另一份 prior_art_cross_layer_zoom 則稱 AWAD 僅摘要。我這次也只能取得摘要（mdpi.com 對程式請求回 403，未繞過），無法重現前者對標註/訓練協定的描述；兩份先前報告互相矛盾，AWAD 的標註/凍結欄位應視為未核實。
2. prior_art_cross_layer_zoom 把 TunCLIP 標為「TFA/TTA adaptation、multi-scale feature infiltration、無法評估機制」。我取得的摘要並未提 TFA/TTA，而是寫 AAFI（空間注意力 mask＋注入 learnable tokens）、H-LASD（在多層特徵上對估計的正常基線建模殘差偏離）、ASE；其中 H-LASD 與「層殘差」字面相關，被低估。仍是僅摘要，無法判斷機制。
3. prior_art_cross_layer_zoom 把 Qiu et al. 列為 UNKNOWN（未取得）。本次已取得全文：CLIP ViT-L/14@336、blocks 6/12/18/24，輔助資料 + GT mask（Focal+Dice）監督，映射的是視覺→文字空間，無跨層預測，與 A–D 無機制重疊。
4. prior_art_cross_layer_zoom 稱 AnomalyCLIP「以 intermediate-layer maps 相加（Sec.3 已讀）」。原文腳註 1 的說法是程式實作只用頂層特徵圖、但可整合中間層；官方 repo 的 train.py/test.py 預設 features_list=[6,12,18,24] 並傳入 encode_image。論文文字與官方程式不一致，引用時兩者都要標。
5. L2BT 的 arXiv 題名在 v3 前為「Looking for Tiny Defects via Forward-Backward Feature Transfer」（v1/v2，2024-07），v3（2025-06-26）改為「Learning to Be a Transformer to Pinpoint Anomalies」；先前報告只用新題名，未註記，舊題名檢索會漏。先前報告「IEEE Access 2025、vol.13」與 Crossref 一致。另補：預設層對 j=8,k=12（DINOv2 ViT-B/14）、其後向 Student 即 Final→中層，這是與候選 A 重疊的關鍵事實，先前報告只寫「selected layers」。
6. FATE：先前報告「v1 2026-11-05、v1/v2 題名不同」與 arXiv 一致（v2 2026-11-08）。補充一個細節：先前稱「異常 mask 只用於診斷」大致正確，但前景 prior 另以 SAM-2 pseudo-mask 訓練（非異常標註）；並且 backward-only 僅降 0.28pp、forward-only 降 2.39pp——代表「深層→中層」方向恰是主要訊號，對 A 的重疊更大。
7. AnomalyDINO：先前稱「單一最後層」。論文文字確實避免選層，官方程式預設也是最後 block（layers=None），但目前 repo 已提供可選 layers 參數；引用時不宜寫成「不支援多層」。
8. 先前 AUDIT_D 稱 ITF-TAD 用「PatchCore（WideResNet-50）」——經我核對全文片段為 Anomalib PatchCore + Wide ResNet-50-2（解析度 256），此點正確，無需更正。

## 6. 限制與偏離（請連同結論一起讀）

1. AWAD 與 TunCLIP 僅取得摘要：mdpi.com 全文對程式請求回 HTTP 403（已申請並獲准存取網域，但伺服器本身拒絕；未使用任何替代鏡像或偽裝 UA），IEEE 全文為封閉存取。因此這兩篇的 12 欄多數為「未明示」。
2. IDIF（AAAI 2025）僅取得搜尋片段：AAAI 伺服器回 HTTP 520、OpenReview 回 403，未達摘要以上；其欄位不得視為已核實。
3. 多數背景論文（WinCLIP、APRIL-GAN、AA-CLIP、AnomalyCLIP、RD4AD、PatchCore、AnomalyDINO、Dinomaly、VisualAD、LogSAD、CFM、DMDD、MVMCAD、ITF-TAD、KAN-AD）僅做針對性段落 grep（凍結、層、損失、標註），未逐頁讀完；標「未核對」的欄位未填推測值。
4. L2BT Table 7（層對消融）的數值為圖像化表格，文字擷取失敗，只引用內文敘述。
5. 候選 D 的 CfC/LNN 在異常偵測的先例（僅搜尋片段）、HVQ-Trans/Logical AD with MIM、Masked feature reconstruction distillation（Springer SIVP 2024）、KACNet（hyperspectral）、DCRDF 等多模態分解相關論文，只見搜尋片段，未納入 12 欄表，也未核實；時序側（ViT4TS 家族）文獻不在本次範圍，僅 ITF-TAD 與 KAN-AD 作背景。
6. 搜尋為有界（約 9 次成功的 web_search＋arXiv/CVF/PMC/Crossref 直連），未使用 OpenAlex；所有「未找到先例」都是 absence-of-evidence，不是不存在證明。

## 7. 對研究設計的含意（僅就文獻而言）

1. 若保留 A，建議把貢獻定義為「正常殘差向量 memory + kNN」相對於 L2BT/FATE 的「殘差範數」，並以後者作為必要的匹配基線（同一 g、同一資料）。
2. B 應以「W 線性時等價於 A 的殘差」為前提設計對照，否則難以證明 shared/private 投影的額外價值。
3. C（KAN）在文獻上空白，但只有在 g 的函數族對殘差品質有可測影響時才有意義；FATE 的 capacity-matched 對照（表 17）可作為實驗設計範本。
4. D 要與 GATE-AD/NFAD 區分，需強調單視窗 1-D 序列與時序域；並先取得 CfC/LNN 在 AD 的第一手文獻。
5. 在取得 TunCLIP 全文前，對「跨層殘差」的新穎性聲明請保留一句：TunCLIP 的 H-LASD 摘要字面與之相關，機制未核實。