# 02 — LITERATURE_NOVELTY_MATRIX：2024–2026 先例對照

日期：2026-11-21。由兩個獨立文獻子代理核實（視覺側、時序／KAN／CfC 側），主審抽查關鍵條目並整合。
完整逐篇 12 欄表與核實來源在附錄：

* `appendix/PRIOR_ART_VISION_SIDE_2026_11_21.md`（26 篇；L2BT、FATE、Qiu、VisualAD、GATE-AD、NFAD、HKT、CFF 為全文或方法節）
* `appendix/PRIOR_ART_TS_KAN_CFC_2026_11_21.md`（約 31 筆；CrossAD、KAN-AD、TimeRCD、PaAno、VETime、CfC/LTC、KAN or MLP 為全文或方法節）

**核實深度的硬限制（隨結論一起保留）：**
1. **AWAD、TunCLIP 只讀到摘要**（MDPI 對程式請求回 403、IEEE 為封閉存取；未使用鏡像或偽裝 UA）。TunCLIP 的 H-LASD 摘要寫「對估計的正常基線、在多層特徵上建模殘差偏離」，字面上是本研究最接近的 CLIP 側先例，但 baseline 如何估計（是否由他層預測）**未明示**。在讀到全文之前，任何「CLIP 上的跨層殘差是新的」說法都必須附上這條保留。
2. IDIF（AAAI 2025）只見搜尋片段；KambaAD、MAET、MFRM、Liquid NN 影片 AD 只見搜尋摘要，未進入判定。
3. 所有「未找到先例」都是有界搜尋的結果（約 9 次 + 若干次 web_search 加 arXiv/CVF/PMLR/Crossref 直連；未用 OpenAlex 引用圖），不是不存在的證明。
4. FATE（arXiv 2611.08140）是 2026-11-05 的預印本，未經同儕審查；v1 標題為「Fault-Guided Cross-Layer Prediction for Unsupervised Anomaly Detection」，v2 改為「FATE: Fault-Aware Transfer Error for Unsupervised Anomaly Detection」。

## 1. 名稱線索核實

| 線索 | 是否存在 | 正式來源 | 核實深度 | 與本研究的關係 |
|---|---|---|---|---|
| CrossAD | 是 | Li et al., NeurIPS 2025；arXiv 2510.12489 | 全文 | 「跨尺度」是**輸入序列的時間池化尺度**（粗→細重構），不是網路層；「cross-window」是訓練期 query library／prototype。與 #73 有關，與本次跨層候選**無直接重疊** |
| AWAD | 是 | Li et al., Applied Sciences 16(21):10499, 2026，DOI 10.3390/app162110499 | **僅摘要** | 摘要中的跨層語意解耦在**文字端**；視覺層→層映射未明示 |
| TunCLIP | 是 | Zhang, Pang, Lu, IEEE TMM 2026，DOI 10.1109/TMM.2026.3684998 | **僅摘要** | H-LASD 的「多層殘差偏離」字面最近；**無法判定** |
| Multi-level CLIP feature learning | 是 | Qiu et al., Complex & Intelligent Systems 2026，DOI 10.1007/s40747-026-02462-6 | 全文 | 映射是視覺→文字空間、用 GT mask 監督；**無跨層預測**，與 A–D 無機制重疊（更正 PR #80 的「未取得」） |
| AA-CLIP | 是 | Ma et al., CVPR 2025；arXiv 2503.06661 | 片段 | 殘差 adapter（結構名稱），不是層殘差訊號；非 normal-only |
| AnomalyCLIP | 是 | Zhou et al., ICLR 2024；arXiv 2310.18961 | 片段＋官方程式 | 多層圖相加；論文腳註說只用頂層，官方程式預設 [6,12,18,24]（兩者不一致，引用時都要標） |
| KAN-AD | 是 | Zhou et al., ICML 2025（PMLR v267）；arXiv 2411.00278 | 全文＋程式 | Fourier 基底的時間點預測；**釋出程式並未使用 KAN 層**（固定 cos 特徵＋Conv1d）；與跨層映射無關 |
| CfC | 是 | Hasani et al., Nature Machine Intelligence 2022，DOI 10.1038/s42256-022-00556-7 | 期刊摘要＋arXiv v2 全文 | 優勢在速度（免 ODE solver）與不規則取樣；等距序列上無決定性優勢 |
| LTC | 是 | Hasani et al., AAAI 2021；arXiv 2006.04439 | 全文 | 同上 |
| 跨層 feature prediction | 是 | **L2BT**（Costanzino et al., IEEE Access 13, 2025，DOI 10.1109/ACCESS.2025.3582900；arXiv 2407.04092，v1/v2 原題「Looking for Tiny Defects via Forward-Backward Feature Transfer」）；**FATE**（arXiv 2611.08140） | 全文 | **候選 A/B 的機制層直接先例**（見 §3） |
| 跨層 feature distillation | 是 | RD4AD（CVPR 2022）、HKT（J. Imaging 11(4):102, 2025）、CFF（Sensors 26(7), 2026） | 片段／全文 | 師生跨網路蒸餾或一致性正則，不是同一 backbone 的層→層預測殘差 |
| Conditional normality／contextual | 是 | TimeRCD（ICML 2026，PMLR v306 lan26b）、PaAno（ICLR 2026；arXiv 2602.01359）、Anlu（arXiv 2610.06180） | 全文 | 原始值 patch 上的情境相對差異；與 D 的「patch 對 context」概念相鄰 |
| Masked temporal feature modeling | 是 | DADA（ICLR 2025）、TimeRCD（含 masked 重構輔助損失）、TimeRadar、LEARN-TS；TFMAE（ICDE 2024，僅摘要） | 全文／片段 | 原始值或預訓練語言模型特徵；非凍結 CLIP 折線圖 token |
| Cross-layer feature residual | 是 | L2BT、FATE；同層版 NFAD（arXiv 2608.29112）、ProCon（arXiv 2607.04894，對記憶鄰居的投影殘差） | 全文 | 見 §3 |

## 2. 關鍵先例的 12 欄摘要（全文核實者）

| 論文 | Backbone | Frozen | 異常標籤 | Normal-only | 層 | 跨層轉換 | 學正常層間關係 | 層殘差 | TSAD | 短/局部改善 | 與本研究最實質差異 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **L2BT** 2025 | DINOv2 ViT-B/14 | 教師凍結；兩個 3 層 MLP student | 否 | 是 | 預設 j=8、k=12；附錄比較多組層對 | **是，雙向**；後向 S_B：12→8（＝Final→中層） | 是 | 是：‖f−f̂‖₂，兩向相乘；**只用殘差範數** | 否 | 針對微小瑕疵（defect-size 指標） | 只差在：殘差向量記憶＋kNN、CLIP、渲染時序 |
| **FATE** 2026（預印本） | DINOv2 ViT-L/14 reg（另 ViT-B、RADIO-B） | 骨幹凍結；8 個 3 層 MLP＋可學捷徑 α·f_s | 預測器訓練不用；層角色診斷用過一次測試 mask（不入推論） | 是 | 來源 1 與 21–23 → 目標 7、14 | **是**：backward {21,22,23}→{7,14} | 是 | 是：1−cos，hardest-5% token 損失；**backward-only 只比全集低 0.28pp**，forward-only 低 2.39pp | 否 | 動機是「深層缺局部細節」，未單獨評估短/小異常 | 同上；「深→中」恰是其主要訊號來源 |
| PaDiM 2020（背景，前輪已讀，本輪未重核） | CNN 多層 | 凍結 | 否 | 是 | 多層 concat | 隱含（聯合高斯） | 是（共變異數） | Schur 補分解即條件創新項 | 否 | — | 線性高斯的跨層條件殘差是聯合 Mahalanobis 的一部分 |
| NFAD 2026 | DINOv3 ViT-B 教師、MAE 學生 | 教師凍結 | 否 | 是（需擾動資料） | {2,4,6,8} | 否（同層重建） | 否 | 是（同層）；投影移除 nuisance 子空間 | 否 | 以保留局部證據為目標 | 同層＋子空間移除＝候選 B 的「同層」版本 |
| ProCon 2026 | DINOv2 ViT-B/14 | 是（training-free） | 否 | 是 | {−3,−6,−8,−9} 逐層 memory | 否 | 否 | 層內：對記憶鄰居的投影殘差 | 否 | — | 殘差對象是記憶鄰居，不是他層預測 |
| GATE-AD 2026 | DINOv3/v2（最後 8 層平均） | 凍結；GAT 訓練 | 否 | 是（few-shot） | 平均成單一表徵 | 否 | 否（學空間鄰域關係） | masked token 重建誤差 | 否 | — | 2-D 空間鄰域 masked 預測，近似候選 D 的「patch 對 context」 |
| VETime 2026（預印本） | 凍結 MAE ViT-B | 凍結；PTA 自注意力訓練 | 合成異常預訓練、監督 | 否 | — | 否 | 否 | 否 | **是** | 點異常為主 | 凍結視覺 token 之上接時間依賴模型＝候選 D 最近的 TS 側結構 |
| PaAno 2026 | 自訓 1D-CNN | — | 否 | 是 | — | 否 | 否 | 否 | 是 | — | patch 時間連續性 pretext＋memory；原始值 |
| TimeRCD 2026 | 自訓 Transformer | — | 合成異常 BCE | 否 | — | 否 | 否 | 否 | 是 | 自述點異常持平、增益在 contextual | patch 對 context 的相對差異 |
| CrossAD 2025 | 自訓 | — | 否 | 是 | — | 否（跨的是時間尺度） | 否 | 否（重構誤差） | 是 | ablation 未分層 | 與跨層無關 |
| KAN-AD 2025 | Fourier 基底＋Conv1d | — | 訓練集含異常（TODS） | 非嚴格 | — | 否 | 否 | 否 | 是 | — | KAN 名稱與實作不符 |
| KAN or MLP（2024，技術報告） | — | — | — | — | — | — | — | — | — | — | 等參數/FLOPs 下，除符號公式擬合外 MLP 通常較佳 |
| CfC 2022 | RNN cell | — | — | — | — | — | — | — | — | — | 等距 bit-stream XOR：多種 RNN 與所有 CfC 皆 100%；IMDB：純 CfC 85.9 < LSTM 87.3、GRU 86.2 |

## 3. 各候選最接近的三篇先例

### A — Cross-layer Conditional Residual（g: Final→B6，殘差記憶 kNN）

| # | 先例 | 重疊 | 差異 |
|---|---|---|---|
| 1 | **FATE**（arXiv 2611.08140） | 凍結 ViT、normal-only、**深層→中層**逐 token MLP（含線性捷徑，Ridge/線性是其特例）、1−cos 殘差當異常訊號；且 backward-only 幾乎等於全集 | 殘差只取大小並平均成圖；無殘差向量記憶、無 kNN；DINOv2 影像 AD |
| 2 | **L2BT**（IEEE Access 2025） | 後向 student 12→8 即 Final→中層；MLP；殘差範數計分；normal-only | 同上；逐 patch 獨立；影像 AD |
| 3 | PaDiM（聯合高斯，Schur 補） | 線性高斯下「中層 \| 深層」的條件殘差是聯合 Mahalanobis 的一個分解項 | 不做有向預測、不單獨用殘差 |

**判定：機制層 `PRIOR_ART_SUBSUMED`。** 兩位子代理獨立得到相同結論：「normal-only、凍結 ViT、深→中層預測、以殘差為異常訊號」已被 L2BT 與 FATE 涵蓋。
剩下未見先例的只有三件事：(i) 對殘差**向量**建正常記憶並做 OEWK kNN；(ii) CLIP＋折線圖渲染；(iii) 時序異常偵測。
(ii)(iii) 是域遷移；(i) 是讀出換法。依任務書「不能只因名稱不同就判定新穎」，三者都不足以構成方法層級新穎性。

### B — Shared／Private 分解

| # | 先例 | 重疊 | 差異 |
|---|---|---|---|
| 1 | L2BT／FATE | W 線性、P6/PF 為恆等或固定投影時，U_private = U − WV 與 A 的線性迴歸殘差**代數上相同**（主審推演，論文未明述）；FATE 的捷徑 α·f_s 就是線性 shared 部分 | 不學投影頭、不稱 shared/private |
| 2 | DisenMamba（KDD 2026；arXiv 2607.22829，非精讀） | shared／private 分離＋cross-covariance 去相關＋normal-only 重構，用於（網路流量）時序異常偵測 | 分離對象是多視角掃描分支，不是淺/深層 |
| 3 | NFAD（arXiv 2608.29112） | 從特徵中投影移除一個學得的線性子空間，用剩下部分計分 | 子空間來自擾動響應、同層 |

**判定：`PRIOR_ART_SUBSUMED`**（線性情形與 A 同型、A 已被涵蓋）；學得投影的版本則被 DisenMamba 的「分解」部分與 NFAD 的「子空間移除」部分覆蓋，且本 repo 的 M-G1／Paper11-C 已在真實資料上測過同層幾何變換（置中、whitening），結果族群相依、INCONCLUSIVE。

### C — KAN 作 g

| # | 先例 | 重疊 | 差異 |
|---|---|---|---|
| 1 | L2BT／FATE | g 的位置、輸入輸出與損失完全相同；KAN 只替換函數族 | 兩篇都用 MLP |
| 2 | KAN or MLP: A Fairer Comparison（arXiv 2407.16674） | 直接評估「KAN 取代 MLP」：等參數/FLOPs 下 MLP 通常較佳 | 非異常偵測 |
| 3 | KAN-AD（ICML 2025） | KAN 概念用於 TSAD、以預測殘差計分 | 原始值時間點預測；釋出程式不是 KAN 層 |

**判定：未找到同一設定的先例，但沒有研究理由（`NO_GO`，見 04、05）。** 額外證據：2026 年表格資料研究報告 KAN 參數 2.8–16 倍、延遲 1.2–1.5 倍、準確度優勢不穩定；KAN 作者自述常比 MLP 慢約 10 倍（經 PowerMLP 轉述）。

### D — 窗內 15 欄序列模型（CfC/LNN/GRU/1D-CNN）

| # | 先例 | 重疊 | 差異 |
|---|---|---|---|
| 1 | VETime（arXiv 2602.16681） | 凍結視覺 token 反折疊到時間軸，再接 learnable PE＋self-attention 建 patch 間依賴，TSAD | 合成異常監督預訓練；MAE 不是 CLIP；非 masked feature prediction |
| 2 | GATE-AD（arXiv 2603.15300） | 凍結 ViT 特徵上的 masked token 預測，前提是正常 patch 可由鄰域預測；normal-only | 2-D 空間圖；影像域 |
| 3 | PaAno（ICLR 2026）／TimeRCD（ICML 2026） | normal-only patch 時間關係＋memory（PaAno）；patch 對 context 的相對差異＋masked 重構輔助損失（TimeRCD） | 原始值 patch，不是凍結 CLIP token |

**判定：完整組合未見先例，但每個元件都有直接鄰居；CfC 的主張條件（不規則取樣、連續時間、速度）在 15 步等距序列上不成立（`NO_GO`）。**

## 4. 對先前 repo 文獻審查的更正（兩位子代理共 17 條，擇要）

1. AWAD：PR #76 `LITERATURE_REVIEW.md` 稱已讀 methods 與 training protocol，PR #80 稱僅摘要；本輪也只取得摘要。**AWAD 的標註/凍結欄位應視為未核實。**
2. TunCLIP：PR #80 描述為「TFA/TTA adaptation」；摘要實際是 AAFI、H-LASD、ASE，其中 H-LASD（多層殘差偏離）與本研究字面相關，**先前被低估**。
3. Qiu et al.：PR #80 標「未取得」；本輪已讀全文，與 A–D 無機制重疊。
4. AnomalyCLIP：論文腳註（只用頂層）與官方程式預設（[6,12,18,24]）不一致。
5. L2BT：先前只寫「selected layers」；關鍵事實是預設 j=8、k=12，其後向 student 正是 Final→中層。另需註記舊題名。
6. FATE：backward-only 只降 0.28pp，「深→中」是主要訊號，與 A 的重疊比先前描述更大；前景先驗用 SAM-2 pseudo-mask（非異常標註）訓練。
7. CrossAD：先前矩陣標 SNIPPET 層級；本輪全文確認「跨尺度」是輸入時間池化尺度，不是網路層。
8. TimeRCD：確認為 ICML 2026（PMLR v306 lan26b, pp.62494–62529），且含 masked 重構輔助損失。
9. ITF-TAD：影像是 CWT scalogram，不是折線圖。

## 5. 本研究在文獻中還剩下什麼

| 可主張的部分 | 性質 | 強度 |
|---|---|---|
| 把 L2BT/FATE 式跨層殘差遷移到「凍結 CLIP＋折線圖＋時序」 | 域遷移 | 弱：不構成方法新穎性 |
| 殘差向量記憶＋OEWK kNN 讀出 | 讀出換法 | 弱：CLP-0 在短事件上無增量 |
| **在渲染時序上，分開量測「跨層可解碼性」與「異常可分性」，並說明兩者為何不一致** | 分析型貢獻 | 中：需要 CLP-1 在真實資料上補齊，且必須與 E-READ、E-CAUSE 帳目整合 |
