# LIT_A：視覺式 / foundation-model TSAD 文獻盤點（2024–2026）

> Literature Research Agent A。檢索日：2026-11-10。所有數字皆取自我實際下載並以 pypdf 抽字閱讀的 arXiv PDF（本地 `pp/<id>.pdf`），或 web_search 結果；未讀到者標 `NOT_VERIFIED`。「我沒找到」不等於「沒有人做過」。

## 0. 範圍縮減與偏離（deviations，請先讀）

1. **閱讀深度低於任務要求。** 任務要求「25+ 篇 FULL/PARTIAL」。我下載並抽字了 54 份 PDF，但沒有任何一篇逐頁讀完；方法是 pypdf 抽字 + 關鍵字視窗（abstract、method、ablation、limitation、conclusion）。只有 VLM4TS（2506.06836）達到 FULL（主文方法、實驗、消融、限制、附錄設定都讀過；附錄多數表格未讀）。
2. 其餘標 `PARTIAL` 者，下表再分 **P+**（讀過 abstract 加方法/結果/消融至少兩類段落）與 **P−**（abstract 加一兩段）。**P+ 約 15 篇、P− 約 15 篇**，因此「25+ 篇達 PARTIAL 以上」只在寬鬆定義下成立；嚴格定義下沒達標。
3. **未讀圖表。** 抽字不含圖；凡結論來自圖的，一律未讀。PDF 表格是抽字結果，引用前請對照原 PDF。
4. **Chronos / TimesFM / Moirai / MOMENT 只讀到 abstract（或 intro）**，沒有讀其異常偵測相關實驗；它們在 AD 的表現我只引用 2601.00446 的表（該文自行以 forecasting error 當異常分數）。
5. **TSB-AD（NeurIPS 2024 D&B）全文未讀**，只讀到 web_search 回傳的片段（slides、GitHub README、PDF 片段）。VUS 原論文（Paparrizos 等）未讀。標 `NOT_VERIFIED`。
6. 沒有使用 alphaXiv / Exa 連接器（本次未探測是否存在）；檢索僅用 arXiv API（約 60 個查詢）與一次 web_search。arXiv 查詢有關鍵字語法限制，部分查詢（例如「rendering resolution」「wide canvas」）無命中，**不代表文獻不存在**。
7. 未使用付費外部模型 API、遠端算力、GitHub 寫入。未對任何標註資料做運算；本報告沒有新實驗數字。
8. repo 筆記在我完成自己的檢索後才讀（見 §6）。

---

## 1. Prior-art 矩陣

深度：FULL／P+／P−／ABS（僅 abstract 或標題驗證）。「code」欄只記論文文字中出現的連結，沒出現者寫「文中未見」。

### 1A. 視覺式 TSAD 與 TS→image

| # | 論文（年） | id | 深度 | 機制（我讀到的） | 假設 | 限制（作者所述或我從表中看到） | code |
|---|---|---|---|---|---|---|---|
| 1 | VLM4TS / ViT4TS，He+（2025；AAAI 2026） | 2506.06836 | FULL | 單變量序列→滑窗（Lw=影像寬，stride=⌊Lw/4⌋，實作 224×224、step 56）→乾淨折線圖→CLIP ViT-B/16 penultimate patch 特徵→平均池化 k∈{2,3} 做多尺度→對其他 window 的 patch 做 `S[p]=median_j min_r (1-cos)`（主實驗用 median-reference 變體 `V[r]=median_j L_j[r]`）→多尺度調和平均→EWMA 平滑，μ+kσ 閾值取區間→（Stage 2）GPT-4o 驗證 | 異常稀有，其他 window 提供正常參考；固定 y 軸範圍 | 限制段只提 prompt 簡單、僅單變量。評估是 Orion 的 contextual F1（重疊式事件）+EWMA，F1-max 掃 k；無 VUS-PR、未引用 TSB-AD / PatchCore / MuSc / Matrix Profile / Keogh（我 grep 全文 0 次命中）。Table 1：ViT4TS Yahoo-A3 0.614 → VLM4TS 0.497，A4 0.565 → 0.474（Stage 2 在密集合成異常下反而更差）；平均 0.612→0.659。 | github.com/ZLHe0/VLM4TS |
| 2 | ITF-TAD，（2024） | 2408.14756 | P+ | 小波 scalogram→隨機映射壓成單一表示（要求 scalogram 稀疏）→R/G 放能量、B 放頻率索引（frequency encoding）→影像 foundation model + PatchCore | 有正常訓練段（PatchCore 記憶庫）；scalogram 稀疏 | 文中明言稀疏假設不成立時聚合失效；使用 best-F1 閾值，並採 point adjustment（作者辯稱 PA 在此類標註下合理）；資料集 UCR/PSM/SMAP/MSL/SMD | 文中未見 |
| 3 | PRISM，Smendowski+（2026） | 2608.03926 | P+ | 多變量 TS→多通道影像的 meta-workflow；提出通道化方案 MSM（統計式）；ImageNet 預訓練 ResNet-AE 等；>7000 次實驗，14 個 TSB-AD 多變量資料集，VUS-PR | 有訓練資料；影像由 TS2I 轉換 | frozen encoder 保留 fine-tuned 的 92%；作者列為未來工作：研究影像解析度對偵測的影響（即解析度尚未被它研究）；僅多變量 | github.com/Smendowski/PRISM |
| 4 | KALEIDO，（2026） | 2610.04786 | P− | **預測**任務：偵測主要週期→多種 fold 幾何→同一凍結 MAE inpaint→凸組合 gate（僅用驗證集）→只訓練 LayerNorm（0.05%）降 MSE 13%；frozen 降 6.6% | 週期可偵測 | 不是異常偵測；證明「渲染幾何是可控設計軸」與「LN-only 適配」在 forecasting 可行 | 文中未見 |
| 5 | VETime，（2026） | 2602.16681 | P+ | 季節-趨勢分解→adaptive folding→224×224×3 影像→凍結 MAE ViT-B；以反折 folding 把視覺 patch 對齊回 1D 時間 token（PTA）；與 TimeRCD 式 1D 分支做 dual cross-attention；anomaly window contrastive learning；source 域只用合成異常訓練（附錄文字顯示 LoRA 用於載入 Time-RCD 權重的 1D 分支；視覺 MAE 凍結——此對應為我的讀法，未逐段核對） | 可估週期；合成預訓練可遷移 | 限制：依賴分解，對高頻噪聲敏感；高維受限。Table 3：VLM4TS 在 Standard-F1/VUS-PR 遠低於 VETime，但**點異常的 VUS-PR 上 VETime 59.33 < TimeRCD 61.85**；批評 VLM4TS「時間對齊弱、定位粗」。報 Affiliation-F1（見 #35 對此指標的疑慮） | 文中未見 |
| 6 | ViTs，（2025；WWW 2026） | 2510.04710 | P+ | 把任意長度序列按比例縮放座標軸成固定大小影像（不改值，只縮放 index 軸，作者強調不同於降採樣）；VLM 三階段訓練（SFT 知識注入、AD 強化、RL 推理精煉）；演化演算法生成圖文對 | 需要 VLM 訓練資料 | RL 約帶來 10% 提升；window/resize 倍率人工設定；是訓練式 VLM，非 frozen encoder | anonymous.4open.science/r/ViTs-C484（匿名） |
| 7 | TAMA，（2024） | 2411.02465 | P− | TS→圖→LMM few-shot in-context，輸出區間與語意說明 | 付費 LMM API | 以 abstract + intro 為主 | 文中僅見 TranAD 連結，TAMA 本身未見 |
| 8 | VisualTimeAnomaly / TSAD-Agents，（2025；WWW 2026） | 2502.17812 | P+ | 基準：point/range/variate-wise 異常上 MLLM zero-shot；發現 MLLM 擅長粗粒度、傳統方法擅長細粒度；文字→影像常大降（表中某些模型 text 98→vision 0） | — | MLLM 在細粒度異常弱；結論含「MLLM 與傳統方法互補」 | github.com/mllm-ts/VisualTimeAnomaly |
| 9 | Can LLMs Understand TS Anomalies?（2024/25） | 2410.05440 | P− | 假設檢定式實驗；發現 LLM 看影像比看文字好；顯式推理不增益；與重複/算術偏誤無關 | — | 作者結論：沒有證據顯示 LLM 懂非平凡異常 | github.com/rose-stl-lab/anomllm |
| 10 | VisAnomReasoner / VisAnomBench，（2026） | 2605.30344 | P+ | 用多 VLM 生成解釋、以 reward 篩選，parameter-efficient 微調 VLM；也在 TSB-AD-U 上評估 | 需要含解釋的訓練資料 | Table 6 渲染敏感度（基線 F1 73.94）：1000×350 +4.85、500×175 −0.38、放大脈絡 20% +7.93、y 範圍 2× +0.32（僅微調後 VLM，非 frozen encoder） | 文中未見 |
| 11 | MLLM4TS，（2025） | 2510.07513 | P− | 各通道水平堆疊彩色折線圖→CLIP 視覺編碼器→「temporal-aware visual patch alignment」→與 TS 嵌入融合；TSB-AD-M 以 VUS-PR 評估 | — | 以 abstract + 設定段為主 | 文中未見 |
| 12 | VAN-AD，Chen+（2026） | 2603.26842 | P+ | ImageNet MAE，窗口→224×224（雙線性縮放）；ADMM（用局部統計重校 MAE 重建，免訓練）+ Normalizing Flow Module；9 個資料集，報 AUC/VUS | 需要訓練 NF | 原始 MAE 有 over-generalization 與局部感知不足；窗口大小有敏感度圖 | github.com/PenyChen/VAN-AD |
| 13 | VisionTS，（2024；ICML 2025） | 2408.17253 | P+ | 預測=影像重建：週期折成 2D、雙線性縮放到影像、MAE inpaint | 週期性 | 作者限制：無法建模多變量交互與機率預測；翻轉實驗顯示左右/上下方向影響不大 | 文中未見 |
| 14 | VisionTS++，（2025） | 2508.04379 | P+ | 對視覺骨幹持續預訓練；vision-model-based filtering、彩色多變量 subfigure、多分位頭；去 filtering 退步 7%，改灰階 MSE +12% | — | 作者把 anomaly detection 列為未來工作 | github.com/HALF111/VisionTSpp |
| 15 | Unlocking Pretrained ViTs for TS classification，（2025） | 2506.08641 | ABS | 只在查詢結果看到標題 | — | 未讀 | — |

### 1B. Time-series foundation models 與 AD

| # | 論文（年） | id | 深度 | 機制 | 假設 | 限制／觀察 | code |
|---|---|---|---|---|---|---|---|
| 16 | TimeRCD，Lan+（2025–26 v6） | 2509.21190 | P+ | Relative Context Discrepancy：訓練模型比較 query 與周遭 context，而非靠重建誤差；合成語料含 context-dependent 標籤；固定 context 5000；Transformer encoder + 專用 anomaly head | 合成異常與真實分佈可遷移 | 比較中也含簡單統計 baseline，作者稱「簡單統計仍是有意義的對手」；指標 Affiliation-F1、F1-T、Standard-F1、VUS-PR | 文中未見 |
| 17 | DADA，Shentu+（ICLR 2025） | 2405.15273 | P− | 多領域預訓練；adaptive bottlenecks + dual adversarial decoders，zero-shot | 預訓練涵蓋足夠異常型 | 作者說對漏偵測的異常型可把該型加入預訓練 | github.com/decisionintelligence/DADA |
| 18 | MOMENT，（2024） | 2402.03885 | P− | 遮罩重建預訓練的 TS foundation model；AD 為其五項任務之一 | — | 僅讀 abstract+intro | 文中未見 |
| 19 | Chronos / Chronos-Bolt，（2024） | 2403.07815 | ABS | 量化 token + T5，預測模型 | — | 僅 abstract；AD 數字見 #20 | github.com/amazon-science/chronos-forecasting |
| 20 | TimesFM（2023–24）、Moirai（2024） | 2310.10688、2402.02592 | ABS | 預測型 foundation model | — | 僅 abstract | 文中未見 |
| 21 | TSFM 在 TSB-AD-U 的適配比較（2026） | 2601.00446 | P+ | zero-shot（forecast error 當分數）、全量微調、LoRA/OFT/HRA 的比較 | — | **表對文字的張力**：Table 1 的 SAND VUS-PR 0.353 高於 Table 2 所有 zero-shot TSFM（最高 0.319，Chronos-Bolt-small），LSTMAD AUC-PR 0.332 vs Bolt-small 0.346；文字寫「substantial advantages」是在微調後。PEFT 與全量微調相當 | 文中未見 |
| 22 | TimeRep，（2025） | 2509.12650 | P+ | 取 TSFM **中間層** patch token，建參考集合（core-set 壓縮），異常分數=與參考的距離；UCR Anomaly Archive、Top-1 accuracy | 有正常訓練資料 | 作者採用 Wu&Keogh 的評估論點；與 ViT4TS 的 patch-memory 思路同構，但骨幹是 TS 模型 | 文中未見 |
| 23 | ChronosAD，（2026）；RATFM，（2025）；Conformal-TSFM，（2026） | 2606.01300；2506.02081；2604.20122 | ABS（RATFM P−） | ChronosAD：TSFM 嵌入+BiLSTM/attention；RATFM：檢索增強、可用正常範例做 test-time 適配，並指出標準 deviation 評分的限制；conformal：p-value 分數 | — | 僅 abstract（RATFM 另讀貢獻段） | ChronosAD：github.com/intelligolabs/ChronosAD |

### 1C. 基準、評估與批判

| # | 論文（年） | id | 深度 | 主要內容 | 限制／我的備註 |
|---|---|---|---|---|---|
| 24 | Wu & Keogh（2020–21） | 2009.13807 | P− | 四類缺陷（Yahoo/Numenta/NASA 等）；「one-liner」可解多數樣本；提出 UCR Anomaly Archive | 我只讀 abstract 與 one-liner 論述；VLM4TS 的 11 個資料集正是 NAB/NASA/Yahoo，屬被批評的一類 |
| 25 | TSB-AD，Liu & Paparrizos（NeurIPS 2024 D&B） | 無 arXiv（NOT_VERIFIED 全文） | ABS（web 片段） | 1070 條曲線、40 資料集；宣稱 VUS-PR 最可靠；slides 稱 TSB-AD-U/M 為最大的人工策展集合 | 只讀 neurips.cc slides、GitHub README、PDF 片段 |
| 26 | Quo Vadis, TAD?，Sarfraz+（ICML 2024） | 2405.02678 | P− | 立場文：指標與基準有問題；多數 SOTA 深度模型學到近似線性映射；應以簡單 baseline 對照 | 讀 abstract+結論 |
| 27 | TAB，（2025；VLDB） | 2506.18046 | P− | 29 多變量資料集、1,635 單變量序列；含 LLM-based 與 pre-trained 方法的 leaderboard | 只讀 abstract+結論 |
| 28 | mTSBench，（2025） | 2506.21550 | ABS | 344 條多變量序列、24 偵測器；無單一偵測器全勝；模型選擇仍遠非最佳 | 僅 abstract |
| 29 | MSAD，（VLDB 2023 / 2025 延伸） | 2510.26643 | P− | 以時序分類做偵測器選擇：234 種設定、16 個基礎分類器、>1980 條序列；基準顯示無一方法在所有領域最佳 | 讀 abstract 與 §2.3 |
| 30 | Matrix Profile on TSB-AD（MMPAD），（2026） | 2604.02445 | ABS | MP 系方法在 TSB-AD 的可重現實作（kNN 檢索、後處理移動平均） | 僅 abstract |
| 31 | Did We Actually Fix It?，（2026） | 2607.11969 | ABS | N=1（誠實單次）時六個基準上無替代指標可被隨機偵測器騙過；best-of-N 下 Affiliation-F1 與 ROC 系指標大幅膨脹，PR 系與 PA%K 抗性較強 | 僅 abstract；作者自稱獨立對抗檢驗，未經同行評審（我未驗） |
| 32 | Disjoint or Overlapping?，（2026） | 2606.09874 | ABS | 重建式方法的 inference stride：重疊視窗平均相對提升最高 +28%，且會改變方法排名（TSB-AD） | 僅 abstract；針對重建式模型，非 patch-matching |
| 33 | Kim+ 評估（PA 的問題）、Tatbul+ range P/R、Huet+ affiliation | 2109.05257、1803.03639、2206.13167 | ABS | PA 使隨機分數也可得近乎頂級 F1；range-based P/R；affiliation 局部評估 | 僅 arXiv 摘要 |

### 1D. 視覺 AD：patch 匹配、適配、上採樣、解析度

| # | 論文（年） | id | 深度 | 機制 | 備註 |
|---|---|---|---|---|---|
| 34 | MuSc，（ICLR 2024） | 2401.16753 | P+ | 正常 patch 能在其他無標註影像找到許多相似 patch，異常只找到少數→**互相打分**（MSM）；LNAMD 以多種鄰域大小聚合 patch 特徵（偵測不同尺寸異常）；RsCIN 抑制影像層級誤報 | 限制：測試影像越多，時間與記憶體越大；分子集後 AC 降 <1.1%、AS 降 <0.2%。VLM4TS 未引用 |
| 35 | PatchCore，（2021） | 2106.08265 | P− | patch memory bank + coreset；定位圖雙線性上採樣，再以 σ=4 高斯平滑（作者稱未調參） | 讀到上採樣段 |
| 36 | AnomalyDINO，（2024） | 2405.14529 | P+ | DINOv2 patch-NN，免訓練；同樣雙線性上採樣 + σ=4；輸入解析度可為 14 的倍數 | 批次零樣本表：AnomalyDINO-S 448 → 93.0/89.7、672 → 94.2/90.7（MVTec/VisA 影像 AUROC），MuSc 97.8/92.8；證明解析度改變會動結果（影像域） |
| 37 | WinCLIP（2023）、AnomalyCLIP（2023）、AdaCLIP（2024）、AA-CLIP（2025）、AF-CLIP（2025）、HeadCLIP（2025） | 2303.14814、2310.18961、2407.15795、2503.06661、2507.19949、2505.22259 | ABS（AF-CLIP P−） | WinCLIP：視窗特徵+prompt ensemble；其餘為在輔助異常資料上學 prompt / residual adapter / adapter+多尺度鄰域聚合 / head 權重 | 全部以自然影像工業/醫學缺陷為域；AF-CLIP 有「multi-scale spatial aggregation」 |
| 38 | DRAEM（2021）、AnomalyGPT（2023） | 2108.07610、2308.15366 | ABS | 合成異常 + 判別式訓練；LVLM 工業 AD | 僅 abstract |
| 39 | BoundarySupport（2026）、KeepAD（2026） | 2608.23299、2608.03681 | ABS | 含缺陷影像的「近缺陷正常 patch」可提升 DINOv2 記憶庫（P-AP 73.34→76.95）；防缺陷 token 剪枝 | 僅 abstract；對「記憶庫組成」問題有啟發 |
| 40 | ViTAR（2024）、MSPE（2024）、NaViT（2023） | 2403.18361、2405.18240、2307.06304 | P−／P−／ABS | ViTAR：Adaptive Token Merger + fuzzy positional encoding；MSPE：只換 patch embedding 為多尺寸 kernel（PI-resize），僅需少量訓練；NaViT：sequence packing 任意解析度/長寬比 | 全部在自然影像分類/分割；MSPE 自述未處理 position embedding。**沒有一篇在畫成折線圖的影像上驗證** |
| 41 | FeatUp（2024）、JAFAR（2025）、AnyUp（2025） | 2403.10516、2506.11136、2510.12764 | ABS／P−／P− | 以高解析度引導影像做特徵上採樣；JAFAR 的全域 attention 在 key 數大（≥64×64）時成本高；AnyUp 與編碼器無關、推論時使用 | 引導訊號皆為 RGB 影像；未見以 1D 序列為引導 |

---

## 2. 從已讀文獻直接得到的觀察（不含推測）

1. **所有已讀視覺式 TSAD 論文的評估都各自不同**：VLM4TS 用 contextual F1-max（Orion）；VETime 用 Affiliation-F1/F1-T/Standard-F1/VUS-PR；PRISM 與 MLLM4TS 用 TSB-AD-M 的 VUS-PR；TimeRep 用 UCR Top-1。互相不可直接比較。
2. VLM4TS 的 Stage 1（ViT4TS）本身已是方法主體：Table 3 去掉 patch-level embedding 降 11.94%（平均）、cross-patch 與 column-wise 比較在 Yahoo 分別帶來 18.76% 與 30.54%，ViT-B/32 在 NAB −14.89%、Yahoo −8.99%。這些消融只在 11 個資料集、F1-max 下完成。
3. VETime 的結果顯示：1D 模型在點異常的 VUS-PR 仍可勝過視覺融合（TimeRCD 61.85 vs VETime 59.33），視覺分支的價值主要出現在 context 異常（57.59 vs 44.93）。
4. 在 TSB-AD-U 的一篇比較（2601.00446）中，**簡單的 SAND（VUS-PR 0.353）高於所有 zero-shot TSFM（≤0.319）**；與 Quo Vadis、Wu&Keogh 的方向一致，但這只是單一表，須自行重現。
5. 視覺 AD 側，patch 距離圖→像素的標準做法是雙線性上採樣加固定 σ=4 高斯平滑（PatchCore、AnomalyDINO）。VLM4TS 的對應步驟是 EWMA 平滑與 μ+kσ，沒有討論 patch→timestamp 的對應誤差。
6. 在已讀範圍內，**凍結視覺編碼器 + 對渲染折線圖做自監督/合成異常適配**的 AD 工作我沒找到；最近者：KALEIDO（預測，LN-only）、ViTs（訓練 VLM）、PRISM（訓練 ResNet-AE）、VAN-AD（凍結 MAE + 額外 NF）、VETime（凍結 MAE，融合層以合成資料訓練）。

---

## 3. 開放問題（可用 frozen 或輕量適配的視覺編碼器、在公開單變量基準上測）

每題列最近的 3–5 篇與「精確差異」。「我沒找到」皆指本次檢索範圍。

### Q1　渲染的像素密度與畫布長寬比（每個 time step 多少 pixel；寬畫布 vs 方形 224）
- 最近：VLM4TS（Lw×Lw 方形，1 px/tick）；ViTs 2510.04710（按比例縮放 index 軸，倍率人工設）；VETime 2602.16681（fold 到 224×224；附錄稱 5000 步壓成 196 token）；VisionTS 2408.17253（fold+雙線性縮放）；PRISM 2608.03926（解析度列為未來工作）；ViTAR/MSPE（影像域解析度泛化）；AnomalyDINO（448→672 影響結果）。
- 差異：沒有一篇在**免訓練 patch-matching** 設定下，系統性地變動 px/step、畫布寬高比、patch 對應的 time step 數，並同時報告對點異常與區間異常的影響。ViT-B/32 → B/16 的消融只間接觸及（VLM4TS Fig. 4）。VisAnomReasoner Table 6 是微調後 VLM 的渲染敏感度，不能外推到 frozen encoder。
- 可測：同一編碼器（CLIP/DINOv2）、位置編碼插值或 MSPE/ViTAR 式適配，掃畫布寬度與線寬，看 VUS-PR 與 lag 容忍度。

### Q2　window→point 讀出：stride/重疊、patch→timestamp 對應、上採樣
- 最近：VLM4TS（step=窗口 1/4，EWMA）；2606.09874（重疊 inference 對重建模型最高 +28%）；PatchCore/AnomalyDINO（雙線性+σ=4）；FeatUp/JAFAR/AnyUp（引導式特徵上採樣）；VETime PTA（以 folding 反推時間）。
- 差異：沒有人比較「patch 分數→時間軸」不同讀出（最近鄰、線性、1D 引導、以原序列局部統計引導）對 VUS-PR 與對 contextual F1 的影響；引導式上採樣文獻的引導訊號是 RGB，不是原始 1D 序列。
- 可測：固定 score map，只換讀出；同時報 tolerant（VUS-PR、affiliation）與 intolerant（point-wise F1、AUC-PR）指標。

### Q3　指標容忍度：視覺方法的排名是否隨指標改變
- 最近：TSB-AD（主張 VUS-PR）；2607.11969（best-of-N 下 Affiliation-F1 與 ROC 系膨脹）；Kim+ 2109.05257（PA）；Wu&Keogh；VETime 用 Affiliation-F1。
- 差異：VLM4TS 的 contextual F1-max 與 VETime 的 Affiliation-F1 對**定位偏移**的容忍度各不相同，尚無用同一組 score map 在 TSB-AD-U / UCR 上做 tolerant vs intolerant 並列重評。
- 可測：同一 ViT4TS score map，重評四組指標，看方法間排名反轉。

### Q4　凍結 ViT patch-matching 對上強簡單 baseline 的實際位置
- 最近：Quo Vadis 2405.02678；2601.00446 Table 1/2；2604.02445（MMPAD）；TimeRep 2509.12650；ITF-TAD。
- 差異：已讀視覺式 TSAD 論文大多比 deep/LLM baseline，我沒看到在 TSB-AD-U VUS-PR 上與 SAND、Sub-PCA、Matrix Profile 並列的 ViT4TS 式結果（VisAnomReasoner 在 TSB-AD-U 報 precision/F1，我未見 VUS-PR）。
- 可測：UCR + TSB-AD-U，以 ViT4TS 分數對 SAND / Sub-PCA / MP。

### Q5　編碼器與層的選擇（CLIP vs DINOv2 vs MAE vs SigLIP；中間層）
- 最近：VLM4TS（只換 CLIP 家族尺寸）；VAN-AD（MAE）；VETime（MAE，並有骨幹比較表，但屬訓練式融合）；AnomalyDINO；MuSc（取中間層）；TimeRep（TSFM 中間層 + core-set）。
- 差異：沒有人在**同一免訓練 patch-matching 流程**下比較不同預訓練目標與層對渲染折線圖的效果。
- 可測：固定渲染與讀出，掃編碼器×層。

### Q6　輕量適配渲染圖（LN-only、LoRA、residual adapter、合成異常自監督）
- 最近：KALEIDO（LN-only，預測）；AA-CLIP / AF-CLIP / AdaCLIP / HeadCLIP（自然影像 adapter / prompt）；DRAEM（合成異常）；ViTs（SFT+RL）；PRISM（凍結 vs 微調 92%）。
- 差異：沒找到以 CutPaste/DRAEM 式 1D 合成異常（或自監督）適配**凍結 CLIP/DINO 在折線圖上**以提升 patch 判別度，並在單變量基準評估的工作。
- 可測：僅用被測序列自身的合成擾動（避免標註），比較 frozen / LN-only / LoRA。

### Q7　參考集合的組成與污染（median vs all-pairs vs k-th NN；重複異常）
- 最近：VLM4TS 附錄（all-pairs F1-max 較高但耗記憶體）；MuSc（RsCIN；子集化）；BoundarySupport 2608.23299（近缺陷正常 patch 的價值）；Keogh 系 discord 方法（repo 筆記指出，我未獨立閱讀）。
- 差異：在時序中異常重複或佔比高（如 Yahoo A3/A4 密集合成）時參考集合被污染的影響，未見針對 ViT4TS 類方法的單獨分析。

### Q8　時間尺度：patch 空間池化 vs 以多個窗口長度重新渲染
- 最近：ViT4TS（池化 2×2、3×3）；MuSc LNAMD、AF-CLIP（多尺度鄰域聚合）；ViTs（縮放 index 軸）；KALEIDO、VETime（多 fold 幾何）。
- 差異：池化改變的是特徵感受野，重新渲染改變的是每個 patch 覆蓋的實際時間跨度，兩者在 frozen encoder 下是否等價未見比較。

### Q9　分數層 1D–2D 融合
- 最近：VETime（特徵層、訓練式）；MSAD 與 mTSBench（偵測器選擇/集成）；2503.21833（LLM 精煉，repo 筆記，我未讀）。
- 差異：免訓練的分數層融合（視覺分數 + SAND/MP 等）我沒找到直接先例；這是「本次沒找到」。

---

## 4. PRIOR_ART_SUBSUMED（看似新穎，實為既有）

| 想法 | 已被涵蓋於 | 精確對應 |
|---|---|---|
| 跨 window 的 patch 互相打分（正常 patch 在他處找得到相似者） | MuSc 2401.16753（影像）；ViT4TS 2506.06836（時序） | MSM ≈ cross-patch + median；新意最多只剩「CLIP + 折線圖」這個設定 |
| 對 patch 特徵做多尺度鄰域平均 | ViT4TS 池化 k=2,3；MuSc LNAMD；AF-CLIP 多尺度聚合；WinCLIP 視窗特徵 | 相同操作 |
| TSFM/視覺特徵的 patch 記憶庫 + 距離分數 | TimeRep 2509.12650（TSFM 中間層 + core-set）；ITF-TAD 2408.14756（PatchCore 於 scalogram） | 已用於時序，只是骨幹或影像表示不同 |
| 免訓練的影像 foundation model TSAD | ITF-TAD 2408.14756 | 已有，但影像是 CWT scalogram |
| 渲染多種 fold 幾何並融合，使用凍結視覺骨幹 | KALEIDO 2610.04786（預測）；VETime 2602.16681（AD，自適應 folding）；VisionTS 2408.17253 | 在 AD 的「多幾何」僅 VETime，且為單一 fold 尺度、訓練式融合（此句來自 repo 筆記並與我讀到的 TIC/PTA 描述相符，但我未核對 ACF 估週期的細節） |
| 把長序列縮放成固定影像以避開 context 限制 | ViTs 2510.04710；VisionTS（resize） | 已有，但 ViTs 為訓練式 VLM |
| 視覺 patch 對回時間軸 | VETime PTA；MLLM4TS（temporal-aware visual patch alignment） | 已有（訓練式） |
| 凍結 ImageNet 編碼器在 TS 影像上可保留大部分微調效果 | PRISM 2608.03926（92%） | 已有（多變量、訓練 AE） |
| 只訓練 LayerNorm 適配視覺骨幹於時序 | KALEIDO 2610.04786 | 已有（預測，非 AD） |
| 影像比文字更適合 LLM 看時序異常 | 2410.05440 | 已有 |
| 重疊 inference 視窗提升 | 2606.09874 | 已有（重建式模型） |
| PA 會高估、需要容忍型指標 | Kim+ 2109.05257、VUS（TSB-AD）、2607.11969 | 已有 |
| 簡單 baseline 與基準缺陷 | Wu&Keogh、Quo Vadis、TSB-AD、2601.00446 表 | 已有 |
| 視覺 AD 端的雙線性上採樣+σ=4 | PatchCore、AnomalyDINO | 標準做法 |

---

## 5. NOT_VERIFIED 清單

1. TSB-AD 全文（NeurIPS 2024）內容、VUS-PR「最可靠」之實驗依據：只讀片段。
2. VUS 原論文（Paparrizos+ 2022）。
3. Chronos / TimesFM / Moirai / MOMENT 的 AD 能力：只讀 abstract 或 intro；AD 數字僅來自 2601.00446。
4. VETime 的 ACF 週期估計、「0.5B 合成點」預訓練規模（repo 筆記的說法）：我讀到分解、folding、合成預訓練，但未核對這兩個細節。
5. 2503.21833（LLM 精煉偵測器）：僅下載，未閱讀；repo 筆記中的「delete-only 有先例」我未獨立驗證。
6. 2506.08641、DRAEM、AnomalyGPT、KeepAD、BoundarySupport、mTSBench、MMPAD、2607.11969、2606.09874、Kim/Tatbul/Huet：僅 abstract。
7. 任何圖（例如 VLM4TS 的 Figure 4 backbone 趨勢）：未讀。
8. 發表場域：VLM4TS 論文首頁標示 Copyright 2026 AAAI（我讀到）；VETime「NeurIPS 2026」、KALEIDO「workshop」、ViTs/MLLM-TSAD 的 WWW 2026：以論文頁首或 repo 筆記為準，未向官方核對。
9. 2607.11969 為作者自稱的獨立對抗檢驗，未見同行評審；其結論我未重現。
10. 「沒找到」類陳述（Q1、Q2、Q4、Q6、Q9）：僅基於約 60 個 arXiv 關鍵字查詢，arXiv 檢索對複合詞不穩，且未涵蓋會議論文集、OpenReview、Semantic Scholar。

---

## 6. 與 repo 既有筆記的比對（在完成自己的檢索後才讀）

讀了 `research/paper/appendix/prior_art_positioning.md` 與 `research/vlm4ts_o1_temporal_scale/o1_prior_art_window_scale.md`（未讀 `vlm4ts_landscape_notes.md` 全文，只確認其存在與主題）。

**一致（我獨立核對）：**
- VLM4TS 全文未引用 MuSc、PatchCore、TSB-AD、VUS、Matrix Profile、Keogh（我 grep 皆 0 次）。
- ViT4TS A3 0.614→0.497、A4 0.565→0.474、平均 0.612→0.659（Table 1 抽字核對一致）。
- 池化核 2×2、3×3；median-reference 為主、all-pairs 在附錄較佳；GPT-4o 為 Stage 2。

**需注意的差異／細節：**
1. 筆記寫 window 240、stride 60 為 repo 設定；VLM4TS 論文原設定是 224×224、step 56（附錄）。兩者不同，比較時應註明（repo 用 ViT-B-16-plus-240 屬刻意改動，不是論文設定）。
2. 筆記把「VETime 單一尺度」當成與 O1 的差異；我讀到 VETime 的 Table 13 有跨骨幹/尺度評估，但那是骨幹尺度，不是時間跨度尺度，此點與筆記不衝突，但「單一尺度」的說法需限定為「單一 fold 週期」。
3. **筆記遺漏而我找到者**（以 repo 檢索該 id/名稱無命中為準）：TimeRep 2509.12650（TSFM 中間層 patch 記憶庫，與 ViT4TS 最同構的時序先例）；Quo Vadis 2405.02678；Can LLMs Understand TS Anomalies 2410.05440；TAB 2506.18046 與 mTSBench 2506.21550；FeatUp/JAFAR/AnyUp（引導式特徵上採樣，對讀出問題有關）；DRAEM。2601.00446 與 2607.11969 在 repo 中僅各出現在 1 個檔案。
4. 筆記提到 ViTAR、MSPE 各僅 1 檔；我讀到它們在自然影像上的機制，但沒有任何一篇驗證於折線圖。

---

## 7. 檢索紀錄（可重做）

- arXiv API（export.arxiv.org）關鍵詞：time series anomaly + vision-language / CLIP / image / plot / rendering / resolution；VisionTS；ViTAR；MSPE；TSFM + anomaly；TSB-AD；benchmark flawed；model selection；VUS-PR；feature upsampling；zero-shot anomaly CLIP adapter；MuSc；AnomalyDINO；DRAEM 等（共約 60 個查詢，含重複的放寬查詢）。
- web_search：1 次（TSB-AD / VUS-PR）。
- 全文：arxiv.org/pdf/<id>，共 54 份，pypdf 抽字。
