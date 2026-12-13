# S7_P4｜P4-ROUTE 新意地圖（novelty map）

寫於 2026-12-14。對象：`stage7/PREREG_S7_P4.md`（v1＋P4-A1／A2／A3）、issue #115。
**狀態**：P4 仍在等 P2（`f570e80`：`P4_WAITING_P2`、`PT_WAITING_P4`），**目前沒有任何 P4 數字**。所以 §3 建議的基準仍可在看到數字前，用具名修正案預先登記。

**查詢與隱私**：所有網路查詢都只用一般學術關鍵字（例如 "model selection time series anomaly detection"），沒有送出任何專案名稱、repo、數字或檔案。
**證據等級**：【全文】讀過方法段；【摘要+】讀過摘要加搜尋節錄或部分 HTML；【沿用】沿用本 repo 先前已核實的文獻報告（S4_NIPS_A、S6_LIT），沒有重讀；「未核實」表示查不到一手來源，或某個細節沒查到。

---

## 0. 先講結論

1. **「TSAD 模型選擇」本身、「學習式選擇器」、「局部／動態偵測器選擇」、「MoE 閘門」、「監督式組合無監督分數」、「視覺＋數值互補」、「差分 robust-z 點偵測」都有直接先例。** P4-ROUTE 不能把其中任何一項單獨當成新意。
2. 查得到、與 P4-ROUTE **最接近**的四類先例：
   - **MSAD／Choose Wisely**：先逐視窗預測、再聚合成整序列權重。期刊版明寫「試過逐子序列標籤，結果明顯較差」。
   - **TS-Router**（2026-10）：凍結 TSFM 表示、路由異質偵測器，單位是整序列。
   - **LSCP／DCSO／動態分類器選擇**：逐樣本局部選擇偵測器，無監督。
   - **FlowFuse**（IJCAI 2026）：有標籤時，以學習式路由器**逐時間點**加權集成成員，但成員是同型的 coupling flows。
3. **仍可守的新意邊界**（是否成立要看結果）有三個構面，前提是三者同時成立：
   - (a) 候選不是不同偵測器，而是**同一次凍結 ViT4TS encode 衍生的零樣本證據路徑**（參考池策略、尺度），所以「省下執行其他偵測器的成本」這個選模動機不適用；
   - (b) 閘門**以點標籤端到端訓練**，在 **16 點欄**的單位混合，不是「預測最佳偵測器」的分類；
   - (c) 增益要能歸因到**局部**：ROUTE 必須贏 SERIES，也要贏 P4-A3 的「推論時改用平均權重」對照。
   
   PT 的新意只在「欄閘門權重 × 欄內點秩殘差」這個接法，**不在 PT 本身**。
4. **最需要補的基準**：在**相同候選池、相同 5 個來源組外折、相同評分**下，重新訓練並公平復現 **MSAD**（ConvNet-128 選擇器；k = 1 投票、top-k 平均兩種聚合）；同時附上**零訓練的平均集成 OE**。另加一個「MSAD 逐視窗不聚合」變體，直接檢驗 MSAD 期刊版那句「逐子序列較差」在我們的設定下是否成立。規格見 §3。

---

## 1. 文獻表

欄位說明：
- **單位**：選擇或混合發生在哪一層——資料集、整條序列、視窗或子序列、點或樣本；
- **監督**：選擇器或閘門的訓練是否用到真實標籤；
- **候選異質**：候選是不是不同的偵測器；
- **差別**：與 P4-ROUTE 的差別。

### 1.1 TSAD 模型選擇與自動化

| # | 論文 | 作者、年份、出處 | 單位 | 監督 | 候選異質 | 和 P4-ROUTE 的差別 | 等級／連結 |
|---|---|---|---|---|---|---|---|
| M1 | Choose Wisely: An Extensive Evaluation of Model Selection for Anomaly Detection in Time Series | Sylligardos, Boniol, Paparrizos, Trahanias, Palpanas；2023；PVLDB 16(11) | **把序列切成非重疊子序列，逐子序列分類，再多數決選一個偵測器給整條序列** | 是：標籤是整序列 AUC-PR 最佳的偵測器，所有子序列共用 | 是：TSB-UAD 的 12 種 | 雖然有逐視窗預測，最後一律聚合成整序列。訓練目標是「誰最好」的分類，不是點標籤。OOD（留一資料集）時平均集成勝過選擇 | 【全文】DOI [10.14778/3611479.3611536](https://doi.org/10.14778/3611479.3611536)；[PDF](https://www.vldb.org/pvldb/vol16/p3418-boniol.pdf)；code github.com/boniolp/MSAD |
| M2 | MSAD: A Deep Dive into Model Selection for Time Series Anomaly Detection | Sylligardos, Paparrizos, Palpanas, Senellart, Boniol；2025；VLDB Journal 34:72 | 逐子序列輸出機率，再用 **Average（平均機率）或 Vote** 得到**整序列**的 top-k 權重，加權組合 | 是 | 是：12 種 | **最需要對照的先例**。原文明寫：「子序列共用整序列標籤是為了學全域特徵；我們試過逐子序列給不同標籤，結果明顯較差」。它的 Average 策略就等於 P4-A3 的「推論時改用序列平均權重」對照。推薦預設 ConvNet-128、k = 5；OOD 時 k > 1 很關鍵 | 【全文】DOI [10.1007/s00778-025-00949-1](https://doi.org/10.1007/s00778-025-00949-1)；arXiv [2510.26643](https://arxiv.org/abs/2510.26643)；code github.com/sylligardos/MSADv2 |
| M3 | TSB-AutoAD: Towards Automated Solutions for Time-Series Anomaly Detection | Q. Liu, S. Lee, J. Paparrizos；2025；PVLDB 18(11) | 整序列（選擇、集成、生成三類）；SENSE＝選擇 top-k 後集成 | 有的方法用歷史標籤（SATzilla、MSAD、MetaOD…），有的完全無監督 | 是：20 種方法、70 個變體 | 在 **TSB-AD**（我們的 TSB-AD-U Eval 350 就來自這裡）上，有一半以上的自動化方法沒有贏隨機選擇。平均集成 OE 很強，在點異常上尤其明顯。SATzilla 式回歸與 MSAD 在 ID 最好、在 OOD 退化。**審稿人一定會拿它當參照** | 【全文】DOI [10.14778/3749646.3749699](https://doi.org/10.14778/3749646.3749699)；[PDF](https://www.vldb.org/pvldb/vol18/p4364-liu.pdf)；code github.com/TheDatumOrg/TSB-AutoAD |
| M4 | Automatic Unsupervised Outlier Model Selection（MetaOD） | Y. Zhao, R. Rossi, L. Akoglu；2021；NeurIPS | **資料集** | 選擇器用歷史資料集的成績（元學習）；新資料不用標籤 | 是 | 單位最粗，而且不是 TSAD 專用 | 【沿用 S4_NIPS_A】[NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/23c894276a2c5a16470e6a31f4618d73-Abstract.html)；arXiv [2009.10606](https://arxiv.org/abs/2009.10606) |
| M5 | Unsupervised Model Selection for Time-series Anomaly Detection | M. Goswami et al.；2023；ICLR | 資料集或序列 | 否：用代理指標（預測誤差、中心性、合成注入）＋ robust rank aggregation | 是 | 完全無監督、整序列層級 | 【沿用 S4_NIPS_A】arXiv [2210.01078](https://arxiv.org/abs/2210.01078)；[OpenReview](https://openreview.net/forum?id=gOZ_pKANaPW) |
| M6 | AutoTSAD: Unsupervised Holistic Anomaly Detection for Time Series Data | Schmidl, Naumann, Papenbrock；2024；PVLDB 17(11) | 整序列：排序後 top 演算法的分數集成 | 否：在輸入序列上做 regime 擷取與合成注入，當作代理 | 是：8 種，含超參數 | 原文指出「SELECT 逐點獨立選擇會丟失時間脈絡」，這是逐點選擇的已知風險 | 【全文】DOI [10.14778/3681954.3681978](https://doi.org/10.14778/3681954.3681978) |
| M7 | Retrieval Over Training: Similarity search-based Model Selection for TSAD（RAMSAD） | Panourgias, Stanzione, Petralia, Palpanas, Boniol；2026；NeurIPS poster | 逐片段檢索，再**聚合到整序列**；選擇也在整序列層級 | 用歷史知識庫的 VUS 矩陣；查詢序列不用標籤 | 是 | 整序列；用 Chronos2 嵌入檢索；OOD 最穩 | 【沿用 S6_LIT／S4_NIPS_A＋本輪 HTML 摘要】arXiv [2610.20243](https://arxiv.org/abs/2610.20243) |
| M8 | Generalist Representation, Specialist Detection: TS-Router for TSAD | T. Lan, Y. Gao, Y. Lu, X. An, M. Wang, Y. Pan, W. He, C. Liu, C. Zhang；2026；arXiv（10 月；未見收錄） | **每條目標序列**選 top-k 專家 | 是：在**模擬任務**上依專家相對成績得到軟能力標籤；部署時不用標籤 | 是：異質偵測器，在目標序列上無監督擬合 | **「凍結基礎模型表示＋路由器」最接近的先例**，但單位是整序列，候選是不同偵測器。與 VETime、Anlu 同實驗室 | 【摘要+】arXiv [2610.00978](https://arxiv.org/abs/2610.00978) |
| M9 | KDSelector | 作者群未逐一核實（PVLDB 版作者列與 SIGMOD demo 版可能不同）；2025 SIGMOD Companion demo／2026 PVLDB 19 | 逐子序列預測，**多數決選一個給整序列** | 是：PISL 用成績 softmax 當軟標籤 | 是 | 改進的是 MSAD 選擇器的訓練（軟標籤、元知識、資料剪枝），單位不變 | 【摘要+】DOI [10.1145/3722212.3725110](https://doi.org/10.1145/3722212.3725110)；DOI [10.14778/3819518.3819525](https://doi.org/10.14778/3819518.3819525)；arXiv [2503.12478](https://arxiv.org/abs/2503.12478) |
| M10 | RAMSeS: Robust and Adaptive Model Selection for TSAD Algorithms | 作者未核實；2026；ICDE | 滑動視窗的 contextual bandit（Thompson sampling）＋ GA 堆疊集成；線上每 N 個視窗重新優化 | 以合成注入的獎勵為主（自監督） | 是 | 視窗層級的「選擇再更新」，但仍輸出整段的單一模型或集成，不是逐欄混合 | 【摘要+】DOI [10.1109/icde65706.2026.00161](https://doi.org/10.1109/icde65706.2026.00161)；arXiv [2602.21766](https://arxiv.org/abs/2602.21766) |
| M11 | Time Series Anomaly Detection via Reinforcement Learning-Based Model Selection | J. E. Zhang, D. Wu, B. Boulet；2022；CCECE | **每個時間步**由 DQN 選一個偵測器 | 是：獎勵用標籤 | 是：預訓練的不同偵測器 | **逐點、監督、動態選擇偵測器的直接先例**。狀態只用分數、門檻與共識信心，不讀表示 | 【摘要+】DOI [10.1109/ccece49351.2022.9918216](https://doi.org/10.1109/ccece49351.2022.9918216)；arXiv [2205.09884](https://arxiv.org/abs/2205.09884) |
| M12 | Heat-RL: Online Model Selection for Streaming TSAD | 作者未逐一核實（Wang et al.）；2022；ACML（PMLR 199） | 每條序列在線上逐期更新選擇 | 用少量人工回饋 | 是：模型與超參數 | 整序列、線上 | 【摘要+】[PMLR](https://proceedings.mlr.press/v199/wang22a.html) |
| M13 | SEAD: Unsupervised Ensemble of Streaming Anomaly Detectors | Shah et al.（名字未逐一核實）；2025；ICML（PMLR 267） | **逐點**輸出加權組合，權重隨時間更新（MWU） | 否：以「異常罕見」當代理 | 是 | 權重是同一條流內的全域時間函數，不依局部表示改變 | 【摘要+】[PMLR](https://proceedings.mlr.press/v267/shah25c.html) |
| M14 | An Adaptive Approach for Anomaly Detector Selection and Fine-Tuning in Time Series（ATSDLN） | 作者未核實；2019；arXiv | 整序列（選偵測器與參數） | 是 | 是 | 整序列 | 【摘要+】arXiv [1907.07843](https://arxiv.org/abs/1907.07843) |

### 1.2 異常偵測的集成、動態集成與局部選擇（非時序專用）

| # | 論文 | 作者、年份、出處 | 單位 | 監督 | 候選異質 | 差別 | 等級／連結 |
|---|---|---|---|---|---|---|---|
| E1 | LSCP: Locally Selective Combination in Parallel Outlier Ensembles | Y. Zhao, Z. Nasrullah, M. K. Hryniewicki, Z. Li；2019；SDM | **逐測試樣本**：用 kNN 定義局部區域，選局部最一致的偵測器 | 否：以平均分數當偽標籤，用 Pearson 相關衡量 | 是 | 「局部選擇偵測器」的經典先例；局部用特徵空間的鄰居定義，不是時間上的欄 | 【全文】DOI [10.1137/1.9781611975673.66](https://doi.org/10.1137/1.9781611975673.66)；arXiv [1812.01528](https://arxiv.org/abs/1812.01528) |
| E2 | DCSO: Dynamic Combination of Detector Scores for Outlier Ensembles | Y. Zhao, M. K. Hryniewicki；2018；KDD ODD workshop | 逐測試樣本 | 否 | 是 | LSCP 的前身 | 【摘要+】arXiv [1911.10418](https://arxiv.org/abs/1911.10418) |
| E3 | XGBOD: Improving Supervised Outlier Detection with Unsupervised Representation Learning | Y. Zhao, M. K. Hryniewicki；2018；IJCNN | 逐樣本：把無監督分數當特徵，餵給 XGBoost | **是** | 是 | 「監督式學習怎麼用多個無監督分數」的直接先例，但是堆疊分類器，不是閘門 | 【全文】DOI [10.1109/IJCNN.2018.8489605](https://doi.org/10.1109/IJCNN.2018.8489605)；arXiv [1912.00290](https://arxiv.org/abs/1912.00290) |
| E4 | Less is More: Building Selective Anomaly Ensembles（SELECT） | S. Rayana, L. Akoglu；2016；ACM TKDD 10(4) | 逐資料集或序列選偵測器子集；「水平」策略以元素為基礎 | 否 | 是 | 時間圖上的事件偵測；AutoTSAD 批評它逐點處理、丟失時間脈絡 | 【全文】DOI [10.1145/2890508](https://doi.org/10.1145/2890508)；arXiv [1501.01924](https://arxiv.org/abs/1501.01924) |
| E5 | Dynamic classifier selection: Recent advances and perspectives | R. M. O. Cruz, R. Sabourin, G. D. C. Cavalcanti；2018；Information Fusion 41 | 逐樣本（DCS／DES） | 是（分類） | 是 | 「依輸入動態選擇或加權基學習器」的總體先例與分類法 | 【摘要+】DOI [10.1016/j.inffus.2017.09.010](https://doi.org/10.1016/j.inffus.2017.09.010) |
| E6 | Adaptive Mixtures of Local Experts | R. A. Jacobs, M. I. Jordan, S. J. Nowlan, G. E. Hinton；1991；Neural Computation 3(1) | 逐樣本的軟閘門 | 是 | 專家共同訓練 | MoE 閘門的原始先例 | 【摘要+】DOI [10.1162/neco.1991.3.1.79](https://doi.org/10.1162/neco.1991.3.1.79) |
| E7 | ADMoE: Anomaly Detection with Mixture-of-Experts from Noisy Labels | Y. Zhao, G. Zheng, S. Mukherjee, R. McCann, A. Awadallah；2023；AAAI | 逐樣本的 MoE 層 | 是（多組噪聲標籤） | 否：子網路 | MoE 用在 AD；噪聲標籤也當閘門輸入 | 【全文】DOI [10.1609/aaai.v37i4.25620](https://doi.org/10.1609/aaai.v37i4.25620)；arXiv [2208.11290](https://arxiv.org/abs/2208.11290) |
| E8 | Anomaly Detection by Recombining Gated Unsupervised Experts（ARGUE） | Schulze et al.（未逐一核實）；2020 arXiv | 逐樣本軟閘門 | 部分（半監督） | 否：同型自編碼器專家 | softmax 閘門決定信任哪個專家的異常判斷 | 【摘要+】arXiv [2008.13763](https://arxiv.org/abs/2008.13763)；出處未核實 |

### 1.3 MoE 與學習式路由在 TSAD

| # | 論文 | 作者、年份、出處 | 單位 | 監督 | 候選異質 | 差別 | 等級／連結 |
|---|---|---|---|---|---|---|---|
| R1 | Multi-View Ensemble for TSAD via Coupling Flows（FlowFuse） | W. Qiu, C. Liu, S. Hu, Z. Li, C. Guo, B. Yang；2026；IJCAI | **逐時間點**：有標籤時，以學習式路由器（依分數不確定性）加權 E 個 coupling flow 集成成員 | 主體無監督；路由器用標籤做 ranking loss | **否**：E 個同型 flow；底層四個 view（時域與頻域 × 分群與重建）先由 flow 融合 | **逐點、監督式路由集成成員的先例**；成員同質，路由依據是分數向量，不是表示 | 【全文】DOI [10.24963/ijcai.2026/332](https://doi.org/10.24963/ijcai.2026/332) |
| R2 | Graph Mixture of Experts and Memory-augmented Routers for MTS Anomaly Detection（Graph-MoE） | 作者未逐一核實；2024 arXiv（code 公開） | 逐實體與時間步，路由 GNN 各層表示 | 無監督（重建或預測） | 否：同一 GNN 的各層 | MoE 在 TSAD 的表示層 | 【摘要+】arXiv [2412.19108](https://arxiv.org/abs/2412.19108)；出處未核實 |
| R3 | Conflict-Aware Multivariate TSAD（CAD，MMoE 式） | 作者未逐一核實；2023 arXiv | 逐指標 | 無監督 | 否 | MMoE 閘門用於多指標 | 【摘要+】arXiv [2308.08915](https://arxiv.org/abs/2308.08915) |
| R4 | Task-Aware Mixture-of-Experts for Time Series Analysis（PatchMoE） | 作者未逐一核實；2025 arXiv | **逐 token（時間與通道）** top-k 路由 | 依任務 | 否 | token 層級 MoE 已用在 TSAD 任務，但專家是表示子網路 | 【摘要+】arXiv [2509.22279](https://arxiv.org/abs/2509.22279) |
| R5 | RR-MoA | Phan, Nguyen, Dinh, Tran；2026；NeurIPS poster | 逐序列 top-2 adapter | 是（預測或插補誤差） | 否 | 不是 TSAD；凍結 TSFM＋原始輸入閘門 | 【沿用 S4_NIPS_A】arXiv [2609.39445](https://arxiv.org/abs/2609.39445) |

### 1.4 視覺式 TSAD 與視覺＋數值

| # | 論文 | 作者、年份、出處 | 單位 | 監督 | 候選異質 | 差別 | 等級／連結 |
|---|---|---|---|---|---|---|---|
| V1 | Harnessing Vision-Language Models for TSAD（VLM4TS；篩選階段 ViT4TS） | Z. He, S. Alnegheimish, M. Reimherr；2026；AAAI-26 | 多尺度圖用**固定的調和平均**融合，沒有選擇 | 零樣本 | 否 | P4 的基底；原文的多尺度是固定融合，沒有學習式路由 | 【沿用 S6_LIT 全文】arXiv [2506.06836](https://arxiv.org/abs/2506.06836)；DOI [10.1609/aaai.v40i26.39319](https://doi.org/10.1609/aaai.v40i26.39319) |
| V2 | VETime: Vision Enhanced Zero-Shot TSAD | Y. Yang, T. Lan, Y. Gao, Y. Lu, X. An, W. He, M. Wang, C. Liu, C. Zhang；2026；NeurIPS | 視覺與時序兩路用**動態權重路由**融合（單位未核實） | 在合成資料上監督預訓練，再零樣本評估 | 兩條模態流 | 「學習式融合視覺與數值證據」的先例；它是端到端預訓練的融合，P4 是凍結證據加小閘門 | 【沿用 S6_LIT 全文】arXiv [2602.16681](https://arxiv.org/abs/2602.16681) |
| V3 | Can Multimodal LLMs Perform Time Series Anomaly Detection?（VisualTimeAnomaly） | X. Xu, H. Wang, Y. Liang, P. S. Yu, Y. Zhao, K. Shu；2025 arXiv／WWW 2026 | 不是方法；是 benchmark | 零樣本 | — | 明確結論：MLLM 擅長區間與變量層級、不擅長**點異常**，與傳統方法**互補**；圖像輸入對點異常反而變差。**支持 PT 的動機，也代表「視覺弱於點異常、要補數值」不是新發現** | 【摘要+】arXiv [2502.17812](https://arxiv.org/abs/2502.17812)；DOI [10.1145/3774904.3792376](https://doi.org/10.1145/3774904.3792376) |
| V4 | TRACE | S. Mishra et al.；2026 arXiv | 凍結 CLIP patch kNN，參考是外部的正常資料 | 零樣本 | 否 | 沒有路由 | 【沿用 S6_LIT】arXiv [2612.10987](https://arxiv.org/abs/2612.10987) |
| V5 | ViRe | G. Yu, J. Wang, S. Wang；2026；NeurIPS poster | 視覺 query 對數值 token 做 cross-attention | 是（分類） | — | 不是 TSAD；任務監督下的證據選擇 | 【沿用 S4_NIPS_A】arXiv [2609.34652](https://arxiv.org/abs/2609.34652) |

### 1.5 點異常專用的數值偵測與簡單基準

| # | 論文 | 作者、年份、出處 | 重點 | 和 PT 的關係 | 等級／連結 |
|---|---|---|---|---|---|
| P1 | Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress | R. Wu, E. Keogh；2021；IEEE TKDE | Yahoo 367 條中有 316 條（86.1%）能被 `abs(diff(TS)) > …` 一類的 one-liner 解決 | **PT（一階差分 robust-z）就是這類 one-liner 的無門檻版本**，不能主張是新偵測器 | 【全文】arXiv [2009.13807](https://arxiv.org/abs/2009.13807) |
| P2 | Detecting outliers: Do not use SD around the mean, use absolute deviation around the median | C. Leys et al.；2013；J. Exp. Soc. Psych. 49(4) | 中位數 ± k·MAD，b = 1.4826（可追溯到 Hampel 1974） | PT 的尺度（1.4826 × MAD）就是這個標準 | 【全文】DOI [10.1016/j.jesp.2013.03.013](https://doi.org/10.1016/j.jesp.2013.03.013) |
| P3 | Automatic Anomaly Detection in the Cloud Via Statistical Learning（S-H-ESD） | J. Hochenbaum, O. S. Vallis, A. Kejariwal；2017；arXiv | 季節分解後，以中位數與 MAD 做 ESD 檢定 | robust 點異常的工業先例 | 【摘要+】arXiv [1704.07706](https://arxiv.org/abs/1704.07706) |
| P4 | Time-Series Anomaly Detection Service at Microsoft（SR／SR-CNN） | H. Ren et al.；2019；KDD | 頻譜殘差（借自視覺顯著性）＋ 用合成標籤訓練的 CNN | 「點異常＋監督判別器」的先例 | 【全文】DOI [10.1145/3292500.3330680](https://doi.org/10.1145/3292500.3330680)；arXiv [1906.03821](https://arxiv.org/abs/1906.03821) |
| P5 | The Elephant in the Room: Towards a Reliable TSAD Benchmark（TSB-AD） | Q. Liu, J. Paparrizos；2024；NeurIPS D&B | 主指標定為 VUS-PR；點異常上 TSFM 較強，序列異常上統計方法較強 | 我們 TSB-AD-U Eval 350 的來源；點與序列的分層是已知的分析軸 | 【全文】[NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html) |
| P6 | Position: Quo Vadis, Unsupervised Time Series Anomaly Detection? | M. S. Sarfraz et al.；2024；ICML | 簡單基準（L2-norm、1-NN、PCA 誤差）常勝過深度模型 | 支持「一定要附簡單基準」 | 【全文】arXiv [2405.02678](https://arxiv.org/abs/2405.02678)；[PMLR](https://proceedings.mlr.press/v235/sarfraz24a.html) |

**沒收進表的**：Ying et al. 2020（Alibaba 的 TSAD 自動選模）、CAE-Ensemble（Campos et al., PVLDB 2022）、DADA（ICLR 2025）——本輪沒有讀到一手頁面，列為**未核實**，不引用。

---

## 2. 新意邊界

### 2.1 把 P4-ROUTE 放進三個軸

| 軸 | 文獻已涵蓋 | P4-ROUTE 的位置 |
|---|---|---|
| **選擇或混合的單位** | 資料集（M4）、整序列（M1–M3、M5–M9、M14）、視窗後聚合回序列（M1、M2、M7、M9）、逐點或逐樣本（M11、M13、E1–E3、R1） | 16 點欄、軟混合，**不聚合回序列**。逐點已有先例（M11、R1、E1），所以「局部」本身不新；可能的空缺是「在時序 TSAD 的局部單位上，用監督式閘門路由異質證據」，而且**和同容量的整序列版本做受控對比** |
| **監督方式** | 選擇器學「哪個最好」的分類或回歸（M1–M3、M9）、代理指標（M5、M6、M13）、強化學習獎勵（M11）、ranking loss（R1） | 閘門**以點標籤的 BCE 端到端訓練**，專家權重是隱變量，沒有「最佳專家」標籤。這一點與 MSAD、KDSelector 明確不同，可以寫 |
| **候選的性質** | 不同偵測器（幾乎全部）、同型集成成員（R1）、同網路的子網路或層（R2–R4、E7） | **同一次凍結 encode 衍生的零樣本證據路徑**（參考池策略 R1a／R1b／R2、尺度 T7）＋一個 APP 學習專家＋一個標籤無關的點專家 PT。候選之間高度相關、成本幾乎為零 |

### 2.2 可以主張的說法（都要等結果；括號是必要條件）

1. 「在凍結的 ViT4TS 表示上，同一次 encode 產生的多條零樣本參考與尺度證據路徑，能以小型點監督閘門在 16 點欄單位混合，並在自然事件池上相對 P2 提升 VUS-PR。」（P4-ROUTE − P2 達到 `P4_EFFECTIVE`／`POSITIVE_SMALL`；限於**已曝光 DEV 的巢狀估計**。）
2. 「在相同專家、容量、梯度路徑下，逐欄路由比整序列路由多出增量。」（ROUTE − SERIES 的 CI 下界 > 0，**而且** P4-A3 推論時的平均權重對照也顯示欄間差異有貢獻。）缺任何一項，就只能寫「加入零樣本專家集合有用」。
3. 「點監督的端到端局部混合，在我們的設定下勝過『預測最佳偵測器再聚合』的 MSAD 範式（含逐視窗不聚合的變體）。」（需要 §3 的公平復現。這是唯一能正面回應 MSAD 期刊版「逐子序列標籤較差」的說法；措辭要寫明兩者的監督訊號不同，**不能說推翻了 MSAD**。）
4. 「點專家的接法：用閘門學到的欄權重放大欄內點秩殘差，能在 16 點欄的解析度限制下保留單點位置。」（ROUTE+PT − ROUTE 為正，而且 P4-A3(a)「關掉點殘差」的對照顯示增益來自殘差。）
5. 診斷性描述：閘門權重依資料層與事件長度變化（必報的閘門權重表）。只能寫描述，不能寫成「閘門學會辨識異常類型」。

### 2.3 不能用的說法

- 「首次／新的 TSAD 模型選擇」「首次學習式偵測器路由」——M1–M3、M8 已經有。
- 「首次局部／動態選擇偵測器」「首次逐點路由」——E1、E2、E5、M11、R1 已經有。
- 「首次把 MoE 用在 TSAD」——R2–R4、E7 已經有。
- 「首次用監督學習組合無監督或零樣本的異常分數」——E3、P4（SR-CNN）、R1 已經有。
- 「首次結合視覺與數值證據」或「發現視覺 TSAD 弱於點異常」——V2、V3 已經有。
- 「PT 是新的點異常偵測器」——它是 P1 的 one-liner 加上 P2 的 MAD 尺度。
- 「整個系統是零樣本」——閘門與 APP 都用真實點標籤訓練。只能說「零樣本證據路徑加監督式閘門」。
- 「可以轉移到新設備或新資料集」——全部是已曝光 DEV 的巢狀估計；P4 不在 EDB 的選擇表（A8），PT 也不加入 EDB。MSAD 與 TSB-AutoAD 都顯示學習式選擇在 OOD 會退化，這正是審稿人的第一個質疑。
- 「勝過模型選擇方法」——在沒有公平復現 MSAD／OE 之前不能寫。P4-LEN 只是一個特徵的回歸樹，不等於模型選擇的 SOTA。
- 「推翻 MSAD『逐子序列較差』的結論」——監督目標、候選池、資料都不同，只能說「在本設定下觀察到相反的方向」。
- 以「省下執行偵測器的成本」當賣點——P4 的所有路徑都已經算好，選模文獻的效率動機不適用。反過來說，**OE（全部平均）在這裡沒有成本劣勢**，所以必須當作基準。
- 「依資料庫選擇」的 +.036 不能當作方法或上界（審查附錄已這樣規定）。

### 2.4 審稿人最可能的攻擊與對應的證據

| 攻擊 | 需要的證據 |
|---|---|
| 「這只是 MSAD 或 TSB-AutoAD 的模型選擇，加一個 MoE 外殼」 | §3 的 MSAD 公平復現＋ OE；ROUTE − SERIES；P4-A3 的平均權重對照 |
| 「專家高度相關，平均就夠了」 | OE（等權 rank 平均）與「P2 + OE」；報告專家之間的分數相關 |
| 「增益只是多了參數」 | 已有：ROUTE 與 SERIES 同為 531,240；相對 P2 多 +1,028（約 0.194%）。報告時照寫 |
| 「看過 Phase 1 才挑的專家」 | 已揭露：收入 R、T 槽的全部候選；維持揭露 |
| 「PT 只是 one-liner」 | 單獨報告 PT 的 VUS-PR，以及 OE+PT、P2+PT（不訓練閘門的加法）。證明增益來自閘門接法，而不是 PT 本身 |
| 「點異常的增益只是 VUS 緩衝帶的假象」 | 事件長度中位數 = 1 的子集＋ AP ＋ 1% 事件召回（P4-A2 已規定）|

---

## 3. 最需要補的基準：MSAD 的公平復現（附 OE）

### 3.1 為什麼是它

- 它是**最被認可**的 TSAD 監督式選模方法（PVLDB 2023＋VLDB J 2025；TSB-AutoAD 評為 ID 最佳之一），有公開程式碼，主指標同樣是 VUS-PR。
- 它的流程（逐子序列輸出機率 → Average 或 Vote 聚合 → 整序列 top-k 權重）**正好對應 SERIES 與 ROUTE 的分界**：MSAD 的 Average 策略＝「把局部權重平均成序列權重」，等同 P4-A3 的推論對照。
- 期刊版明確主張逐子序列標籤較差。ROUTE 若勝過 MSAD，又勝過 MSAD 逐視窗不聚合的變體，就是對「這只是模型選擇」最直接的回應。
- SERIES 是我們自己的同容量對照，但審稿人會要求**外部已發表的方法**，不會接受只和自家變體比較。
- OE 不用訓練、在 TSB-AutoAD 中表現強、在 MSAD 的 OOD 實驗中勝過選擇；在 P4 裡也沒有成本劣勢。不放 OE，等於少了最便宜的反駁。

### 3.2 在我們的資料上怎麼跑才公平（建議寫成修正案 P4-A4，**在任何 P2／P4 數字之前**登記）

1. **候選池**：P4-ROUTE 的 6 個零樣本分數專家（B0、R1a、R1b-x30、R1b-k3、R2、`B0__T7_k3`），用 Stage 7 store 現成的全池點分數；+PT 版本另加 PT（7 個）。
   - APP 是逐折訓練的專家，**不放進 MSAD 的候選**（MSAD 選的是固定偵測器）；
   - 敏感度分析：把 P2 的外折輸出當第 7（或第 8）個候選，讓選擇器可以退回 P2。
2. **分折與隔離**：照用 Stage 7 的 5 個來源組外折、586 條共同有效集合。選擇器只用另外四折的序列訓練。
   - 早停與驗證在訓練折內**依來源組**切分（MSAD 原本的隨機 70/30 會讓同組序列跨切）；
   - 所有標準化只在訓練部分擬合。
3. **標籤**：每條訓練序列、每個候選的官方 VUS-PR（同一個 harness）。硬標籤取 argmax；另跑 KDSelector 的 PISL 軟標籤當變體（可選）。
   - 平手規則要事先固定，例如依固定專家順序取第一個。
4. **選擇器與超參數事先固定**，不能在已曝光的 DEV 上調：
   - 主設定：ConvNet、子序列長度 ℓ = 128（VLDB J 的推薦預設），非重疊切窗，z-normalization；
   - 敏感度：ResNet、ℓ = 1024；
   - 長度 < ℓ 的序列照原始碼方式補齊，或整條當一窗（事先擇一並寫明）；
   - 原文的學習率、批次、早停照抄，最大 epoch 依算力上限寫明；
   - 3 個種子（20261208／09／10），分數平均後再評分。
5. **組等權**：訓練時每組等權取樣，或在交叉熵上加組權重，與 P2 的「每組每 epoch 256 個視窗」同精神；類別權重照 MSAD 的加權交叉熵。
6. **聚合**：
   - k = 1 Vote（原版選一個）；
   - k = 3 Average（候選只有 6 個，所以不用原文預設的 k = 5）；
   - **MSAD-local**：每個非重疊子序列直接用自己的機率，對該段的候選分數加權，不聚合（直接檢驗「逐子序列」的主張）。
7. **分數組合**：候選分數在每條序列內先做同一種轉換再加權，事先固定為 min-max（MSAD 原文的做法）或與閘門相同的 rank。
8. **一起報告的基準**：
   - **OE**：6 個（或 7 個）候選的序列內 rank 等權平均，不訓練；
   - **OE+PT**、**P2+PT**：不訓練閘門的加法，用來把 PT 本身的貢獻和接法分開；
   - **SATzilla-lite**：每個候選一個回歸器，以 ctx50（與閘門同一組脈絡特徵）預測 VUS-PR，取最大。P4-LEN 是它的單特徵版本；
   - **整序列 oracle**：每條序列取最佳候選，**只當上界**，不進判定。
9. **評分與統計**：同一個官方 VUS-PR、序列先在組內平均再組等權、UCR／TSB-MULTI／TSB-SINGLE 分層、組級 bootstrap 10,000 次（seed 另外固定）。
   - 必報對比：ROUTE − MSAD、ROUTE − MSAD-local、SERIES − MSAD、ROUTE − OE、MSAD − B0、MSAD − P2；+PT 版本照此對應。
   - 這是另一個獨立的比較家族，不併入既有的 Holm 家族，揭露方式同 P4-A1／A2。
10. **不能使用 MSAD 的預訓練權重**：它在 TSB-UAD 上訓練，與我們的 UCR／TSB-AD-U 來源重疊，而且候選池不同（屬於污染與錯置）。

### 3.3 成本與風險

- 成本低：選擇器吃的是原始序列子窗，不需要 ViT encode；ConvNet 用 CPU 或少量 GPU 就能跑。OE、SATzilla-lite 只要幾分鐘。
- 風險 1：樣本少（約 286 組、586 條），選擇器容易過擬合。這對 MSAD 和 ROUTE 一樣，正好是公平之處；報告時要寫明。
- 風險 2：6 條路徑高度相關，選擇的上界（oracle 缺口）可能很小。先報 oracle − B0：若 oracle 缺口本身就很小，任何選擇或路由的增益都有天花板，這也是要誠實報告的結果。

---

## 4. 投稿前要再補查的項目

- TS-Router（M8）只讀了摘要：要確認它是否有視窗層級的實驗，以及是否和同實驗室的 VETime 共用路由模組。
- VETime「動態權重路由」的單位（逐 patch 還是逐序列），目前未核實。
- KDSelector PVLDB 版、RAMSeS、Heat-RL、SEAD、Graph-MoE、ARGUE 的完整作者列與正式出處，部分未核實。
- 文獻變動很快（TS-Router、RAMSAD、TRACE 都是近三個月的工作），投稿前要再掃一次「segment-level／local model selection TSAD」與「visual TSAD routing」。
