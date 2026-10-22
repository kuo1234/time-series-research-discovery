# Round 2：近期論文清單

查核日期：2026-10-21 至 10-22。
本輪做法是先找具體方法論文，再看其中的設計，不從熱門方向出發。

篩選方式：
1. 用 alphaXiv 依機制類別搜尋 2025-07 之後的論文，類別包括跨變量互動、token 壓縮、loss、記憶、TSAD 與 MoE / routing，共 6 組查詢。
2. 從 TSB-AD 官方 repo 的 leaderboard 結果，找出近期有公開程式碼、而且表現靠前的異常偵測方法。

核對深度：
- `[FT]`：讀了全文的 Method、Ablation 與 Limitation 段落。
- `[CODE]`：讀了官方程式碼的關鍵檔案。
- `[ABS]`：只讀摘要或索引摘要。

第一輪已處理的 C1–C3（Chronos-2 缺值遮罩、SPOT declustering、TSFM context masking）本輪不重做。

## A. 深入閱讀的論文（6 篇）

| # | 論文 | 作者 | 年份 / 發表處 | 論文 | 官方程式碼 | 值得調查的設計 | 深度 |
|---|---|---|---|---|---|---|---|
| 1 | **DUET: Dual Clustering Enhanced Multivariate Time Series Forecasting** | Xiangfei Qiu, Xingjian Wu, Yan Lin, Chenjuan Guo, Jilin Hu, Bin Yang | KDD 2025 | arXiv 2412.10859；doi 10.1145/3690624.3709325 | https://github.com/decisionintelligence/DUET（MIT） | Channel Clustering Module 只用 rFFT **振幅**，搭配可學習的 Mahalanobis 距離來決定哪些通道互相連接：相位被丟棄，而且距離是對稱的 | `[FT][CODE]` |
| 2 | **What If We Let Forecasting Forget? A Sparse Bottleneck for Cross-Variable Dependencies（MS-FLOW）** | Fan Zhang, Shiming Fan, Hua Wang | ICML 2026（PMLR 306） | arXiv 2605.08289 | https://github.com/Cola-Fsm/MS-FLOW（Apache-2.0） | 每個變量固定保留 Top-K 條跨變量邊，K 依資料集手動設定；作者在 Limitations 中自承這一點。依賴圖由「各 patch 平均後」的狀態計算，且所有 patch 位置共用同一張圖 | `[FT][CODE]` |
| 3 | **MixBench-TS: A Multivariate Time Series Forecasting Benchmark Where Channel Mixing Pays Off** | Ibram Abdelmalak, Mischa Putzke, Jungmin Choi, Tom Hanika, Vijaya Krishna Yalavarthi 等 | 2026 預印本（under review） | arXiv 2609.32656 | 匿名 repo：https://anonymous.4open.science/r/mixbench-ts-B027（本輪未開啟） | 不是方法論文，而是**驗證資料來源**。它指出標準 MTSF 資料集的跨通道「滯後耦合」很弱，並提出 10 個真實耦合資料集 | `[FT]` |
| 4 | **Surprised by Attention: Predictable Query Dynamics for Time Series Anomaly Detection（AxonAD）** | Kadir-Kaan Özer, René Ebeling, Markus Enzweiler | 2026 預印本 | arXiv 2603.12916 | https://github.com/iis-esslingen/AxonAD（Apache-2.0）；已整合進 TSB-AD（`TSB_AD/models/AxonAD.py`） | 把 attention query 的可預測性當成異常訊號，最終分數 = rz(重建誤差) + rz(query 不一致)，兩者等權 | `[FT][CODE]` |
| 5 | **TimeSqueeze: Dynamic Patching for Efficient Time Series Forecasting** | Sravan Kumar Ankireddy, Nikita Seleznev, Nam H. Nguyen, Yulun Wu, Senthil Kumar, Furong Huang, C. Bayan Bruss | 2026 預印本 | arXiv 2603.11352 | 論文中未找到程式碼連結 | 依「相鄰差值 > τ·局部功率平方根」這條固定規則決定 patch 邊界，τ=0.3；作者自承 τ 仍需調整 | `[FT]` |
| 6 | **Rethinking Cross-Channel Importance in Time-Series Forecasting** | Yong-Hoon Choi, Kwang-Hyun Park, Youngjin Cho | 2026 預印本 | arXiv 2609.32187 | https://github.com/dearyonghoon/rethinking-cross-channel | 分析型論文：通道之間「統計相關」「可用於預測」「模型實際使用」三者不一致。可作為「相關 ≠ 有用」的文獻證據 | `[FT]` 摘要與引言 |

## B. 篩選但未深入的論文

| # | 論文 | 年份 / 發表處 | 識別碼 / 程式碼 | 為何沒有深入 | 深度 |
|---|---|---|---|---|---|
| 7 | CPiRi: Channel Permutation-Invariant Relational Interaction for MTSF（Jiyuan Xu 等） | ICLR 2026 | arXiv 2601.20318；論文中未找到程式碼連結 | 主要設計是凍結的 Sundial encoder 加 channel shuffling 訓練；未找到官方程式碼，暫不投入 | `[FT]` 部分 |
| 8 | TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration（Yifan Hu 等） | ICML 2025 | arXiv 2501.13041；https://github.com/TROUBADOUR000/TimeFilter | 是候選 R2-2、R2-3 的**直接重疊**（以 Top-p 動態選擇濾波器類型，且有跨通道的時空邊） | `[ABS]` |
| 9 | LIFT: Rethinking Channel Dependence for MTSF: Learning from Leading Indicators（Zhao & Shen） | ICLR 2024 | arXiv 2401.17548 | 屬於 lead-lag 重疊文獻 | `[ABS]` |
| 10 | VCformer: Variable Correlation Transformer with Inherent Lagged Correlation（Yingnan Yang, Q. Zhu, J. Chen） | IJCAI 2024 | arXiv 2405.11470；doi 10.24963/ijcai.2024/590 | 屬於 lead-lag 重疊文獻 | `[ABS]` |
| 11 | MillGNN: Learning Multi-Scale Lead-Lag Dependencies for MTS Forecasting | 2025 預印本 | arXiv 2509.03852 | 屬於 lead-lag 重疊文獻（先用 FFT 互相關初始化 lead-lag 圖） | `[ABS]` |
| 12 | TSPulse: Dual Space Tiny Pre-Trained Models（IBM） | 2025 | arXiv 2505.13033；granite-tsfm | 異常偵測靠多個 head 等權融合，與 AxonAD 一樣屬於融合層級，沒有核心機制可改 | `[ABS]` |
| 13 | Time-RCD（Towards Foundation Models for Zero-Shot TSAD …） | 2025 | arXiv 2509.21190；https://github.com/thu-sail-lab/Time-RCD | TSB-AD 上已有改良版 TimeRCD_MAFT（僅提供編譯檔），改良空間已有人在做 | `[ABS][CODE: wrapper]` |
| 14 | MMPAD / Matrix Profile on TSB-AD（Chin-Chia Michael Yeh） | 2026 | arXiv 2604.02445；https://github.com/mcyeh/mmpad_tsb | 作者指出單變量 discord 對重複、長異常較弱（twin-freak），但這類問題已有 top-k discord 等成熟解法 | `[ABS]` |
| 15 | Structured Block Skipping in Two TSFMs | 2026-10 | arXiv 2610.13208 | 剛發表，本身就是推論效率的改良；本輪不追 | `[ABS]` |
| 16 | CoRe: Coherence and Relational Alignment for MTSF | 2026-09 | arXiv 2609.19670 | 標題有 coherence，但依摘要開頭，談的是直接預測（direct forecasting）的訓練目標，例如 horizon 之間的一致性，與頻譜 coherence 無關（未讀全文）；用於排除 R2-1 的重疊 | `[ABS]` |

## C. TSB-AD 官方 leaderboard 的參考數字（用於判斷代表性）

來源：https://github.com/TheDatumOrg/TSB-AD 的 `benchmark_exp/leaderboard_results/*.csv` 與 `benchmark_exp/benchmark_eval_results/multi_mergedTable_VUS-PR.csv`。數字是由我讀取 CSV 後計算的平均 VUS-PR。

| 方法 | TSB-AD-M（180 條）平均 VUS-PR | 備註 |
|---|---|---|
| CHARM | 0.539 | 需呼叫託管 API，不適合作為改良對象 |
| **AxonAD** | **0.495** | 開源方法中最高 |
| StreamVAE | 0.435 | 未找到論文 |
| xLSTMAD | 0.392 | |
| TSPulse (FT) | 0.387 | |
| MMPAD | 0.354 | |
| Time-RCD | 0.317 | |
| CNN（原 benchmark 最佳經典方法） | 0.313 | |

注意：各 leaderboard 檔案的序列數不完全相同。例如 AxonAD 的單變量檔有 822 列，所以單變量數字不可直接比較，本表只列多變量。

## D. 本輪引用的資料集與 benchmark 來源

| 名稱 | 書目 / 說明 | URL | 核對深度 |
|---|---|---|---|
| TFB | Qiu et al., *TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods*（MixBench 引用為 Qiu et al., 2024） | https://github.com/decisionintelligence/TFB（MIT）；前處理資料連結在 DUET README（Google Drive / Baidu） | `[CODE: repo 存在]` |
| CausalRivers | Stein et al., 2025（依 MixBench 引用；河川流量因果探索 benchmark，有真實因果圖） | https://github.com/CausalRivers/causalrivers | `[CODE: repo 存在]`；論文本身未讀 |
| TIME benchmark | Qiao et al., 2026（依 MixBench 引用，提供 WaterQuality-Darwin、Current-Velocity） | 本輪未找到官方連結 | 未核對 |
| Beijing Multi-Site Air Quality | Zhang et al., 2017；UCI | doi 10.24432/C5RK5G | 取自第一輪 data guide |
| Individual Household Electric Power Consumption | Hebrail & Berard, 2006；UCI | https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption | 未重新核對 |
| ETT | Zhou et al. | https://github.com/zhouhaoyi/ETDataset | `[CODE: repo 存在]` |
| TSB-AD | Liu & Paparrizos, NeurIPS 2024 D&B | https://github.com/TheDatumOrg/TSB-AD（Apache-2.0） | `[CODE]` |
