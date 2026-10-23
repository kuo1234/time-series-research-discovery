# Time-series anomaly detection 論文選題調查

查核日：2026-10-22（Asia/Taipei）。本輪由三個 `luna_worker` 平行搜尋，root 複核核心來源、程式可得性與研究假說。這是選題報告，不是實驗結果或新穎性認證。

## 建議先選哪一篇

**優先做 IGAD（NeurIPS 2025）的機制否證：跨通道獨立的頻域取樣，是否限制它偵測「單通道正常、聯合關係異常」的能力？**

建議題名：**保留跨通道頻域依賴的冪等重建式時間序列異常偵測**（Dependence-Preserving Spectral Sampling for Idempotent Time-Series Anomaly Detection）。

這個推薦是「先投入小型機制驗證」，不是直接決定整篇論文。IGAD 官方實作尚不完整；若優先考量完整程式與快速起步，第二選擇是 **CrossAD（NeurIPS 2025）的原型庫容量選擇**，但它的方法新穎性風險較高。偏好 VLM 則選 **VLM4TS（AAAI 2026）的關係異常候選生成**，成本與評估難度更高。

| 順序 | 基底方法 | 只改一個核心機制 | 為何值得研究 | 最大風險 | 目前判定 |
|---|---|---|---|---|---|
| 1 | IGAD，NeurIPS 2025 | 頻域正則化輸入的聯合取樣分布 | 官方程式可定位到未使用跨通道共變異；可做因果控制實驗 | 獨立取樣可能正是有益正則化；完整重現包缺失；取樣技巧本身並不新 | `GO_FOR_PILOT`，成效 `NOT_PROVEN` |
| 2 | CrossAD，NeurIPS 2025 | global context 的 prototype bank 容量選擇 | 作者明述最適 query/prototype 數依資料而變 | 可能只是超參數選擇；已有自適應原型方法 | `CONDITIONAL` |
| 3 | VLM4TS，AAAI 2026 | relation-aware candidate/view generator | 原本單變量 screening 可能漏掉純關係異常 | 後段 VLM 未必比 numeric detector 有價值；多圖/API 成本 | `CONDITIONAL` |
| 4 | ImAD，NeurIPS 2024 | missingness-aware temporal joint detection objective | 作者把 incomplete time series 留為未來工作 | 原作是 tabular AD，轉換成本高；與時序補值方法重疊 | `BACKUP`，非現成 TSAD 基底 |

所有改良都是本輪推論，未執行實驗。`GO_FOR_PILOT` 不代表已確認可投稿。

三路意見有分歧：串流 worker 較偏好 CrossAD 的 online scale gate；整合後保留它為旁支，因它把題目擴張到因果串流推論與新 gate，且作者直接明述的是 query/prototype 容量限制。主推薦 IGAD 的理由是可定位的取樣機制與更直接的受控否證，而非認為它必然較強。CrossAD 容量題也只保留為附條件備案，GBOC 已大幅壓縮泛用自適應原型的新穎空間。

## 搜尋範圍與證據強度

- 主時間窗：2024-10-22 至 2026-10-22；以正式發表在窗內為準，或尚未正式發表但 arXiv 首次提交在窗內。DADA、CATCH、TSAD-C 等較早 preprint 以近兩年的正式會議版本納入。
- 優先來源為使用者指定會議、期刊、OpenReview、arXiv，補充官方 GitHub。會議 main track、workshop、preprint 分開標記。
- 本輪是有界的選題搜尋，不是所有 venue 的完整 systematic review。JMLR/SIGMOD 未找到比本 shortlist 更合適且已深入核實的主候選，不代表沒有相關論文。
- root 深讀 IGAD 正式 PDF §3.3、§4.5、Appendix F，核對官方 README 與 Git tree；重讀 CrossAD 方法、Appendix G 與 repository；複核 VLM4TS、CAROTS、AnomSeer、GBOC、One-Liners 的官方發表頁，以及 CARMA、cross-channel benchmark 診斷論文。
- 三路詳細報告的推薦是各自領域內的排序；本頁是整合後排序。有衝突時，以本頁的收斂範圍、來源狀態與較保守判定為準。

## 近期文獻地圖

| 論文 / 方法 | 已確認發表狀態 | 對選題的意義 |
|---|---|---|
| [IGAD](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html) | NeurIPS 2025 main | 本輪首選基底：重建泛化過度、冪等與收緊目標 |
| [CrossAD](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c9658e8c20879632cb1cfca91d80ceb7-Abstract-Conference.html) | NeurIPS 2025 main | 跨尺度、跨視窗原型；容量問題有作者明述 |
| [CATCH](https://github.com/decisionintelligence/CATCH) | ICLR 2025 | 頻率 patch 與通道關係基線，不能把一般頻域關係建模當新意 |
| [DADA](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ca7998666c2e53cc1e882b7268414d8a-Abstract-Conference.html) | ICLR 2025 | 通用 detector；公開預訓練程式不完整，需分辨 inference 與 pretrain 重現 |
| [CAROTS](https://proceedings.mlr.press/v267/kim25aa.html) | ICML 2025 | 已使用保留／破壞依賴的資料增強；是 IGAD 改良必查近鄰 |
| [KAN-AD](https://proceedings.mlr.press/v267/zhou25u.html) | ICML 2025 | 輕量 Fourier 函數建模；提供低成本強基線的提醒 |
| [VLM4TS](https://ojs.aaai.org/index.php/AAAI/article/view/39319) | AAAI 2026 technical track | 先 screening 再 VLM；多變量延伸要先處理候選召回 |
| [VisualTimeAnomaly](https://doi.org/10.1145/3774904.3792376) | WWW 2026 | 視覺多變量／定位測試；注意合成資料外部效度 |
| [AnomSeer](https://proceedings.mlr.press/v306/zhang26aw.html) | ICML 2026 | 已做 grounded reasoning 與 RL；泛稱「用推理改善 TSAD」容易重疊 |
| [TimeRCD](https://arxiv.org/abs/2509.21190) | ICML 2026 accepted，作者 repo 公告；本輪未另核 PMLR record | 相對 context discrepancy、合成預訓練；context 題目需逐機制查重 |
| [DIVAD](https://www.vldb.org/pvldb/vol18/p1691-jacob.pdf) | PVLDB 18(6)，2025 | 異質 domain 的正常行為轉移；可做弱監督但範圍需收斂 |
| [AnoMamba](https://www.ijcai.org/proceedings/2026/276) | IJCAI 2026 | 選擇性全域依賴與重建對齊；root 本輪僅摘要核對，未列主推薦 |
| [FERDA](https://ieeexplore.ieee.org/abstract/document/11433483) | IEEE Internet of Things Journal，2026 | 污染過濾與時頻一致性已有人做；root 本輪僅摘要核對 |
| [Adaptive Conformal AD with TSFMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f54c9fc57aa6e1c72400cc127917fcf8-Abstract-Conference.html) | ICLR 2026 | 自適應 conformal 已是近鄰；不宜只加 quantile threshold 即主張新方法 |
| [When Foundation Models are One-Liners](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cf70320e93c08b39b1b29a348097a376-Abstract-Conference.html) | ICLR 2026 | 提醒 forecast/reconstruction error 不一定提供額外異常資訊 |
| [CARMA](https://arxiv.org/abs/2610.15250) | arXiv，2026-10-11；本輪未確認正式接受 | 已顯式重建 correlation；不可將新增 correlation branch 說成空白題目 |
| [Anomalies in Multivariate Time Series Benchmarks Are Mostly Univariate](https://arxiv.org/abs/2606.02670) | KDD 2026 MiLeTS workshop，非 KDD main | 常用 benchmark 不足以單獨證明 cross-channel 能力 |
| [TSB-AD](https://thedatumorg.github.io/TSB-AD/) / [TAB](https://www.vldb.org/pvldb/vol18/p2775-hu.pdf) | NeurIPS 2024 D&B / PVLDB 2025 | 統一資料、基線與指標；仍須控制標籤洩漏與假設 |

## 題目一：IGAD 的依賴保留頻域取樣

### 問題與證據

IGAD 對 reconstruction backbone 加入 idempotency 與 tightness regularization。root 已核對[正式全文](https://proceedings.neurips.cc/paper_files/paper/2025/file/ebba26f4dbcfe7318e4a263c54e9cf42-Paper-Conference.pdf) §3.3、§4.5、Appendix F。作者承認少數實驗退化、方差及計算成本；**作者沒有宣稱「忽略共變異造成退化」**。

[官方 README](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD/blob/3ea3abe94e8a5e498108a9e00e6f79b0f901b884/README.md) 的 `get_freq_means_and_stds` 沿 batch 維計算每個通道、頻率的 real/imag mean/std；`get_noise` 使用逐元素 Gaussian sampling。這可確認「取樣擾動未顯式保留跨通道共變異」，但不代表所有平均波形關係都消失。

**研究假說 H1：** 當正常行為有穩定跨通道依賴，而異常只破壞該依賴時，改變正則化輸入的聯合分布，可能讓 IGAD 學得更適合辨識關係異常的重建映射。

關鍵反駁：IGAD 約束的是 `f(f(z)) ≈ f(z)`，不是 `f(z) ≈ z`。因此 z 在正常流形外不必然是錯誤；原始獨立取樣可能提供更廣的探索與有益收緊。H1 必須靠下游可辨識性與對照實驗成立，不能只靠「生成樣本更像正常」成立。

### 單一改動

每個正頻率 k，把 C 個通道的複數係數寫成 2C 維實向量 `u_k = [Re(X_k), Im(X_k)]`，從訓練資料估計聯合 covariance。採用簡單 shrinkage：

`Sigma_k(lambda) = (1-lambda) * Sigma_k + lambda * diag(Sigma_k)`。

在相同頻率統計與取樣預算下比較 diagonal 與 full covariance。MVP 保留 loss、backbone、推論分數、threshold 不動；先用少通道資料，避免一開始加入 robust estimator、低秩、STFT、attention 等多項變更。若需要高維擴展再評估低秩與估計成本。

實數訊號的一致性要另做控制：`rfft/irfft` 或 conjugate symmetry 的修正，不能和 cross-channel covariance 同時加入後就把增益全歸因於後者。另比較每通道 real/imag 聯合、但跨通道 block-diagonal 的 sampler，以隔離跨通道效益。

### 新穎性界線

聯合 Gaussian、shrinkage covariance、多變量 phase-randomized surrogate 都是既有技巧。**僅把它們接到 IGAD 上，貢獻可能不足。** 可爭取的論文貢獻是：定位原始取樣在哪種依賴／異常結構下有效或失效、用控制實驗證明取樣幾何與異常辨識的關係，以及形成可跨 backbone 驗證的設計原則。

歷史 prior art：[Prichard & Theiler, Generating surrogate data for time series with several simultaneously measured variables（1994）](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.73.951)。此篇超出近兩年窗，但必須納入新穎性與基線檢查。

必須與 CAROTS 的依賴保留增強、CARMA 的 correlation reconstruction，以及 shared-phase surrogate 比較。不同名字或不同 loss 不足以證明新穎；完整 prior-art review 尚未完成。

### 最小否證實驗（設計，未執行）

| 階段 | 設計 | 往下做的條件 |
|---|---|---|
| G0：不訓練 | 正常多變量合成程序，控制 coupling 強弱／lag／噪聲；比較各 sampler 的 cross-spectrum、每通道 PSD、擾動幅度及多樣性 | 能在控制邊際統計與多樣性後隔離「跨通道依賴」；否則先修正對照，不進入訓練 |
| G1：小模型 | 同一個小 AE：無 IGAD、原 README IGAD、symmetry-only、block-diagonal、joint covariance、shared-phase surrogate；固定 loss 搜尋預算 | 在純關係異常測試上有穩定成效，且不是只因 symmetry 修正、較大超參數搜尋或取樣幅度不同 |
| G2：外部驗證 | 第二種具跨通道能力的 backbone、預先選定的真實 TSB-AD-M subsets；另報純單通道、關係與混合異常 | 合成機制結果可外推，正常噪聲下誤報不惡化；若只有合成收益，只能宣稱受控場景貢獻 |

G1 至少包含 Pinet 等人的 NOISEFLIP/NPROLL 類控制、正常相關擾動、幅度異常與不同正常 operating modes。CI detector 是負對照，簡單 lagged linear residual/Mahalanobis detector 是必要強基線；不能只打敗大型神經方法。

資料以 train／validation／test 時間順序隔離，重疊視窗在邊界留 gap。normal-only 設定必須明示資料假設；不能用 test labels 挑乾淨 prefix。另以 train contamination sweep 測穩健性，測試標籤只用於最後評估。

建議主要指標：純關係異常 subset AUPRC、整體 VUS-PR、固定校準規則下 event recall 與 false alarms；另報偵測延遲、訓練時間和峰值記憶體。5 個 seed 是起點；統計以獨立 series/event cluster 為單位，而非把高度相依的 windows 當獨立樣本。

**停止條件：** G1 無穩定改善；shared-phase 或簡單線性 detector 已解決問題且新方法無額外價值；收益只來自 symmetry/尺度修正；或要靠 test-label tuning 才成立。停止是正常研究結果，不再堆疊模組挽救。

### 實作可得性

2026-10-22 查核 IGAD main commit `3ea3abe94e8a5e498108a9e00e6f79b0f901b884`：Git tree 只有 README、MIT LICENSE、Architecture 圖與目錄 placeholder，未見 README 提及的完整 models、`train.sh`、`IGN_Ordinary.py`。狀態是 **`PARTIAL_CODE`**。可依 snippet 實作小模型機制測試，不能稱為重現作者主表。這是第一個實務 gate。

## 題目二：CrossAD 的資料依賴原型容量

[CrossAD 全文 Appendix G](https://arxiv.org/html/2510.12489v1#A7) 明說最佳 query/prototype 數因資料集而異。它本來就有 period-aware query router 和訓練時 EMA prototypes；不能再把「加入動態 routing」當全新發現。

收斂題名：**無測試標籤的 CrossAD 原型容量選擇**。先只在訓練階段依 assignment occupancy／held-out normal representation distortion 選 global prototype bank 大小 K，query library、尺度、loss、threshold 固定；推論不更新。研究問題是這些無標籤 proxy 是否真的預測異常辨識的最佳容量，而不只是降低正常重建誤差。

比較原作者固定 K、同搜尋預算的固定 K sweep、random K、簡單 complexity penalty、參數量相當的版本。增加 K 的模型要報完整訓練成本；不能只比推論。若 adaptive selector 不優於簡單固定選擇，或只有調參收益，方法論文價值偏弱。

直接撞題：[GBOC（AAAI 2026）](https://ojs.aaai.org/index.php/AAAI/article/view/39722) 已用 density-guided splitting 形成自適應正常原型。新方法必須有 CrossAD 特定的跨尺度選擇理由與跨資料泛化證據，不能只套通用 clustering。

[官方 repository](https://github.com/decisionintelligence/CrossAD) 的預設分支 `dev_tsb-ad`，本輪 SHA `ff0fb2d41291b76452898910312dd38ed3389bf3`。已核對 models、train/test scripts、run entrypoints 存在；未執行，未在 tree 發現獨立 LICENSE。可得性比 IGAD 完整，不等於已成功重現。

## 題目三：VLM4TS 的關係異常候選生成

基底為 [VLM4TS（AAAI 2026）](https://ojs.aaai.org/index.php/AAAI/article/view/39319)。原本先做視覺 screening，再讓 VLM 檢查候選。若兩個感測器分別都正常、但彼此關係失常，單通道 screening 可能完全不提案；再強的後段 VLM 也無法修復候選召回為零。

只改 candidate/view generator：保留原 univariate 候選，另加入由訓練／固定歷史 prefix 估計的 lagged-relation residual 候選，對候選對應通道生成對齊圖；後段 VLM、prompt、驗證規則固定。不是同時新增 RL、校準器與 agent pipeline。

先驗證 proposal recall、relation-only recall、同 candidate/token budget 的 random/fixed grouping，以及 numeric-only relation detector。如果 numeric-only 就達到相同或更佳結果，不能主張 VLM reasoning 是增益來源。AnomSeer、VisualTimeAnomaly/TSAD-Agents 與 TimeRCD 是必要近鄰；API 型號、版本和成本要固定記錄。

## 共通評估要求

1. 不能用 best test F1 選 threshold 作主結果；threshold 在 train/validation 固定，或使用預先指定的無標籤串流規則。
2. 不以 point-adjusted F1 單獨作結論。至少報 AUPRC/VUS-PR、事件指標、正常段誤報；指標本身也要做 no-skill sanity check。
3. 「多變量資料上改善」不等於「用到了跨變量關係」。必須加入純關係異常、依賴破壞控制與 CI baseline。
4. online 必須用只見過去的資訊；若需要完整 window 才輸出，延遲須把 window 等待時間計入。沒有物理時間戳的 dataset，用每固定點數誤報，不能硬稱每小時誤報。
5. 缺值是 nuisance 還是 anomaly 必須先定義；不能同時把 dropout 當正常補值、又用它當異常標籤而不區分。
6. 本輪沒有 GPU/API 呼叫、模型訓練、資料集下載或實驗結論；只下載一份 IGAD 論文到系統暫存作全文查核。

## 詳細報告

- [多變量、頻域、污染與缺值](multivariate_methods.md)
- [Foundation models、zero-shot 與 VLM](foundation_models.md)
- [串流、概念漂移與事件層級評估](streaming_evaluation.md)

既有 Round 1–3 文件未修改。本輪只新增獨立 TSAD 研究文件；不改寫先前 forecasting 選題或實驗結論。
