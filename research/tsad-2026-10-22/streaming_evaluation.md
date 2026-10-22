# TSAD 近兩年研究：streaming、concept drift、calibration、threshold 與 event-level evaluation

> 本檔保留串流 worker 的分領域建議及反向審查。整合後的主排序與單一機制選擇請看 [總報告](README.md)：online scale gate 為旁支，未被選為本輪主推薦。GBOC 對 prototype 容量題的重疊是風險證據，不表示它直接解決 scale gating。

研究範圍：2024-10-22 至 2026-10-22。只把論文原文、官方 proceedings/OpenReview/arXiv、作者或官方 code/artifact 頁面當作證據。`作者明述` 是原文直接提出的問題、限制或 future work；`研究推論` 是由這些證據提出的可否證研究設計。這份文件沒有跑模型，也沒有把 leaderboard 結果當成可部署保證。

## 候選總表

| 論文（venue/date） | code / artifact 核驗 | 作者明述的未解問題 | 可作論文的改良與可否證假說 |
|---|---|---|---|
| [The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark](https://papers.nips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)（NeurIPS 2024 D&B；2024） | [TSB-AD GitHub](https://github.com/TheDatumOrg/TSB-AD)，Apache-2.0，公開資料、程式與 benchmark | 1070 條、40 datasets、40 detectors；作者主張 VUS-PR 較可靠，並把 threshold setting 視為主要研究焦點之外的問題；checklist 明載主實驗固定 seed 單次執行。這些是 paper 的 protocol 描述，不把「缺少 streaming/drift protocol」誤寫成作者的明示 limitation。 | **TSB-Stream-Eval**：在 TSB-AD-U/M 外加嚴格 chronological split；預先指定一段最前面的 calibration segment，假設該段 normal-only，不依賴知道第一個 anomaly 的 oracle；其後固定 threshold，並以 event recall、delay、false-alarm rate、alarm cardinality 與 VUS-PR 同時評估。H1：在無 test-label、無 post-hoc PA 的條件下，排名與 peak-F1/VUS-PR 排名顯著不同，且 calibration policy 對 drift 的影響大於模型架構差異。 |
| [Adaptive Anomaly Detection in the Presence of Concept Drift: Extended Report](https://arxiv.org/abs/2506.15831)（arXiv；2025-06-18） | [AnDri code/data](https://github.com/mac-dsl/AnDri)，README 與 tests/sample notebook 可取得 | AnDri 以 dynamic normal model、AHC 與 active/inactive pattern 共偵測 drift/anomaly；作者明說下一步是 dynamic currency-window size 與 native multivariate TS。Paper 的線上程序需 initial normal model，多變量實驗採逐維處理再用 `l2` 合併，評估報告 AUC/peak-F1；後兩點是讀取到的 protocol，不冒充作者的 future-work claim。 | **Drift-Calibrated AnDri**：先只改一個機制：adaptive currency-window size W；normal-model update gate、score threshold、AHC 與逐維 multivariate aggregation 全部固定。H2：在 gradual、recurring、abrupt drift 混合串流中，adaptive-W 能降低 false alarms/重複重訓成本，同時維持 event recall 與 detection delay。另以固定 W 的強化版 grid search（同一 validation budget、含 per-dataset 最佳 W）作主要比較；若 adaptive-W 不能在 unseen stream 勝過該 fixed-W oracle-like baseline，假說失敗。 |
| [Unsupervised Anomaly Detection in Multivariate Time Series across Heterogeneous Domains](https://www.vldb.org/pvldb/vol18/p1691-jacob.pdf)（PVLDB 18(6)，2025；arXiv 2503.23060） | [DIVAD repository](https://github.com/exathlonbenchmark/divad)，PVLDB 明載 source/data/artifacts 已公開，Apache-2.0 | DIVAD 將 normal-behavior shift 視為 domain generalization，Dense/Rec DIVAD-G/GM 在 Exathlon 報告最大 peak-F1 約 15–20% 改善；作者明列 future work：few-label weak supervision、移除 anomaly signal 的 robustness、explainability。評估以 peak-F1/AUC 與 offline train/online inference 定義為主。 | **Weakly-supervised Explainable DIVAD**：以 0、0.1%、1%、5% noisy anomaly labels 作 label-budget sweep，加入 domain-invariant/condition-specific causal attribution，並以 Exathlon root-cause/effect intervals 做 event-level attribution。H3：少量、可污染 labels 在跨 domain leave-one-domain-out 下能提高事件召回與 top-k root-cause precision，且不破壞 zero-label 的 domain-shift robustness。 |
| [CrossAD: Time Series Anomaly Detection with Cross-scale Associations and Cross-window Modeling](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c9658e8c20879632cb1cfca91d80ceb7-Abstract-Conference.html)（NeurIPS 2025；arXiv 2510.12489，2025-10-14） | [官方 CrossAD code](https://github.com/decisionintelligence/CrossAD)，API inspected at commit `ff0fb2d41291b76452898910312dd38ed3389bf3`, default branch `dev_tsb-ad`; models/train/test scripts/metrics present，inspected tree 未見 LICENSE | CrossAD 已處理 cross-scale reconstruction 與 cross-window global context；Appendix G 明說最佳 query/prototype 數會因 dataset 改變，目前使用統一參數，未來要依 data characteristics 自動調整。Paper protocol 另讀到 non-overlap windows 與 SPOT threshold；這兩點是實作描述，不寫成作者的 open-problem claim。 | **單一改良：Adaptive-Scale CrossAD**。只加入一個 online scale gate，依窗口的 multi-scale score disagreement/complexity 選擇既有尺度的子集；query library 大小、prototype 數、SPOT/threshold、backbone 與 loss 全部固定。H4：在不同 anomaly duration、trend/log drift、dropout/noise 下，scale gate 能提高 event recall/earliness，且在相同 GPU/latency budget 下不劣於 fixed-scale。比較必須包含：原始 fixed-scale、同一 validation budget 的 fixed-scale grid search、以及每 dataset 在 validation 上選出的最佳固定尺度；若 adaptive gate 不能在 chronological unseen stream 勝過最佳固定尺度，假說失敗。Calibration 使用預先固定的 chronological calibration segment，假設 normal-only；不使用「知道 anomaly 起點」的 oracle。 |
| [ScatterAD: Temporal-Topological Scattering Mechanism for Time Series Anomaly Detection](https://proceedings.neurips.cc/paper_files/paper/2025/file/4b52b3c50110fc10f6a1a86055682ea2-Paper-Conference.pdf)（NeurIPS 2025；arXiv 2509.24414，2025-09-29） | [ScatterAD GitHub](https://github.com/jk-sounds/ScatterAD)，MIT，含 model/solver/metrics/scripts | NeurIPS checklist 的 limitations 明列 graph-construction quality、static topology、缺乏 explicit causality；Appendix K future work 明列 adaptive graph for streaming/non-stationary、causal discovery、semi-supervised/active learning。作者也展示 Aff-F1 在 SWAN 對一個 timestep shift 可由 1.0 降到 0.065，且 threshold `δ` 是重要 hyperparameter。 | **Drift-gated Causal ScatterAD**：以 change-point/graph-drift gate 更新 temporal graph，加入稀疏 causal prior 與 event-aware score calibration；保留 static graph、random/KNN topology 與原始 `δ` 作 ablation。H5：在 graph topology 變動和 sensor dropout 下，drift-gated causal graph 能改善 root-cause top-k 與 event delay；若只改善 PA-F1、而 Aff-F1/VUS-PR/event metrics 不改善，假說視為失敗。 |
| [Benchmarking IoT Time-Series AD with Event-Level Augmentations](https://ismart.ece.mcgill.ca/ASTAD_Papers/14_Benchmarking_IoT_Time_Serie.pdf)（AAAI-26 ASTAD workshop accepted paper；2026；arXiv 2602.15457） | PDF 說「code/data in Supplementary materials」、ASTAD accepted-paper page 有 PDF；本輪未找到作者獨立 public repo，故 code 狀態標為 **supplementary claimed / repo not located** | 以 zero test-time calibration、fixed validation thresholds、event aggregation，加入 sensor dropout、linear/log drift、noise、window shift 與 sensor probing；14 models、5 public + 2 industrial datasets。Conclusion 明說 event definitions 與 stress severity 目前固定，下一步是 data-specific stress testing。 | **Cross-domain Stress/Calibration Benchmark**：把固定 severity/event definitions 擴展成 dataset-agnostic 的因果/運轉狀態 stress generator，加入 univariate TSB-AD 與公開 multivariate domain splits，並比較 frozen threshold、prequential conformal、drift-triggered recalibration。H6：在不看 test labels 的情況下，data-specific stress calibration 能預測模型 ranking reversal；若 fixed protocol 與 adaptive protocol 排名一致，則不支持該假說。 |

## 讀取深度與直接證據

### TSB-AD（NeurIPS 2024）

- 讀取：NeurIPS abstract、31-page paper PDF 的 dataset construction、evaluation-measure analysis、benchmark results、Appendix D 與 checklist，另讀官方 GitHub README。
- 作者明述：官方摘要寫明 1070 high-quality series、40 datasets、40 algorithms、VUS-PR 與 unified hyperparameter tuning；PDF 的 discussion 指出 statistical/simple methods 常勝、foundation models 對 point anomalies 有潛力、sequence anomalies 仍弱，且提醒 foundation pretraining contamination。PDF checklist 明載主實驗 fixed random seed 單次執行；code/data URL 為官方 GitHub。
- 研究推論：TSB-AD 適合作為共同資料/演算法底座，但若論文只報 max/peak threshold metrics，仍無法回答線上部署的固定 threshold、alarm delay、drift recovery 與 false-alarm budget。

### AnDri（arXiv 2025）

- 讀取：arXiv HTML 全文（含 Algorithms 1–7、online detection、evaluation、ablation、efficiency、Conclusion）與作者 PDF/官方 GitHub README。
- 作者明述：online processing 需要 initial normal model；active set 由 currency window 維護，空 active set 才觸發 AHC model update；作者明說 next steps 是動態 W 與 native multivariate TS。Online examples 也承認新 pattern 尚未 active 時會產生暫時 false positives，並提及小 reporting delay 可緩和。
- 研究推論：最小且可驗證的改良是先改 adaptive W/false-positive guard，再改 native multivariate；不要把「AUC/peak-F1 提升」直接說成低延遲、低誤警的線上優勢。

### DIVAD（PVLDB 2025）

- 讀取：PVLDB 14-page full PDF（problem formulation、domain generalization、DIVAD variants、Exathlon/ASD experiments、runtime、conclusion）與官方 repository。
- 作者明述：normal shifts 被形式化為 domain shift；Dense DIVAD-G/GM 在 Exathlon 最大 peak-F1 0.79/0.76 對 TranAD 0.66；future directions 明列 weak supervision、few anomaly labels、anomaly-signal removal robustness、explainability。
- 研究推論：弱監督與 root-cause 是有作者授權的直接延伸；需要把 label budget、label noise、leave-one-domain-out 和 event-level attribution 寫入 protocol，否則只是換 loss 後在相同 domain 內再調 peak-F1。

### CrossAD（NeurIPS 2025）

- 讀取：arXiv HTML 全文（method、SPOT threshold、experiments、Appendix D/G）與官方 NeurIPS abstract、官方 GitHub README。
- 作者明述：cross-scale associations 與 global multi-scale context 解決固定 window；Appendix G 明說 query/prototype 最佳數依 dataset 而異，目前用統一參數，未來做自動調整。
- 研究推論：paper 另採 SPOT threshold 與 non-overlap windows；這是實作 protocol，不是作者明示的 future work。單篇改良應只選 scale gate，並以 streaming/prequential split 和 latency/compute budget 驗證，避免變成 per-dataset hyperparameter sweep。

### ScatterAD（NeurIPS 2025）

- 讀取：NeurIPS 32-page full PDF（method、12 metrics、limitations checklist、threshold sensitivity、dynamic topology experiment、Appendix K）與 MIT GitHub。
- 作者明述：限制是 static topology、graph construction quality、缺少 explicit causality；future work 是 streaming adaptive graph、causal discovery、semi-supervised/active learning。作者也承認 Aff-F1 對 SWAN 的單步 localization shift 過度敏感。
- 研究推論：這篇適合做 drift/graph adaptation，但 GDME 已同時使用 dynamic graph 監 drift；要有新意必須加 event-level calibration、causal root-cause validity 或 zero-test-calibration stress，而非只把 graph 每窗重建。

### AAAI-26 ASTAD event-level benchmark

- 讀取：ASTAD accepted-paper page、9-page PDF 全文（protocol、datasets、model cohorts、results、conclusion/limitations）與 arXiv abstract。
- 作者明述：固定 validation threshold、zero test-time calibration、event aggregation；stress 包含 sensor dropout、linear/log drift、additive noise、window/phase shift；14 models 在 7 datasets 下 ranking 會翻轉。Conclusion 的 limitation 是 stress severity 由 validation statistics 正規化且 event definitions 固定，下一步是 data-specific stress testing。
- 研究推論：這篇應作為任何「deployment-aware TSAD」方法的必備 baseline/protocol；若新論文再提出固定 event stress + zero-calibration，而沒有跨 univariate/multivariate、動態事件語意或 threshold policy 的差異，容易被判為重複。

## 最值得先做的三個論文題目

### 1. Adaptive-Scale CrossAD under drift（首選；只改一個機制）

基底是 CrossAD。作者明述的是 query/prototype 最佳數會因 dataset 而異；本研究不把這句 future work 當授權，而是提出一個有界的替代假說：只加入 online **scale gate**，依窗口內既有多尺度分數 disagreement/complexity 選擇尺度子集。query library 大小、prototype 數、backbone、loss、SPOT/threshold 全部保持不變。threshold 由預先固定的 chronological calibration segment 選取，並標註其 normal-only assumption；不假設已知第一個 anomaly 的位置，也不使用 test labels。

資料用 TSB-AD-M、SWaT/WADI/SMD，加 AAAI stress：dropout、linear/log drift、noise、window shift；GBOC 作為已具 adaptive-normal-prototype 的額外 baseline。主要結果用 event recall、median/90th-percentile delay、false alarms per hour、alarm cardinality、VUS-PR、Aff-F1、GPU latency/memory；peak-F1 只能當輔助。

可否證條件：在三種以上 drift/stress regime、至少五個 datasets、固定 compute budget 下，adaptive gate 必須勝過原始 fixed-scale 與同 validation budget 的 fixed-scale grid search；另報每 dataset validation 選出的最佳固定尺度作強基線。若 adaptive gate 不能在 chronological unseen stream 勝過最佳固定尺度，或只改善 VUS-PR 而 event recall/delay 沒改善，假說失敗。

### 2. Drift-Calibrated AnDri：adaptive currency window + contamination-safe event gate

基底是 AnDri，直接對應作者明列的 dynamic W 與 native multivariate future work。若要維持單一機制版本，先只改 adaptive currency-window size W；normal-model update gate、score threshold、AHC 與逐維 multivariate aggregation 全部固定。與固定 W、原始 AnDri、SAND、CANDI/GDME 比較，使用 prequential stream，報告新 pattern activation delay、false positives caused by inactive patterns、retraining/cluster cost、event detection delay 與 recall。

可否證條件：在 synthetic + real 的 gradual/recurring/abrupt drift 混合序列中，adaptive W 必須改善至少一個 drift-specific 指標且不犧牲 anomaly-event recall；比較要包含同一 validation budget 的 fixed-W grid search 和 validation 上的最佳固定 W。若改良來自看見 test labels 或事後 threshold，拒絕結果。

### 3. Weakly-supervised Explainable DIVAD with event/root-cause calibration

基底是 DIVAD；這是作者明示的 weak supervision/explainability 延伸。以 few noisy labels 做 anomaly-signal removal，保留 domain-invariant normal representation，再以 attribution head 或 intervention test 輸出 root-cause variables。Exathlon 的 root-cause/effect labels 可做主要驗證，ASD 做 unseen-domain transfer。結果除了 VUS-PR/peak-F1，還要報 top-k root-cause precision/recall、event-level delay、calibration error 與 label budget curve。

可否證條件：在未見 target domain、label budget 不超過 1% 且加入標籤污染時，至少一個 event/root-cause 指標顯著優於 DIVAD-GM 和 TranAD；若只有 in-domain peak-F1 上升，不能宣稱 explainable domain generalization。

## 有界反向審查與 IGAD 比較

CrossAD 首選題目若同時改 scale、query、prototype 與 calibration，會有四個自由度，無法知道增益來自哪一項，也很容易被較好的固定超參數搜尋擊敗。修訂後只保留一個新機制：**online scale gate**。所有 query/prototype、backbone、loss、threshold 與 SPOT 設定固定；主要對照是原始 fixed-scale、同 validation budget 的 fixed-scale grid search，以及 validation 上最佳固定尺度。這使得失敗條件清楚：若 scale gate 在 chronological unseen stream 不能勝過最佳固定尺度，題目不成立。

IGAD 的官方 NeurIPS 摘要、root 暫存的 59-page PDF（讀取 Sections 3、4.2–4.5、Appendix E.3/E.5/E.6/F）與 repository 顯示：它對每個 time interval/variable 的 FFT real/imaginary components 估計分布，再獨立 sampling、IFFT 形成擾動樣本，配合 idempotent/tightness objectives 收緊 normal manifold；作者已有 objective ablations、frequency-resampling vs time-domain PCA、noise stress 與 Nyquist verification，但仍明說少數 performance drops unexplained、部分結果標準差偏大、large-model complexity 需後續處理（[official paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html)、[official code](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD)）。若研究題目改成「joint frequency sampling」，最大否證風險是增益其實來自 perturbation distribution/energy 或 existing idempotent/tightness regularization，而非 joint sampling；原始 IGAD 的獨立 real/imag sampling 沒有證明跨 channel phase/coherence，joint covariance 反而可能把 anomaly-like spectral pattern 寫入 normal manifold，或在有限窗口產生 aliasing/不真實波形。最低限度要在原論文既有 ablations 之外加入：joint sampling only（關閉 idempotent/tightness）、idempotent/tightness only（關閉 sampling）、matched-energy time-domain augmentation、channel/phase-shuffle control、以及 cross-channel covariance/phase-preserving control；並在未參與 sampling 的真實 noise/dropout/drift 與 event-level metrics 上驗證。若 joint sampling 不能勝過 augmentation-only 與 matched-energy time-domain controls，或只在 synthetic perturbations 改善，應判定機制沒有被證明。

以「單一方法改良、可隔離否證、可公平勝過強 fixed baseline」為標準，CrossAD 的單一 scale gate 比 IGAD 的 joint-frequency-sampling 延伸更適合先做，但 GBOC 必須加入 baseline。CrossAD 可直接用 fixed-scale grid search、GBOC granular-ball prototypes、以及 stress/prequential split 作強對照；若 scale gate 只在 nominal clean set 勝出，或不能改善跨尺度事件 under drift，題目應收回。IGAD 的 frequency sampling、idempotent loss、tightness loss 與多 backbone 交互作用較多，雖然原文已做部分 objective/PCA/noise/Nyquist checks，仍須完成新的 joint/coherence/equal-energy controls 才能證明新增 sampling 機制本身有效。IGAD 適合在有足夠時間做機制分離與頻譜/相位診斷時再選。

## 撞題與避免重複

以下不是主候選，而是提交前必須明確區分的近鄰工作；本輪用 exact-title、abstract/keyword、venue page 與 code search 做 preliminary collision search，不能視為完整 systematic review。

| 近鄰工作 | 已有內容 | 對本研究題目的限制 |
|---|---|---|
| [GDME: A Graph-based Framework for Online TSAD Using Model Ensemble](https://arxiv.org/abs/2601.01403)（arXiv 2026-01-04） | dynamic model pool、score-correlation graph、community selection、graph structural drift；作者報七個 series、最高 AUC +24%，future work 是更多 graph structure。 | 不要把「dynamic graph + drift detection」單獨當 novelty；CrossAD 題目需聚焦單一 scale gate，AnDri 題目需聚焦 adaptive W。GDME 的 drift threshold 0.2–0.4 也不能直接沿用，應做 prequential calibration。 |
| [GBOC: Finding Time Series Anomalies Using Granular-Ball Vector Data Description](https://ojs.aaai.org/index.php/AAAI/article/view/39722) / [code](https://github.com/notshine/GBOC)（AAAI 2026-03-14） | GVDD 以 density-guided hierarchical splitting/refinement 建立 data-adaptive granular-ball normal prototypes；官方 repository 公開，MIT license。 | GBOC 已覆蓋「自適應 normal prototypes、減少 prototype 數、密度分裂/精煉」這條路線；因此 CrossAD 不應再把 automatic K/prototype 數作主要 novelty。scale-gate 題目必須把 GBOC 作 multivariate baseline，並證明跨尺度事件/streaming drift 的額外價值；否則固定參數搜尋或 GBOC 可能已足以解釋增益。 |
| [CANDI](https://ojs.aaai.org/index.php/AAAI/article/view/38524) / [code](https://github.com/kimanki/CANDI)（AAAI 2026-03-14） | FPM 挑 potential false positives，SANA 只更新 lightweight residual，TTA under distribution shift，AUROC 最多 +14%，使用少於 2% test data。 | 任何「test-time adaptation under drift」題目都必須比較 CANDI；若主張 zero-test-calibration，不能偷偷把 unlabeled test adaptation 當成 calibration-free。 |
| [Adaptive Conformal Anomaly Detection with TSFMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/f54c9fc57aa6e1c72400cc127917fcf8-Abstract-Conference.html)（ICLR 2026；[arXiv](https://arxiv.org/abs/2604.20122)） | weighted-quantile conformal bounds、adaptive weights、p-value/false-alarm interpretation、distribution-shift calibration。 | 新 threshold/calibration 論文必須區分 event-level alarm budget、drift guard、multivariate root-cause 或 stress protocol；只換 quantile/conformal score 很可能重複。 |
| [When Foundation Models are One-Liners](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cf70320e93c08b39b1b29a348097a376-Abstract-Conference.html) / [replication data](https://rdr.kuleuven.be/dataset.xhtml?persistentId=doi:10.48804/MCVI4N)（ICLR 2026） | 系統比較 MOMENT、Chronos、TimesFM、Time-MoE、TSPulse 與 moving-variance/squared-difference；作者結論是 TSFM error score 常退化成 one-liner，並建議 multi-horizon、hidden representation、fine-tuning。 | 不要再做「單步 forecast/reconstruction error + 一個 ensemble」；若使用 TSFM，必須先打敗 one-liner，並以 per-series intermediate scores、long-sequence event recall、multi-horizon ablation 證明機制。 |
| [Did We Actually Fix It?](https://arxiv.org/abs/2607.11969)（arXiv 2026-07-17） | 對 12 個 post-PA metrics 做 adversarial/no-skill stress；指出 affiliation-F1 與 ROC variants 可被 game，VUS-PR 也非所有 benchmark 安全。 | 任何 metric 改良必須有 no-skill/adversarial baseline、per-benchmark gameability 與 PR/ROC 分析；不能引用 VUS-PR「最可靠」就停止驗證。 |

## 建議的最小可投稿實驗矩陣

1. **資料切分**：train normal-only → 預先固定的 chronological calibration segment（假設 normal-only；不得用「第一個 anomaly 發生點」作 oracle）→ strictly chronological test stream；另外做 cross-domain leave-one-domain-out。若要研究 calibration contamination，另設明確污染比例，不把它藏在 tuning。
2. **壓力條件**：clean、sensor dropout、additive noise、linear/log drift、window/phase shift、gradual/abrupt/recurring drift；severity 在 validation 固定，test 不再調參。
3. **比較組**：原始方法、作者推薦 baseline、簡單 statistical one-liners、CANDI/GDME（若是 multivariate drift）、fixed threshold、SPOT、conformal/quantile gate。
4. **指標**：event recall/precision、median and P90 detection delay、false alarms per hour、alarm cardinality、time-to-recovery、VUS-PR/VUS-ROC、Aff-F1/Range-AUC；另報 calibration error 與 compute/latency/memory。
5. **失敗判準**：任何使用 ground-truth test label 選 threshold、事後 point-adjust 將整段補成 TP、或只在單一 dataset/單一 seed 顯著的結果，都不能支持「online robust」或「deployment-ready」宣稱。

## 原始來源索引（依優先順序）

- NeurIPS 2024 TSB-AD：[official abstract](https://papers.nips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)、[full PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)、[code](https://github.com/TheDatumOrg/TSB-AD)。
- AnDri：[arXiv](https://arxiv.org/abs/2506.15831)、[author PDF](https://www.cas.mcmaster.ca/~fchiang/pubs/andri.pdf)、[code](https://github.com/mac-dsl/AnDri)。
- DIVAD：[PVLDB full PDF](https://www.vldb.org/pvldb/vol18/p1691-jacob.pdf)、[arXiv](https://arxiv.org/abs/2503.23060)、[code](https://github.com/exathlonbenchmark/divad)。
- CrossAD：[NeurIPS official abstract](https://proceedings.neurips.cc/paper_files/paper/2025/hash/c9658e8c20879632cb1cfca91d80ceb7-Abstract-Conference.html)、[arXiv](https://arxiv.org/abs/2510.12489)、[official code](https://github.com/decisionintelligence/CrossAD)。
- ScatterAD：[NeurIPS full PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/4b52b3c50110fc10f6a1a86055682ea2-Paper-Conference.pdf)、[arXiv](https://arxiv.org/abs/2509.24414)、[code](https://github.com/jk-sounds/ScatterAD)。
- GBOC：[AAAI official page](https://ojs.aaai.org/index.php/AAAI/article/view/39722)、[arXiv](https://arxiv.org/abs/2511.12147)、[official code](https://github.com/notshine/GBOC)。
- IGAD：[NeurIPS official abstract](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ebba26f4dbcfe7318e4a263c54e9cf42-Abstract-Conference.html)、[official code](https://github.com/ProEcho1/Idempotent-Generation-for-Anomaly-Detection-IGAD)；完整 PDF 於本輪讀取 `C:\Users\kuo\AppData\Local\Temp\tsad-igad-neurips2025.pdf`。
- AAAI-26 ASTAD event benchmark：[accepted-paper page](https://ismart.ece.mcgill.ca/astad3/)、[full PDF](https://ismart.ece.mcgill.ca/ASTAD_Papers/14_Benchmarking_IoT_Time_Serie.pdf)、[arXiv](https://arxiv.org/abs/2602.15457)。
