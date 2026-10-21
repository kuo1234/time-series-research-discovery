# 參考文獻（可核實來源）

核對日期：2026-10-21。標記說明：
- `[FT]`：已取得全文，並以關鍵段落閱讀（方法、實驗、限制）。
- `[ABS]`：只讀摘要、alphaXiv 索引摘要或檢索片段。
- `[CODE]`：已檢查官方 repo、程式碼或公開 artifact。
- `[META]`：只核對書目資料（Crossref 或官方頁面）。
- 「未重新核對」：在本輪中只提及、沒有查證。

arXiv 編號可直接以 `https://arxiv.org/abs/<id>` 查閱。本 repo **不存放**任何論文 PDF。

## A. 保留候選的核心文獻

| 簡稱 | 書目 | 識別碼 / 連結 | 標記 |
|---|---|---|---|
| Chronos-2 | Ansari et al., *Chronos-2: From Univariate to Universal Forecasting*, 2025 | arXiv 2510.15821；https://github.com/amazon-science/chronos-forecasting（Apache-2.0）；HF `amazon/chronos-2` | `[FT][CODE]` |
| SensorFault-Bench | Windmann et al., *Benchmarking Sensor-Fault Robustness in Forecasting*, 2026 | arXiv 2605.10822；https://github.com/awindmann/SensorFault-Bench（Apache-2.0；已讀 `models/chronos2.py`、`paper_artifact/R/data/backbone_scenario_heatmap_data.csv`、`paper_artifact/compute_accounting/compute_aggregates.csv`、`data/README.md`） | `[FT][CODE]` |
| SPOT/DSPOT | Siffer et al., *Anomaly Detection in Streams with Extreme Value Theory*, KDD 2017 | doi 10.1145/3097983.3098144；作者公開 PDF（amossys.fr）；libspot：https://github.com/asiffer/libspot（LGPL-3.0）；原版 `spot.py` 收錄於 https://github.com/imperial-qore/TranAD（`src/spot.py`）與 https://github.com/NetManAIOps/OmniAnomaly（`omni_anomaly/spot.py`） | `[META][ABS][CODE]` |
| TSB-AD | Liu & Paparrizos, *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark*, NeurIPS 2024 Datasets & Benchmarks | https://github.com/TheDatumOrg/TSB-AD（Apache-2.0）；NeurIPS proceedings 頁面 | `[ABS][CODE]` |
| Uray et al. | Uray et al., *Exploring Zero-Shot Foundation Models for Multivariate Time Series Anomaly Detection*, 2026 | arXiv 2607.12454 | `[FT]` |

## B. 最直接的重疊與支持證據

| 簡稱 | 書目 | 識別碼 | 標記 |
|---|---|---|---|
| GITCO | *GITCO: Gated Inference-Time Context Optimization in TSFMs*, 2026 | arXiv 2606.05332；https://github.com/birla-ai-labs/gitco（repo 存在，未標授權） | `[ABS]` |
| t0 report | *t0: A Time-Series Foundation Model for Forecasting with Context*, 2026 | arXiv 2609.24559（第 5.3 節，缺值穩健性） | `[ABS]` |
| TSFM 能源 benchmark | *Time Series Foundation Models for Energy Load Forecasting on Consumer Hardware: A Multi-Dimensional Zero-Shot Benchmark*, 2026 | arXiv 2602.10848 | `[ABS]` |
| Ferro & Segers | Ferro & Segers, *Inference for Clusters of Extreme Values*, JRSS-B, 2003 | doi 10.1111/1467-9868.00401 | `[META]` |
| Süveges & Davison | Süveges & Davison, *Model Misspecification in Peaks over Threshold Analysis*, Annals of Applied Statistics, 2010 | doi 10.1214/09-AOAS292；arXiv 1010.1357 | `[ABS]` |
| FluxEV | *FluxEV: A Fast and Effective Unsupervised Framework for Time-Series Anomaly Detection*, WSDM 2021 | doi 10.1145/3437963.3441823 | `[META]` |
| Adaptive EVT | *Structure-Aware Unsupervised Anomaly Detection for Spacecraft Telemetry with Adaptive EVT Thresholding*, 2026 | arXiv 2609.10017 | `[ABS]` |
| SCS / MACS | Segmented Confidence Sequences 與 Multi-Scale Adaptive Confidence Segments（標題未核對） | arXiv 2508.06638 | `[ABS]` |
| DCDSPOT | *Spacecraft Telemetry Anomaly Detection Based on Parametric Causality and Double-Criteria Drift Streaming Peaks over Threshold*, Applied Sciences 12(4):1803, 2022 | https://www.mdpi.com/2076-3417/12/4/1803 | `[ABS]` |
| NCL | *Normality Constraint Learning: Adapting Foundation Models for Time Series Anomaly Detection*, 2026 | arXiv 2610.06453 | `[ABS]` |
| Anlu | *Anlu: Enabling In-Context Time Series Anomaly Detection in Foundation Models via Counterfactual Supervision*, 2026 | arXiv 2610.06180 | `[ABS]` |
| TimeRCD | *Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy*, 2025 | arXiv 2509.21190 | `[ABS]` |
| IBM adaptive conformal AD | *Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring*, 2026 | arXiv 2604.20122 | `[ABS]` |
| ChronosAD | *ChronosAD: Leveraging Time Series Foundation Models for Accurate Anomaly Detection*, 2026 | arXiv 2606.01300；https://github.com/intelligolabs/ChronosAD | `[ABS][CODE: repo 存在]` |

## C. 支持 landscape 與淘汰判斷的文獻

TSAD 流程與 benchmark：
- *Disjoint or Overlapping? Inference Windowing for Reconstruction-Based Time Series Anomaly Detection*, arXiv 2606.09874 `[ABS]`
- *Anomalies in Multivariate Time Series Benchmarks Are Mostly Univariate*, arXiv 2606.02670（MiLeTS@KDD 2026；程式碼 https://github.com/marcpinet/mtsad-benchmarks-are-mostly-univariate，MIT）`[ABS][CODE: repo 存在]`
- *In a Streaming World, Should You Stand Still? A Comprehensive Benchmark of Anomaly Detection in Streams*, arXiv 2609.39215 `[ABS]`
- *TRACE-C: Rank-Calibrated Relational Anomaly Detection for Multi-Stream Operational Telemetry*, arXiv 2608.21251 `[ABS]`（僅標題）

TSFM 效率與 context：
- *Instance-Adaptive Prompts as Context for Time-Series Foundation Models*, arXiv 2609.34786 `[ABS]`
- *How Much Computation Does Every Forecast Need? Structured Block Skipping in Two Time-Series Foundation Models*, arXiv 2610.13208 `[ABS]`
- *When Do Foundation Models Pay Off? A Break-Even Analysis of Pretrained Time Series Forecasters*, arXiv 2607.04919 `[ABS]`（僅標題）
- *In-Context Learning Under Regime Change*, arXiv 2604.16988 `[ABS]`
- *TiRex-2: Generalizing TiRex to Multivariate Data and Streaming*, arXiv 2607.01204 `[ABS]`
- *TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting*, arXiv 2510.25502 `[ABS]`
- TiRex（Auer et al., NeurIPS 2025，*TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning*）`[META]`

Test-time / online adaptation（僅標題或摘要開頭）：
- arXiv 2605.17250 *Towards Principled Test-Time Adaptation for Time Series Forecasting*
- arXiv 2609.34638 *Correction-space Cross-variate Interaction for Test-time Adaptation in Time Series Forecasting*
- arXiv 2610.12232 *Training on the Future: A Delay-Aware Audit of Test-Time Adaptation for Time-Series Forecasting*
- arXiv 2605.08005 *STEPS: A Temporal Smooth Error Propagation Solver on the Manifolds for Test-Time Adaptation in Time Series Forecasting*
- arXiv 2601.12893 *AdaNODEs: Test Time Adaptation for Time Series Forecasting Using Neural ODEs*
- arXiv 2610.00405 *RACE: Residual-Aware Test-Time Adaptation for Neighbor-Rich Time-Series Foundation Model Forecasting*
- arXiv 2606.14222 *Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models*
- arXiv 2609.01126 *When Does Online Adaptation Pay on the Edge? A Leakage-Free Evaluation of Warmup, Learning-Rate Selection, and Resource Trade-offs for Time-Series Forecasting*
- arXiv 2610.22872 *Look Back, Correct Forward: Error Feedback Calibration for Time Series Forecasting*
- Proceed，arXiv 2412.08435（未重新核對）

Conformal（僅標題或摘要開頭）：
- arXiv 2610.26987 *Dynamic Dual-Feedback Conformal Inference for Time Series Forecasting*
- arXiv 2608.10553 *Retrieval-Corrected Conformal Prediction for Time Series*
- arXiv 2605.08857 *RareCP: Regime-Aware Retrieval for Efficient Conformal Prediction*
- arXiv 2610.02777 *Efficient conformal prediction intervals for time series: Online PID-Expert aggregation*
- arXiv 2601.18509 *Conformal Prediction Algorithms for Time Series Forecasting: Methods and Benchmarking*
- arXiv 2609.33866 *Valid and Efficient Split Conformal Regression for Time Series*

週期性與輕量預測：
- CycleNet, arXiv 2409.18479（NeurIPS 2024）`[ABS]`
- SparseTSF, arXiv 2405.00946（ICML 2024）`[ABS]`
- POEM, arXiv 2608.03630；PAMod, arXiv 2605.00466；Paloma, arXiv 2610.25392；CAMP, arXiv 2608.04051；CARNet, arXiv 2607.21681 `[ABS]`（僅標題）

不規則採樣與補值（僅標題）：
- arXiv 2505.11250 *Rethinking Irregular Time Series Forecasting: A Simple yet Effective Baseline*
- arXiv 2609.33303 *BITS: Rethinking Fair and Comprehensive Evaluation for Irregular Time Series Forecasting*
- arXiv 2608.17293 *Beyond MSE: Rethinking the Evaluation Metric and Benchmarking for Irregular Time Series Forecasting*
- arXiv 2608.17284 *Rethinking Irregular Time Series Forecasting from the Perspective of Basis Functions*
- arXiv 2608.21207 *Curriculum-Aware Interpolate-then-Refine: Learned Physiological Time-Series Imputation under Realistic Missingness*
- arXiv 2607.23503 *Impute On-Demand: Adaptive Correlated Time Series Imputation for Changing Environments*

## D. 資料集來源

| 資料 | 來源 | 標記 |
|---|---|---|
| ETTh1 | https://github.com/zhouhaoyi/ETDataset（ETT-small） | `[CODE: repo 存在]` |
| Traffic | https://huggingface.co/datasets/thuml/Time-Series-Library（`traffic/traffic.csv`）；SensorFault-Bench 說明的存檔 doi 10.5281/zenodo.4656132 | 取自 benchmark data guide |
| Beijing Multi-Site Air Quality | UCI，doi 10.24432/C5RK5G | 取自 benchmark data guide |
| Penmanshiel wind farm SCADA v3 | Zenodo，doi 10.5281/zenodo.16807304 | 取自 benchmark data guide |
| TSB-AD-U / TSB-AD-M | https://www.thedatum.org/datasets/TSB-AD-U.zip、https://www.thedatum.org/datasets/TSB-AD-M.zip | 取自官方 README |
| SMD | https://github.com/NetManAIOps/OmniAnomaly（ServerMachineDataset） | `[CODE: repo 存在]` |
| SWaT | SUTD iTrust（需申請） | 未重新核對 |

## E. 無法核實或刻意未引用的項目
- 原 SPOT repo `github.com/Amossys-team/SPOT` 目前回應 404，因此改引 libspot 與收錄原版 `spot.py` 的 repo。
- 本 repo 沒有引用任何本輪未查到來源的論文、數據或實驗結果。
