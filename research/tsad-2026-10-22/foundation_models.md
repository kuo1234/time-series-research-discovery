# TSAD foundation / zero-shot / vision-language 調查（2024-10-22–2026-10-22）

本文件只做文獻與題目發現，不跑模型、不宣稱已重現結果。搜尋優先使用 NeurIPS、ICLR、ICML、AAAI、WWW、PMLR/OpenReview、IEEE 與 arXiv 的論文頁、PDF 及作者官方程式碼。`DOCUMENTED` 表示作者或官方 artifact 明載；`INFERENCE` 是從已讀設計推導的研究假說，尚未實驗驗證。

## 讀取範圍與方法

每篇至少讀取：官方摘要與日期/venue 頁、全文 PDF 的方法與限制/結論段、作者程式碼 README（若有）。沒有跑程式或重新計算數字。時間窗按「正式 venue 發表日或 arXiv 首次提交日」判定；DADA 的 arXiv v1 在時間窗前，但 ICLR 2025 正式發表在時間窗內，因此保留。

## 候選論文總表

| 論文 | 日期 / venue 狀態 | 核心方法 | 官方 code / license | 作者明述限制 | 本調查判定 |
|---|---|---|---|---|---|
| DADA — *Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders* | ICLR 2025 conference；arXiv 2405.15273（2024-05-24，僅作版本追蹤） | 多 domain 預訓練；complementary mask reconstruction；Adaptive Bottleneck pool；normal/anomaly dual adversarial decoders；跨 domain 時以 channel independence 拆成 univariate | [iambowen/DADA](https://github.com/iambowen/DADA)，官方 PyTorch；README 明說 pre-training code 因 IP 不公開 | 論文沒有獨立 limitation section；設計上明載 channel independence，未建模跨 channel；異常樣本大量由 injection 生成 | 可重現 inference/eval，但預訓練不可重現；適合做跨變量關係與 synthetic-to-real gap 的 baseline |
| VisualTimeAnomaly — *Can Multimodal LLMs Perform Time Series Anomaly Detection?* | arXiv v1 2025-02-25、v2 2026-02-17；WWW 2026，DOI 10.1145/3774904.3792376（正式 paper） | VisualTimeAnomaly：12.4k TS images；point/range/variate 三 granularity；regular/irregular；8 個 proprietary/open MLLMs；TSAD-Agents（scanning/planning/detection/checking）動態切換 text/image 與傳統 detector | [mllm-ts/VisualTimeAnomaly](https://github.com/mllm-ts/VisualTimeAnomaly)，MIT；dataset/code released | 作者明述仍需更有效的 time-series representation、降低 hallucination；高維時每 variate 圖像解析度下降；point-wise 明顯弱於 range/variate | 強 benchmark 與 agent baseline；實驗仍偏 synthetic injection + 少量 UCR/UEA real case，外部效度是可攻 gap |
| VLM4TS — *Harnessing Vision-Language Models for Time Series Anomaly Detection* | arXiv 2025-06-07；AAAI 2026 technical track，published 2026-03-14，DOI 10.1609/aaai.v40i26.39319；AAAI-26 Oral | ViT4TS 先用 CLIP patch-level multi-scale cross-patch screening，再用 VLM4TS 以長期全局圖驗證候選；zero-shot；作者報告較最佳 baseline F1-max +24.6% 且 token 約少 36× | [ZLHe0/VLM4TS](https://github.com/ZLHe0/VLM4TS)，MIT；可重現腳本，但 VLM stage 需 OpenAI API key | 作者明述 prompt 仍簡單；目前聚焦 univariate；multivariate 需新的 visualization/encoding 捕捉 inter-series 關係 | 最適合作為「改良既有方法」起點；多變量、校準、faithfulness 仍未解決 |
| TimeRCD — *Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy* | arXiv 2025-09-25；ICML 2026 accepted（官方 repo 2026-05 news）；不是本題首選母題，列為高重疊風險與強 baseline | Relative Context Discrepancy（RCD）取代 test-time reconstruction error；2.5B synthetic points、token-level labels；standard Transformer；univariate/multivariate；主表固定 context 5000 | [thu-sail-lab/Time-RCD](https://github.com/thu-sail-lab/Time-RCD)，Apache-2.0；2026-05 釋出 dataset generation code/hparams | 作者明述：大量 anomaly 會被 local reference 吸收；固定 5000 對資料集敏感；standard Transformer 效率與 reconstruction scaffold 理論仍開放 | 最新版本已有 2026-04 checkpoint/data 改善（uni VUS-PR +6.7、multi +4.5）；context/objective 改良不是全面禁止，但必須提出不同 failure mode、理論或評估語意，否則重疊風險高 |
| ViTs — *ViTs: Teaching Machines to See Time Series Anomalies Like Human Experts* | arXiv 2025-10-06；WWW 2026，DOI 10.1145/3774904.3792323（pages 5286–5297） | line-plot image + rescaling 支援任意長度；STL/異常 injection 產生 QA；Chain-of-TS 三階段：TS knowledge SFT → TSAD SFT → GRPO reasoning refinement | [Uni-WangZexin/ViTs](https://github.com/Uni-WangZexin/ViTs)，public；repo 僅 1 commit，頁面未見 license，不能把授權當成已確認 | 作者 setup 顯示訓練長度固定 200、synthetic QA 15k、以 periodic/KPI 型 anomaly 為主；未提供成熟 multivariate pipeline。非週期/強 stochastic、跨變量依賴是 `INFERENCE` gap | 能研究 synthetic curriculum 與長度泛化，但與 VLM4TS/Tiny 的視覺路線重疊；需改成明確的多變量或 faithfulness 問題才有區隔 |
| Tiny but Trusted — *Tiny but Trusted: Efficient Vision-Language Reasoning for Time-Series Anomaly Detection* | arXiv 2026-05-28；截至 2026-10-22 未查到正式 conference acceptance | VisAnomBench：KPI、GutenTAG、UCR-EGI、UCR-TSAD 加上 temporally grounded rationales；Qwen2.5-VL 3B/7B + LoRA；interval localization 與 explanation 聯合輸出 | [arXiv](https://arxiv.org/abs/2605.30344)、project page [plan-lab.github.io/projects/VisAnom](https://plan-lab.github.io/projects/VisAnom)；未找到作者官方 GitHub code | 作者明述目前只支援 univariate；效果依賴 plot scale/quality；視覺壓縮可能造成 hallucinated/weakly grounded explanation；僅 SFT，RL/preference optimization 留作 future work | 已改善 VLM4TS 的 explanation 與 parameter efficiency，但其自身 limitation 正好提供「多解析度 + 可校準 faithfulness」題目；目前 code 可得性不如前五篇 |

## 逐篇證據與研究缺口

### 1. DADA（ICLR 2025）

**已確認設計。** ICLR PDF 將目標定義為預訓練後直接套用到未見 target dataset；不同 domain 的多變量資料被拆成 C 條獨立 univariate（PDF §3，`channel independence`）。Adaptive Bottlenecks 從 bottleneck pool 動態選 latent size；dual adversarial decoders 一個學 normal reconstruction，一個在 injection anomaly 上形成邊界。官方 repo 的 inference/evaluation 可用，但 README 明載 pre-training component 因 intellectual-property 不公開，因此完整 pretrain 不能從公開 code 重現。

**未解問題。** `DOCUMENTED` 是它實際採 channel independence；`INFERENCE` 是這會丟掉同期、滯後或跨 sensor 的聯合異常訊號。另一个 `INFERENCE` 是 injected anomaly distribution 可能與真實 failure morphology 不同。TimeRCD 的全文用同一 backbone/corpus 對照 DADA-style injection：DADA injection 在 fine-grained F1-T 與 Standard-F1 低於其 in-context injection，支持「synthetic anomaly curriculum 仍會左右 zero-shot 結果」，但這不是 DADA 作者的 failure claim。

**可做改良（備選，不是本輪首選）。** 以固定的跨 channel relation encoder 或 relation-aware anomaly score 補足 channel independence，並以真實 MSL/SMAP/SMD/SWaT 的跨 channel intervention 評估。必須把 normal-only / injected / real-failure 三種來源分開報告，否則無法知道增益來自關係建模還是資料生成。

### 2. VisualTimeAnomaly（WWW 2026）

**已確認結果。** v2 PDF（arXiv 2502.17812）明載 MLLMs 對 coarse range/variate 異常較好，對 fine point 異常弱；image 輸入可大幅降低 hallucination（例如 72B LLaVA 的 text 98.3 次/100，image 21.7 次/100）。高維度實驗顯示 dimension 從 4 增至 36 時性能下降；作者用 splitting 把 100 維拆成多張 20 維圖，能改善但只是手工固定分組。TSAD-Agents 用掃描、規劃、偵測、檢查 agent 合併傳統 detector 與 MLLM。

**作者明述限制與 `INFERENCE`。** 作者 conclusion 的 future work 是更好的 representation 與降低 hallucination；高維圖像解析度瓶頸是 appendix 實驗直接觀察到的。資料集設計以 sine/cosine injection 為主，real-world 僅 UCR/UEA case study，且作者因 label quality 與 anomaly isolation 沒有直接使用現成 TSAD datasets；因此 `INFERENCE` 是 synthetic-to-real transfer 與 production multivariate dependency 尚未充分驗證。

**後續是否已解決。** AnomSeer（ICML 2026）直接在 VisualTimeAnomaly 上評估並以 ExpCoT/TimerPO 解 fine-grained reasoning；它改善分類/定位，但仍以合成 AnomLLM 訓練，沒有證據已解決高維圖像解析度或真實跨 sensor 因果關係。Tiny but Trusted 以 VisAnomBench/TSB-AD-U 做 explanation fine-tuning，也仍是 univariate。故「多變量、資料品質不佳、可校準 hallucination」仍是可做 gap。

### 3. VLM4TS（AAAI 2026）

**已確認方法。** AAAI PDF 與官方 repo 都把方法分成：ViT4TS 用短 sliding-window line plots + CLIP patch-level multi-scale cross-patch 做候選 screening；VLM4TS 對候選重畫更長時間範圍，用 VLM 以全局 context 驗證、修正 interval。官方 repo 輸入是兩欄 timestamp/value，VLM stage 讀 `OPENAI_API_KEY`；因此 code 是可用但不是完全離線。作者報告 VLM4TS 平均 token 約少 36×、F1-max 提升 24.6%。

**作者明述限制。** arXiv/AAAI 版本明確寫目前 prompt strategy simple，未做 chain-of-thought/RAG；研究聚焦 univariate，multivariate 需要新的 visual/encoding scheme 捕捉 inter-series relation。這是比「調 window 或換 backbone」更清楚的 thesis seam。

**後續是否已解決。** Tiny but Trusted 加入 explanation-augmented SFT，並以 LoRA 變小，但作者仍明載 univariate、plot quality、faithfulness 與只做 SFT；AnomSeer 加入 RL grounding，但不是 VLM4TS 的多變量 view encoder。結論：VLM4TS 的 multivariate 與 calibrated evidence gap 尚未被後續工作完整封閉。

### 4. TimeRCD（ICML 2026）—防撞基準

**已確認方法與公開狀態。** 以 RCD 直接學鄰近 window 的 contextual discrepancy，test time 不把 reconstruction error 當 anomaly score；官方 repo 2026-05 宣布 ICML 2026 accepted，並釋出 synthetic-data generation code、超參數與 uni/multi checkpoint。主結果固定 context=5000，但全文的 sensitivity experiment 已指出最佳 context 依資料集與 anomaly type 而變。

**作者明述限制。** 其全文 §4 明列三點：大量 anomaly 會污染 local reference；固定 5000 不是 context 不重要；reconstruction 僅作 dense representation scaffold，其與 sparse anomaly objective 的理論關係未解；另提 standard Transformer 的效率問題。

**後續是否已解決。** 官方 repo 2026-04 已更新資料與 checkpoint，VUS-PR 有提升；但更新仍使用同一 RCD 類問題設定。這表示原作者已處理部分 checkpoint/data scaling，沒有表示所有 context 問題都已解決。若研究自適應 context 或 event-level context calibration，必須先證明它不是把 RCD 換一個 window；需要新的 failure mode、統計語意或理論，否則仍屬高重疊風險。

### 5. ViTs（WWW 2026）

**已確認方法與資料。** PDF 將任意長序列先 rescale 成固定尺寸圖像，避免 raw numeric token context limit；以 STL 生成 periodic/trend/noise 描述和 anomaly injection，Chain-of-TS 三階段（knowledge SFT、TSAD SFT、GRPO reasoning）。arXiv appendix 寫 training QA 約 15k、每條 synthetic series 長度固定 200；public-data zero-shot 用 Yahoo、KPI、WSD 等資料的 sliding windows。作者提供 GitHub repo，但目前只有 1 commit 與資料生成/訓練框架，頁面未見 license。

**缺口。** `DOCUMENTED-SETUP` 是 periodic/KPI 偏重、訓練長度固定、未展示成熟 multivariate relation pipeline；「非週期 stochastic 與 sensor dependency 泛化不足」是 `INFERENCE`，需用 held-out finance/industrial MTS 驗證。這與 VLM4TS 的 univariate gap 相近，若要選 ViTs 作母方法，題目必須聚焦跨變量或 faithfulness，不能只換 backbone。

### 6. Tiny but Trusted（arXiv 2026）

**已確認方法與結果。** 全文 PDF §3 將四個 public benchmark 加上 temporal grounded explanations，使用多個 VLM 產生 candidate rationale，再以 anomaly accuracy、visual groundedness、axis awareness、clarity reward 選取；LoRA 微調 Qwen2.5-VL 3B/7B。作者報告 VisAnomBench 的 precision/F1 至少提升 21.23/23.87 percentage points，TSB-AD-U 仍有 cross-benchmark gain。

**作者明述限制。** PDF 的 `G. Limitations` 明載：只支援 univariate；結果依賴 plot rendering scale；視覺模糊會造成 weakly grounded/hallucinated explanation；目前只有 supervised fine-tuning，RL/preference optimization 留待 future work。這些限制是直接可操作的研究問題，但 code 尚未在作者頁面明確公開，重現成本比 VLM4TS/VisualTimeAnomaly/AnomSeer 高。

## 2025/2026 後續工作與防撞結果

### 已出現的直接後續

- **AnomSeer（ICML 2026）**：[PMLR paper](https://proceedings.mlr.press/v306/zhang26aw.html)、[official code](https://github.com/jrzhang33/AnomSeer/)。以 ExpCoT（FFT、Matrix Profile、gradient 等 classical evidence）與 TimerPO（OT grounded advantage + orthogonal projection）做 RL post-training；在 AnomLLM、VisualTimeAnomaly、TSB-UAD 評估。它已占用「MLLM fine-grained reasoning + RL」方向，故本題不採 RL/ExpCoT 作主要新意。
- **Time-RCD（ICML 2026）** 已占用 RCD/context-relative synthetic foundation model 方向，且 2026-04/05 已釋出較強 checkpoint/data；同類 RCD 或 fixed-context 修補屬高重疊風險，只有提出不同 failure mode、理論或 event-level 評估語意時才值得再開題。
- **Tiny but Trusted（arXiv 2026）** 已占用 explanation-augmented SFT/LoRA 方向，但未解 multivariate、plot scale、faithfulness calibration；可在這些未解部分做小幅、可驗證改良。

### 防撞與高重疊風險

- **When Foundation Models are One-Liners（ICLR 2026）**：[official page](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cf70320e93c08b39b1b29a348097a376-Abstract-Conference.html)。該文已指出 MOMENT/Chronos/TimesFM/Time-MoE/TSPulse 的 reconstruction/forecasting error 常不優於 moving variance/squared difference；單純換 threshold 的重疊風險很高。但它不排除有實質新意的 threshold 研究，例如把 threshold 對應到事件誤報預算、依 serial dependence 做有效樣本校正、或提供可證明的 calibration guarantee。這些必須超過調參，並以 event-level protocol 證明價值。
- 只把 VLM4TS 的 window、alpha、backbone 或 prompt 換掉，屬調參/工程修正；若沒有新 supervision、view selection、calibration 或 multivariate relation evidence，不足以成論文主貢獻。

## 最可行的兩個改良題目

### 題目 A（條件首選）：Relation-aware Candidate Views for VLM4TS

**母方法。** VLM4TS（AAAI 2026）兩階段 zero-shot pipeline。題目 A 只改「candidate proposal stage」：把原本以 univariate ViT4TS 為唯一候選來源，換成一個 relation-aware candidate/view generator；VLM verification、prompt 與 backbone 先固定。研究問題是候選召回與 relation view 的效益，不是把 grouping、numeric verifier、calibration 疊成三個方法。

**要改的單一機制。** 將 VLM4TS 的 candidate stage 改成一個 relation-aware candidate generator：

1. 對未標註的 inference context 直接估計同步/滯後關係與 missingness；不得用 anomaly label 挑「乾淨 normal context」，也不得假定 context 無污染。關係估計使用 contamination-robust covariance/lag statistic，並把污染比例敏感度列為實驗因素。
2. 產生 relation views（例如一組通道的相對差、lag-aligned residual 或 small-multiple plot）並在同一 candidate generator 中打分，輸出時間區間、affected channels、view type。這個輸出與原本 univariate local candidates 合併後再送 VLM；沒有第二個 post-hoc numeric verifier。
3. 必須保留一條 relation candidate channel。純 relational anomaly（每個 channel 單獨看都正常，但跨 channel 關係失常）可能完全不被原本 univariate ViT4TS 篩出；若只保留原 screening，後續 VLM 根本看不到該事件，不能宣稱 relation-aware VLM 能捕捉它。

**候選召回是主要瓶頸。** VLM verification 只能重畫與修正已進入候選集合的區間；若 relation generator 漏掉純 relational anomaly，VLM 端無法補回。因此主要結果必須先報 candidate recall / proposal recall（oracle candidate 只作上界），再報 end-to-end VUS-PR、Affiliation-F1。relation generator 若只提高 end-to-end precision、卻降低 candidate recall，不能稱為成功。

**可檢驗假說。** 相比 VLM4TS/VisualTimeAnomaly：relation candidate channel 能在 univariate score 近正常的情況召回 pure relational anomaly；高維度下 adaptive relation views 比固定 splitting 有更高 proposal recall；這是候選機制假說，尚未驗證。不得預先保證能捕捉所有 relational anomaly。

**最小實驗設計。**

- **資料**：VisualTimeAnomaly 的 multivariate/irregular split；TSB-AD-M 的 MSL、PSM、SMAP、SMD、SWaT；可加 UEA/UCR 真實多變量 case。關係估計使用預先固定的 chronological context prefix，標籤完全 withheld；不使用 GT 挑 normal，並在 0/1/5/10% 未標註污染下測試 robust estimator。
- **baseline**：VLM4TS（ViT4TS+VLM4TS）、VisualTimeAnomaly MLLM image/text/hybrid、TSAD-Agents、AnomSeer（若硬體可用）、DADA/TimeRCD 作 numeric foundation baseline；Tiny but Trusted 只在其可支援的 univariate split 作對照。
- **stress matrix**：channel 數 4/9/16/25/36/100；missing ratio 0/5/10/25%；point/range/variate；regular/irregular；每格至少 3 seeds（LLM API 隨機性另報 5 次 temperature=0/固定 seed 能力）。
- **主要指標**：先報 proposal recall、proposal precision、relation-only recall，再報 VUS-PR、Affiliation-F1、standard/event F1、event precision/recall、detection delay；另報 hallucination/invalid interval rate、per-series latency/token cost。不要只報 point-adjusted F1；同時依 TSB-AD 建議報 VUS-PR。
- **歸因 ablation**：原始 univariate candidate only、relation candidate only、union candidates、fixed splitting、adaptive relation view、random relation/lag shuffle、oracle candidate（只作候選召回上界）。不要把 oracle grouping 當成可部署方法；relation shuffle/lag shuffle 用來檢驗增益是否真的來自 relation。
- **成功門檻**：至少兩個真實 multivariate datasets 上，union candidate 的 relation-only recall 不低於 univariate-only 且 end-to-end VUS-PR/Aff-F1 同時優於 VLM4TS；高維與 25% missing 下 proposal recall 不崩；若只在 synthetic split 增益，停止宣稱泛化。這是附條件推薦，不是「改動小即可成論文」。

**風險。** 需要 API/多張圖，成本會高；若 relation generator 在無標籤污染 context 上不穩定，可能只複製 VisualTimeAnomaly 的 splitting。relation shuffle、contamination sensitivity 與 real-data held-out 是必要否證。

### 題目 B（備選）：Multi-resolution Faithfulness Calibration for VisAnomReasoner

**母方法。** Tiny but Trusted（arXiv 2026）VisAnomReasoner；不複製其 SFT dataset，而聚焦作者明列的 plot-scale 與 explanation-faithfulness limitation。

**要改的單一機制。** 在 inference 時自動生成 global/medium/local 三種時間解析度，並由模型選擇 view 後輸出 interval + rationale + evidence tags。校準只使用 test-free evidence consistency：跨解析度 interval agreement、對 plot perturbation 的穩定性、axis consistency、局部 slope/periodicity/frequency check；不得用 test GT IoU 選 threshold 或 fit calibration。test GT IoU 只在最後作 evaluation metric。這不是 RL，避免直接撞 AnomSeer。

**最小實驗。** VisAnomBench test + TSB-AD-U zero-shot；view selector 與校準規則只在 training/development split 或無標籤 calibration prefix 定義，test GT 不參與。比較 single-view、固定三視圖、adaptive view selector；指標為 interval P/R/F1、VUS-PR、test-only explanation faithfulness（rationale 是否落在 GT/正確 axis/shape，GT 只作評估）、hallucination rate、ECE/Brier、latency。要明確區分「test-free evidence consistency」與「使用 GT 的最終 faithfulness 評估」。

**成功門檻與風險。** 若三視圖只提升 explanation judge score、沒有提高 interval F1 或 test-free calibration，不能宣稱 TSAD 改善；若需大量人工作業標 rationale，成本會抵銷題目價值。此方向仍受 univariate 限制，論文題名與 claim 必須寫清楚。

## 建議採用的評估規範

以 NeurIPS 2024 TSB-AD 作共同底線：[official paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html)、[official code](https://github.com/TheDatumOrg/TSB-AD)。該 benchmark 收錄 1070 條、40 datasets，指出 VUS-PR 是較可靠的 TSAD measure；因此任何新題目至少應報 VUS-PR、事件/affiliation 指標、正常段誤報與 latency/token。若使用 point-adjustment，需另外報原始 point-wise/event-wise 結果，避免把 heuristic adjustment 當成方法增益。

## 優先順序

1. **題目 A 僅附條件推薦**：先做 relation-only candidate recall 的否證實驗；若原始 univariate screening 已涵蓋大多數 relational anomaly，或 relation generator 無法在無標籤污染 context 保持召回，應停止，不進入 VLM 改造。只有在 candidate recall 與 relation shuffle ablation 都支持後，才值得做完整 multivariate VLM4TS。
2. **題目 B 作備案**：若無法取得足夠多變量資料或 GPU，先做 Tiny 的多解析度與 test-free faithfulness calibration；需保守宣稱為 univariate interpretable TSAD，並以 GT 僅作最終評估。
3. DADA 作 numeric foundation baseline 或 cross-channel ablation；synthetic injection 改良本身與 TimeRCD 高重疊，除非另有實質的資料生成理論或 real-failure transfer 證據。

## 主要來源（精確 URL）

- DADA ICLR 2025 PDF: https://proceedings.iclr.cc/paper_files/paper/2025/file/ca7998666c2e53cc1e882b7268414d8a-Paper-Conference.pdf
- DADA arXiv: https://arxiv.org/abs/2405.15273
- DADA code: https://github.com/iambowen/DADA
- VisualTimeAnomaly WWW 2026 DOI record: https://doi.org/10.1145/3774904.3792376
- VisualTimeAnomaly arXiv v2: https://arxiv.org/abs/2502.17812
- VisualTimeAnomaly code: https://github.com/mllm-ts/VisualTimeAnomaly
- VLM4TS AAAI 2026 page: https://ojs.aaai.org/index.php/AAAI/article/view/39319
- VLM4TS PDF: https://ojs.aaai.org/index.php/AAAI/article/download/39319/43280
- VLM4TS arXiv: https://arxiv.org/abs/2506.06836
- VLM4TS code: https://github.com/ZLHe0/VLM4TS
- TimeRCD arXiv: https://arxiv.org/abs/2509.21190
- TimeRCD code/checkpoints: https://github.com/thu-sail-lab/Time-RCD
- ViTs arXiv: https://arxiv.org/abs/2510.04710
- ViTs WWW 2026 DOI: https://doi.org/10.1145/3774904.3792323
- ViTs code: https://github.com/Uni-WangZexin/ViTs
- Tiny but Trusted arXiv: https://arxiv.org/abs/2605.30344
- Tiny but Trusted PDF: https://arxiv.org/pdf/2605.30344
- AnomSeer ICML 2026 PMLR: https://proceedings.mlr.press/v306/zhang26aw.html
- AnomSeer code: https://github.com/jrzhang33/AnomSeer/
- One-Liners ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/cf70320e93c08b39b1b29a348097a376-Abstract-Conference.html
- TSB-AD NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/hash/c3f3c690b7a99fba16d0efd35cb83b2c-Abstract-Datasets_and_Benchmarks_Track.html
