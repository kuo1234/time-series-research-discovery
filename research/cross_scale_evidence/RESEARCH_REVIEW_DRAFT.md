# Cross-Scale Evidence and Reliable Anomaly Decisions

**獨立研究審查草案｜2026-10-26｜DESIGN_ONLY / NOVELTY_UNRESOLVED / EXECUTION_NOT_AUTHORIZED**

> **審查後前置gate：C1_NO_GO_CURRENT_GATE。** [短篇資料／成本／novelty gate](C1_FEASIBILITY_AND_NOVELTY_GATE.md)優先於下文原始開發排序與時程；目前停止C1 adapter／policy開發，C3僅為下一個待審設計選項，未授權實驗。

本文件為首輪研究交付；審查後只補上述短篇gate。以 #20／PR #21 與 #26／PR #27 的原件、原始論文及作者程式碼為依據；沒有新訓練、forward、資料集／模型下載、GPU、Pilot、Confirm，也沒有重算舊測試以挑方法。候選、門檻、工時與成本均為待審設計，不是觀測結果。既有 STOP 不變；兩條研究線已曝露的資料只用來形成假說，不再當獨立確認集。

## 1. 研究判斷與核心問題

**有值得研究的共同問題，但目前不能斷言它未被既有研究覆蓋，更不能宣稱已找到可發表的新演算法。** 建議問題是：

> 在保留細粒度 detector 原始排名及其既定告警的條件下，有限的額外時間尺度觀測，能否提供「改變錯誤決策」的條件增量，而不是只增加分數或覆蓋？這個增量能否在正常 regime 變動、短異常與長異常上，以相同告警和計算預算成立？

#20 提供「觀測尺度會改變可見性，但成本、選擇偏差和長事件傷害都是真問題」的證據；#27 提供「L 與 F 的效用依事件型態不同，壓成單一排名可能丟失局部證據」的動機。**互補性是待驗證的條件性假說，不是兩條線已共同證實的結論。** 跨系統結果不可當作同一個受控消融。

推薦先研究 **C1：保留 point 告警的條件式 interval 證據取得**，以現有 CPU detector 和真正的新實測資料檢查決策增量。若成本相同的隨機／固定取得、雙分支 OR、簡單 scan 即可解釋收益，就停止主張 acquisition 方法貢獻。次選 C2 是對已知校準器的局部改進；C3、C4 分別改序列檢定與 reference 檢索，不把四個候選一次疊在一起。

不能使用的廣泛新穎性主張：第一個多尺度 TSAD、第一個 coarse-to-fine、第一個主動驗證、第一個 point＋interval detector、第一個 shift-aware conformal、第一個 evidence log。下文的直接先例已覆蓋這些概念。

## 2. 已有證據：接受哪些結論，不能推出哪些結論

原件快照：PR #21 HEAD `7a34c33b581d6bf7a66f7eac32ffd15449b60011`；PR #27 HEAD `9be28537845ae8f83e298ef3aba252896ac0847c`。以下連結固定 commit，避免把 issue 開頭的過時摘要當成最新實驗狀態。

| 階段與原始來源 | 接受的觀測／狀態 | 對新研究的限制 |
|---|---|---|
| [Phase R](https://github.com/kuo1234/time-series-research-discovery/blob/997c2a61f20801ef189199fdcd07b58c10befc9b/research/vlm4ts_o1_temporal_scale/results/phase_r/PHASE_R_RESULT.md) | `R_REPRODUCED`：歷史 w240 的 9/9 格重現；附錄 w28=.906 未重現 | 不是整個論文所有設定已復現 |
| [G1 confirm](https://github.com/kuo1234/time-series-research-discovery/blob/81dec70ba892ef508618755fec0684776b61f0f8/research/vlm4ts_o1_temporal_scale/g1/results_confirm/G1_CONFIRM_RESULT.md) | 80 條 A3，raw AUPRC .0650→.3101，Δ+.2451，95% CI [.2229,.2656]，77/80 正；`G1_CONFIRM_PASS`。成本 9.48×；α=.1 的 FP 81→514、precision .818→.550 | 排名改善不等於固定告警成本改善；沒有隔離出 pixel resolution 單一因果 |
| [G1 NAB guardrail](https://github.com/kuo1234/time-series-research-discovery/blob/ae2024b1665279773e279b78b58ef92923f50980/research/vlm4ts_o1_temporal_scale/g1/results_nab/G1_NAB_RESULT.md) | `G1N_GUARDRAIL_FAIL`：Art raw AUPRC Δ−.0984、AdEx Δ−.1633；Art repo F1 .5455→.6667，但 Orion event F1 維持 .4444 | 長事件碎片化可製造指標改善；短窗不能全面替換長窗 |
| [G2-D0](https://github.com/kuo1234/time-series-research-discovery/blob/4cb60a49d6cb5d4828c985b915da76a7e4de8c2a/research/vlm4ts_o1_temporal_scale/g2/G2_D0_FEASIBILITY.md) | `G2_D0_REFRAME`：coarse top10 覆蓋 .531 vs random .165；hybrid AP .223／「恢復65%」是 full-memory 樂觀反事實，237 encodes 超成本 | oracle 可見性不能當可部署 policy 增量 |
| [G2-P0](https://github.com/kuo1234/time-series-research-discovery/blob/50b795de52b96253e80f7fa05b18ae6ba67f0945/research/vlm4ts_o1_temporal_scale/g2/G2_P0_RESULT.md) | `P0_APPROX_VIABLE`：n=5、1,185 encodes、5/5 parity；m12/m25 保留約 .98–1.03× local hybrid gain；coarse-selected memory H−UX 為 +.0019／−.0036 | 是快取／近似可行性，非方法、泛化或 novelty 驗收 |
| [G2-P1](https://github.com/kuo1234/time-series-research-discovery/blob/edefcd9dcf51269dd97de94c941345dd1faa20e3/research/vlm4ts_o1_temporal_scale/g2/G2_P1_DECISION.md)／[FC](https://github.com/kuo1234/time-series-research-discovery/blob/b7d640f123acfb3738179fb577c6a65821268cb4/research/vlm4ts_o1_temporal_scale/g2/G2_FC_RESULT.md) | `P1C_GATE_FAIL`：width gate 未觸發，無 arm 同過 A3/NAB；`FC_PILOT_STOP`：A3 M1 .0566 vs coarse .0722／PL .2268，勝 PL 0/20；NAB Δ−.033 | 不復活 post-hoc MAXFUSE 或 focus＋context 敘事 |
| [H3](https://github.com/kuo1234/time-series-research-discovery/blob/9351c073aac73da4c7abe6428f3667ae30f4ddc1/research/vlm4ts_o1_temporal_scale/h3/O1_H3_DESIGN_NOTE.md) | 特定 m12／≤2×／per-series 1% window-tail 設計 `H3_DESIGN_STOP`。僅32–34個不重疊校準窗，rank 粒度約2.86–3.03%；1% 至少需99個有效單位，補足成本下界5.84×，超2× | 無 quality run，不能當模型效能 FAIL；重疊窗數不能冒充獨立校準量，無 selection-matched null 不可聲稱1%控制 |
| [H4 attempt1](https://github.com/kuo1234/time-series-research-discovery/blob/f1d3b59de2c1e2fcbcd08c0938fdd336c24644aa/research/vlm4ts_o1_temporal_scale/h4/H4_CPU_RESULT.md)／[attempt2](https://github.com/kuo1234/time-series-research-discovery/blob/64aeedb412dae7dbc313aea6f461a937da1c42ea/research/vlm4ts_o1_temporal_scale/h4/H4_CPU_ATTEMPT2_RESULT.md) | attempt1 `H4_TECH_BLOCKED`，0 labels／encodes；另授權 attempt2 完成。n=5，MEAN−OWNER fine-U AP +.055355；但 EWMA AP −.023809、pooled F1 −.062374、FP10>9；P5 覆蓋18/48 vs S10 28/48，失10、得0。`METHOD_SCREEN_FAIL / NO_O1_METHOD_SUCCESS` | raw 局部機制觀測不救回方法失敗；Art/AdEx/A4/confirm 尚未評估 |
| [H5 candidates](https://github.com/kuo1234/time-series-research-discovery/blob/7a34c33b581d6bf7a66f7eac32ffd15449b60011/research/vlm4ts_o1_temporal_scale/h5/H5_METHOD_CANDIDATES.md)／[CPU protocol](https://github.com/kuo1234/time-series-research-discovery/blob/7a34c33b581d6bf7a66f7eac32ffd15449b60011/research/vlm4ts_o1_temporal_scale/h5/H5_CPU_PROTOCOL.md) | `H5_DESIGN_RESEARCHABLE_CONDITIONAL / NOVELTY_UNRESOLVED / PILOT_NOT_AUTHORIZED`。8 initial＋2 new/requery；d·e／coarse mass risk surrogate；保留 coarse 告警，fine 新告警需 admission。full private-cache runner 未完成 | 不是已證實的 VoI；80%幾何coverage不保護事件；G3/G3m matched requery、G4 admission placebo、G5 NMS等已列必要對照。本提案不能把它改名當新方法 |
| [P0.6](https://github.com/kuo1234/time-series-research-discovery/blob/9be28537845ae8f83e298ef3aba252896ac0847c/research/issue20_integration_design/P06_RESULT.md) | `TRANSFER_FAIL/REFRAME`：frozen F spike AP .03161 vs raw L .19962；interval macro .59917 vs continuous max .46407（Δ+.13510）；control FPR clean .01739、regime .03823、unseen .32971、drift .48977 | 區段增量與尖峰／安全失敗同時成立。生成器與校準同時改變，無法單因果歸因 |
| [P0.7 confirm](https://github.com/kuo1234/time-series-research-discovery/blob/9be28537845ae8f83e298ef3aba252896ac0847c/research/issue20_integration_design/execute_once_v3/RESULT.md) | 24 episodes完整執行，`POINT_MECHANISM_STOP / METHOD_NOT_ACCEPTED / ALL_CONTROL_SAFETY=false`。S spike AP .059740 vs L .377626；top1 .041667 vs .416667。Interval macro S .555550、max .568037、mean .568143、hardgate .551271、F .572008。三must-beat皆FAIL。unseen FPR .266951、drift .414915 | 不是工程未完成或校準資格失敗。只能否證該凍結融合；不能反推所有 complementary evidence 無用，也不能重用此confirm挑權重 |

P07 spike S−L adjusted99.5% CI：AP [−.508429,−.119970]、top1 [−.583333,−.166667]，皆低於 NI margin；五 interval S−F NI 僅 omission PASS，其餘 INCONCLUSIVE。正常點FPR在 inversion／frequency／repeated 超3%。**正常校準 eligible 不等於 shift safety，更不是 detector GO。**

## 3. 文獻證據表：方法機制與直接碰撞

檢索截止2026-10-26；以2024–2026原論文、會議／期刊頁及作者連結repo為主。先查 multiscale／cross-scale TSAD，再查 adaptive acquisition／selective verification，最後反查 shift calibration／sequential testing。這是聚焦調查，非完整系統性文獻回顧。`全文`表示閱讀相關方法段，`摘要`表示證據只及出版頁摘要；程式碼是否深入讀取另列。搜尋未找到程式碼不表示程式碼不存在。未把作者報告的SOTA數字移植成此repo的預期收益。

| ID／原始文獻 | 核心機制與本次證據層級 | 對候選的實際限制／作者程式碼 |
|---|---|---|
| L1 [CrossAD，NeurIPS2025](https://arxiv.org/html/2510.12489v1) | 全文＋code：coarse→fine reconstruction、跨窗context；多尺度誤差插值後加總 | 已佔據cross-scale association，不能以「跨尺度一致性」自稱新穎；[官方code](https://github.com/decisionintelligence/CrossAD) |
| L2 [CATCH，ICLR2025](https://openreview.net/forum?id=m08aK3xxdJ) | 方法＋code：frequency patch、patch-specific channel links；time/frequency reconstruction score合成 | 已有異質局部／區段建模；channel mask不是購買未觀測資訊。[官方code](https://github.com/decisionintelligence/CATCH) |
| L3 [MODEM，ICLR2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9f7f063144103bf6debb09a3f15e00fb-Abstract-Conference.html) | 出版頁方法摘要：multi-resolution、coarse-to-fine diffusion | 多尺度生成／重建已知；本輪未確認作者code，不能據此估算可重現成本 |
| L4 [Resource-Aware Safety-First Active Sensor Acquisition，Sensors2026](https://doi.org/10.3390/s26165065) | 全文方法：cheap screen遇alarm／uncertainty／OOD才啟動高資訊sensor，另有watchdog | 與「快篩＋昂貴確認」直接碰撞；不是本提案首創。其window classifier與需確認告警不同於不可撤銷point支路；[作者原摘要與限制](https://pubmed.ncbi.nlm.nih.gov/42655375/)。作者repo未核實 |
| L5 [Active feature acquisition via explainability-driven ranking，ICML2025](https://proceedings.mlr.press/v267/guney25a.html) | 論文方法＋code：local explanation supervision訓練decision-transformer取得policy | label-driven acquisition不是新意；[官方code](https://github.com/vkola-lab/icml2025)；不自動處理相依時間窗與告警單位 |
| L6 [Evaluation of Active Feature Acquisition Methods for Time-varying Feature Settings，JMLR2025](https://www.jmlr.org/papers/v26/23-1635.html) | 方法／假設：NDE、NUC及positivity下做semi-offline policy evaluation | 已有acquisition policy評估理論；既有log缺未觀測actions時不能直接因果估計VoI。本輪未做其實作重現 |
| L7 [AnomaMind，arXiv2602.13807v1，2026](https://arxiv.org/html/2602.13807v1) | 全文相關方法：coarse-to-fine定位、工具取得features、RL學決策與多輪refinement | 「TSAD是順序證據決策」也已被提出；[論文連結作者repo](https://github.com/Xiaoyu-Tao/AnomaMind-TS)。本輪未深入code，preprint，不依HTML模板文字認定會議錄取 |
| L8 [AgentIAD，2512.13671v2，2026修訂](https://arxiv.org/abs/2512.13671v2) | v2原始摘要：zoom、retrieval／web memory、SFT＋RL | 主動放大／查normal reference已有；圖像任務，不能宣稱其已解時間序列FPR。v1與v2題名／工具集合有變，本輪不混用v1數字；code未核實 |
| L9 [When Model Meets New Normals，AAAI2024](https://ojs.aaai.org/index.php/AAAI/article/view/29210) | 原出版方法摘要：trend＋self-supervised test-time adaptation | 線上學new normal已知，持續故障被吸收仍是需實驗的風險。作者code鏈結本輪未核實 |
| L10 [Conformal Inference for Online Prediction with Arbitrary Distribution Shifts，JMLR2024](https://jmlr.org/papers/v25/22-1218.html) | 方法：線上調ACI步長、local-interval regret | 不等於任意shift下每個告警FPR受控；[出版頁有code入口](https://jmlr.org/papers/v25/22-1218.html) |
| L11 [Error-Quantified Conformal Inference，ICLR2025](https://openreview.net/forum?id=RD9q5vEe1Q) | 方法＋code：用score到threshold的連續距離更新quantile | severity-aware feedback已知；[官方code](https://github.com/creator-xi/Error-quantified-Conformal-Inference)。coverage不是fault辨識 |
| L12 [CPTC，NeurIPS2025](https://openreview.net/forum?id=HgLaVgCpCl) | 方法＋code：predicted state搭配state-specific residual quantile | regime-conditioned calibration已知；[官方code](https://github.com/Rose-STL-Lab/CPTC)。不能用state估計替代正常性證明 |
| L13 [Adaptive Conformal Anomaly Detection with TS Foundation Models，2604.20122v1，2026](https://arxiv.org/html/2604.20122v1) | 全文＋code：以p-value與uniform的Wasserstein距離調整歷史score權重 | 直接佔據adaptive conformal alarm calibration；shift bound含TV偏離項，非任意shift免費保證。[作者連結code](https://github.com/ibm-granite/granite-tsfm/tree/9d0b839f997eb4918822a43036012ce8c277687c/notebooks/hfdemo/adaptive_conformal_tsad)。repo稱ICLR2026；本文件按可核對arXiv v1標示 |
| L14 [Conformalized Multiple Testing after Data-dependent Selection，NeurIPS2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6b99cfe8f27a30d013f49a970aacd6e8-Abstract-Conference.html) | 原方法：held-out labeled set重建selection分布，構造選後p-values並以BH控制FDR | 「挑完窗再校準」已有正式研究；其exchangeability與label要求不能省略，也不能直接搬到重疊串流窗 |
| L15 [Conformal e-testing，Pattern Recognition2025](https://doi.org/10.1016/j.patcog.2025.111841) | 全文相關命題：e-testing、CUSUM；明示e-pseudomartingale不一般滿足Ville | 不可把逐點p轉成任意可乘的e-process；本輪未核實作者repo |
| L16 [Validity and efficiency of conformal CUSUM，COPA2025](https://proceedings.mlr.press/v266/vovk25b.html) | 原方法／假設：反覆檢定IID null、檢查validity與efficiency | sequential evidence accumulation是成熟方向；其null不等於所有正常regime |
| L17 [TimeRCD，2509.21190v1，2025](https://arxiv.org/html/2509.21190v1) | 全文相關方法：合成token labels預訓練relative-context discrepancy | context差異本身已知，不能以「比較兩段」主張新意；本輪未驗證其code／權重可用性 |
| L18 [NCAD，IJCAI2022](https://www.ijcai.org/proceedings/2022/394) | 原文：context／suspect windows的representation對比；背景先例 | [論文所列實作](https://github.com/awslabs/gluon-ts/tree/master/src/gluonts/nursery/ncad)，本輪未核實現行路徑；不作可立即執行承諾 |
| L19 [TFAD，2210.09693，2022](https://arxiv.org/abs/2210.09693) | 原始方法摘要：decomposition＋time-frequency anomaly detection | 兩域融合與局部／context不足以新穎；本輪沒有重現或code深查 |
| L20 [TS-Router，2610.00978v1，2026-10-01](https://arxiv.org/abs/2610.00978v1) | 原始摘要：frozen representation估specialist competence；合成任務提供supervision | 「自動選專家」也非空白；論文連結anonymous code，尚無作者可歸屬repo核實；不依preprint自報rank認定優越 |

補充但未列入主要候選：[AMAD（2024）](https://doi.org/10.1016/j.cose.2023.103603)是主動取得**人工標籤**，不等於新增時間尺度觀測；[DADA（ICLR2025）](https://openreview.net/forum?id=aKcd7ImG5e)是內部adaptive bottleneck，不等於取得尚未付費的觀測。重訓大模型、把所有scales先算好再挑結果、改成LLM tool agent，均不列為本輪優先方案。

### 3.1 官方程式碼靜態核對：真正改的是哪一層

只透過GitHub讀原始文字，沒有import／安裝／執行作者程式。commit是本次讀取的版本，不能把後續main變化當成已查證。

| 實作快照／入口 | 程式層觀察 | 對研究設計的含義 |
|---|---|---|
| [CrossAD `Basic_CrossAD.py`](https://github.com/decisionintelligence/CrossAD/blob/ff0fb2d41291b76452898910312dd38ed3389bf3/models/CrossAD/Basic_CrossAD.py#L96) `_forward`／`_ms_anomaly_score` | 全尺度encoding；各scale MSE插值加總成point score | C1改取得policy與alarm admission，不宣稱發明CrossAD的尺度關聯；需與其full-observation上界分開 |
| [CATCH `detect_score`](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/CATCH.py#L288)／[`CATCHModel.forward`](https://github.com/decisionintelligence/CATCH/blob/3647c69be5eb56649b072596cf89098e689e20c3/ts_benchmark/baselines/catch/models/CATCH_model.py#L60) | FFT、frequency patch、learned mask後合成time/frequency score | 已有細粒度適應；沒有因此得到新sensor或稀疏query的成本節省 |
| [AFA `model_gpt.py`](https://github.com/vkola-lab/icml2025/blob/d08f39ae7a50c0dd2bc6d9113d9a124b1cec085e/Tabular_Experiments/model_gpt.py#L297)／[`test_tabular.py`](https://github.com/vkola-lab/icml2025/blob/d08f39ae7a50c0dd2bc6d9113d9a124b1cec085e/Tabular_Experiments/test_tabular.py#L183) | GPT policy入口與mask-limited inputs；不是免費讀完整feature後稱active | C1 policy只能看已取得state；evaluation-side oracle不得回流policy |
| [CPTC `conformal_prediction_cptc`](https://github.com/Rose-STL-Lab/CPTC/blob/f6925bf42ba38d239bb2f207594b27c4b8ba4b5b/algos/cptc.py) | per-state residual lists；樣本少時使用all-state fallback；觀測後更新抽樣state的calibration | C2必須與已存在state quantile及fallback比較；不能只多個state欄位 |
| [ECI `ECI`](https://github.com/creator-xi/Error-quantified-Conformal-Inference/blob/05086e774e9c8836cae299774549abda14b0a290/core/methods.py) | binary miscoverage＋score-distance feedback；`ahead`控制結果可見時間 | 沒有新label並不等於沒有feedback；殘差可見與異常GT可見必須區分 |
| [ACAS `conformal.py`](https://github.com/ibm-granite/granite-tsfm/blob/9d0b839f997eb4918822a43036012ce8c277687c/tsfm_public/toolkit/conformal.py)／[`main_acas_w1.py`](https://github.com/ibm-granite/granite-tsfm/blob/9d0b839f997eb4918822a43036012ce8c277687c/notebooks/hfdemo/adaptive_conformal_tsad/main_acas_w1.py) | weight更新與p-value路徑；demo另有依PA-F1選threshold的evaluation步驟 | 比較時只用預封存calibration閾值；不可把demo test-label threshold搬進部署policy |

## 4. 四個實質不同的候選

所有候選都需新資料與新預註冊；**不改 #20／#26 原始程式**。以下是概念模組邊界，檔名並非已存在API。每次只選一候選作方法驗證，其他固定為baseline。

### C1：保留 point 告警的條件式 interval 證據取得（優先）

**問題／機制。** 當cheap point evidence已足夠時，額外context可能只扭曲排名；當局部弱但持續偏離時，context才可能增量。先保留L原始score與排序，再固定point branch告警；額外取得只能新增有證據的interval告警，不能取消point告警。選query的目標是**觀測後錯誤決策的預期減少**，不是disagreement越大就越值得查。

用新development labels估小型policy（例如depth≤2 tree）：輸入僅為已付費的causal local-score、持續長度、背景穩定性；action為不查／短context／長context。development outcome記錄該action是否增加真事件命中或新增false alert及其成本。Test不見outcome，不在test學policy。這是受監督policy的成本，不稱training-free；固定detector可不重訓。若無足夠labels，退回固定rule baseline，不包裝成VoI估計。

**最近五篇的method差異。** 相對L4，不讓confirm取代point最終決策；相對L5，取得的是時間context且獎勵為告警增量，不是解釋式feature排序；相對L6，先用完整新原始實測序列建可審計replay，避免直接從缺actions舊log推因果；相對L7，不靠LLM／RL多輪重寫決策；相對L1，不改encoder／reconstruction，只決定何時支付另一尺度。這些是設計差異，尚非novelty證明。

**與H5的關係。** H5已有paid-state、8+2 new/requery、admission及matched null；不能沿用d·e而改名。C1擬保護的是**fine point**支路，不是coarse告警；取得可為較長context而非只有fine zoom；gain需由獨立dev的實際錯誤減少校驗。實驗必須把「只保留兩支路＋OR」與「主動取得policy」分開。若只靠前者有效，C1的acquisition貢獻為零，最多是已知cascade的局部應用。

**只改模組。** 新的 `acquisition_and_admission` adapter；原L/I detector、reference、calibration方法先固定。輸出tuple含raw scores、有效時間支持、已取得scales、告警來源與未取得狀態，不產生假想的「統一AP score」。

**改善假說／反例。** 在同FP與query budget下，針對會改變決策的context提高interval recall；point branch不被後處理抹除。反例：背景漂移和fault完全同形，或所有context與L等價；可能多查也無資訊。若matched-budget random／fixed trigger同樣好，或收益只來自多花費／擴大觀測coverage，否決policy增量。

**資料／標籤／成本。** 新真實連續原始序列、正常運轉prefix、事件起訖與可核對benign regime metadata；policy需development異常labels，confirm labels必須封存。CPU短/長殘差或robust scan可起步，GPU需求0；未來換frozen vision encoder會增加forward／memory成本，另案審批。估2–3週adapter與評估、再2–3週標註／分析；未實測。

**最強baseline／消融。** 同一L＋I的預算分配OR、max／mean／hardgate；固定間隔取得、seeded random、uncertainty-only取得、same-action-count／support-matched null；full context作成本已知的上界。消融policy target、point protection、admission，分別固定其餘兩項。任何policy只能讀已取得資訊，不能提前看I。

**NOVELTY：低至中且未決；FEASIBILITY：中高；EXPECTED BENEFIT：未知。** 只有相對強null仍有可重現的決策增量，才可能形成「對既有cascade的局部改進」；單純雙支路保留不是論文貢獻。

### C2：對 regime-conditioned calibration 加「正常性確認後才更新」

**問題／機制。** 固定threshold可把new normal當fault；快速適應則會把fault學成normal。保留immutable raw score；只用已確認運轉mode／延遲的正常性回饋決定哪個calibration buffer可更新。未知mode進quarantine；等待期間照常計入告警、FP、漏報與延遲，不能把它當作不算分的abstain。Point branch保留原始告警紀錄。

**最近五篇差異。** L9改模型，本候選先只改calibration；L10調線上步長，本候選限制哪些觀測可入buffer；L11用連續誤差但非正常性gate；L12已有state quantile，需加明確fault-contamination gate才有差異；L13已有weighted conformal anomaly calibration，本候選不以使p-values均勻作為吸收未知變動的理由。沒有GT正常回饋時，gate只是heuristic，不得宣稱可靠區分benign shift。

**只改模組。** `calibration_buffer_admission`；不換encoder／scorer／acquisition。起步先固定一種既有calibrator（rolling quantile或CPTC），不把多個新元件同時加入。

**否證。** 比matched-freeze interval的rolling quantile／CPTC更差，或FP降低只因quarantine把故障延後、persistent fault被normal吸收，則停止。必要壓力例為short anomaly貼著mode switch、持續故障在switch後出現、mode metadata延遲／錯誤。

**資料／成本。** 有mode／維護紀錄的系統觀測最合適；公共資料常沒有benign shift GT，不能把低score段自動標normal。需開發及評估的正常／故障判定，部署若仰賴人工確認需明報人力。CPU、GPU0；約2–4週方法與實作，另計標註。最強baseline為frozen threshold、rolling quantile、ACI／ECI／ACAS、CPTC、CUSUM-reset；消融mode condition與update gate，並配對相同buffer size／更新次數。

**NOVELTY：低；FEASIBILITY：有可信mode資料時高，否則低；EXPECTED BENEFIT：可能減FP，但保護fault的證據缺口最大。** 適合碩論的明確局部改進，不能重新命名state-aware conformal。

### C3：point bypass＋序列累積的 interval evidence

**問題／機制。** 單點低幅異常可能要累積，單點強異常不能被平滑。固定兩個告警來源：即時point bypass，以及用過去score做CUSUM／multiscale scan的interval支路。保留raw ranks，不把累積統計加回每點score。先使用可檢驗的parametric/empirical null，不承諾任意shift下e-process有效。

**最近四篇差異。** L16已做conformal CUSUM；L15已討論sequential e-testing的限制；L14已有選後檢定；[AgACI／ACI時間序列研究（ICML2022）](https://proceedings.mlr.press/v162/zaffran22a.html)已有線上誤差回饋。候選的局部差異只可能是point bypass與incident-level多尺度累積共同預算的具體設計及效用，不是新發明sequential evidence。

**只改模組。** `sequential_alarm_aggregator`，detector／reference固定，不做額外acquisition。它是C1的便宜替代架構：若僅累積既有score即可，無須主動查更多尺度。

**否證／代價。** 對單點造成等待、對慢drift長期累積出大量FP，或同成本簡單EWMA／CUSUM／最大scan等效，即無新貢獻。測多尺度multiplicity、restart、cooldown、重複告警；不能把sum/power後的p-value任意當e-value。資料需正常長流及短／長事件起訖；CPU、GPU0，約2–3週。消融bypass、單尺度／多尺度、independent calibration／selection-unmatched calibration。與C1同告警預算比較。

**NOVELTY：低；FEASIBILITY：高；EXPECTED BENEFIT：可作強baseline，理論保證難度高。** 不以補上一個e-value名詞作為論文新意。

### C4：對 interval expert 做中心排除的 context-reference 檢索

**問題／機制。** #27的flank可能也含異常；正常regime切換又可能找錯reference。只改I branch的reference retrieval：用不含當前中心／候選事件區的歷史描述子找相似工況，要求數個相互分離reference提供一致比較；資料不足則保留「I無有效reference」，不把缺證據設為正常。L支路不改。排除區域由預封存無GT規則決定，不可用test labels擦掉污染。

**最近四篇差異。** L18已有context/suspect對比；L19已有時頻decomposition；L17已有relative-context discrepancy預訓練；L1已有跨窗global context。候選若只是nearest-neighbor context，就是已知reference matching。可研究的窄差異是「reference失配／污染的明示失效處理，能否改善固定I expert且不以遺失coverage換FP」。P06的label-aware oracle repair不是可用模組，也未證實這個因果機制。

**只改模組。** `interval_reference_retriever`，固定距離／描述子起步，最多三個不重疊歷史references；不更改原#27 head。把「無reference」episode保留在denominator；若I無法輸出，仍是miss，不准刪除。

**否證／成本。** 若簡單同mode recent-reference或不檢索的scan等效；或benefit只在oracle-clean context成立，就停止。最強baseline是最近正常reference、random matched-time reference、same-mode reference、全部reference平均及既有I；消融center exclusion、分離reference／consensus、mode匹配。需足夠正常history及mode/事件labels。簡單版CPU、GPU0、約3–5週；若為對齊而必須重訓NCAD／CrossAD等則升到GPU與新train split，列為暫緩。

**NOVELTY：低至中且未決；FEASIBILITY：中；EXPECTED BENEFIT：不確定，可能降低support失配，也可能漏掉沒有歷史reference的新故障。**

## 5. 排序、時程與退出條件

實際論文deadline未知，不假設剩餘週數。下列僅為各phase的人力／工程估算，不是已核准連續開發排程；資料前置gate不過即停止。1高／5低的成本直覺容易混淆，故直接列文字判斷，不做假精確總分。

| 順位 | 研究價值 | 難度／可驗證性 | 真實資料需求 | 計算／工程 | 碩論策略 |
|---|---|---|---|---|---|
| 1 C1 | 直接回答兩線共同問題；貢獻可能被強null否決 | 中；action/control清楚，不能只比AP | 新連續原始資料、dev事件labels；至少一批可信normal regime | CPU起步，policy與取得記帳約4–6週 | 先2週data／oracle feasibility gate；成立才寫adapter，不先做GPU |
| 2 C2 | 工業FP最直接，局部改進目標清楚 | 有可信mode時中；否則不可識別 | mode／維護紀錄與fault裁決，最難的是labels | CPU，約2–4週＋標註 | 若已有運轉metadata，可優先於C1；無metadata不硬做 |
| 3 C3 | 成熟可靠的低成本替代與必備baseline | 實作低，理論保證高；可快速否證 | 長正常段、短／長事件時間標籤 | CPU，約2–3週 | 更適合作C1強baseline；若等效就接受簡單方法 |
| 4 C4 | 切中context污染，但新穎性與可辨識性較弱 | 中高；history匹配易漏標污染 | 重複工況、長history與事件資料 | CPU原型3–5週；重訓版成本高 | 僅在證明reference失配為獨立瓶頸後考慮 |

不推薦的第五方向是「再訓練一個多尺度fusion／expert router」：CrossAD、CATCH、TimeRCD、TS-Router已有強直接先例，且會把取得、表徵、校準、監督不平衡一起改動。資源低不代表問題價值低；本輪優先單模組、單假說、可被簡單baseline否決。

## 6. 第一名的最小可否證實驗草案（尚未授權）

### 6.1 精確問題與不可同時得到的保證

主假說H：相同預先設定的總告警預算與取得成本下，且相對控制的實際誤報成本非劣，C1相對最強固定／隨機取得控制增加interval事件命中，且保留同預算point branch的短事件決策。相同nominal alpha不代表shift後實際FPR相同；下列相對誤報門檻是額外必要條件。

定義causal歷史 `H_t` 只含已取得值與已到達metadata；L的分數 `l_t` 永不改寫。固定 `A_P(t)=1[l_t>tau_P]`。Policy只從 `H_t` 選 `q_t∈{skip, context_short, context_long}`；已取得context產生interval decision `A_I(t)`。最終告警是 `A_P OR A_I`，告警時間是實際取得完成的時間，不回填到事件起點。

`A_P`保護的只是**相同tau_P／相同point預算那一支路**；不能宣稱保留「L獨占所有alpha」時的召回。總預算需預先分成alpha_P＋alpha_I，例如dev封存0.005＋0.005；所有同輸入控制使用相同分配。另設「L獨占0.01」作強baseline，正面測量拆預算的代價。只有各支路在所需null下真有有效的error bound，union bound才可用；本實驗先報經驗控制，不聲稱相依／shift下理論FPR保證。

固定L排序可使L的AP保持相同，這只是interface invariant，不是效益證明。Final decisions沒有自然唯一總排序；主要終點是同預算告警品質，不計虛構的final AP。另報L／I各自AP；任何scalarization只作預封存baseline，不用test挑最佳組合。

### 6.2 新資料與可辨識性

1. **優先真實系統觀測**：已留存且可去識別化的服務／設備原始metric，配維護、排程、故障單與mode時間。此時未讀取任何新系統資料；可用性未知，不能假設已有可信GT。兩名裁決者在看不到方法結果下標事件與benign switch；分歧保留unknown，列出比例與敏感度上下界。
2. **公開備案**：從[TSB-AD來源與檔名／split說明](https://github.com/thedatumorg/TSB-AD/blob/main/Datasets/README.md)選未曝露的真實Sensor／Facility等domain，回到原資料確認license、train prefix與point／interval GT；排除Synthetic、已用Yahoo A3及#20已讀Art／AdEx和相同底層來源。TSB-AD含多種來源，不能把整包叫真實資料或假設各檔獨立。[原benchmark研究](https://papers.nips.cc/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)是評估設計依據，不是dataset無缺陷保證。
3. [NAB corpus原始說明](https://github.com/numenta/NAB/blob/master/data/README.md)可補實際server／known-cause stream，但已用檔及同源檔不得進新confirm；寬anomaly window不能當精確單點GT。沒有benign regime labels時，只能測annotation定義的FP，不能證明new-normal識別能力。
4. 暫擬8個獨立source groups做development、8個正常calibration groups、至少24個未見confirm groups、至少2個真實domain；同設備／原始record及其切窗不可跨split。這是最低規劃量，**不是power已足夠的主張**。另要求confirm至少20個可定位短事件、20個interval事件及可審計benign switches；若來源數或標籤不足，先記DATA_NOT_IDENTIFIABLE，不用同一序列切24段假裝24個獨立樣本。
5. 短事件按採樣時間定義，例≤2個native samples，interval例≥16個；中間長度單列，不丟掉。實際秒數與native sampling frequency一併報。24 groups、事件數與定義需在啟動前對metadata可行性審查後封存。

P06／P07的人工generator、seeds及所有#20已讀test/cache均排除。未來人工stress只補機制反例，單獨標synthetic，不代替真實確認。首次資料稽核、標註、任何scoring亦需下一輪明確授權。

### 6.3 固定元件與取得單位

先以CPU殘差detector＋固定robust interval scan作L/I，不直接把舊HGB的弱spike能力搬到新問題。L可用只依過去資料的seasonal-naive／robust residual；I用其固定短／長context統計。這些baseline形式先選定，參數只在development封存。C1、random、fixed及OR控制共享完全相同L/I與calibration，不能替C1換好encoder。

一個action是「在指定時間、指定支持範圍取得一個尚未付費context descriptor」，不是換個prompt或同一cache重新讀取就稱新觀測。若全分辨率原始值本來已到手，本實驗只能主張**計算取得**，不能主張sensor節能；若query有服務端歷史fetch，另外記bytes、latency。最多兩個尺度、單次query，不作無限requery。

I也只能看截至決策時點的資料。需要future flank的版本另標offline，不能把原#27雙側context結果稱online偵測延遲。長context的時間成本需加到delay，保留短異常在等待期間已結束的案例。

### 6.4 Dev估值、selection bias與H3教訓

Dev可完整取得actions，測量「新增命中事件−lambda_FP·新增false incident−lambda_C·query成本」的結果標籤，fit depth≤2 tree或固定分箱表；lambda、features、tie-break與target只在dev決定。新增命中按固定一對一incident匹配，相同事件只能領一次credit；false incident的merge規則也固定，不能把重複query／切碎事件當多次收益。這是**估計的決策效用**，不是資訊熵，也沒有VoI最適定理。對dev做group cross-fitting減少同資料估policy／評效的樂觀偏差；最後用全部dev封存一次。

Test環境即使有完整raw record，policy仍透過acquisition API看已允許state；評估器可離線持有未查的counterfactual，但不能交給policy。完整取得本身只是一個高成本參考，未必是告警效用上界。若另建label-aware best-action oracle，只能在dev作feasibility：明列它允許的action／admission集合，包含候選全部可行決策，才可把它當樂觀上界；不能將oracle資訊交給policy或當method GO。

Calibration需在**相同已凍結selection/admission規則**下的獨立正常groups進行，包含未被選中／缺context情況；不能用所有normal points的I分布校準selected-I告警。以含test點的rank解析度1/(n+1)計，`n_min=ceil(1/alpha_branch)-1`：1%至少需99個、例中的每支路0.5%則各至少需199個真正合適且有效的校準單位；selected-I要計取得後可用的單位，而非合併兩支路湊數。I若作整體policy校準，應明列其joint statistic；若另對scale／state設獨立null，需先分配各自alpha並逐層計算所需單位，不能每層各用完整0.005。這只解離散粒度，還不解exchangeability、重疊或conditional validity。以incident/block為單位時，199個點絕不夠。若有效單位不足，停在CALIBRATION_INSUFFICIENT，不補重疊窗、換null或調鬆門檻救run。

### 6.5 必須打敗的簡單對照

| 控制 | 對齊什麼 | 目的 |
|---|---|---|
| L-only全alpha；I-only；雙分支固定OR | 原資料、calibration、incident定義；分別報預算分配 | 檢查只是保留兩支路就夠 |
| 同L/I的max／mean／hardgate | 相同input availability及threshold預算；不得用oracle full I替部分方法 | 與#27最強簡單融合正面比較 |
| 固定間隔／輪替scales；uncertainty-only trigger | 同預封存query上限／deadline與可選support種類，各自在自身state選擇，不事後匹配C1動作 | 檢查policy是否勝過便宜rule；另報實際query與成本 |
| 可部署seeded random | 各自paid state、同預封存cap／deadline；至少10個seeds全數報，實際query數／種類可不同 | 政策競爭，不依C1實現動作補齊；另報實際成本frontier |
| action-type／count／support-matched replay null | 可條件化C1實現動作；同eligible pool與幾何支持分布，匹配不讀test labels | 僅條件識別消融，非可部署policy或因果VoI；若無法匹配記NOT_COMPARABLE |
| C3的EWMA／CUSUM／固定multiscale scan | 共享L、同alpha與延遲限制，成本實測 | 若現有score累積即可，無須active acquisition |
| 全觀測I；另列dev-only best-action oracle | 前者所有成本照算；後者明列可行集合，明標非部署policy | 全I只作高成本參考；只有包含候選全部action/admission的oracle才可作樂觀上界 |

必要消融為：C1換uncertainty target、取消point protection、只OR不admission、固定policy不adaptive；每次只改一項。先封存主對照best fixed／random控制的選擇規則，不能confirm後挑最弱者。Random控制的多seed平均與其分布一起報，不挑敗者seed；同source的重複seeds不能當獨立樣本膨脹CI，重抽以source group為外層。

### 6.6 終點、成本與可否證門檻

以下數值是供審查的草案，不由舊confirm估計power或最佳門檻。未核定前不執行。

- **主要效益**：以dev選定的最強簡單控制為B，在相同預設總告警預算、query成本與deadline下，interval event recall提升至少.05，paired source-group bootstrap 95% CI下界>0，且同時通過下列實際誤報成本NI。Bootstrap單位是source group，不是點／窗；小樣本／wide CI標INCONCLUSIVE。
- **短異常保護**：相對B及L-only全alpha，short-event recall差值的NI CI下界均≥−.02，並報每類原始值。Point branch固定不被取消只是實作檢查，不能代替與L-only全預算的實證NI。
- **可靠性**：每個domain及benign-regime類別正常點FPR≤.03，另報每正常device-day的false incidents。假設公定預算為≤1 false incident/device-day，需有足夠正常device-days且上側95% bound亦通過；.01 point目標與incident-rate是不同指標。無真實device-day定義者不虛構換算，改為原採樣時間及每萬點false incidents，另案核定門檻。不能用全域平均蓋過shift段失敗。
- **相對實際誤報成本NI**：相對B，normal-point FPR差的單側95% CI上界≤+.002；有device-day資料時，false incidents/device-day差的上界另須≤+.1，按source-group保留相依性估CI。門檻屬預審草案，啟動前封存；沒有足夠正常時長不能宣稱NI。若改用每萬點單位，需先核定對應NI值，不能沿用+.1。這是有明示容忍度的近似成本非劣，不稱精確等FP；方法.029、B.005即使各自低於.03也不過關。不得事後利用confirm調threshold來匹配FP。
- **定位／延遲**：一對一alarm-run/event匹配、event precision／recall、native-sample delay／秒數、alarm duration、short／long分層；AP僅報raw L/I，不point adjustment或test-label F1-max。無alarm的delay是miss／censored，不填0。
- **成本**：proposal cap為相對L-only總CPU wall≤2×、額外context query比例≤20%、RSS≤4GB；另報cache construction、calibration、所有retrieval／query與p95 latency。1×成本定義需包含相同資料讀取與初始化；不得先算全尺度卻只記最後選中的calls。這些是上限，非已達成。Calibration成本不能像H3一樣被漏算。
- **停止**：point NI、效益、個別safety或成本任一明確FAIL即C1_STOP；不足precision／樣本為INCONCLUSIVE；資料／校準／匹配不足分別BLOCKED。若已證包含候選全部可行決策的dev oracle亦無.05實質增量，先停研究機制；固定full-I不佳本身不是這種證明。若C1與matched-null差異無法識別，不稱active增量。數字失敗後不改point threshold、policy、split或oracle定義再用同confirm。

多個共同必要條件應在最終協定封存CI方法與整體宣稱邏輯；此草案的95% CI不是已完成family-wise inference保證。若為探索而列多budget曲線，單列exploratory，不用它事後挑主budget。

### 6.7 執行順序與碩論交付邊界

| 未來階段 | 最小工作與決策 | 預算／退出 |
|---|---|---|
| 資料與原始碼可行性（最多2週） | 查新source身份、GT精度、mode紀錄、有效calibration量；封存split與adapter介面；超出metadata範圍需另外授權 | 16–24人時上限；不是需花滿，資料不可識別即停止，不以舊人工confirm補位 |
| development（前置gate過後另審） | 先比較固定OR／always-on scan／全觀測參考；只有已定義superset oracle才可當上界；再決定是否估policy | 原CPU8小時／RSS4GB僅待審上限，並非授權，不擴GPU |
| 封存對照與測量（另審） | matched-null可比性、causal資訊隔離、selection-matched calibration、point保護與成本帳 | 任何不符合先BLOCKED，不讀confirm labels |
| 單次新confirm（另審） | 新source-scoped封存資料，單次評估，完整失敗也交付 | 明確授權與最終wall cap後才啟動；不因本文件取得執行權 |
| 結果整理 | 若有效，只主張一個已知cascade的局部改進並寫邊界；若無效，停止此候選，另審C2/C3或縮題 | 不把失敗重寫成成功，也不預定把論文改成失敗機制論文 |

## 7. 對共同問題的最後判斷

**比簡單分數融合更有價值的方向，是「保留不同證據可支持的決策，並估計何時值得取得新證據」；不是再找一個壓成總分的公式。** 然而H5已相當接近，L4、L5、L7也已佔據主動證據取得／決策workflow。因此本提案不宣稱整體架構未被覆蓋。

尚值得被否證的窄問題是：**在不同正常regime下，對已保護的point告警之外，能否以有成本的context action產生超越固定OR、簡單scan與matched acquisition的interval增量，且不把「未知」當正常、不吞掉短異常？** 若成立，可是一個既有方法的明確局部改進；若只有換label、換記帳或多看資料才成立，則沒有方法貢獻。研究排序由這個可驗證性決定，不由新名詞數量決定。

本文件經既有證據、取得方法文獻、shift文獻三路查核後整合，另作獨立全文邏輯審查。審查指出的分支0.5%校準解析度、實際誤報成本可比性及全觀測假上界已修正。這不是外部文獻逐篇獨立重現；各來源的閱讀與code深度以第3節為準。文件校驗只檢查文字、來源鏈結格式與單檔diff，未執行實驗。

原候選排序：**C1_DESIGN_RECOMMENDED / PUBLICATION_NOVELTY_NOT_PROVEN / EXPERIMENT_NOT_RUN**；審查後現階段決策由[前置gate](C1_FEASIBILITY_AND_NOVELTY_GATE.md)更新為 **C1_NO_GO_CURRENT_GATE**，不得依原排序啟動開發。本草案只請審查問題定義、優先順序、資料可行性與最小否證協定；不批准任何後續訓練、forward、GPU、Pilot或Confirm，不合併原PR、不關閉原Issue。
