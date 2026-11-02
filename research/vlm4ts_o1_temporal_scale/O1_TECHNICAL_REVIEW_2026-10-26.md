# O1 / ViT4TS：技術架構、實作差異、實驗證據與外部審查手冊

> **文件性質**：外部技術／研究複審材料（read-only technical review package）。非論文方法成功宣告、非新的執行授權、非可直接部署說明。
>
> **版本基準與更新**：原稿 2026-10-26，**2026-10-27 更新至 #20 全線研究整合（O1/GX/S1/S2）**；研究主線由 PR #21／#28／#29／#36 整合，原始實驗 source SHA 見各節；[PR #21](https://github.com/kuo1234/time-series-research-discovery/pull/21)、[Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)。**2026-10-27：PR #21、#28、#29、#36 已整合至 `main`；GX、S1/S2 的來源仍可用原固定 commit／PR 分辨。研究仍在持續；單次實驗完成或 gate STOP 不代表整個題目終止。**
>
> **H5 歷史狀態**：Phase R 基準重現 PASS；G1「全面使用 w28」於 Yahoo A3 改善，但 NAB Art/AdEx guardrail FAIL；H4 局部重疊聚合改善、整體方法 screen FAIL；H5 技術數值修復完成，但 Recovery 試驗依預先註冊的 label-free 條件停於 **<code>H5_NO_INCREMENT</code>**。H5 的 AP／F1／FP、相對 23 arms 品質、方法新穎性與跨資料集改善 **NOT_ASSESSED**。**請勿把 H5_NO_INCREMENT 寫成實測模型 F1 降低。**

## 目前研究位置速覽（請外部 Reviewer 先讀）

**2026-10-27 現況是多個已完成實驗支撐的持續研究：H5 方法測試、S1/S2 決策檢查、GX 表示/參考庫幾何測試須各自辨識，後續新方法尚待驗證。**

| 線別 | 研究對象與執行方式 | 最強的實測結論 | 不可宣稱 |
|---|---|---|---|
| **O1/H5（特定 Pilot 已完成）** | w240 coarse → 有預算的 w28 fine requery；固定 M12；原始 ViT4TS scoring + H5 8+2 gate | H5 Recovery 400 paid cached-score calls、parity PASS；1 verification action、0 verified pair；`H5_NO_INCREMENT` before labels | H5 改善 F1/FP，或 H5 已經測得 F1 降低 |
| **GX P0–P1（工程完成）** | 固定28個原始值，FULL240 / PAD28 / PARTIAL120，校正 pixel↔raw-time mapping | 54 CPU geometry tests（後續整體套件 122 passed／1 skipped）；保留未觀測時間點 | PAD 是更正確或更好的異常表示 |
| **GX P2（真實探索 Pilot 已完成）** | 同一凍結 CLIP ViT、3 序列、每條4個 query，三種 Query × 三種 M12 渲染；另有位置、反轉、合成 context controls | **198 真實 image forwards、144 Query–Memory pairs、288 native scoring paths、144/144 Source/Adapter parity、最大差異0**；影像渲染／Reference 表示對分數和部分排名有可見影響 | PAD 提升 AP/F1、改動來源只有 X 軸、或可以拆出唯一的「shape% vs rendering%」 |

**GX 的最重要反例：** A3 TS4 相對 FULL/FULL，在共同原時間點的四個 Query 中位 MAD 從 PAD-query/FULL-memory 的 **0.11304** 變為 PAD-query/PAD-memory 的 **0.01142**；但 PAD/PAD 的四 Query Spearman 仍 **0**，Top-2 Jaccard 仍 **1/3**。**同一渲染的 Memory 可以讓分數更接近原基準，卻不保證「哪個窗口比較異常」的排序被保留。** 詳 §15–§16。

**現在可供跨領域審查的中心假說：** frozen vision encoder + normal reference matching 的異常分數，可能對 *query/reference preprocessing consistency、視角／位置、reference coverage 和 token geometry* 敏感。這是已觀測的**敏感性問題**，還不是可靠度修正的新方法，也沒有在**真實影像異常偵測**資料上驗證。若要轉向 image anomaly detection，請看 §17–§19 的可遷移／不可遷移條件與否證實驗。

## 0. 供外部 Reviewer 先讀（Executive summary）

O1 的研究問題是：在不訓練新的視覺模型、且單一部署組態影像編碼成本不超過 w240 coarse-only 的 2 倍下，能否以 **label-free 時間多尺度選擇**，改善 ViT4TS 的時序異常偵測品質？其核心張力是短窗口放大瞬時異常，卻可能失去長時間脈絡與事件覆蓋。

歷史 H5 實作不是新 Backbone。它使用固定論文時期 CLIP-based ViT／few-shot patch-memory anomaly scoring；在前端加上 w240 coarse 排名、只支付 10 個 w28 fine query；在後端加上 branch agreement／時間邊緣／驗證視角的異常警報採納策略。H5 的「8+2」是先買 8 個不重疊候選，再逐次決定剩下 2 個位置用於 **new coverage** 或 **verification requery**。

**已觀測**：五條 Yahoo A3（TS2/4/5/13/23）的 Recovery Runner 以快取 token 在 CPU 完成 400 次 paid scoring、每次 7 項固定 P0 parity；B 僅做 1 次 verification requery，108 個 anchor proposal components、0 個 pair-VERIFIED components、3 個 pre-label fine-added intervals。因規格要求整批至少有驗證成功的成分且有 Fine 新增區間，於標籤解鎖前 STOP；不知新增區間是否為真異常。此結果只支持「目前這套 H5 選擇＋採納機制在固定小型探索集上不具足夠機制增量」。

**必須由外部挑戰的設計假設**：(i) coarse 最大分數選窗是否有足夠 recall；(ii) M12 是否可靠／memory selection 是否造成 confounding；(iii) new coverage 和 d×e verification gain 是否具可比效用；(iv) 三尺度同一 Backbone 的 rank disagreement 是否可表徵可驗證性；(v) ±1 peak 與全部三 branch ≥0.9 是否讓兩視角通過率過低；(vi) 使用從 coarse 分數導出的 raw threshold 判 fine 是否跨尺度失校準；(vii) Fine 只增補而不否決 Coarse 告警，是否限制 FP 改善。這些是**待審研究問題**，不能視為實驗已證實的原因。

### Short English abstract for independent reviewers

This branch studies **training-free, budget-constrained temporal multi-resolution anomaly detection** on top of a frozen, paper-era ViT4TS implementation. The model architecture, CLIP weights and canonical P0 fine anomaly scoring are unchanged. The interventions are an explicit candidate-excluded 12-view reference memory, coarse-to-fine temporal window allocation (w240 → up to ten w28 queries), an 8+2 sequential choice between new coverage and paid context re-observation, and a role-aware coarse/fine alert admission gate. A pre-registered, five-series cached-CPU recovery pilot established 400/400 source numerical parity checks, but produced only one verification action and zero successfully verified pairs. The **label-blind H5_NO_INCREMENT** gate stopped before anomaly ground-truth access: no H5 precision, recall, AP, F1, novelty or deployment benefit has been measured. This document separates pinned source facts, exploratory findings, unverified hypotheses and proposed future research. **2026-10-27 update:** a separate, now-closed GX experiment used 198 real frozen ViT image forwards across 3 exploratory series and a crossed Query/Reference 3×3 rendering design. Matched Query/Reference rendering typically reduced common-time score deviations relative to a canonical FULL/FULL configuration, **but did not ensure stable four-query rankings**. With no anomaly labels, neither improved anomaly detection nor a unique signal-vs-renderer attribution was established. We outline a *hypothetical*, untested transfer to native industrial image anomaly detection, against memory-based baselines.

## 1. 上游原始系統與研究邊界

### 1.1 固定來源（不混淆最新 HEAD 與論文時期版本）

- 上游 [ZLHe0/VLM4TS](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa)，論文時期程式固定 commit：<code>0be0fc57112debc488b646202884547465d4a0fa</code>。
- 主要上游入口：<code>src/models/vision_inference_subproc.py</code>（Stage-1 ViT4TS）；<code>src/models/model_utils.py</code>（patch scale、few_shot、harmonic_aggregation、top fraction／stitch）。
- 固定模型組態：<code>ViT-B-16-plus-240</code>、<code>laion400m_e31</code>，輸出影像 240×240，patch size16，line plot；論文文字、上游當前 HEAD 與論文時期 CLI 有差異，不能混用。
- 上游是 VLM4TS（含可能的 Stage 2 語言模型），**本 O1/H5 驗證的是 Stage 1 ViT4TS 視覺異常評分**；未使用 GPT-4o／VLM Stage 2、未調整其 prompt 或訓練。
- 上游預設 <code>build_memory</code> 由載入的窗口構造 assumed-normal tokens（逐位置 median）。未能證明每個 reference 真的正常，也不能將此過程描述為以真實正常標籤監督訓練。

### 1.2 原本 Stage 1 的完整路徑

~~~text
Raw univariate time series
  -> fixed-length overlapping temporal windows
  -> 240×240 line-chart renderer
  -> CLIP_AD ViT image encoder (frozen/pretrained)
  -> large / mid / patch visual tokens
  -> assumed-normal memory built from input windows
  -> per-branch few_shot: normalized cosine dissimilarity to per-token median memory
  -> large/mid harmonic_aggregation; patch reshape
  -> fuse three *2-D maps*: (L+M+P)/3
  -> torch.nan_to_num(nan=0, posinf=0, neginf=0) [AFTER fusion]
  -> bilinear interpolation to image pixel resolution
  -> per-column top-25%-of-rows mean
  -> overlap/stitch to 1-D anomaly score
  -> threshold/evaluator downstream
~~~

**原始模型已有** spatial Large/Mid/Patch、Memory Bank、few-shot matching、harmonic aggregation、top-25% 和 overlapping-window stitching。O1 的 temporal coarse/fine 尺度**不是** Large/Mid/Patch 的重新命名。重要：在固定程式中空間三分支是「算術平均融合」而非三個 1-D 結果平均，top-25% 是排序後平均，不是直接取數學 75th percentile。

## 2. 各研究階段／分支成果地圖

| 階段 | 主要檢驗與結果 | 對後續解法的實際限制 |
|---|---|---|
| Phase R | [R_REPRODUCED](results/phase_r/PHASE_R_RESULT.md)：A3、NAB Art、AdEx 共 9 個 published α cells 與論文時期結果 3 位小數一致 | 基準可重現；也確認上游 interval evaluator 在長事件會有配對計數膨脹 |
| G1 | [A3 80-series confirm](g1/results_confirm/G1_CONFIRM_RESULT.md)：raw AUPRC macro w240=0.0650、w28=0.3101，差 +0.2451（95% paired CI [0.2229, 0.2656]）；但 full w28 影像數約為 full w240 的9.48× | 「短窗可改善 A3 排序」確定；不是局部策略的成果，也不是單一因子（像素解析度）的因果證明 |
| G1N | [NAB guardrail](g1/results_nab/G1_NAB_RESULT.md)：Art ΔAUPRC −0.0984；AdEx −0.1633，均 FAIL | 不能全面改用 w28；長事件／領域移轉可能受傷害 |
| G2/H3 | [研究目錄](g2/)／[H3 設計](h3/O1_H3_DESIGN_NOTE.md)：P0/scorer fidelity、候選區分、固定 M12 和經驗尾校準研究；多項 STOP / REFRAME | 不能把 candidate score correlation、太少 null 樣本、或 Oracle 選窗當作增益 |
| H4 | [CPU Attempt 2](h4/H4_CPU_ATTEMPT2_RESULT.md)：固定 P5 同 support，MEAN−OWNER Fine-U raw AP +0.055355（4/5 正）；但 full post AP、pooled F1、FP safeguard FAIL；P5 覆蓋 18/48 events vs S10 28/48 | 只有局部 aggregation 訊號，無 end-to-end 方法成功；捨棄未看見窗口有明顯 opportunity cost |
| H5 原始 | [第一次 CPU 終止](h5/H5_CPU_KILL_RESULT.md)：TS2 第一個 paid view 因 Large branch 融合前非有限值，被過度嚴格的 H5 finite assert 擋下，labels0 | TECH_BLOCKED 是工程數值契約失配，不能當方法 FAIL |
| H5 Recovery | [最終結果](h5/H5_RECOVERY_CPU_RESULT.md)：400/400×7 parity PASS，B verify=1、pair-VERIFIED=0、fine-added=3；<code>H5_NO_INCREMENT</code> pre-label STOP | **方法機制門檻未達**，H5 AP／F1、對照組品質及 novelty 沒有被測量 |
| GX P0/P1 | [PR #36 / GX geometry](https://github.com/kuo1234/time-series-research-discovery/pull/36)：FULL240、PAD28、PARTIAL120 三種 renderer 與有效時間遮罩、像素對齊 | 工程／合成對照；不是異常品質改善 |
| GX P2 real pilot | [Result@006824f](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_PILOT_RESULT.md)；198 real ViT forwards、144 pairs、288 native paths，parity0；三條序列皆有 rendering/reference score sensitivity | label-free、n=3、4 query/series；**PAD_OOD_RISK / REFRAME**，不能判斷 anomaly detection 是否改善 |
| GX 收尾 | [3×3 matched M12 summary@ae516ff](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md)；只整理既有 score | 沒有新增 Forward；GX Pilot CLOSED／STOP，不再重跑 |

**資料界線**：G1 80-series 確認集與 H5 五條重複探索的 A3 pilot 不是同一種證據等級。H5 五序列反覆出現在 H3/H4/H5 設計與故障分析；任何後續改良都不可將其當成新的 held-out confirmation。A4、NAB Art/AdEx、未讀資料上的 **H5 方法確認仍 NOT_ASSESSED**。

## 3. H5 Recovery 完整資料流（特定實驗已完成；研究線繼續）

~~~text
Input: single full univariate series x[0:T], offline (NOT streaming)
    |
    +--> COARSE  (temporal window=240, stride=60, image=240×240)
    |       25 views for T=1680; existing frozen Stage-1 coarse scores c[t]
    |       coarse raw/EWMA thresholds; all original coarse alerts C retained
    |
    +--> Candidate selector (no ground truth)
    |       score each possible w28 index by max coarse c[t] in its support
    |       rank descending, tie smaller ID, choose K10 with spacing >=4 strides
    |       order K10 by coarse strength
    |
    +--> Geometry/cost/Memory preflight
    |       w28 stride7; 237 legal fine views for T=1680
    |       candidate sets for K10, P5/S10/uniform/random/greedy, and K10±1
    |       exclude +/-3 fine indices around union; sample common M12 refs
    |       reject if no 12 eligible refs or if nCoarse + 12 + 10 > 2*nCoarse
    |
    +--> B main policy: acquire K10[0:8] with PAID-view broker
    |       use immutable ViT4TS P0 fine scorer + diagnostic branch paths
    |       rounds 9 and 10 (1 paid view each):
    |         choose next unseen K10 anchor (NEW)
    |           OR neighboring unbought shifted view for an existing anchor (VERIFY)
    |       no oracle, no unpurchased fine score, no q->q chain
    |
    +--> Alert admission
    |       original candidate anchor J: fine > frozen coarse-derived raw tau
    |       stable branch peaks OR paid q/anchor verified evidence
    |       q-only components are NEVER independently admitted in B
    |       Fine admitted intervals add to unchanged coarse alert intervals
    |
    +--> Fixed controls 23 arms, each with own paid-view policy
    |       source P0 parity, masks, roles, budget and action traces
    |
    +--> GLOBAL GATE (ALL FIVE SERIES, NO LABELS):
    |       identification blocked / no action / no verified increment -> STOP
    |       only if all guards pass -> import five fixed GT records -> metrics
    |
    +--> Recorded result: H5_NO_INCREMENT, stopped BEFORE GT
~~~

### 3.1 幾何與費用

| 參數 | Coarse | Fine |
|---|---:|---:|
| 時間點窗口 W | 240 | 28 |
| 時間步長 S | 60 | 7 |
| 圖像大小 | 240×240 | 240×240 |
| Patch size | 16 | 16 |
| A3 T=1680 的合法 views | 25 | 237 |
| H5 單組部署使用數 | 25 | 最多10 |

以完整 A3 為例，部署預算是 **25 coarse + 12 reference + 10 Fine = 47 encoded images = 47/25 = 1.88×**。這是和研究定義的 coarse-only「25 張」基準比較，**不是**與原始作者完整端到端兩次 memory/scoring encoder passes 的精確成本比較。H5 pilot 的 400 次 fine **scorer callbacks** 透過既有 cache 比對 token，不等於 400 次新增 ViT forward，也不可聲稱免費部署。未計算的 CPU matching、harness/scoring overhead 仍有真實成本；本次 Recovery 實際 wall 233.052 秒，不是未來每序列即時延遲。

**離線前提**：Coarse 權重、threshold/median/std、reference 選取與觀測策略需要整段序列；沒有 causal-prefix 或即時串流保證。

### 3.2 Memory 建構：最容易混淆的設計改動

- 原始上游 memory：對輸入集合的窗口取得 tokens，依位置 median 合成 reference prototype；其「normal」為 assumed-normal，而非由真值標籤驗證。
- H5：**每條序列所有選窗政策共用相同的 12 個 reference window indices（M12）**，從候選聯集及所有可能 q 附近排除 ±3 個 fine index 後，用固定種子 <code>20261024</code> 在剩餘 pool 選 12 個。候選聯集包含 S10/P5/uniform/random/greedy 及相關鄰窗，沒有使用 anomaly labels。
- 設計目的：固定 memory 成本、避免候選附近 reference contamination、讓 H5 內各政策比較時 Memory 不隨政策變化；**不是動態 cache、不是 learned normal bank，也不是證明這 12 個都正常**。
- 重要公平性：H4 A/B 有各自 memory 選擇；只有在同一批 memory、同一來源評分與相同 support 下的指標才可因果比較其他運算。G1 的 full-memory/all-window 設定不能直接與 H5-M12 比較並將差歸因於 8+2。

## 4. Frozen ViT4TS scoring 與 H5 新增診斷

### 4.1 官方 P0 Fine 分數（保持語義不變）

對每張選中的 fine render，CLIP ViT 產生 Large/Mid/Patch tokens；上游 <code>few_shot</code> 先對 reference token 做 per-position median、正規化、cross-token cosine matching，依最小 dissimilarity 產生各 branch token anomalies。Large/Mid 經 <code>harmonic_aggregation</code> 投影為 15×15 anomaly map；Patch reshape 15×15。

**唯一可稱「與原始 P0 一致」的融合：**

~~~text
L, M, P (each a 2-D 15×15 map)
  -> fused = (L + M + P) / 3
  -> torch.nan_to_num(fused, nan=0, posinf=0, neginf=0)
  -> bilinear 240×240
  -> for each of 240 columns: average largest ceil(0.25 * 240) row values
  -> original native 240-pixel fine score
  -> align/stitch to original time axis (preserve NOT_OBSERVED)
~~~

這是非線性管線：<code>A((L+M+P)/3) ≠ (A(L)+A(M)+A(P))/3</code>。H5 不能先平均三個「各自列聚合後的 1-D 分數」再冒充官方 P0。

### 4.2 數值修復：結構性 NaN 不是 H5 新的理論貢獻

固定上游 <code>patch_scale.make_mask</code> 建立 0..224 的 patch index，但 <code>harmonic_aggregation</code> 檢查 <code>idx+1</code>。最後一格查詢 225 不在任何 mask 中，造成 zero numerator / zero denominator → NaN。原始官方 P0 是在 **三分支融合後** 執行 <code>nan_to_num</code>；原 H5 卻要求 raw branch 全部 finite，因此在第一個 paid view 即阻擋。

Recovery 版 **沒有改動上游**，而是獨立比對 raw branches 的 expected finite/NaN support、dtype、有限值，以及 fusion 前後、bilinear、top fraction vector、time projection 的七項 parity。對不應出現的 NaN/Inf 一律 TECH_BLOCKED。實際記錄：400 筆均報 Large/Mid 每張 224/225 finite、Patch 225/225；七項 parity 最大 recorded error0。這證明 recovery scoring 與固定數值路徑相容，**不代表 H5 偵測較準**；亦不代表上游零基索引語義已修正。

### 4.3 H5-only diagnostic：分支排名、邊緣暴露與有效性

正式 Fine 分數只取上節官方 P0。為了決定是否重查，H5 **另外**計算 L/M/P 各自的診斷 1-D trace（它們不是三個獨立 classifier）：

- Branch rank：在**同一 paid view 且有效支援**的時間點上，計算 average-tie relative rank <code>R_L(t), R_M(t), R_P(t)</code>，高者代表該 branch 對該位置的相對 salience。這不是校準過的概率或 p-value。
- Disagreement：<code>d(t) = max(R_L,R_M,R_P) - min(R_L,R_M,R_P)</code>。三分支同源於一個 Backbone，因此不宜把它視為三個統計獨立的證據。
- Edge exposure：若 Fine 圖像中異常映射到像素橫座標 u∈[0,239]，<code>e(t)=1-min(u,239-u)/119.5</code>（截到 [0,1]）。邊緣越高。
- Recovery 新增 **diagnostic_mask**：Branch NaN 僅在診斷路徑以獨立 sanitization 輔助 bilinear；保守地要求每個有效列的所有正權重來源均具支援、top-25% 聚合時該欄所有 row 具支援、時間投影兩端點有效，最後與三分支共同支援及官方 fine coverage 交集。**官方分數不因 mask 被重寫**；但 d、選窗 verify gain、branch gate、G4 placebo 等不能使用診斷無效的位置。
- Recovery 実測 216/240 有效 branch pixel columns、每個 paid view 約25–26 個有效診斷 timepoints。這會收窄 branch-gated evidence，屬明確披露的 H5 額外約定。

## 5. H5 8+2 的決策規則

### 5.1 Coarse 選 K10

令 <code>c_t</code> 為已取得的完整 Coarse 異常分數，合法 fine window <code>W_k=[7k,7k+28)</code>。候選以 <code>S(k)=max_{t in W_k} c_t</code> 排序，tie 選較小 index；選 10 個互距至少4個 fine-index 的候選，再按 coarse 最高分產生有序 <code>k1..k10</code>。

令 <code>w_t = max(c_t - median(c),0) / sum_s max(c_s-median(c),0)</code>；若分母0則 uniform 1/T。**w 只是 proposal mass，不是 anomaly probability**。

先購買 k1..k8，之後 round9 和 round10 各自選一次：

**NEW**：下一個未購買 K10，gain 為 <code>G_new(j)=sum_{t in W_j \ U(paid)} w_t</code>。

**VERIFY**：對某個已購買原始 anchor k，選未購買、包含 anchor 已知最大 Fine score 時間點的 <code>q in {k-1,k+1}</code>，使該峰值相對 q 的中心最靠近（tie 小 index）。不能預知 q 的 score、不能 q->q、同 anchor 最多一次。Gain：

~~~text
G_verify(k) = sum over t in:
  acquired_support(k)
  ∩ possible_geometry(q)
  ∩ diagnostic_valid(k)
  ∩ { f_k(t) > tau_raw }

  of [ w_t * d_k(t) * e_k(t) ]
~~~

兩類候選以最大 gain 決定；tie 優先 NEW，再依 index。剩餘 budget 不能溢出；每個 policy 使用分離的 paid-view broker，所有 scoring 前先 charge，其標籤隔離不能因檔案已快取就取消。未買的 q 或全 237 個 Fine 的分數在決策階段不可讀。

**關鍵可疑假設**：<code>G_new</code> 是可新增覆蓋的 w 質量，<code>G_verify</code> 卻是舊支援的子集合再乘 d、e、門檻、診斷有效性；雖然都是無量綱質量，**它們不是同一個有校準意義的預期決策效用**。這可導致重查在設計上被抑制。H5 5 條共10個可選 slot，只有1個 VERIFY；這種偏置是 plausible mechanism，不是已證明的唯一原因。

**80% floor 注意**：初始 8 個 spacing≥4 的28點 window，理想支援224點；S10 為280點，8/10=80%。此 floor 對第9、10個 Fine 機會損失基本上**沒有保護力**，不可把它描述成守住80%事件 recall。實際 time mask 仍以 P0 pixel projection 為準，不可用理想28點替代。

### 5.2 Fine 提案與 Alert Admission

固定 raw coarse threshold <code>tau_raw = mean(c) + z_(0.99) * std(c)</code>（主 alpha=.01；z≈2.326；其他 .1/.001 是固定補充，不做 test-label oracle winner）。這個閾值本來是從 coarse score 的同序列 Gaussian mean/std 得來，**未證實可跨 240→28 分數尺度轉用，也沒有 1% FPR 保證**。

每個 paid 原始 K10 anchor 的 Fine score 超過 tau_raw 的連續有效 timepoints，構成 proposal component <code>J</code>；主方法只允許 anchor 提案、q 不能獨立提出新告警：

1. <code>STABLE_SINGLE_VIEW</code>：J 的 Fine 峰值在 Large/Mid/Patch 三 branch relative rank 都 ≥0.9，且 edge exposure ≤0.5；直接採納 J。
2. <code>VERIFIED_PAIR_INTERSECTION</code>：如果不是 stable，且已有 paid q，要求 q 的一個 Fine>tau_raw component 峰值與 anchor 峰值距離 ≤1 原始 timepoint、q 峰值的三 branch ranks 都 ≥0.9，兩段有效區間有非空交集；採納 intersection 並取 pointwise <code>min(f_anchor,f_q)</code>。
3. 未滿足者 <code>UNVERIFIED</code>（證據不足，不是 normal）。q-only score 再高也不能在 B 新增告警。已採納成分互相重疊則取 pointwise max；未觀測維持 NaN，絕不默認0代表正常。

Coarse alert <code>C</code> 來自固定 adjusted EWMA（span=floor(.01*T)）及各 phase 的 Gaussian threshold。主系統的 Fine 是 **增加告警**：

~~~text
  Coarse alerts C (kept as-is)
            UNION
  admitted Fine J (stable OR verified) not already in C
            |
  canonical connected-component alert intervals + provenance
~~~

因此 H5 **不能靠 Fine 否決原本的 Coarse false positive**。主 full-series AP 使用標準化 coarse EWM score 與在 admitted Fine 支援內的 Fine score max；Fine channel 沒有再加 EWMA。要區分 full-series/raw/post AP、matched support Fine AP、event F1/FP、以及 alert count；這些不能互換。

### 5.3 一個必要的解讀限制

Recovery prelabel 的 **108 anchor J**、**3 fine-added intervals** 代表模型在分數規則上有產生 proposal/新警報區間，但不能證明它們是真的異常。**1 次 paid VERIFY、0 verified pairs** 則是 H5 選窗+驗證機制本身未達研究門檻；即使部分 J 被 stable 單視角採納，也不能宣稱 conditional requery 有增益。

## 6. 23 個 frozen comparison arms 與識別問題

H5 Recovery 每條 A3 series 在相同資料、共同 M12、閾值／評估器、每部署≤47 images 下產生**23 個 arms**；多個 arms 重放 B 已買的分數，不能每個 arm 都算額外部署成本。

| 類型 | Arms（實際 Runner 名稱） | 試圖排除的替代解釋 |
|---|---|---|
| Coarse-only / main | COARSE, B | 只是 coarse score 本來就足夠；B 是否有 fine admission |
| Acquisition | S10, P5, UNIFORM10, RANDOM10, GREEDY | 比例／coverage、候選排序是否比簡單選法更好 |
| Sequential controls | G3, G3m | 隨機獨立兩個 verify（可合法 fallback） vs B；matched B new/verify action-type/count 的獨立目标選擇 |
| Same-paid-view replay | GATE_OPEN, BRANCH_ONLY, OR, MAX_E16 | 只是取消 gate、分支有效性約定或普通 OR/max |
| Numeric/alert operators | REP_RAW, REP_E7, REP_E16, CON_E16, REP_SCAN, CON_SCAN | 換一個 score reducer、EWMA 或掃描而已 |
| Event-interval operations | HYSTERESIS, HARD_NMS, SOFT_NMS | 簡單雙門檻／後處理是否足夠 |
| Reliability-placebo | G4 | 同一 B 已買 views 與 Fine maps，打亂 component 的 branch rank/edge tuple 後，gate 是否仍相同 |

**G3m 是依 B 的「new/verify 類型」條件化的 null**，不是完全獨立部署政策／隨機化因果對照。若沒有匹配的合法 q，必須 <code>NOT_COMPARABLE</code>，不能借 B 的 q score 或改成 new。若 B 幾乎不 verify，G3m 無法識別驗證**位置選擇**的價值。H5 全部 quality comparisons 因前置 STOP **未執行**，不可填 0、不可援引 H4 或 G1 在不同 Memory 配置下的指標冒充 H5 matched controls。

## 7. Label barrier、評估方法與 STOP

### 7.1 避免 test-label leakage

H5 Recovery 使用保留原始模型語義的 scorer、每個 policy 分離的 paid-view access、外部授權 JSON（綁 SHA/版本）、固定 clean pushed branch、exact 5 A3 allowlist、永久 <code>O_EXCL</code> claim。所有來源／cache digest、幾何/M12、P0 7-part numerical parity、paid query ledger、固定 arms/alert masks、G3m comparability 和全五條「無標籤機制增量」檢查**必須在讀任何 ground truth 前完成**。

**Global prelabel STOP 優先序（固定，不能事後鬆綁）：**

1. G3m 對照不可比較 → <code>H5_IDENTIFICATION_BLOCKED</code>。
2. 全五條 B verify actions=0 或 anchor J=0 → <code>H5_NO_ACTION</code>。
3. 全五條 B pair-VERIFIED components=0 **或** fine-added intervals=0 → <code>H5_NO_INCREMENT</code>。
4. 全部通過才讀五條標籤，用預先固定 evaluator 計算 raw/post point AP、pooled event P/R/F1、FP、跨 arm、leave-TS5-out 等。

此次 Recovery 走到第3步 STOP（<code>H5_NO_INCREMENT</code>），**labels_read=0；AP/F1/FP/ground-truth event-coverage/novelty = NOT_ASSESSED**。STABLE_SINGLE_VIEW 或 Fine-added 的「有成分」不是 pair-VERIFIED 的替代條件；若要改這個機制，那將是另一個新假說，不能改寫本次結果。

### 7.2 正確的 evaluation 尺度

- Point-level AUPRC（raw 與 EWMA/post 分開）用於排序，評估時要分清 macro over series vs pooled over timepoints。
- 固定 alpha=.01 的 canonical interval union TP/FP/FN/F1 是方法 gate；不允許用測試標籤事後挑 alpha 或 EWMA span。
- 原 repo <code>window_wise_metrics</code> 對長事件可能把一件真值由多個預測區間重覆計入；Orion unweighted contextual count（公開入口）是另一把尺。**長事件資料要同時呈現這兩套計數差異**，不能只看 published F1-max。
- 未觀測的 Fine interval = NOT_OBSERVED，不是 predicted normal；對 unmatched coverage 必須明確比較 observed support，而不是把缺值當0後宣稱 Precision 提高。
- H5 尚無 H5 method 的 NAB/A4/heldout 評估，也未做異常標籤導向參數搜索。

## 8. H5 Recovery 真正測得什麼（不要過度宣告）

執行基準：封存實作 <code>8df7f11be90bd0b418b4448c313d2be10e663b98</code>，終局 evidence commit <code>737866ccc37a55c183ca11551dc439fcd34c341d</code>；既有 CPU token caches，4 threads，CUDA disabled，TERM900s/KILL+10s watchdog；沒有新 ViT image encoding。

| 量測 | 實際值／意義 |
|---|---|
| Wall / peak memory | 233.052 s / 1,838,305,280 bytes |
| Source geometry, common M12, cache preflight | 五條均通過 |
| Paid scorer calls | 80/條，五條共400；**不是**400個全新編碼 |
| Official source parity | 每次七項均 PASS，報告最大絕對差0.0 |
| Numerical supports | Large/Mid 224/225 finite；Patch 225/225；diagnostic valid columns 216/240 |
| 23-arm validation | 每條 23 arms / 138 alert masks / 22 coverage masks（結構驗證，不是品質） |
| B verify actions（TS2/TS4/TS5/TS13/TS23） | 0 / 1 / 0 / 0 / 0 |
| B anchor J components | 8 / 19 / 27 / 29 / 25，合計108 |
| B pair-VERIFIED components | **0（所有序列）** |
| Fine-added intervals | 1 / 1 / 0 / 0 / 1，合計3 |
| Label read / new image encodes / retries | 0 / 0 / 0 |
| Termination | exit4、<code>H5_NO_INCREMENT</code>（domain STOP，非 scoring exception） |
| H5 detection AP／F1／FP | **NOT_ASSESSED** |

H5 首次試驗封存 commit <code>cedd333</code> 是另一份已消耗 claim 的 <code>H5_TECH_BLOCKED</code>；Recovery 不覆寫它。Recovery 自己另消耗不可重置的 <code>h5_cpu_numerics_recovery_once.claim</code>。本文件只供審查，**不授權重跑任何 claim**。

## 9. Code-level source map（閱讀路徑）

下表仍是 PR #21 的歷史 O1/H5 程式；**GX P0–P2 已合併於 `gx_geometry/` 子目錄**，固定執行來源及結果連結見 §13–§19。上游原始程式始終保持獨立。

| 目的 | 建議入口 |
|---|---|
| 固定基準和為何選 O1 | [本目錄 README](README.md)、[PHASE_R_PROTOCOL](PHASE_R_PROTOCOL.md)、[Phase R result](results/phase_r/PHASE_R_RESULT.md) |
| G1 window28 vs window240 實驗 | [G1_CONFIRM_RESULT](g1/results_confirm/G1_CONFIRM_RESULT.md)、[G1_NAB_RESULT](g1/results_nab/G1_NAB_RESULT.md) |
| H3 架構假說 | [O1_H3_DESIGN_NOTE](h3/O1_H3_DESIGN_NOTE.md) |
| H4 聚合與覆蓋證據 | [H4_CPU_ATTEMPT2_RESULT](h4/H4_CPU_ATTEMPT2_RESULT.md) |
| H5 凍結方法定義與 controls | [H5_METHOD_CANDIDATES](h5/H5_METHOD_CANDIDATES.md)、[H5_CPU_PROTOCOL](h5/H5_CPU_PROTOCOL.md) |
| 可重現的 no-label 基礎契約 | [h5_cpu_contracts.py](h5/h5_cpu_contracts.py) |
| H5 首次數值 TECH_BLOCKED | [H5_CPU_KILL_RESULT](h5/H5_CPU_KILL_RESULT.md)、[partial failure](h5/results_cpu_kill/partial_failure.json) |
| Recovery 的數值 root cause / 支援 mask | [H5_NUMERICS_ROOT_CAUSE](h5/H5_NUMERICS_ROOT_CAUSE.md)、[h5_recovery_numerics.py](h5/h5_recovery_numerics.py) |
| Recovery 的 P0 scorer、parity | [h5_recovery_scoring.py](h5/h5_recovery_scoring.py) |
| 8+2 policy、matched controls、admission | [h5_recovery_policy.py](h5/h5_recovery_policy.py) |
| Grant、claim、label barrier、STOP | [h5_recovery_runner.py](h5/h5_recovery_runner.py)、[recovery seal](h5/H5_NUMERICS_RECOVERY_SEAL.json) |
| 固定品質 evaluator | [h5_evaluation.py](h5/h5_evaluation.py) |
| Recovery 事實與 artifact 指紋 | [H5_RECOVERY_CPU_RESULT](h5/H5_RECOVERY_CPU_RESULT.md)、[TRANSFER_SHA256](h5/results_cpu_recovery/TRANSFER_SHA256.json) |
| Recovery 無標籤輸出（大檔） | [no_label_preflight.json](h5/results_cpu_recovery/no_label_preflight.json)、[run_manifest.json](h5/results_cpu_recovery/run_manifest.json) |

**Reader note**：本目錄 README 的歷史「最新」若停在 H4，應以本文件、H5 immutable results 和 §13–§19 的 GX 跨分支固定 refs 為準。H5 不曾得到品質 PASS，GX 完成真實模型 Pilot 也不代表偵測品質 PASS。

## 10. 待外部質疑的設計／科學問題

| 研究風險 | 已有支持 | 缺少的檢查／不應直接作的推論 |
|---|---|---|
| 時間尺度 vs 視覺放大混雜 | G1 A3 w28 勝出、NAB 負向 | G1 同時改窗長、render scale、window count、memory；不是單純像素解析度因果 |
| Coarse proposal recall | H4 P5 相對 S10 少觀測10/48 events | H5 沒有 label-based recall；須防 label-blind K10 遺漏低粗分數異常 |
| M12 representativeness | 來源排除／固定 seed 確實施行 | 沒有 normal certification；mode collapse、少樣本 median、跨製程 drift 可使分數失真 |
| Cross-scale score calibration | coarse-derived Gaussian threshold 固定 | coarse tau 不等於 Fine 對應 tail probability；108 J 不是證明校準有效 |
| Acquisition utility mismatch | G_verify 更多 gate 且乘 d×e；實際1/10 verify | 需要 pre-label action trace 研究 gain 分布；不能從彙總斷言偏置唯一原因 |
| Rank uncertainty | 三分支同一 Backbone | d 未驗證可預測 requery success、false alarm 或 decision reversal |
| Pair verification strictness | ±1 peak、q三分支≥0.9、非空交集；實測 pair0 | 缺直接 TS4 某項失敗分解；不能事後改閾值稱 H5 成功 |
| Alarm architecture | Fine 只能新增，Coarse 不可撤回 | FP reduction 能力受限；若需 reject/abstain，是新的 hypothesis |
| Missingness semantics | Recovery 支援 mask 嚴格且來源 parity PASS | 可能錯過有效但靠邊界的位置；不能在原封存上偷偷放寬 |
| Evaluator & statistical power | Phase R 與 G1N 顯示 event F1 計數問題 | H5 n=5、反覆探索；無真實 heldout verification 或長事件 method test |
| Novelty | H5 自承 coverage、OR、NMS、Memory 與 active inspection 都有先例 | 需對最近同機制的方法做逐項同預算對照；「多尺度＋Cache」組合本身不等於原創 |

### 不屬於現有 H5 的可討論新假說（不要把它們當已實作）

1. **Coarse proposal → Fine accept/reject/abstain**：允許 Fine 證據反駁 Coarse，但先要定義避免刪掉真正異常的可靠性規則及誤報 guardrail；這與 H5 單向 union 不同。
2. **Reference reliability / contamination-aware static or adaptive memory**：比較多個正常證據、標記可疑參考、漂移下安全更新與回滾；H5 目前 M12 **固定不更新**。要有真正未被事後選擇的 drift 序列和相同 memory budget baseline。
3. **Expected decision change / value-of-information query**：比較 new view 和 verify view 對最終決策的預期改變，並明確校準該效用；不同於 H5 任意的 d×e 尺度不一致 surrogate。
4. **Scale-conditional score calibration**：考慮 coarse/fine 各自 score distribution，不把 coarse tau 直接當 fine 正確門檻；但一般 EVT/conformal/threshold tuning 有充足先例，需單獨建立新穎性及 heldout efficacy。

以上只作外部 brainstorming。不能基於這五條已用於探索的 A3 重新調固定 H5 gate，然後將改後 positive outcome 稱「原 H5 confirmation」。需先訂清楚新問題、現有先例、無標籤前置契約、同成本對照與未使用資料。

## 11. 外部複審可直接使用的 Checklist（中文／English）

請 Reviewers **獨立核對固定 commit 的 code 與 evidence**；如發現錯誤，請指出具體路徑／函數、反例和影響，不需先接受上述方法主張。

- [ ] **Baseline equivalence** — 是否正確區分官方論文時期 ViT4TS Stage 1、Memory 建構與我們 M12 的差別？是否把「numerical P0 parity」錯誤說成「和 original full-memory end-to-end 同設定」？
- [ ] **Temporal vs spatial scale** — w240/w28 是否確實是 temporal view selection，而 L/M/P 是同 Backbone 的 spatial feature branches？
- [ ] **Numerical fidelity** — frozen source 的 mask index、NaN 與 post-fusion sanitization 順序能否重現？獨立 branch diagnostics 是否可能改變 selection 卻被誤稱 official ViT4TS？
- [ ] **Budget/information leakage** — 47/25=1.88× 是相對何種成本基準？是否有任何未付費 Fine scores、oracle labels、cache-all 可見資料滲入 B/G3/G3m 的 action selector？
- [ ] **Causal attribution** — G1 的 window size/confounding、H4 的不同 memory、H5 G3m 的 conditional null 是否被正確界定？
- [ ] **Utility comparability** — G_new 與 G_verify 有無共同、可校準的 gain 單位？d×e surrogate 及無保護性的 80% floor 是否偏向新增 coverage？
- [ ] **Verification identifiability** — 若只有1次 VERIFY／0 pair-VERIFIED，哪些 H5 主張是可被否證的、哪些仍不能從無標籤 aggregate 推論？
- [ ] **Score calibration and decision semantics** — Coarse-derived tau 直接套 Fine 是否有理由？Fine 只能 OR 增警，能否解決 Coarse 的 false positives？
- [ ] **Evaluator correctness** — Are event counts one-to-one, or can multiple predicted intervals inflate TP? Are raw/post AP, fixed-α event F1, and F1-max kept separate?
- [ ] **Research ethics/reproducibility** — 是否保留所有失敗、兩次 H5 claim、原 protocol/seal，並承認 n5 探索、NAB/A4 H5 confirmation NOT_ASSESSED？
- [ ] **Novelty/prior art** — 同樣 training-free、同樣 image budget、動態 requery、reference retrieval、reliability gating 是否已有直接先例？請提供原論文／repo 機制級比較，不只看標題或摘要。
- [ ] **Recommended smallest next experiment** — 如果原方法不可取，請明確給出 *one change*, falsifiable prediction, matched controls, public/heldout dataset, compute bound, and pre-declared STOP，不要事後追逐同一 A3 的 positive result。

## 12. 引用、重現邊界與不可變證據

1. 上游：[ZLHe0/VLM4TS@0be0fc5](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa)。固定 <code>model_utils.py</code> blob <code>1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8</code>。
2. O1 原始研究 [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)、[Draft PR #21](https://github.com/kuo1234/time-series-research-discovery/pull/21)。此 PR 含多輪未合併研究與負結果；不代表已通過論文驗收。
3. [H4 Attempt2](h4/H4_CPU_ATTEMPT2_RESULT.md) 的 result commit <code>64aeedb</code>；[H5 first STOP](h5/H5_CPU_KILL_RESULT.md) result commit <code>cedd333</code>；H5 repaired runner <code>8df7f11</code>；[H5 Recovery terminal STOP](h5/H5_RECOVERY_CPU_RESULT.md) result commit <code>737866c</code>。
4. H5 及 H4 已消耗之永久 claim 都不得重設或重跑。新研究需要獨立協定、資料與授權。本文件不是 CLI 執行手冊，也不提供生成授權 JSON 或繞過 claim 的操作。
5. 所有 private cache tokens、時間序列原始值、逐點分數和 labels 都**不附在此文件**；O1/H5 的封存與 GX 的跨分支 derived-score artifacts 具有不同的資料邊界；GX 真實 Pilot 的授權衍生分數在 PR #36，詳 §16。
6. 用於重現統計結果的 cache/資料來源和某些大檔只在受控環境可取得；外部 Reviewer 若無相同授權環境可做**靜態方法審查、計數交叉查核與對照設計評估**，不能假裝獨立重跑了 GPU/CPU 私有 pipeline。
7. H5 正式 terminal 結論：<code>H5_NO_INCREMENT (PRELABEL)</code>；**數值 fidelity 已核對，異常偵測品質尚未獲得標籤測量**。研究結論與工程完成度須分開。

## 13. 2026-10-27 GX 後的整體研究架構（跨分支；獨立於 H5）

### 13.1 研究對象、因果因素與兩條流程

**研究系統仍是 ViT4TS Stage 1 的 frozen CLIP-based image encoder + patch/region normal-memory matching。** 但兩個實驗**不是同一個方法**：

- **H5（歷史，已終止）**：選哪個 temporal window 才值得支付 Fine 影像，以及細窗是否可加入告警。它是 *acquisition / decision policy* 問題；結果固定為 pre-label `H5_NO_INCREMENT`。
- **GX（2026-10-27 完成探索）**：對相同原始28點、相同 Y normalization、相同 backbone、相同 12 個參考來源索引，改變 X 軸 renderer 與 Query/M12 的渲染組合，檢查 *representation & reference consistency* 如何影響 frozen-score。它沒有 H5 的 coarse candidate selector、8+2、警報 gate 或 event evaluator；研究結論不可合併。
- **未來 image AD（尚未執行）**：若不再把時序轉成線圖，而直接輸入工業影像，要重新設計 ROI 座標、擷取與 Resize/Padding controls、正常參考庫及像素分數對齊，不能宣稱 GX 結果直接移植。

```text
                       RESEARCH EVIDENCE MAP
                  same paper-era CLIP/ViT reference
                                |
                +---------------+----------------+
                |                                |
    O1/H5 (historical STOP)                GX (pilot CLOSED)
    raw TS -> W240 coarse                  raw TS -> global detrend/minmax
      -> K10 candidate select               -> fixed W28 raw numeric windows
      -> selected W28 Fine                   -> X renderer G in:
      -> fixed M12 -> source score                FULL240 / PAD28 / PARTIAL120
      -> branch gate & 8+2                   -> same 12 M12 indices, render H in:
      -> coarse OR fine alerts                   FULL240 / PAD28 / PARTIAL120
      -> H5_NO_INCREMENT                     -> frozen ViT tokens
                                               -> source P0 few_shot + 2D fusion
                                               -> source-native map/vector
                                               -> GX pixel-support / raw-time map
                                               -> 3 x 3 Query G × Ref H contrasts
                                               -> rank, MAD, support, interactions
                                               -> REFRAME / PAD_OOD_RISK
                                                     |
                                                     v
                                     cross-domain scientific question:
                                  image resizing / crop / letterbox / ROI
                                  vs normal-memory representation reliability
                                  -> NOT YET IMPLEMENTED OR TESTED
```

**控制因素與不可控制因素**：GX 固定每條序列的 numeric samples、固定全序列 global Y、固定 Query IDs／M12 reference IDs、encoder checkpoint、P0 matching/scorer。改變的是影像幾何、背景／絕對位置，以及 Query/M12 哪一方被渲染。這種介入能識別**此一 intervention family 下的條件分數敏感度**，無法辨識唯一的「幾％異常分數來自真實形狀」；缺少交叉的 `shape × renderer` factorial，且 OOD padding 與非線性 attention 可能有交互項。

### 13.2 Geometry 與有效時間支持契約

| 影像呈現 | 同樣的 28 個資料點在 240px 畫布的 X 範圍 | Pixel→time/對齊 | 真實 scored source-time support |
|---|---|---|---|
| FULL240 | 橫向鋪滿；約239/27≈8.85px/相鄰點 | 原生影像240欄 → 原始28個時間點；保留原始 harmonic structural support | **25/28** |
| PAD_CENTER | 保留約1px/點；訊號位於中間約28px，其餘白色／空白 | 只把有效 ROI 像素映射回28個來源點 | **28/28** |
| PARTIAL_CENTER | 同28點置於中間120px | 與實際120px ROI 對應回28個來源點 | **28/28** |
| PAD_LEFT | 28px 訊號移至左側 | 不同 absolute patch positions；時間支援單獨求交集 | **28/28** |
| PAD_RIGHT | 28px 訊號移至右側 | 位移後撞到 source harmonic valid-support 缺口 | **4/28** |
| TRUE_CONTEXT_COMPOSITE240 | 中央28px 完全複製 PAD 的相同 ROI 像素；外212px 使用實際240點上下文繪製 | 人為拼接、有 seams；不是天然 w240 renderer | **28/28** |

**極重要的分界**：避免把 padding 空白映射成新的時間點，是**投影/支援正確性**；不代表空白不會經 CLIP attention、positional embedding 和 Patch token 改變 encoder 表示。PAD28 中央只橫跨約3個 ViT patch 欄，FULL240 橫跨15欄，PARTIAL120 橫跨約9欄。不能稱 PAD 是「除去視覺扭曲的無偏地面真值」。未觀測位置 = NOT_OBSERVED；不能設零、算成 normal、或混入共同時間比較。

Y 軸亦不應被誤診：固定上游 `preprocess.py` **全序列** detrend + global minmax，`standardization=True` -> `y_scale=(0,1)`；`draw_image.py` 會強制 `plt.ylim((0,1))`。**本系統不是每個 w28 窗口局部自動縮放 Y**；GX 檢驗 X 幾何／reference 錯配，而非修正一個不存在的 per-window Y auto-scaling bug。

## 14. GX P2 真實 Pilot 的程式、資料與評估契約

### 14.1 來源錨點（GX 已合併 `main`；原始執行仍使用固定 commit）

| 目的 | PR #36 的固定版本／檔案 |
|---|---|
| 完整 GX 專案與 source/mapping 入口 | [PR #36@ae516ff](https://github.com/kuo1234/time-series-research-discovery/tree/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry) |
| 原始 Geometry/source audit | [GX_SOURCE_GEOMETRY_AUDIT.md](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_SOURCE_GEOMETRY_AUDIT.md) |
| Renderer + source-time projection | [renderer.py](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/renderer.py), [geometry.py](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/geometry.py) |
| 實際 Query/Reference 矩陣／來源與 Runtime | [GX_P2_MATRIX.json](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATRIX.json), [runtime_adapter/](https://github.com/kuo1234/time-series-research-discovery/tree/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter) |
| 真實 Pilot 實驗結果、限制 | [GX_P2_PILOT_RESULT@006824f](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_PILOT_RESULT.md) |
| 27 個 3×3 Matrix cells | [GX_P2_MATCHED_MEMORY_SUMMARY@ae516ff](https://github.com/kuo1234/time-series-research-discovery/blob/ae516ffd466cd65a36a03f63cec55ed20569c5a3/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md) |
| Raw derived scores (no original TS/GT) | [result.json](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter/evidence/PILOT_ATTEMPT01/result.json) |
| Matched contrast／bootstrap | [paired_analysis.json](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter/evidence/PILOT_ATTEMPT01/paired_analysis.json), [analyze_pilot.py](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter/analyze_pilot.py) |
| 執行授權／claim／ledger／terminal／result seal | [PILOT_ATTEMPT01 evidence](https://github.com/kuo1234/time-series-research-discovery/tree/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/runtime_adapter/evidence/PILOT_ATTEMPT01), [result seal](https://github.com/kuo1234/time-series-research-discovery/blob/006824fe9aec860c27848a521ab37a5ebd231ac1/research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_PILOT_RESULT_SEAL.json) |

Pilot 執行的 **source commit 是 `4736165a067e1068ef645416561e62fccb17c873`**，結果整理 `006824fe9aec860c27848a521ab37a5ebd231ac1`，唯讀收尾 `ae516ffd466cd65a36a03f63cec55ed20569c5a3`。**後兩者不是另一輪 GPU 計算。** 技術核驗只在那次實際執行的環境成立，不應誤解為我或外部 reviewer 已獨立重跑。

### 14.2 實驗矩陣與與 H5 的差異

- 固定凍結模型：`CLIP_AD('ViT-B-16-plus-240')` + `laion400m_e31`，image240×240、patch16、三路 Large/Mid/Patch；`few_shot` + native source 2D map fusion + post-fusion `nan_to_num` + bilinear + top25%-rows。
- 真實資料：Yahoo A3 `TS2`、`TS4` 各 **1680** 點；NAB `art_daily_flatmiddle` **4032** 點。全序列 normalization 指紋及固定 checkpoint（833,543,412 bytes, SHA256 `f65b63...6840`）經來源核驗；只用 signal-only，不讀 anomalies labels。
- 每條序列固定 **4 個 Query IDs**、固定 **12 個 M12 Reference window IDs**；M12 的**來源窗口索引相同**，僅 Reference 如何畫圖被改變。Reference 沒有 ground-truth normal certification。這與歷史 H5 的 M12 候選／參考設計同屬固定 memory 思想，但不是同一 H5 scoring/acquisition pilot。
- 主因子：`Query geometry G = FULL / PAD_CENTER / PARTIAL_CENTER` × `Memory geometry M = FULL / PAD_CENTER / PARTIAL_CENTER`，形成每序列 **3×3、4 queries** 的 crossed pair。另有 PAD_LEFT/RIGHT 絕對位置、FULL reversal 和 `TRUE_CONTEXT_COMPOSITE240` seams 對照；反轉只出現在 FULL，並未完整交叉到 PAD/PARTIAL。
- 實際成本：**198 真實 encoder image forwards**、**144 logical Query/M12 score pairs**、**288 individually billed native SOURCE/ADAPTER scoring calls**；所有 callback 均 COMPLETE、一次成功、零重試，外部 timeout TERM900/KILL10。Source vs independent adapter 的 2D/raw/vector+time projector parity **144/144 PASS，最大誤差0（容差1e-6）**。
- **這198張不是 H5 的每條序列47-image部署預算**；GX 是機制辨識成本，不是提出較省推論的 detector。Source／Adapter parity0 是**兩個評分實作數值相同**，不是不同 renderer 的模型分數差為0。

### 14.3 分數定義（避免把不同指標混算）

令 `s_{u,q,g,m}(t)` 是序列 `u` 的第 `q` 個 Query 在 X 幾何 `g`、Reference M12 幾何 `m` 下，於有效原始時間支援上的 source-compatible anomaly score。

- **Native mean**：對每個 Query 的 whole-240px native score 先取 median，再對4 Queries 平均；**沒有**先轉為以時間點為單位的 AP。看 score magnitude 與參考分布交互。
- **Common-time MAD**：同一 Query 的 `FULL/FULL` 與新組態在**真實共同原始時間點**上 `mean_t |s_gm(t)-s_FF(t)|`，然後在4個 Query 上取 median；有 missing/structural NaN 的時間點只能標 NOT_OBSERVED。本文引用的 raw 小數皆是此 MAD，**不是 accuracy、錯誤率、AUROC 或真正的正常/異常校準**。
- **Rank**：用每個 Query 的 whole-canvas native median，對相同4 Query IDs 計算 Spearman/Kendall、Top-2 Jaccard；不是 pointwise detection AUPRC。4 Query 的統計力非常低，tie handling 需保留。
- **Normalized MAD / baseline IQR**：以該序列4個 canonical FULL/FULL native Query medians 的 IQR 作分母；TS2=0.00527712、TS4=0.00378939、NAB=0.07334181。Yahoo 的小分母會放大 ratio，**必須連同 raw MAD 呈現**。
- **Interact / bootstrap**：有54個 difference-in-differences-style interactions、210 constructed contrasts、999 bootstrap（unit = **3個完整序列**，不是28時間點、Patch 或144 pairs）；這些數量**不是可當獨立樣本的 n**，置信區間只能當探索性描述。

## 15. GX 真正測得的數字：Memory geometry 比單純改 Query 更關鍵？

### 15.1 對同一 canonical FULL/FULL 的偏差（median of 4 query common-time MAD）

| 序列 | FULL→PAD Query、M12 保持 FULL（mismatched） | Query+M12 都 PAD（matched） | FULL→PARTIAL Query、M12 保持 FULL | Query+M12 都 PARTIAL（matched） |
|---|---:|---:|---:|---:|
| A3 TS2 | **0.14146** | **0.00678** | 0.04149 | 0.00575 |
| A3 TS4 | **0.11304** | **0.01142** | 0.02908 | 0.00634 |
| NAB art_daily_flatmiddle | **0.08422** | **0.03389** | 0.04391 | 0.02382 |

**閱讀方式**：每格和同一 FULL/FULL 比較；matched 讓 Query 與 M12 *共同變更*，不是「只修改 Memory 一個因素」的孤立實驗。由 crossed 3×3 matrix 可再檢查 Query-only、Memory-only 和 Q×M interaction。這組對照**支持 query/reference 表示一致性可使分數更接近原基準**，但不意味 PAD 提升任何 anomaly-detection quality；也不能簡化成「改對 M12 就不受 geometry 影響」。

### 15.2 分數看似穩定，排名仍可能翻轉

| 四 Query native rank vs FULL/FULL | PAD Query / FULL M12 Spearman | PAD Query / PAD M12 Spearman | PAD/PAD Top-2 Jaccard |
|---|---:|---:|---:|
| A3 TS2 | 0.0 | 0.8 | 0.3333 |
| A3 TS4 | **−0.8** | **0.0** | **0.3333** |
| NAB art_daily_flatmiddle | 0.8 | 0.8 | 1.0000 |

**TS4 是重要反例**：PAD/FULL 與 FULL/FULL 的 scores 差距大，PAD/PAD 縮小偏差但 rank 仍為0；Top-2 overlap 只有1/3。所以「分數接近／score-scale consistency」與「異常優先順序／stable ranking」是不同的目標，不能互相替代。

### 15.3 不支持的更強主張

1. **不是證明 per-window local Y rescaling 是兇手**：GX Y 軸固定全序列 [0,1]，視覺幾何變更同時改背景面積、Patch position 與 CLIP attention。
2. **不是證明真實異常檢出較佳**：GT reads0；GX 無 AP/F1/FP／Pixel segmentation metric。
3. **不是唯一分解 true-shape% vs image-rendering%**：FULL-only reversal 不識別 shape×geometry interaction；即使做完整 factorial，比例仍依變異分解定義、刺激集合、尺度正規化而變。
4. **不是保證生效於每個資料集**：只3條探索序列；A3 與 NAB 的 G1 真值趨勢相反，提醒有 domain/event-type 異質性。
5. **不是證明 LARGE/MID/PATCH 分歧由 X 拉伸引起**：144 native full maps parity 有做；但 feature-level token drift、ROI CKA 和 branch disagreement 因果對照沒有做，均 NOT_ASSESSED。
6. **不是 H5 的重試或 H5 品質結果**：GX 的一回真實 forward 不改 H5 prelabel STOP，也不修正 H5 8+2 的原始決策問題。

## 16. 已確認 vs 未確認的機制：給外部多方 Reviewer 的爭點

| 提案中的可能原因 | 現有直接證據 | 目前最強限制／反例 | 外部 reviewer 應查的診斷 |
|---|---|---|---|
| **G：畫圖幾何／X stretch** | 同28 raw values、query G 不同，凍結模型 scores 大幅改變 | PAD 改 blank/background / patch occupancy / absolute position；不是單純斜率因果 | Same-pixel-content／different position、nonblank crop/resize、backbone attention、same-valid-support |
| **M：Normal M12 呈現錯配** | 完整 Query × M12 3×3 已觀測 strong interaction；matched 通常比 mismatched 接近 FULL/FULL | matched 同時改 Query+Memory；反例：排名並不恢復；沒有 normal-certification | compare fixed reference only, matched bank, per-position vs cross-position retrieval, coreset/memory diversity |
| **S：真正訊號形狀** | 同一28點在各 G 不變，模型卻變；FULL 下另有 temporal reversal control | 只有 FULL reversal，尚不能推 `shape × G` 或 shape 對異常偵測的重要度 | crossed synthetic shape/geometry; low/high frequency、peak、trend 的 controlled family |
| **P：Patch/absolute position/background** | 位置負控制中24組有5組 position MAD≥geometry MAD；PAD_RIGHT 時間支援4/28 | LEFT/RIGHT 的共同時間支援不同，背景仍影響 Transformer；n非常少 | count valid pixels; direct attention/feature invariance; 不以 padding as unbiased reference |
| **C：Long context vs artificial seam** | 有 2×2 context control；same central ROI bytes by construction | 其餘212 columns是 composite seam，不是自然長窗；無合法因果隔離 | natural crop/context images, seam-free control, fixed ROI alignment |
| **N：Normality, contamination, drift** | M12 source indices 固定，score對bank geometry敏感 | 沒有 GT-free normal certification、drift/time-order handling、memory update | contamination stress, reference influence/selection, stable ranks vs matched budget |
| **Q：真實 anomaly quality** | O1 G1 曾有 A3 AUPRC 改善、NAB 負向（**非 GX**） | GX 的GT0、query只有每series4、沒有 Detector AP | 新研究若有創新機制需獨立資料／固定成本的 image-/pixel-level validation |

**目前可支持的最保守論斷**：在 frozen ViT4TS Stage 1 memory matching 下，**score 對 Query/Reference rendering choice 有條件敏感性**，且沒有簡單的 matching→rank-stability 保證。引入 learned cache、LoRA、dynamic memory、calibrated gate 目前皆為未實作、未驗證新假說；不可將 GX 的描述性結果當作它們會有效的證據。

## 17. 可以轉到「真正的 Image Anomaly Detection」嗎？

### 17.1 必須先分清兩種任務

**A. 時序影像化異常偵測（本專案已做）**：原始資料是一維時間序列，模型吃 240×240 line charts，最終支援／GT 是**時間點或事件**；X pixel→raw time 是方法與評估契約一部分。

**B. 原生影像異常偵測（尚未做）**：原始資料是 camera／sensor images（物件、織物、表面、缺陷），異常通常是**image-level defect** 或**pixel mask**；其空間座標、camera geometry、縮放裁切、defect size、context/ROI 都不同。**不能把 O1 的 A3/NAB AUPRC 帶到 MVTec/VisA，也不能沿用 H5 的 window/threshold/事件 F1**。

| GX 概念 | 原生 Image AD 中合理的對應 | 不能直接移植的部分 |
|---|---|---|
| w28 vs w240／水平拉伸 | image crop/resize、field-of-view、pixel aspect ratio、object scale、letterboxing | raw 1-D temporal stride 和 X pixel→timestamp |
| PAD/partial/frame location | letterbox padding、ROI location、Patch token position、背景比例 | PAD28 本身的3 patch columns 及 harmonic source NaN 位置是此 ViT4TS implementation 專屬 |
| Fixed M12 assumed-normal | k-shot nominal training/reference images、normal patch coreset／prototype memory | 逐位置 median 並非所有影像 Memory 方法都使用；需要在圖像中控制 alignment |
| Query/M12 G×M | Query crop/resize transform vs reference bank transform 的2×2/3×3 crossing | 原 GX 三條 TS 不能證明工業影像也敏感 |
| Source-time missing mask | warp/resize crop 前後的 pixel-valid mask，segmentation mask inverse transform | 原時間點 common-support MAD 需改成 image pixel/ROI support |
| Branch-scale rank | 多層特徵／patch/region score consistency | ViT4TS 的 Large/Mid/Patch 非三個獨立模型，不能直接當 ensemble uncertainty |

### 17.2 已有直接先例：為何「Memory + Multi-scale + consistency」不能直接當新題目

以下是**prior-art starter set（不是完整 systematic review）**。外部 reviewer 應以機制和相同 shot/budget 對照，不要只用論文名稱判斷撞題：

| 方法／原始連結 | 與待轉移問題的重疊 | 必須釐清的差異 |
|---|---|---|
| [PatchCore, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | Frozen/pretrained features + normal patch-memory retrieval、對代表性／coverage 的關注 | 單純建立更大 memory、coarse/coreset 本身是既有方案 |
| [WinCLIP(+), 2023](https://arxiv.org/abs/2303.14814) | CLIP window/patch/image 特徵、few normal samples、跨視角 aggregation | 若只改 multi-window 或 CLIP sampling 很可能已有直接先例 |
| [AnomalyDINO, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/html/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.html) | Training-free DINOv2 few-shot patch similarity，用 normal support 判 anomaly | Frozen backbone + nearest-neighbor bank 不是新穎點 |
| [Retrieval-based Anomaly Detection (RAD), ICML 2026](https://proceedings.mlr.press/v306/zhang26ck.html) | 討論 distribution shift、cross-category / cross-region mismatch 與 multi-level retrieval | 必須辨識 proposed alignment 是否已被 memory retrieval 設計涵蓋 |
| [Unified Anomaly Detection via Multi-Scale Contrasted Memory, TIP 2026](https://doi.org/10.1109/TIP.2026.3663923) | 多尺度 normal prototype、記憶體 contrastive 表示與尺度變異 | `multi-scale memory` 不是未被探索的獨立創新 |

**本文件不主張**：上述論文已完整解決 query/reference renderer domain mismatch（需逐一查實作／評測）；也**不主張**現在提出一個 renderer-invariant memory 就是新穎。這些只證明該領域先例密集、必須找到更精確的 failure mode。

### 17.3 若要轉移，優先驗證的假說（不是實作授權）

**Research question I — Geometry-consistent reference matching。** 固定 k-shot nominal reference source IDs、encoder、feature extractor，操縱 Query vs Memory transforms（resize/crop/letterbox/rotation/FOV），看分數是否受**不一致的前處理**影響，匹配 reference transform 能否讓 anomaly *ranking/defect localization* 穩定；需要和「所有影像都用相同標準 resize」等極簡 baseline 比。單純 matching 本身屬常規工程處置，必須有額外可否證機制才可能做論文。

**Research question II — Reference reliability beyond geometry matching。** 當 nominal memory 來源少量、具 appearance diversity、相機尺度不穩定或部分 normal 樣本代表性不足時，是否存在**不需 label 的記憶體可信度／coverage 估計**，改善真實 anomaly detection 而不是只縮小分數差？需嚴格區分 OOD shift vs novel real defect vs hard normal；要有 frozen nearest-neighbor/coreset/standard augmentation 等強基線。

**Research question III — Geometry-invariant decision, not geometry-invariant raw score。** 以不犧牲微小真缺陷的 recall 為限制，找出可在 transform perturbation 下提升局部 anomaly ranking／calibration 的判決規則。單純 score normalize / rank fusion / TTA 很可能被既有方法涵蓋；要證明相較最簡單 matched TTA 的附加價值，且防止把缺陷平均掉。

**Transfer no-go:** 如果即使經 canonical same-transform、same-memory、same-valid-ROI 控制後，rank 和 localization 幾乎不變，則 GX 的 time-series line-chart 失穩可能主要是人工 render 特例；**不應轉向 Image AD**。反之，若 image anomaly baseline 的 defect localization 受相同 geometry/reference interaction 影響，且 simple augmentation/matching 仍失敗，才可能有研究空間。

### 17.4 最小公平測試的概念規格（非下一次 GPU 指令）

先做**文獻先例 + source-level protocol audit**，之後若值得測，固定 image AD backbone/budget/同一批 normal references（例如 PatchCore-like／AnomalyDINO-like，至少先選**一個**可跑的 native baseline），使用同一組 image pixels/GT 未參與挑選的 transforms，構成：

- **2×2 factor**：Query 用 canonical `g0`／perturbed `g1` × Reference memory 用 `g0`／`g1`。在相同 reference identities、影像數、Patch 數、抽樣 coreset、大致相同 GPU 成本下比較。額外 reference 轉換算真實 encodes／memory cost，不能當免費。
- **Negative control**：normal→normal 的幾何變更、valid ROI/padding/position-only、seam-free context，最好有可逆 transform 的 pixel inverse warp；不能把 crop 掉的 anomaly 計入 recall denominator。
- **Measures**：正常影像的誤警／分數分布、query rank consistency、reference influence、image-level AUROC/AP、pixel-level AP／AUPRO 或相應 segmentation metric、per-category/size breakdown、cost/latency。**只提升 score similarity 而 quality 不改善 = STOP**。
- **Heldout boundary**：先在正常樣本與合成幾何構造上確認因果可比；需要真實缺陷品質時用獨立未參與研究選擇的 dataset split。舊 Yahoo/NAB 的探索關係不能視為 image-domain validation。
- **Tiny-pilot STOP**：若簡單一致化 preprocessing、matched TTA、reference coreset 就已消除差異，或差異只剩 padding / coordinate artifact，判 `BASELINE_SUBSUMED`／`RENDERING_ARTIFACT_ONLY`，不啟動大模型訓練、不稱方法新穎。

## 18. 給第二組、第三組 Reviewer 的可複製審查問題（中文 + English）

以下問題不要求 reviewer 同意我們的 interpretation；**請尋找反例與已發表的反駁**：

1. **GX internal validity** — 從 `result.json` 和 `paired_analysis.json` 獨立重算 §15 的四-query median common-time MAD，核對 FULL25／PAD28／RIGHT4 的 mask，檢查是否有分數尺度與排序混用。 *Can the same raw score matrix support an alternative explanation?*
2. **Query/reference mismatch** — 在相同 3×3 Matrix 內，是否其實只是 memory normalization、median pooling、source per-position alignment，而不是 ViT image geometry？ *Is this a ViT-specific behavior or a retrieval-memory representation mismatch?*
3. **PAD OOD** — 白邊背景佔大多數畫素，ViT positional/attention/patch token 是否產生遠離訓練分布的特徵？*Does PAD create OOD rather than correct horizontal distortion?*
4. **Shape vs geometry identifiability** — FULL-only reversal、q4／n3 支援哪些效應？如何設計不依賴 GT 的 counterfactual 而不把 OOD 添加視為真形狀？ *Is the claimed decomposition identifiable at all?*
5. **Memory normality** — Reference indices label-free 卻不保證 normal。污染、稀有但合法的正常樣態、drift 如何影響 matched-memory 規則？ *Would a robust nominal coreset baseline subsume the idea?*
6. **Image AD transfer** — Real industrial images 的 resize/letterbox、patch alignment、camera scale 與 normal memory lookup 是否存在**同機制** problem，而非僅是一維時間線圖 artifact？*Give a concrete benchmark, baseline source function, and failing example.*
7. **Literature novelty** — PatchCore / WinCLIP / AnomalyDINO / RAD / 2026 multi-scale memory 等先例中哪些已有 confidence weighting、multi-view matching、domain alignment、robust reference selection？請附原文對應方法段落與公平對照。
8. **Go/No-Go** — 請各自提出最小可證偽的 image-domain hypothesis，及一個會讓你否決轉題的實驗結果；明確區分 Engineering fix、Descriptive sensitivity、Detector improvement、Research novelty。

**需要外部 reviewer 的產物**：一個 1-page verdict（`TRANSFER_GO`、`TRANSFER_NEEDS_NOVEL_MECHANISM`、`BASELINE_SUBSUMED`、`RENDERER_ARTIFACT_ONLY`）、每條結論附論文段落／repo function／已封存實驗數據、適用的資料授權／計算範圍與不超過一個最小反例測試。禁止把 speculative proposal 當成現有專案已完成。

**Suggested English audit prompt**:

> Independently review a frozen-encoder, memory-based anomaly-scoring system. A label-free crossed 3×3 experiment on 3 time-series-derived line-chart datasets found large score changes with query/reference rendering mismatch; matched preprocessing often reduced score differences to a canonical configuration but did not reliably recover query ranking. Distinguish rendering artifacts, backbone positional/patch effects, nearest-neighbor/reference mismatch, and unreliable normal memory. Assess whether an analogous, nontrivial and not baseline-subsumed failure mode exists in *native industrial image anomaly detection*. Compare specifically to PatchCore, WinCLIP, AnomalyDINO and recent retrieval/multi-scale-memory methods. Do not claim detection improvement, causal contribution percentages, or cross-domain transfer without new evidence. Provide reproducible smallest counterexamples, source citations and clear GO/NO-GO criteria.

## 19. Current research disposition / invariants

| 狀態名稱 | 截至 2026-10-27 的嚴格解讀 |
|---|---|
| `O1_H5_STOP` | H5 label-blind `H5_NO_INCREMENT`、0 pair-verified，method quality NOT_ASSESSED；不得重試覆寫結論 |
| `GX_ENGINEERING_PASS` | pinned checkpoint／normalization／renderer、198 real forwards、144 pairs／288 SOURCE+ADAPTER calls、一致性 parity PASS；Pilot 真實完成，不是只有 mock |
| `GX_RESEARCH_REFRAME` | 渲染／memory-score sensitivity observed in 3 exploratory series；`PAD_OOD_RISK`、shape-vs-renderer 唯一歸因 `NOT_IDENTIFIABLE`、real anomaly AP/F1 `NOT_ASSESSED` |
| `GX_PILOT_COMPLETE` | GX P2 該次固定矩陣第一次成功、零重試；**該次實驗已完成**、PR #36 已合併 `main`。新的不同機制研究仍開放；不可把舊 claim 當成可重跑。 |
| `IMAGE_AD_TRANSFER_HYPOTHESIS` | **尚未**執行原生影像異常資料／PatchCore/AnomalyDINO baseline；無跨領域效能、novelty 或方法增量主張 |

**下一階段開放外部方法學查核、獨立新假說與 Image AD 先例審查，而不是在成功的 GX Pilot 上重跑同一設定。** 可以轉向 image anomaly detection，但要有不被基本 resize/matched memory/coreset/TTA 吃掉的*具體且可否證的新機制*；GX 的價值是指出要查什麼，不是先證明任何新方法有效。所有原始 source codes、evidence/seal/claims 及 GX pilot outputs 均保持不變。這份文件只是跨分支的獨立技術導讀，不改變任何歷史結果。


## 20. Issue #20 分支整合：S1/S2 的決策層證據與研究開放問題

**目的**：本節補足 O1 主報告原本只有 Phase R/G1/G2/H3/H4/H5/GX、沒有收進 stacked PR #28、#29 的缺口。這些是同一研究 umbrella 下的**不同子問題**，不可把其單次 STOP 當成整個研究的 NO-GO。

| 子題／程式結果 | 不變的實測結論 | 類比影像異常偵測時的可遷移問題 | 絕不能外推 |
|---|---|---|---|
| [S1 / PR #28](https://github.com/kuo1234/time-series-research-discovery/blob/513af295017a0c7a8396e8c672bc9c34fe9d76cb/research/vlm4ts_o1_temporal_scale/s1_score_to_alert/S1_RESULT.md) | 在已測 3 個候選 operator 中，`CON+E16`、`REP+SCAN`、`CON+SCAN` 均未滿足原先 gate；固定 A3 pilot20 α=.01 下 naive `REP+E7` 優於它們，但 NAB FP 增加。歷史判定 `S1_NO_NOVEL_METHOD` 僅針對當時的 score-to-alert operators。 | 是否能讓 score aggregation / alert admission 在幾何 shift 下保有排名與可靠度，而非僅降低平均分數差？ | `REP+E7` 在所有序列或所有 α 都最好；CF full-memory 結果等於真實同成本部署。 |
| [S2 / PR #29](https://github.com/kuo1234/time-series-research-discovery/blob/fc435faa8ffcdb79eb47daff5d678eed2efbbc7c/research/vlm4ts_o1_temporal_scale/s2_candidate_discriminability/S2_REVIEW_AMENDMENT.md) | 五個事先定義的 label-blind median selection rules 沒有同時在 A3、NAB 勝過 random≥0.02；歷史判定 `S2_NOT_IDENTIFIABLE_STOP` 的**唯一有效理由是所測五規則失敗**。審查修正後 NAB **EXACT_POOLED_ORACLE +0.080**（Art0、AdEx+0.112），否定「NAB 不存在改善空間」。 | 能否找到可提前量測、與正常參考穩健性相關的 reliability signal，而不只是事後使用 oracle/已看過 Fine 的證據？ | 不是「所有選擇性細看方法不可能」，也不是已找到部署可用的候選選擇器。 |

### 20.1 特別需要外部複核的 S2 更正

- [S2_RESULT](https://github.com/kuo1234/time-series-research-discovery/blob/fc435faa8ffcdb79eb47daff5d678eed2efbbc7c/research/vlm4ts_o1_temporal_scale/s2_candidate_discriminability/S2_RESULT.md) 原先 `ORACLE_F1` 是每序列選最優再 pooled 的 heuristic，**不是**最優 pooled F1 的上界；以 [S2_REVIEW_AMENDMENT](https://github.com/kuo1234/time-series-research-discovery/blob/fc435faa8ffcdb79eb47daff5d678eed2efbbc7c/research/vlm4ts_o1_temporal_scale/s2_candidate_discriminability/S2_REVIEW_AMENDMENT.md) 為正式更正。A3-CF 精確 +0.095、NAB 精確 +0.080、A3 真實 sparse 五條 +0.243，皆為**使用 labels 的 oracle 上界／探索性**，不是方法可達保證。
- `agree` 在 A3 的置換 p 值由 0.0385 更正為 **0.074**；`φ_F1 > 0` 可以同時增加 FP；Shapley 是平均邊際效果，非部署時「單獨細看」的真實因果收益。
- NAB 的 Art/AdEx 行為不一致；只對未使用資料、公平持有相同 reference/cost、預先聲明的識別機制才可提 quality claims。

### 20.2 下一階段是開放的研究題庫，不是自動執行授權

外部審查可沿**兩條互補主線**提出更精確的設計：(A) 原 ViT4TS 上的變窗/記憶/警報機制，針對已知 G1/NAB 與 H4/H5/S1/S2 失敗條件建立反例；(B) **原生 Image AD**（非線圖）中的 transform × normal-reference consistency、Patch/ROI 位置敏感、少樣本 normal coverage 和 score-ranking reliability。兩者都可以包含 frozen 或小規模可訓練模組，但須針對明確的 failure mode 與已有 baseline（如 PatchCore/WinCLIP/AnomalyDINO）比較。**不要求打贏所有 SOTA，只要求對所選方法有可信、可重現、超越最簡 baseline 的改善。** 不能將「把既有 reference 同步 render」單獨當新穎性，也不能用目前 GX 的 label-free 對照宣稱 Image AD 品質增益。


---

**Maintainer note**：這是一份由現有 code/protocol/結果整理出的供外部挑錯文件；任何審查修正應附 source line／固定 ref／可重現反例，不改寫或刪除失敗實驗。