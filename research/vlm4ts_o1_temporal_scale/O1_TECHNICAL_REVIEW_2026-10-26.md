# O1 / ViT4TS：技術架構、實作差異、實驗證據與外部審查手冊

> **文件性質**：外部技術／研究複審材料（read-only technical review package）。非論文方法成功宣告、非新的執行授權、非可直接部署說明。
>
> **版本基準**：2026-10-26；研究分支 <code>research/vlm4ts-o1-temporal-scale</code>；撰寫時 HEAD <code>737866ccc37a55c183ca11551dc439fcd34c341d</code>；Draft [PR #21](https://github.com/kuo1234/time-series-research-discovery/pull/21)、[Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20)。**本文件加入後 HEAD 會向前移動；所列來源／實驗 SHA 仍是歷史不可變基準。**
>
> **最終狀態**：Phase R 基準重現 PASS；G1「全面使用 w28」於 Yahoo A3 改善，但 NAB Art/AdEx guardrail FAIL；H4 局部重疊聚合改善、整體方法 screen FAIL；H5 技術數值修復完成，但 Recovery 試驗依預先註冊的 label-free 條件停於 **<code>H5_NO_INCREMENT</code>**。H5 的 AP／F1／FP、相對 23 arms 品質、方法新穎性與跨資料集改善 **NOT_ASSESSED**。**請勿把 H5_NO_INCREMENT 寫成實測模型 F1 降低。**

## 0. 供外部 Reviewer 先讀（Executive summary）

O1 的研究問題是：在不訓練新的視覺模型、且單一部署組態影像編碼成本不超過 w240 coarse-only 的 2 倍下，能否以 **label-free 時間多尺度選擇**，改善 ViT4TS 的時序異常偵測品質？其核心張力是短窗口放大瞬時異常，卻可能失去長時間脈絡與事件覆蓋。

截至 H5，實作不是新 Backbone。它使用固定論文時期 CLIP-based ViT／few-shot patch-memory anomaly scoring；在前端加上 w240 coarse 排名、只支付 10 個 w28 fine query；在後端加上 branch agreement／時間邊緣／驗證視角的異常警報採納策略。H5 的「8+2」是先買 8 個不重疊候選，再逐次決定剩下 2 個位置用於 **new coverage** 或 **verification requery**。

**已觀測**：五條 Yahoo A3（TS2/4/5/13/23）的 Recovery Runner 以快取 token 在 CPU 完成 400 次 paid scoring、每次 7 項固定 P0 parity；B 僅做 1 次 verification requery，108 個 anchor proposal components、0 個 pair-VERIFIED components、3 個 pre-label fine-added intervals。因規格要求整批至少有驗證成功的成分且有 Fine 新增區間，於標籤解鎖前 STOP；不知新增區間是否為真異常。此結果只支持「目前這套 H5 選擇＋採納機制在固定小型探索集上不具足夠機制增量」。

**必須由外部挑戰的設計假設**：(i) coarse 最大分數選窗是否有足夠 recall；(ii) M12 是否可靠／memory selection 是否造成 confounding；(iii) new coverage 和 d×e verification gain 是否具可比效用；(iv) 三尺度同一 Backbone 的 rank disagreement 是否可表徵可驗證性；(v) ±1 peak 與全部三 branch ≥0.9 是否讓兩視角通過率過低；(vi) 使用從 coarse 分數導出的 raw threshold 判 fine 是否跨尺度失校準；(vii) Fine 只增補而不否決 Coarse 告警，是否限制 FP 改善。這些是**待審研究問題**，不能視為實驗已證實的原因。

### Short English abstract for independent reviewers

This branch studies **training-free, budget-constrained temporal multi-resolution anomaly detection** on top of a frozen, paper-era ViT4TS implementation. The model architecture, CLIP weights and canonical P0 fine anomaly scoring are unchanged. The interventions are an explicit candidate-excluded 12-view reference memory, coarse-to-fine temporal window allocation (w240 → up to ten w28 queries), an 8+2 sequential choice between new coverage and paid context re-observation, and a role-aware coarse/fine alert admission gate. A pre-registered, five-series cached-CPU recovery pilot established 400/400 source numerical parity checks, but produced only one verification action and zero successfully verified pairs. The **label-blind H5_NO_INCREMENT** gate stopped before anomaly ground-truth access: no H5 precision, recall, AP, F1, novelty or deployment benefit has been measured. This document separates pinned source facts, exploratory findings, unverified hypotheses and proposed future research.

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

**資料界線**：G1 80-series 確認集與 H5 五條重複探索的 A3 pilot 不是同一種證據等級。H5 五序列反覆出現在 H3/H4/H5 設計與故障分析；任何後續改良都不可將其當成新的 held-out confirmation。A4、NAB Art/AdEx、未讀資料上的 **H5 方法確認仍 NOT_ASSESSED**。

## 3. 目前 H5 Recovery 完整資料流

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

以下連結均指向此研究目錄，供 Reviewer 直接交叉查驗；上游原始程式始終保持獨立。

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

**Reader note**：本研究目錄 README 上方「最新」目前停在 H4。請以本文件 + H5 Recovery 的 immutable results 為準；不要因 README 的歷史段落將 H5 說成尚未執行或已得到品質 PASS。本文件為新增解說，不修改任何歷史 source/seal。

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
5. 所有 private cache tokens、時間序列原始值、逐點分數和 labels 都**不附在此文件**；Repo 內保留的是必要的彙整計數、hash、非私密選窗 ledger 與審計紀錄。
6. 用於重現統計結果的 cache/資料來源和某些大檔只在受控環境可取得；外部 Reviewer 若無相同授權環境可做**靜態方法審查、計數交叉查核與對照設計評估**，不能假裝獨立重跑了 GPU/CPU 私有 pipeline。
7. H5 正式 terminal 結論：<code>H5_NO_INCREMENT (PRELABEL)</code>；**數值 fidelity 已核對，異常偵測品質尚未獲得標籤測量**。研究結論與工程完成度須分開。

---

**Maintainer note**：這是一份由現有 code/protocol/結果整理出的供外部挑錯文件；任何審查修正應附 source line／固定 ref／可重現反例，不改寫或刪除失敗實驗。