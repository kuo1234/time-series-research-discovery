# R3 Reviewer 審查勘誤 1（append-only）

- 審查基準：PR #93 HEAD `1b5a4c9f0a164ac16a6b2e32873a4c4caaa303d7`，分支 `research/i91-r3-anomaly-masking-2026-11-25`。回應 Reviewer review 6083973783 的 A–D。
- 授權範圍：只做既有證據審計、勘誤與 evaluator 測試。**0 encode、0 新資料、0 新 fixture、0 anomaly labels（R6）、0 GPU、0 訓練**；未觸 P1/P2/P3、RCT(R)/R1/R2/R5。
- 本檔與 `reviews/r3_erratum_1/` 全部是**新增檔案**。PROTOCOL、A1、runner、metrics、raw score archives、原 CSV、labels、result memo、自審一律保留未動；新舊差異以新檔標示，不回寫歷史檔。
- 程式與重算結果在 `reviews/r3_erratum_1/`（入口 `r3_erratum_1_audit.py`；輸出在 `out/`）。以下數字皆取自 `out/audit_report.json` 與 `out/*.csv`。

## 0. 勘誤摘要

| # | 項目 | 狀態 |
|---|---|---|
| A1 | `r3_metrics.py:37–45` 的 AP 在跨標籤同分時偏離標準 threshold-based AP（程式層級缺陷） | **成立**（單元測試重現：全同分得 AP=1，正確值為 prevalence） |
| A2 | 該缺陷對**已封存的 13,320 個 AP 值**的實際影響 | **零**：沒有任何一個向量出現跨標籤同分；old 與 corrected 最大絕對差 1.11e-16（浮點捨入） |
| A3 | 所有 AP 欄位、配對 AP 對比與 95% CI（protocol bootstrap） | **結論未變**（408 組對比，最大平均差 0，CI 端點差 0） |
| A4 | ER 與全部歷史判定（`labels_stage1/2.json`） | **未變**（以 corrected AP 重跑封存 metrics，兩份 labels 與原檔逐位元組相同） |
| B | PROTOCOL §4 的「ER 隨機約 0.5」 | **撤回**；iid 下 E[ER]=k/(k+1)（SPIKE4 0.9524、REV16 0.9697） |
| C | 因果歸因／紅隊解讀 | **限縮**（見 §3 逐條） |
| C | D1 分位距為零的部署缺陷 | **新增揭露**（`d1_degenerate_demo.py` 示範） |

重要補充：Reviewer 指出的偏差**沒有固定方向**。舊實作讓同分群組內的 positive 排在 negative 前面，但標準 AP 是對整個同分群組給同一個群組末端 precision；當同分群組只含 positive 而前面排了許多 negative 時，舊值反而**低於**標準值（`test_old_bias_is_not_one_directional`）。所以「舊 AP 只會偏高」不能成立，是否有影響只能逐向量檢查，本審計已全數檢查。

## 1. A：AP 評估器審計（全量，非抽樣）

### 1.1 封存檔完整性（A.1、A.4）

- 兩個 tar 的 sha256 與 `R3_RESULT.md` §7 的前綴相符（`94d2637f15a2…`、`3a844d062fd0…`）；`r3_metrics.py`（`4423019b…`）、runner（`71e5feb9…`）、common（`211d291b…`）與 RESULT 記載的雜湊相符。完整雜湊見 `out/audit_report.json` 的 `sealed_hashes`。
- Stage 1：30 個 base × 90 個 key；Stage 2：30 個 base × 153 個 key。兩者的 key 集合與依命名規則獨立推導的期望集合**完全一致**（W/WS/FULLFIX/DTFIX × 3 arm；Stage 2 為 OWN/D1/D2 × W/WS/S-only × 3 arm）。所有向量 shape `(1440,)`、float64、全部有限值。
- meta：兩階段 30 個 base 的 meta key 與所有整數／字串欄位一致，且與 `r3_common.events()` 重算結果一致；浮點欄位相對差最大 3.6e-15。問題清單：無。
- **Fallback 是否實際發生：0。** Stage 2 `own()` 共 4860 次查詢，皆在 Stage 2 的 `|OWN` key 取得，退回 Stage 1 分數 0 次。沒有資料缺漏，未重跑 encoder。
- 已存 per-base CSV 的 AP 儲存格：Stage 1 3600（`AP_W/WS/FULLFIX/DTFIX`），Stage 2 9720（`AP_WS_OWN/WS_D/W_OWN/W_D`、`APs_S_OWN/APs_S_D`），合計 13320，與本審計重算的 AP 評估次數相同。

### 1.2 舊 AP 重放與原 CSV 精度核對（A.1）

- 原樣載入封存的 `r3_metrics.py`（未修改）對解壓後的 archives 重跑 `stage1()`/`stage2()`：`per_base_stage{1,2}.csv`、`cells_stage{1,2}.csv`、`labels_stage{1,2}.json` **六個檔案與已提交檔逐位元組相同**。
- 獨立迴圈重算的舊 AP（`ap_old_replay`，逐字複製自封存程式）轉成 6 位有效數字後，與原 per-base CSV 的字串**全部相符**：Stage 1 3600/3600，Stage 2 9720/9720，不符 0。
- `r3_self_audit_1.py` 以原樣重放，輸出與已提交的 `r3_self_audit_1_out.txt` **完全相同**（`out/self_audit_1_rerun_replay_old_ap.txt`）。

### 1.3 以標準 AP 重算全部欄位（A.2）

- 主要重算：`sklearn.metrics.average_precision_score`（1.9.1）。獨立對照：`ap_tiegroup`（依相異分數門檻分組，不使用 sklearn）；兩者在 13320 個評估上最大絕對差 1.11e-16。
- Evaluator 單元測試 `test_ap_evaluator.py`（11 項，全部通過，`out/test_ap_evaluator_output.txt`）：全同分（AP=prevalence，舊實作=1）、混合標籤同分（手算 5/6，舊實作=1）、同分群組內全為 positive、無同分（新舊相等）、完美／最差排序、400 組多同分隨機向量對 sklearn、舊偏差方向非單向、tie 統計、ER 全同分=0.5、ER iid 期望值、ER 無同分精確值。這些是純 evaluator 測試，不涉及模型。

### 1.4 跨標籤同分與新舊差異（A.3）

| stage | AP 欄位 | 評估次數 | 含跨標籤同分 | 同分群組 | old−corrected 最大絕對差 |
|---|---|---|---|---|---|
| 1 | AP_DTFIX | 360 | 0 | 0 | 2.78e-17 |
| 1 | AP_FULLFIX | 1080 | 0 | 0 | 1.11e-16 |
| 1 | AP_W | 1080 | 0 | 0 | 1.11e-16 |
| 1 | AP_WS | 1080 | 0 | 0 | 1.11e-16 |
| 2 | AP_WS_D | 2160 | 0 | 0 | 1.11e-16 |
| 2 | AP_WS_OWN | 2160 | 0 | 0 | 1.11e-16 |
| 2 | AP_W_D | 2160 | 0 | 0 | 1.11e-16 |
| 2 | AP_W_OWN | 2160 | 0 | 0 | 1.11e-16 |
| 2 | APs_S_D | 540 | 0 | 0 | 5.55e-17 |
| 2 | APs_S_OWN | 540 | 0 | 0 | 1.39e-17 |

- 跨標籤同分向量數：**0 / 13320**；同分群組 0；受影響樣本數 0；全同分向量 0。
- old−corrected：最大絕對差 1.11e-16，平均絕對差 2.60e-18；差值 >1e-12 的評估數 0。最大差為 1 ulp 等級的浮點捨入（非同分效應），例如 `stage1 AP_FULLFIX RWS_202611260002 OEWK SPIKE4 FAR r=4`（0.516667 → 0.516667）；完整前 25 名見 `out/top25_affected_evaluations.csv`。cell 平均的最大差 1.11e-16，全部 444 格中有同分的格數 0。
- 描述性事實：每個評估向量的 Neg 內部都有重複值（13320 / 13320，最多 14 個），例如 `AR2_202611260001` 的 `W_SPIKE4#OEWK` 在索引 0–7 與 1432–1439 各是一段常數（序列兩端各 8 點）。這是 Neg 內部同分，不影響 AP，也不跨標籤；positive 內部重複 0。
- 以 ER 的角度：ER 把 Neg 與 `m_w` 的同分記 0.5，本資料中 Neg 與 `m_w` 相等的評估數為 0，所以 half-credit 規則在已封存結果中從未被觸發；ER 複本與封存 `er()` 最大差 0。

### 1.5 受關注的配對 AP 對比與 CI（A.3；原配對 base 為單位，B=2000，seed 202611260999）

為沿用原協議，bootstrap 直接呼叫封存模組的 `boot()`，並保留原 base 順序；此流程對 `cells_stage1.csv` 的 `dAP`、`dAP_lo95`、`dAP_hi95` 的重現誤差為 5.2e-07（僅為 6 位有效數字捨入）。完整 408 組對比（Stage 1 的 ΔAP、FULLFIX、recovery、compression、DTFIX；Stage 2 所有 D×arm×格的 D−OWN、guard、S-only guard）在 `out/paired_AP_contrasts_old_vs_corrected.csv`；old 與 corrected 的平均與 CI 端點完全相同，CI 是否跨 0 的狀態變更 0 組。

**SPIKE4 NEAR/FAR 與 FULLFIX（OEWK）**

| 弱事件 SPIKE4（OEWK, r=16） | AP(W) | AP(WS) old = corrected | AP(FULLFIX) | ΔAP=WS−W：old | ΔAP：corrected |
|---|---|---|---|---|---|
| FAR | 0.880 | 0.737 / 0.398 / 0.062 (r=1/4/16) | 0.853 | -0.818 [-0.933, -0.693] | -0.818 [-0.933, -0.693] |
| NEAR | 0.879 | 0.783 / 0.474 / 0.108 (r=1/4/16) | 0.849 | -0.771 [-0.885, -0.645] | -0.771 [-0.885, -0.645] |

**D1 recovery 與無強事件 guard（r=16）**

| D1 | arm | 弱事件 | 距離 | 回復 AP(WS,D1)−AP(WS,OWN)：old | corrected | 無強事件 AP(W,D1)−AP(W,OWN)：corrected |
|---|---|---|---|---|---|---|
| D1 | OEWK | SPIKE4 | FAR | +0.691 [+0.551, +0.823] | +0.691 [+0.551, +0.823] | +0.003 [-0.001, +0.008] |
| D1 | OEWK | SPIKE4 | NEAR | +0.713 [+0.581, +0.840] | +0.713 [+0.581, +0.840] | +0.003 [-0.000, +0.009] |
| D1 | OEWK | REV16 | FAR | +0.180 [+0.091, +0.280] | +0.180 [+0.091, +0.280] | +0.033 [-0.037, +0.124] |
| D1 | OEWK | REV16 | NEAR | +0.207 [+0.085, +0.335] | +0.207 [+0.085, +0.335] | +0.033 [-0.037, +0.124] |
| D1 | M0 | SPIKE4 | FAR | +0.569 [+0.408, +0.730] | +0.569 [+0.408, +0.730] | +0.029 [-0.062, +0.117] |
| D1 | M0 | SPIKE4 | NEAR | +0.574 [+0.417, +0.720] | +0.574 [+0.417, +0.720] | +0.030 [-0.061, +0.119] |
| D1 | M0 | REV16 | FAR | +0.077 [+0.020, +0.160] | +0.077 [+0.020, +0.160] | +0.022 [-0.005, +0.067] |
| D1 | M0 | REV16 | NEAR | +0.087 [-0.020, +0.210] | +0.087 [-0.020, +0.210] | +0.026 [-0.002, +0.070] |

**C1 強事件 guard（AP_s，D1 − OWN）**

| arm | r | AP_s(OWN) 均值 | ΔAP_s = D1−OWN：old | corrected |
|---|---|---|---|---|
| M0 | 1 | 1.000 | -0.043 [-0.106, +0.000] | -0.043 [-0.106, +0.000] |
| M0 | 4 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| M0 | 16 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| OEWK | 1 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| OEWK | 4 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| OEWK | 16 | 1.000 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| REF | 1 | 0.939 | -0.031 [-0.140, +0.060] | -0.031 [-0.140, +0.060] |
| REF | 4 | 1.000 | -0.064 [-0.161, +0.000] | -0.064 [-0.161, +0.000] |
| REF | 16 | 1.000 | -0.033 [-0.099, +0.000] | -0.033 [-0.099, +0.000] |

**C2 壓縮效應（OEWK, r=16）**

| 弱事件 | 距離 | 壓縮效應 ΔAP=AP(WS)−AP(FULLFIX)：old | corrected |
|---|---|---|---|
| SPIKE4 | FAR | -0.791 [-0.907, -0.658] | -0.791 [-0.907, -0.658] |
| SPIKE4 | NEAR | -0.741 [-0.865, -0.608] | -0.741 [-0.865, -0.608] |
| REV16 | FAR | -0.273 [-0.415, -0.140] | -0.273 [-0.415, -0.140] |
| REV16 | NEAR | -0.217 [-0.366, -0.081] | -0.217 [-0.366, -0.081] |

註：`R3_SELF_AUDIT_1.md` C1/C2 的 CI 用 `default_rng(7)` 的依序抽樣，與本表的協議 bootstrap（固定 seed 202611260999）會有第三位小數的差異（例如 SPIKE4-NEAR 的 C2 CI 上界 −0.619 對 −0.608；M0 r=1 的 C1 下界 −0.111 對 −0.106），不是 AP 修正造成；本檔以協議 bootstrap 為準，自審文件的數字不改。`out/self_audit_1_rerun_corrected_ap.txt` 是以 corrected AP 重放原自審腳本（含其 rng(7)）的輸出，與原輸出逐字相同。

### 1.6 平台一致性（A.4，僅用既有陣列；0 encode）

- 以現存的 Stage 1（本機 CPU）`W_*/WS_*` 與 Stage 2（kuo GB10）`|OWN` 向量直接比較：1260 條向量，**stitched 分數最大絕對差 3.97e-06，Spearman 最小 0.99999965**。這補上了 Reviewer 指出「不是 raw-score 全量 parity」的缺口，但範圍只限 OWN 參照（W/WS × 3 arm）；D1/D2 條件只在 GPU 上算，沒有 CPU 對照。
- per-base 指標（1080 組 OWN 配對）：最大 |ΔER(W)|=0.000731、|ΔER(WS)|=0.000738；|ΔAP(W)|=3.3e-06、|ΔAP(WS)|=0.000167（old 與 corrected 相同）。與 Reviewer 引用的 0.000731/0.000738 與 3.3e-6/1.67e-4 一致。
- 結論：平台差異遠小於 §1.5 的主要效果；這是 OWN 參照的描述性比較，不是 gate。

### 1.7 ER 與歷史判定（A.5）

- ER 欄位在 old/corrected 重跑中逐位相同；`labels_stage1.json`、`labels_stage2.json` 逐位元組相同。沒有其他錯誤影響 ER；**不覆寫任何歷史判定**：`MASKING_PRESENT_SELF`、`NORM_ATTRIBUTED`（SPIKE4-FAR、REV16-FAR）、`MASKING_PRESENT_REF`（SPIKE4-NEAR）、D1 的 3/4 `D_SCOPED_FIX`、D2 的 `D_NOT_SUFFICIENT` 全部原樣保留。

## 2. B：ER 的定義與解讀

1. ER 的定義（沿用 `r3_metrics.er`）：取事件區間 ±8 內的**最大**分數，看它在 Neg 分數分布的百分位（同分記 0.5）。它不是 event recall，也不是一般的 event-level AUROC。
2. 勘誤 PROTOCOL §4：「ER 介於 0 到 1，隨機約 0.5」**不正確，撤回**。ER 取的是 k 個搜尋點的最大值（SPIKE4：4+16=20；REV16：16+16=32）。在 iid 連續分數、Neg 數量大時，E[ER]=k/(k+1)：SPIKE4 ≈ 0.9524，REV16 ≈ 0.9697。`out/er_iid_null_check_output.txt` 以 20,000 組 iid N(0,1) 向量驗證 evaluator 算術（0.9524、0.9700）。
3. 這個 iid 數值**不是**實測 null：ViT4TS 分數在時間上相關，鄰近點的分數共同升降，不能把 k/(k+1) 當成本資料的隨機水準。它只用來說明「0.5」不是 ER 的機率水準。
4. 原協議的 floor（W-only ER ≥ 0.80）只是原協議的 eligibility 門檻，**不證明事件可辨識**。現存 W-only ER（r=16 各格平均）為：OEWK SPIKE4 0.998／REV16 0.866，M0 0.982／0.813，REF 0.944／0.808；REV16 的數值低於 iid 的 k/(k+1) 只是尺度提示，因相關性不可據此推論。floor 與所有 gate 不作事後修改。
5. 保留的價值：同一事件、同一 Neg 集合下的**配對 ER 差**（ER(WS)−ER(W)、recovery）不依賴絕對水準，因此原判定的證據結構不受 B 影響。解讀上，ER 的絕對值應視為「相對於 Neg 的最大值排名」，不是偵測率。

## 3. C：因果歸因與紅隊解讀（逐條）

| # | 原敘述（來源） | 勘誤後狀態 | 說明 |
|---|---|---|---|
| C1 | R3 測的是「上游」ViT4TS 的遮蔽（RESULT §0） | **限縮** | R3 使用 FIXED harmonic indexing + M0/OEWK/REF，不是完全未修改的 ORIG。結論限於這條 FIXED 評分契約。 |
| C2 | FAR 證明遮蔽；NEAR/FAR 作距離對比 | **限縮** | FAR 支持遮蔽（ER 判定未變）。NEAR/FAR 同時改變強事件的絕對位置、視窗覆蓋與 memory exposure，**不能**當純距離的因果對比。 |
| C3 | OEWK 為「無污染」記憶 | **限縮** | OEWK 只排除重疊的 view（|i−j|≤3），不等於正常無污染的參照。 |
| C4 | `NORM_ATTRIBUTED`；oracle 回復 98%/90% | **限縮（數值保留）** | FULLFIX 固定 W 的 detrend/scale、強事件在畫布外被裁切、自參照 memory 也同步重建。98%/90% 只屬於這條介入路徑，**不能**分離純振幅、裁切、encoder、memory 各自的因果份額。DTFIX 的差異（≈0）也只是該路徑中的增量。 |
| C5 | C2：REV16-NEAR 的 +0.064/+0.020 分解；「halo 來自壓縮」 | **限縮：`HALO_CONSISTENT_NOT_IDENTIFIED`** | 分解本身（壓縮 +0.064、存在 +0.020 且 CI 含 0）成立。但逐 base 的 ER/AP 不足以識別「共享視窗 halo」：ER 可因分子（事件區間最大值）上升，也可因 Neg 分布下降而升高。自審「更正為 halo」的措辭降為「與 halo 一致，未被識別」。不要求新增 view-level 實驗。 |
| C6 | REF 非單調＝「全域抬升」 | **降為假說** | 沒有直接的分數分布證據；不能由非單調 ER 直接推出機制。 |
| C7 | D1 強事件 guard（C1） | **限縮** | 見 §1.5 的 C1 表（corrected 與 old 相同）：OEWK 在 r=1/4/16 的 AP_s 皆飽和於 1.000（Δ=0），無判讀力；M0 r=1 的 D1−OWN 為 -0.043 [-0.106, +0.000]（AP_s 1.000→0.957；30 個 base 中 2 個下降，最大 −0.735，兩者都在 SEAS，其餘 28 個為 0），tie-aware 重算後**退步訊號仍在**。S-only guard 無法代表 WS 中強弱異常同時存在時兩者是否都被保留；也沒有純正常／benign FAR guard。 |
| C8 | 3/4 `D_SCOPED_FIX` | **限縮** | 這是原協議 §6 的存檔判定，**不是**安全性驗收或方法候選；判定本身未變。 |
| C9 | D1 的正向結果 | **限縮** | 只適用於本 fixture 的 4/1440 = 0.278% 強 spike。「低於單側 0.5%」既非充分也非必要的成功條件；畫布裁切不等於保留所有極端幅度（自審 C3：D1 下弱 SPIKE4 在 W 有 9/30、WS 有 3/30 個 base 部分畫出畫布）。 |
| C10 | D1 的分位距 | **新增揭露** | `norm_windows(mode="D1")` 以 `(q99.5−q0.5)` 當分母，沒有像 OWN、D2 那樣的 `hi>lo` 保護。`out/d1_degenerate_demo_output.txt`（純 numpy，未 render、未 encode）：全為 0 的序列，分母恰為 0，輸出 5,040 個 NaN；常數或純線性序列的分母約 1e-15～1e-16（detrend 浮點噪聲），輸出雖為有限值，但把浮點噪聲放大到整個畫布。本實驗的 30 個 base 都是有限值（G3 通過），所以不影響已存結果；**暫不改 renderer，也不跑模型**。 |
| C11 | P1 的 range/robust-range 指標（自審建議） | **限縮** | 它是可觀測的尺度風險 proxy，不等於反事實 κ=R_WS/R_W，更不是遮蔽率。D1 把 q0.5–q99.5 映射到 0.8 的畫布高度，上游把全距映射到 1.0，所以若要解讀為 D1 相對上游的線性增益，需乘上 0.8：增益 = 0.8·(max−min)/(q99.5−q0.5)。 |
| C12 | P1/P2/P3 | **保留為未授權提案** | 本次均未執行。 |

## 4. D：交付契約

- 只新增檔案；原 PROTOCOL、A1、runner、metrics、archives、原 CSV、labels、result memo、自審皆未動。以 `git diff`／GitHub compare API 驗證 additions-only 的結果寫在 PR 留言與回報。
- `out/*_corrected_AP.csv`、`out/labels_*_AP_corrected_rerun.json` 是以 corrected AP 重跑封存 metrics 的完整輸出；與原檔逐位元組相同，是「結論未變」的檔案證據。
- 重現命令：`python reviews/r3_erratum_1/r3_erratum_1_audit.py <repo_root> <scratch> reviews/r3_erratum_1/out`（約 20 秒、CPU）；單元測試 `python reviews/r3_erratum_1/test_ap_evaluator.py`。
- 尚未解決（需 Owner／Reviewer 決定，本次未動）：
  1. `r3_metrics.py` 的 AP 缺陷仍在封存程式中；未來任何新資料或有同分的分數（例如飽和、量化、常數段進入 positive 區）都會受影響，應改用標準 AP 後才能用於新實驗。
  2. D1 分位距為零的保護。
  3. 強事件 guard 的飽和與缺少 benign FAR guard。
  4. REF「全域抬升」與 REV16-NEAR halo 皆未被識別，需要分數分布層級的證據才能升級；本次不授權。
  5. D1/D2 條件沒有 CPU 對照，跨平台 parity 只涵蓋 OWN。
  6. 所有結論仍是合成 fixture、30 個 base、探索性。
- 範圍聲明：本次 0 encode、0 新資料、0 anomaly labels（R6）、0 GPU、0 訓練；僅用 CPU 讀取已封存的 score archives。完成後停止，等待 Reviewer 再審；PR 保持 Draft。
