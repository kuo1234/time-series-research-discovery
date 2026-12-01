# #98 R2｜P2 勘誤（P3 追加；append-only）

**保留 P2 原結果與原檔**；本檔與 `code/`、`results/` 為新增。回應 Reviewer 對 P2 的修正要求。全程 CPU、**0 encode、0 訓練**；只讀既有 P2 檔、kuo 唯讀（sha256、複製分數到暫存目錄，不進 repo）。數字皆由 `results/*.csv` 產生（`code/build_report.py`）；未 git commit。

## 0. 摘要
1. D1／D4／EB／GP 的措辭需限縮（§1）：D1 local AP 的負樣本只排除**同類事件** ±16，與正式 evaluator（排除**任一事件** ±16）不同，E1-WS 的 BASE_P 為 0.452（D1 定義）對 0.810（正式）；D4 的 ~70% 是初始化各事件梯度**範數**加總的份額；EB、GP 都是複合因子。
2. EB×GP 統計交互（H1-WS weak local AP）+0.096 [+0.069, +0.119]、VUS +0.030 [+0.020, +0.042]；但三個訓練 seed 的 weak local 交互為 +0.090／+0.210／-0.013，seed 2 為負。**這是統計交互，不是已證實的因果機制。**
3. A6−A4（STFT guide vs 無 guide）：H2-BURST VUS +0.067 [+0.019, +0.126]（正，限已測設定），E2-BURST 亦為正，其餘集合為 0 或負（§3）。「停止 guide」限縮為「限於已測的 Morlet／STFT 設定」。
4. 匹配**實際 FP 預算**的 oracle 已依 #101 契約實作（§4）。H1-WS：A4 名目門檻的實際 FP 148.7 點／序列是 BASE_LMP（67.0）的 2.2 倍；匹配同序列預算後 A4 的 weak recall（0.28）反低於 BASE_LMP（0.40）。`oracle_own`（只匹配各 base 正常 N0/N1 的 FAR）在事件序列的實際 FP（P1NONE 484.6）遠高於匹配預算，不是同序列 FP 預算。
5. H1 沒有 BEN 條件（0 個）：benign 守衛在 H1／H2 **未驗證**（§5）。
6. Hash／key 稽核：18 checkpoint、31 筆分數／held-out hash、168 個 token 全部一致；68 組 arm×readout×seed 各 372 列、無缺漏無重複（§6）。

## 1. 措辭修正（程式事實）
- **D1**（`reviews/p2/code/diag_p1.py` L90–95、L98–104）：`class_masks` 以「同類事件的聯集」為 mask；`local_ap` 的負樣本＝`halo_mask(mask,240) & ~halo_mask(mask,16)`，只排除**同一類**事件 ±16。正式 `i94_eval._local_ap`（kuo `vendor_i94/i94_eval.py` L189–200；P2 的 `ap_weak_local` 用它）的負樣本＝距該類 ≤240 且在**任一事件** ±16 之外。故在 WS 序列，D1 的 weak local AP 把強事件點（距弱事件 >16、≤240）當成負樣本，數值不等於正式指標。用既有 P-readout 分數重算（WS 條件，base 平均；`results/d1_local_ap_definition.csv`；正式定義與 `eval_rows_p2` 最大差 0.0）：

| 集合 | 臂 | D1 定義 weak local AP | 正式定義 | Δ vs BASE_P（D1／正式） |
|---|---|---|---|---|
| E1-WS | A4 | 0.386 | 0.701 | -0.066／-0.109 |
| E1-WS | BASE_P | 0.452 | 0.810 | +0.000／+0.000 |
| E1-WS | P1NONE | 0.267 | 0.414 | -0.185／-0.396 |
| H1-WS | A4 | 0.537 | 0.699 | +0.009／-0.030 |
| H1-WS | BASE_P | 0.529 | 0.728 | +0.000／+0.000 |
| H1-WS | P1NONE | 0.390 | 0.481 | -0.138／-0.248 |

  方向（P1NONE 低於 BASE_P）兩種定義一致，但水準與降幅不同；P2_RESULTS §1／協議 §1 引用的 0.452→0.27–0.31 是 D1 定義，應讀作「D1 定義（負樣本含強事件點）」，不可與 H1／E1 的正式 weak local AP 直接比較。VAL_BAL 的 local AP（`p2_lib.py` L32–42）則已排除任一事件 ±16，與正式一致。
- **D4**（`diag_p1.py` L172–211）：對每個事件 e 取 `contrib=pair[sel].sum()/pair.numel()`，`backward` 後算該事件梯度的 L2 範數（L196–201）；「FQT ~70%」＝初始化（零初始化 D）時 Σ‖g_e‖ 的份額（`diag_summary.py` L32），不是完整訓練中梯度向量 Σg_e 的貢獻（‖Σg_e‖≤Σ‖g_e‖，方向會抵消／相加）。重算（`results/d4_share_recompute.csv`）：NONE FQT 0.679、MOR 0.702；同一批事件的 **loss 份額** FQT 僅 0.353。只能說「初始化的逐事件梯度範數以 FQT 最大」，且只有 train 150 條、init 與 s0 兩個狀態，未做完整訓練軌跡的向量分解。
- **EB 是複合因子**（`p2_lib.py` L32–57、`p2_train.py` L64–69）：(i) 事件等權（序列損失＝事件平均）；(ii) 每事件 ½ 局部（≤240）＋½ 遠處 negatives；(iii) 族別平衡抽樣（WEAK／STRONG／WS／FQT 各 1）。A2 對 A1 同時改動三者，未隔離。
- **GP 是複合因子**（`p2_lib.py` L60–75、`p2_train.py` L24／L105）：(i) view 共模移除（Δ−mean_view Δ，訓練與推論皆套用）；(ii) 只對正常序列的 token OEWK（k=3）**距離值**做蒸餾（w_geo=1）。它保持的是第 k 近距離的數值，不保證 reference 集合／排序（reference geometry）不變，也沒有分開消融 (i)(ii)。

## 2. EB×GP 交互（統計描述，非因果）
定義：(A4−A3)−(A2−A1)；每 base 先對 seed、再對該族條件平均（同 `p2_analyze.py`），配對 percentile bootstrap 10,000 次，單位 base。Per-seed 欄為同一訓練 seed 的四臂配對（base 平均）。A1 與 P1 AD-NONE 分數相同（P2_RESULTS §3.1）。

| 集合 | 指標 | 交互 [95% CI] | base 正／n | seed 0／1／2 |
|---|---|---|---|---|
| H1-WS | VUS | +0.030 [+0.020, +0.042] | 9／9 | +0.019／+0.060／+0.011 |
| H1-WS | weak local AP | +0.096 [+0.069, +0.119] | 9／9 | +0.090／+0.210／-0.013 |
| H1-W | VUS | +0.057 [+0.008, +0.114] | 7／9 | +0.194／+0.008／-0.030 |
| H1-W | weak local AP | +0.048 [-0.024, +0.126] | 5／9 | +0.085／+0.067／-0.007 |
| H2-BURST | VUS | +0.030 [+0.004, +0.056] | 11／12 | +0.020／+0.109／-0.038 |
| H2-BURST | weak local AP | +0.010 [-0.001, +0.030] | 2／12 | +0.022／-0.030／+0.036 |
| H2-FREQ | VUS | -0.046 [-0.070, -0.024] | 1／12 | -0.034／-0.102／-0.001 |
| H2-FREQ | weak local AP | -0.016 [-0.029, -0.004] | 2／12 | -0.000／-0.047／-0.001 |
| H2-PHASE | VUS | -0.006 [-0.024, +0.013] | 6／12 | +0.056／-0.062／-0.012 |
| H2-PHASE | weak local AP | -0.007 [-0.024, +0.010] | 5／12 | -0.001／-0.044／+0.024 |
| E1-WS（已曝光） | VUS | +0.020 [+0.011, +0.028] | 5／6 | +0.009／+0.041／+0.011 |
| E1-WS（已曝光） | weak local AP | +0.043 [+0.000, +0.083] | 5／6 | +0.046／+0.143／-0.061 |

H1-WS weak local AP 的分解：EB（無 GP）+0.061、EB（有 GP）+0.156；GP（無 EB）+0.015、GP（有 EB）+0.111。交互在 H1-WS 為正且 CI 排除 0，在 H2-FREQ 為負；H1-W、H2-BURST／PHASE 的 weak local AP CI 多含 0。只有 3 個 seed、9／12 個 base，也沒有分開 EB／GP 的成分，不宣稱因果；訓練 seed 間符號不一致時（見上表）尤其不可。

## 3. A6 − A4 直接配對（STFT guide vs 無 guide；H／E 皆列，E 僅描述）

| 集合 | VUS [95% CI] | VUS seed 0／1／2 | weak local AP [95% CI] |
|---|---|---|---|
| H1-WS | -0.008 [-0.016, +0.001] | -0.025／+0.016／-0.015 | +0.003 [-0.017, +0.023] |
| H1-W | +0.014 [-0.026, +0.052] | -0.032／+0.139／-0.066 | -0.013 [-0.058, +0.031] |
| H2-BURST | +0.067 [+0.019, +0.126] | +0.111／+0.075／+0.013 | -0.003 [-0.008, +0.001] |
| H2-FREQ | -0.009 [-0.023, +0.008] | -0.023／-0.003／-0.001 | -0.011 [-0.023, +0.003] |
| H2-PHASE | -0.013 [-0.022, -0.006] | -0.057／+0.008／+0.009 | -0.007 [-0.024, +0.009] |
| E1-WS | -0.007 [-0.013, +0.002] | -0.020／+0.020／-0.021 | -0.007 [-0.019, +0.005] |
| E2-BURST | +0.086 [+0.032, +0.153] | +0.113／+0.030／+0.115 | -0.000 [-0.001, +0.000] |
| E2-FREQ | -0.015 [-0.035, +0.009] | -0.026／+0.022／-0.041 | +0.003 [-0.012, +0.015] |
| E2-PHASE | -0.028 [-0.052, -0.006] | -0.048／-0.039／+0.005 | -0.025 [-0.040, -0.011] |

BURST 的脈絡（H2，VUS）：A6−BASE_LMP -0.037 [-0.161, +0.067]、A6−RK(LMP+GO_STFT) -0.142 [-0.279, -0.011]。STFT guide 在 BURST 有相對無 guide adapter 的 VUS 增量（三個 seed 皆正），但仍未勝簡單 STFT 融合，也未勝原 LMP 的點估計；此對比非預先登記。P2 的 K4 只比 Morlet（A5），因此「停止時頻 guide adapter」應改寫為**限於已測的 Morlet／STFT、EB+GP、CLIP-token adapter 設定**，不外推到其他 guide 設計。

## 4. 匹配實際 FP 預算 oracle（#101 契約；oracle、僅診斷、使用標籤、不可部署）
契約（PR #101 `R6B_REVIEW_ERRATUM_1.md` §3、`erratum1/code/e1_oracle.py`）：bg8＝任一事件 ±8 之外；嚴格 `>`；預算 B＝參照方法在**同一序列**的實際 bg8 FP 點數；τ＝使 #(bg8>τ)≤B 的最低純量門檻＝bg8 分數由大到小的第 B+1 個（B=0→最大值；tie 不算警報，實際 FP 可能 <B，照實報告）。本診斷以 BASE_LMP 在名目 LOBO 1% 門檻的實際 FP 為參照，LMP readout，seed 先平均。自寫程式的名目結果與 `eval_rows_p2` 逐列對帳（1134 列，tau／FAR／recall／coverage／episodes 最大差 0.0）。

H1-WS（9 base × 8 條件；FP＝bg8 點數／序列；recall＝weak recall；cov＝strong coverage；ep＝false episodes/1k）：

| 臂 | 名目 FP／recall | oracle_own(N0/N1) FP／recall | 匹配預算 FP（短少）| 匹配 recall／strong cov／ep | Δrecall vs BASE_LMP [CI] |
|---|---|---|---|---|---|
| BASE_LMP | 67.0／0.40 | 160.1／0.79 | 67.0（0.00） | 0.40／0.96／0.05 | — |
| A4 | 148.7／0.52 | 212.3／0.79 | 67.0（0.01） | 0.28／0.99／0.10 | -0.120 [-0.204, -0.046] |
| P1NONE | 238.1／0.51 | 484.6／0.96 | 67.0（0.03） | 0.19／0.99／0.09 | -0.208 [-0.319, -0.097] |
| RK(LMP+NUM) | 0.2／0.36 | 1.1／0.26 | 66.9（0.10） | 0.93／0.94／3.73 | +0.528 [+0.306, +0.736] |
| RK(LMP+GO_STFT) | 14.2／0.36 | 13.5／0.32 | 66.9（0.12） | 0.88／0.75／3.15 | +0.472 [+0.264, +0.667] |

名目門檻下 A4 的 weak recall 較高（上表），但其實際 FP 是 BASE_LMP 的 2.2 倍；同預算下 A4 的 weak recall 低於 BASE_LMP，P1NONE 更低，P2 在名目門檻的 recall 優勢（P2_RESULTS §3.3）與較多 FP 同時出現（未隔離因果）；加了數值的 RK 融合高（強 coverage：RK(LMP+GO_STFT) 相對 BASE_LMP -0.214 [-0.242, -0.187]，false episodes +3.11/1k）。此比較排除「不同臂實際 FP 不同」的混淆：P1NONE 的 oracle_own 實際 FP 為匹配預算的數倍，故 P1 erratum 的 oracle recall 上升不是同 FP 預算的比較。H2（Δweak recall vs BASE_LMP，匹配預算；[CI]）：

| 族（n=12） | A4 | P1NONE | RK(LMP+NUM) | RK(LMP+GO_STFT) |
|---|---|---|---|---|
| BURST | -0.14 [-0.39, +0.06] | -0.00 [-0.22, +0.19] | +0.17 [+0.00, +0.42] | +0.25 [+0.00, +0.50] |
| FREQ | +0.42 [+0.17, +0.67] | +0.31 [+0.14, +0.53] | +0.42 [+0.17, +0.67] | +0.17 [+0.00, +0.42] |
| PHASE | +0.06 [-0.17, +0.31] | +0.08 [-0.06, +0.28] | +0.17 [-0.17, +0.50] | -0.17 [-0.50, +0.17] |

限制：單一參照（BASE_LMP）、單一名目 α=1%；不是 macro 預算下的全域最優；tie 使 RK 臂 FP 略少於預算（上表短少）；事件序列的 FP 預算在 H2 很小（見 `matched_fp_summary.csv`），recall 解析度粗。

## 5. Benign 守衛
H1 有 0 個 BEN 條件（H2 0、E2 0；僅 E1 有 2）。P2 規則 4 的守衛只檢查 N0/N1，**benign 守衛在 P2 未被驗證**。E1（已曝光、6 base、僅描述）BEN 實測 point FAR：BEN_LVL A4 0.110 vs BASE_LMP 0.080；BEN_AMP A4 0.115 vs 0.075（P1 erratum 亦見 adapter 的 BEN FAR 較高）。需要新的未曝光 BEN 才能下結論。

## 6. Hash／key 稽核（`results/audit_*.csv`、`audit_summary.json`）
- (a) 18 個 checkpoint：`hashes_p2_checkpoints.sha256`＝repo `training/runs`＝kuo `~/i98_adapter/p2/runs`＝scp 複本＝`ledger_training_p2.json`，**18／18** 一致。P1 的 9 個 checkpoint（P1NONE／MOR／STFT 重新打分用）與 P1 `hashes.sha256`、repo、kuo：9／9 一致。
- (b) `scores_hashes_p2.sha256` 共 31 筆（28 個 npz、`base_scores.npz`、`plan.json`、`eval_rows_p2.csv.gz`）對 kuo／repo／scp 複本：**31／31**。`labels.json` 不在該 hash 檔內（kuo＝scp 複本：True；sha256 見 `audit_hashes.csv`）；建議補登。
- (c) `plan.json` 的 `token_sha256` 對 kuo `heldout/tokens/*.npy`：全部 168 個（≥20）**168／168** 一致；kuo 上多出的 token 檔 0 個；`labels.json` 的 H 標籤與 `plan.json` 逐案相同（0 處不同）。
- (d) `eval_rows_p2` 25296 列＝68（A1–A6、P1NONE／MOR／STFT × seed 0–2 × LMP／P＝54；基線 8；RK(LMP+A4／A5)×3 seed＝6）×372 key；完整 key 唯一列數 25296，每組缺 0、重複 0、額外 0。`labels.json` 372 key＝plan 168（H1 108＋H2 60）＋E1／E2 204：True；eval key 集合＝labels：True。
- 時序：checkpoint 最後寫入 2026-12-01 16:27:57、hash commit `f90646a` 2026-12-01 16:29:00、首個 token 寫入 2026-12-01 16:29:17（皆 +0800；假設 Mac 與 kuo 時鐘同步，僅為佐證）；分數／plan／eval_rows 首次入 git 為 `c93787c`。

## 7. 建議 PR 說明更新（不由本任務修改 PR／README）
PR #99 說明仍是第一輪摘要（「不建議訓練 wavelet adapter」），README §1 同。建議（保留舊文，仿 #101 用 `<details>` 收納）把 PR 開頭換成：

> ## 現況（P2＋P3 勘誤）
> 第一輪結論（「不建議訓練 wavelet adapter」）為歷史紀錄，見下方折疊。其後 P1 有限 adapter pilot（負遷移）、P2 自審＋目標／幾何修正＋新 held-out H1／H2、以及 P3 勘誤（`reviews/p3/erratum_p2/`）已追加（append-only，舊結果不改）。
> - **P2**：EB+GP（A4）相對 P1 adapter 在 H1-WS 弱定位 +0.172，但相對原 ViT4TS 仍 −0.095（負遷移未完全修正）；H2-FREQ VUS +0.142 且超過簡單融合（synthetic-supervised，非 zero-shot）。Morlet guide 無增量。
> - **P3 勘誤**：D1 local AP 與正式 evaluator 的負樣本定義不同；D4 的 70% 是初始化逐事件梯度範數份額；EB／GP 為複合因子；EB×GP 超加成只是統計交互（seed 間不一致）；STFT guide 的 BURST VUS 增量限已測設定，停止 guide 僅限 Morlet／STFT；oracle_own 不是匹配事件序列 FP 預算（已補 #101 契約診斷）；H1 無 BEN，benign 守衛未驗證；checkpoint／分數／token hash 與 arm×seed×key 完整性已核對。
> - 結論：不建議把 A4 當原 ViT4TS 的安全替代；數值融合（RK）在 WS／BURST 仍最強。保持 Draft。

README §9 建議追加一行：「**P3 勘誤（對 P2）**：[P2_ERRATUM_P3](reviews/p3/erratum_p2/P2_ERRATUM_P3.md)——措辭限縮（D1／D4／EB／GP）、EB×GP 交互 CI、A6−A4、匹配實際 FP 預算診斷、benign 守衛未驗證、hash／key 稽核；P2 原判定不變。」README §1 的結論句建議加註「第一輪結論，後續見 §9」。

## 8. 限制與檔案
交互與 A6−A4 只有 3 個訓練 seed、H1 n=9／H2 n=12 base，未做多重比較校正；匹配 FP 診斷使用標籤、僅 oracle。檔案：`code/`（e1_wording、e23_contrasts、e4_matched_fp、e5_benign、e6_audit、e6b_audit_extra、build_report；以 `PYTHONDONTWRITEBYTECODE=1` 執行）、`results/`（interaction*.csv、a6_vs_a4*.csv、matched_fp_*.csv、d1_local_ap_definition*.csv、d4_share_recompute.csv、benign_*.csv、audit_*）。kuo 分數複本在暫存目錄 `…/opencode/p3e/`（未入 repo）。
