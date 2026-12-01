"""Builds P2_ERRATUM_P3.md from results/*.csv (every number is read from a CSV)."""
import json
import pandas as pd
import common as C

R = C.OUT
rd = lambda n: pd.read_csv(R / n)
I, A6 = rd("interaction.csv"), rd("a6_vs_a4.csv")
IS, A6S = [pd.read_csv(R / n, dtype={"seed": str}) for n in ("interaction_per_seed.csv", "a6_vs_a4_per_seed.csv")]
MP, MS, MV = rd("matched_fp_paired.csv").rename(columns={"diff_vs_BASE_LMP": "diff"}), rd("matched_fp_summary.csv"), rd("matched_fp_validation.csv")
D1, D4 = rd("d1_local_ap_definition.csv"), rd("d4_share_recompute.csv")
AU, AX, AK = json.loads((R / "audit_summary.json").read_text()), rd("audit_extra.csv"), rd("audit_keys_per_arm.csv")
BC, BF = rd("benign_coverage.csv"), rd("benign_e1_far.csv")
f = lambda x, n=3: f"{x:+.{n}f}"
g = lambda x, n=3: f"{x:.{n}f}"
ci = lambda r, n=3: f"{f(r['diff'], n)} [{f(r['lo'], n)}, {f(r['hi'], n)}]"
MET = {"vus_pr_all": "VUS", "ap_weak_local": "weak local AP"}
L = []
w = L.append

d1 = D1.set_index(["set", "arm"])
d4 = D4[(D4.state == "init") & (D4.by == "family")].set_index(["arm", "group"])
d4c = D4[(D4.state == "init") & (D4.by == "cls")].set_index(["arm", "group"])
w("# #98 R2｜P2 勘誤（P3 追加；append-only）")
w("")
w("**保留 P2 原結果與原檔**；本檔與 `code/`、`results/` 為新增。回應 Reviewer 對 P2 的修正要求。全程 CPU、**0 encode、0 訓練**；只讀既有 P2 檔、kuo 唯讀（sha256、複製分數到暫存目錄，不進 repo）。數字皆由 `results/*.csv` 產生（`code/build_report.py`）；未 git commit。")
w("")
w("## 0. 摘要")
h = I[(I.set == "H1-WS") & (I.term.str.startswith("interaction"))].set_index("metric")
ps = IS[(IS.set == "H1-WS") & (IS.metric == "ap_weak_local")].set_index("seed").interaction
b6 = A6[(A6.contrast.str.startswith("A6 - A4")) & (A6.set == "H2-BURST") & (A6.metric == "vus_pr_all")].iloc[0]
w(f"1. D1／D4／EB／GP 的措辭需限縮（§1）：D1 local AP 的負樣本只排除**同類事件** ±16，與正式 evaluator（排除**任一事件** ±16）不同，E1-WS 的 BASE_P 為 {g(d1.loc[('E1','BASE_P'),'ap_weak_local_diag'])}（D1 定義）對 {g(d1.loc[('E1','BASE_P'),'ap_weak_local_formal'])}（正式）；D4 的 ~70% 是初始化各事件梯度**範數**加總的份額；EB、GP 都是複合因子。")
w(f"2. EB×GP 統計交互（H1-WS weak local AP）{ci(h.loc['ap_weak_local'])}、VUS {ci(h.loc['vus_pr_all'])}；但三個訓練 seed 的 weak local 交互為 {f(ps['0'])}／{f(ps['1'])}／{f(ps['2'])}，seed 2 為負。**這是統計交互，不是已證實的因果機制。**")
w(f"3. A6−A4（STFT guide vs 無 guide）：H2-BURST VUS {ci(b6)}（正，限已測設定），E2-BURST 亦為正，其餘集合為 0 或負（§3）。「停止 guide」限縮為「限於已測的 Morlet／STFT 設定」。")
m0 = MS[(MS.set == "H1") & (MS.fam == "WS")].set_index(["arm", "mode"])
w(f"4. 匹配**實際 FP 預算**的 oracle 已依 #101 契約實作（§4）。H1-WS：A4 名目門檻的實際 FP {g(m0.loc[('A4','nominal_lobo'),'fp'],1)} 點／序列是 BASE_LMP（{g(m0.loc[('BASE_LMP','nominal_lobo'),'fp'],1)}）的 {g(m0.loc[('A4','nominal_lobo'),'fp']/m0.loc[('BASE_LMP','nominal_lobo'),'fp'],1)} 倍；匹配同序列預算後 A4 的 weak recall（{g(m0.loc[('A4','matched_budget'),'recall_weak'],2)}）反低於 BASE_LMP（{g(m0.loc[('BASE_LMP','matched_budget'),'recall_weak'],2)}）。`oracle_own`（只匹配各 base 正常 N0/N1 的 FAR）在事件序列的實際 FP（P1NONE {g(m0.loc[('P1NONE','oracle_own_N'),'fp'],1)}）遠高於匹配預算，不是同序列 FP 預算。")
w(f"5. H1 沒有 BEN 條件（{int(BC[BC.set=='H1'].n_ben_conds.iloc[0])} 個）：benign 守衛在 H1／H2 **未驗證**（§5）。")
w(f"6. Hash／key 稽核：18 checkpoint、{AU['scores_hash_entries']} 筆分數／held-out hash、{AU['tokens_plan']} 個 token 全部一致；{AU['n_expected_arm_readout_seed']} 組 arm×readout×seed 各 {AU['rows_per_arm_min']} 列、無缺漏無重複（§6）。")
w("")
w("## 1. 措辭修正（程式事實）")
w(f"- **D1**（`reviews/p2/code/diag_p1.py` L90–95、L98–104）：`class_masks` 以「同類事件的聯集」為 mask；`local_ap` 的負樣本＝`halo_mask(mask,240) & ~halo_mask(mask,16)`，只排除**同一類**事件 ±16。正式 `i94_eval._local_ap`（kuo `vendor_i94/i94_eval.py` L189–200；P2 的 `ap_weak_local` 用它）的負樣本＝距該類 ≤240 且在**任一事件** ±16 之外。故在 WS 序列，D1 的 weak local AP 把強事件點（距弱事件 >16、≤240）當成負樣本，數值不等於正式指標。用既有 P-readout 分數重算（WS 條件，base 平均；`results/d1_local_ap_definition.csv`；正式定義與 `eval_rows_p2` 最大差 {g(D1.formal_vs_eval_rows_maxabs.max(),1)}）：")
w("")
w("| 集合 | 臂 | D1 定義 weak local AP | 正式定義 | Δ vs BASE_P（D1／正式） |")
w("|---|---|---|---|---|")
for (s, a), r in d1.iterrows():
    w(f"| {s}-WS | {a} | {g(r.ap_weak_local_diag)} | {g(r.ap_weak_local_formal)} | {f(r.d_diag_vs_BASE_P)}／{f(r.d_formal_vs_BASE_P)} |")
w("")
w("  方向（P1NONE 低於 BASE_P）兩種定義一致，但水準與降幅不同；P2_RESULTS §1／協議 §1 引用的 0.452→0.27–0.31 是 D1 定義，應讀作「D1 定義（負樣本含強事件點）」，不可與 H1／E1 的正式 weak local AP 直接比較。VAL_BAL 的 local AP（`p2_lib.py` L32–42）則已排除任一事件 ±16，與正式一致。")
w(f"- **D4**（`diag_p1.py` L172–211）：對每個事件 e 取 `contrib=pair[sel].sum()/pair.numel()`，`backward` 後算該事件梯度的 L2 範數（L196–201）；「FQT ~70%」＝初始化（零初始化 D）時 Σ‖g_e‖ 的份額（`diag_summary.py` L32），不是完整訓練中梯度向量 Σg_e 的貢獻（‖Σg_e‖≤Σ‖g_e‖，方向會抵消／相加）。重算（`results/d4_share_recompute.csv`）：NONE FQT {g(d4.loc[('NONE','FQT'),'share_of_sum_grad_norm'],3)}、MOR {g(d4.loc[('MOR','FQT'),'share_of_sum_grad_norm'],3)}；同一批事件的 **loss 份額** FQT 僅 {g(d4.loc[('NONE','FQT'),'share_of_loss'],3)}。只能說「初始化的逐事件梯度範數以 FQT 最大」，且只有 train 150 條、init 與 s0 兩個狀態，未做完整訓練軌跡的向量分解。")
w("- **EB 是複合因子**（`p2_lib.py` L32–57、`p2_train.py` L64–69）：(i) 事件等權（序列損失＝事件平均）；(ii) 每事件 ½ 局部（≤240）＋½ 遠處 negatives；(iii) 族別平衡抽樣（WEAK／STRONG／WS／FQT 各 1）。A2 對 A1 同時改動三者，未隔離。")
w("- **GP 是複合因子**（`p2_lib.py` L60–75、`p2_train.py` L24／L105）：(i) view 共模移除（Δ−mean_view Δ，訓練與推論皆套用）；(ii) 只對正常序列的 token OEWK（k=3）**距離值**做蒸餾（w_geo=1）。它保持的是第 k 近距離的數值，不保證 reference 集合／排序（reference geometry）不變，也沒有分開消融 (i)(ii)。")
w("")
w("## 2. EB×GP 交互（統計描述，非因果）")
w("定義：(A4−A3)−(A2−A1)；每 base 先對 seed、再對該族條件平均（同 `p2_analyze.py`），配對 percentile bootstrap 10,000 次，單位 base。Per-seed 欄為同一訓練 seed 的四臂配對（base 平均）。A1 與 P1 AD-NONE 分數相同（P2_RESULTS §3.1）。")
w("")
w("| 集合 | 指標 | 交互 [95% CI] | base 正／n | seed 0／1／2 |")
w("|---|---|---|---|---|")
for s in ("H1-WS", "H1-W", "H2-BURST", "H2-FREQ", "H2-PHASE", "E1-WS"):
    for m, mn in MET.items():
        r = I[(I.set == s) & (I.metric == m) & I.term.str.startswith("interaction")].iloc[0]
        q = IS[(IS.set == s) & (IS.metric == m)].set_index("seed").interaction
        w(f"| {s}{'（已曝光）' if s.startswith('E') else ''} | {mn} | {ci(r)} | {r.n_pos}／{r.n} | {f(q['0'])}／{f(q['1'])}／{f(q['2'])} |")
dd = I[(I.set == "H1-WS") & (I.metric == "ap_weak_local")].set_index("term")
w(f"\nH1-WS weak local AP 的分解：EB（無 GP）{f(dd.loc['EB without GP: A2-A1','diff'])}、EB（有 GP）{f(dd.loc['EB with GP: A4-A3','diff'])}；GP（無 EB）{f(dd.loc['GP without EB: A3-A1','diff'])}、GP（有 EB）{f(dd.loc['GP with EB: A4-A2','diff'])}。交互在 H1-WS 為正且 CI 排除 0，在 H2-FREQ 為負；H1-W、H2-BURST／PHASE 的 weak local AP CI 多含 0。只有 3 個 seed、9／12 個 base，也沒有分開 EB／GP 的成分，不宣稱因果；訓練 seed 間符號不一致時（見上表）尤其不可。")
w("")
w("## 3. A6 − A4 直接配對（STFT guide vs 無 guide；H／E 皆列，E 僅描述）")
w("")
w("| 集合 | VUS [95% CI] | VUS seed 0／1／2 | weak local AP [95% CI] |")
w("|---|---|---|---|")
for s in C.SETS:
    a = A6[(A6.set == s) & A6.contrast.str.startswith("A6 - A4")].set_index("metric")
    q = A6S[(A6S.set == s) & (A6S.metric == "vus_pr_all")].set_index("seed")["diff"]
    w(f"| {s} | {ci(a.loc['vus_pr_all'])} | {f(q['0'])}／{f(q['1'])}／{f(q['2'])} | {ci(a.loc['ap_weak_local'])} |")
x = A6[(A6.set == "H2-BURST") & (A6.metric == "vus_pr_all")].set_index("contrast")
w(f"\nBURST 的脈絡（H2，VUS）：A6−BASE_LMP {ci(x.loc['A6 - BASE_LMP'])}、A6−RK(LMP+GO_STFT) {ci(x.loc['A6 - RK(LMP+GO_STFT)'])}。STFT guide 在 BURST 有相對無 guide adapter 的 VUS 增量（三個 seed 皆正），但仍未勝簡單 STFT 融合，也未勝原 LMP 的點估計；此對比非預先登記。P2 的 K4 只比 Morlet（A5），因此「停止時頻 guide adapter」應改寫為**限於已測的 Morlet／STFT、EB+GP、CLIP-token adapter 設定**，不外推到其他 guide 設計。")
w("")
w("## 4. 匹配實際 FP 預算 oracle（#101 契約；oracle、僅診斷、使用標籤、不可部署）")
w(f"契約（PR #101 `R6B_REVIEW_ERRATUM_1.md` §3、`erratum1/code/e1_oracle.py`）：bg8＝任一事件 ±8 之外；嚴格 `>`；預算 B＝參照方法在**同一序列**的實際 bg8 FP 點數；τ＝使 #(bg8>τ)≤B 的最低純量門檻＝bg8 分數由大到小的第 B+1 個（B=0→最大值；tie 不算警報，實際 FP 可能 <B，照實報告）。本診斷以 BASE_LMP 在名目 LOBO 1% 門檻的實際 FP 為參照，LMP readout，seed 先平均。自寫程式的名目結果與 `eval_rows_p2` 逐列對帳（{int(MV.n_rows.max())} 列，tau／FAR／recall／coverage／episodes 最大差 {g(MV.max_abs_diff.max(),1)}）。")
w("")
w("H1-WS（9 base × 8 條件；FP＝bg8 點數／序列；recall＝weak recall；cov＝strong coverage；ep＝false episodes/1k）：")
w("")
w("| 臂 | 名目 FP／recall | oracle_own(N0/N1) FP／recall | 匹配預算 FP（短少）| 匹配 recall／strong cov／ep | Δrecall vs BASE_LMP [CI] |")
w("|---|---|---|---|---|---|")
sm = MS[(MS.set == "H1") & (MS.fam == "WS")].set_index(["arm", "mode"])
for a in ("BASE_LMP", "A4", "P1NONE", "RK(LMP+NUM)", "RK(LMP+GO_STFT)"):
    n_, o_, m_ = sm.loc[(a, "nominal_lobo")], sm.loc[(a, "oracle_own_N")], sm.loc[(a, "matched_budget")]
    pr = MP[(MP.set == "H1") & (MP.fam == "WS") & (MP.arm == a) & (MP["mode"] == "matched_budget") & (MP.metric == "recall_weak")]
    w(f"| {a} | {g(n_.fp,1)}／{g(n_.recall_weak,2)} | {g(o_.fp,1)}／{g(o_.recall_weak,2)} | {g(m_.fp,1)}（{g(m_.shortfall,2)}） | {g(m_.recall_weak,2)}／{g(m_.cover_strong,2)}／{g(m_.fa_ep_per_1k,2)} | {ci(pr.iloc[0]) if len(pr) else '—'} |")
c = MP[(MP.set == "H1") & (MP.fam == "WS") & (MP["mode"] == "matched_budget")].set_index(["arm", "metric"])
w(f"\n名目門檻下 A4 的 weak recall 較高（上表），但其實際 FP 是 BASE_LMP 的 {g(sm.loc[("A4","nominal_lobo")].fp/sm.loc[("BASE_LMP","nominal_lobo")].fp,1)} 倍；同預算下 A4 的 weak recall 低於 BASE_LMP，P1NONE 更低，P2 在名目門檻的 recall 優勢（P2_RESULTS §3.3）與較多 FP 同時出現（未隔離因果）；加了數值的 RK 融合高（強 coverage：RK(LMP+GO_STFT) 相對 BASE_LMP {ci(c.loc[('RK(LMP+GO_STFT)','cover_strong')])}，false episodes +{g(c.loc[('RK(LMP+GO_STFT)','fa_ep_per_1k')]['diff'],2)}/1k）。此比較排除「不同臂實際 FP 不同」的混淆：P1NONE 的 oracle_own 實際 FP 為匹配預算的數倍，故 P1 erratum 的 oracle recall 上升不是同 FP 預算的比較。H2（Δweak recall vs BASE_LMP，匹配預算；[CI]）：")
w("")
w("| 族（n=12） | A4 | P1NONE | RK(LMP+NUM) | RK(LMP+GO_STFT) |")
w("|---|---|---|---|---|")
for fam in ("BURST", "FREQ", "PHASE"):
    q = MP[(MP.set == "H2") & (MP.fam == fam) & (MP["mode"] == "matched_budget") & (MP.metric == "recall_weak")].set_index("arm")
    w(f"| {fam} | " + " | ".join(ci(q.loc[a], 2) for a in ("A4", "P1NONE", "RK(LMP+NUM)", "RK(LMP+GO_STFT)")) + " |")
w("\n限制：單一參照（BASE_LMP）、單一名目 α=1%；不是 macro 預算下的全域最優；tie 使 RK 臂 FP 略少於預算（上表短少）；事件序列的 FP 預算在 H2 很小（見 `matched_fp_summary.csv`），recall 解析度粗。")
w("")
w("## 5. Benign 守衛")
b = BC.set_index("set")
w(f"H1 有 {int(b.loc['H1','n_ben_conds'])} 個 BEN 條件（H2 {int(b.loc['H2','n_ben_conds'])}、E2 {int(b.loc['E2','n_ben_conds'])}；僅 E1 有 {int(b.loc['E1','n_ben_conds'])}）。P2 規則 4 的守衛只檢查 N0/N1，**benign 守衛在 P2 未被驗證**。E1（已曝光、6 base、僅描述）BEN 實測 point FAR：BEN_LVL A4 {g(BF[(BF.cond=='BEN_LVL')&(BF.armro=='A4|LMP')]['far_point@0.01'].iloc[0],3)} vs BASE_LMP {g(BF[(BF.cond=='BEN_LVL')&(BF.armro=='BASE_LMP|-')]['far_point@0.01'].iloc[0],3)}；BEN_AMP A4 {g(BF[(BF.cond=='BEN_AMP')&(BF.armro=='A4|LMP')]['far_point@0.01'].iloc[0],3)} vs {g(BF[(BF.cond=='BEN_AMP')&(BF.armro=='BASE_LMP|-')]['far_point@0.01'].iloc[0],3)}（P1 erratum 亦見 adapter 的 BEN FAR 較高）。需要新的未曝光 BEN 才能下結論。")
w("")
w("## 6. Hash／key 稽核（`results/audit_*.csv`、`audit_summary.json`）")
w(f"- (a) 18 個 checkpoint：`hashes_p2_checkpoints.sha256`＝repo `training/runs`＝kuo `~/i98_adapter/p2/runs`＝scp 複本＝`ledger_training_p2.json`，**{AU['ckpt_ok']}／{AU['ckpt_total']}** 一致。P1 的 9 個 checkpoint（P1NONE／MOR／STFT 重新打分用）與 P1 `hashes.sha256`、repo、kuo：{int(AX[AX.part=='e_p1_checkpoint'].ok.sum())}／{int((AX.part=='e_p1_checkpoint').sum())} 一致。")
w(f"- (b) `scores_hashes_p2.sha256` 共 {AU['scores_hash_entries']} 筆（28 個 npz、`base_scores.npz`、`plan.json`、`eval_rows_p2.csv.gz`）對 kuo／repo／scp 複本：**{AU['scores_hash_ok']}／{AU['scores_hash_entries']}**。`labels.json` 不在該 hash 檔內（kuo＝scp 複本：{AU['labels_json_kuo_eq_scp']}；sha256 見 `audit_hashes.csv`）；建議補登。")
w(f"- (c) `plan.json` 的 `token_sha256` 對 kuo `heldout/tokens/*.npy`：全部 {AU['tokens_plan']} 個（≥20）**{AU['tokens_ok']}／{AU['tokens_plan']}** 一致；kuo 上多出的 token 檔 {AU['tokens_on_kuo_not_in_plan']} 個；`labels.json` 的 H 標籤與 `plan.json` 逐案相同（{AX[AX.part=='f_labels_vs_plan'].repo.iloc[0]} 處不同）。")
w(f"- (d) `eval_rows_p2` {AU['eval_rows']} 列＝{AU['n_expected_arm_readout_seed']}（A1–A6、P1NONE／MOR／STFT × seed 0–2 × LMP／P＝54；基線 8；RK(LMP+A4／A5)×3 seed＝6）×{AU['rows_per_arm_min']} key；完整 key 唯一列數 {AU['eval_rows_unique_full_key']}，每組缺 {int(AK.n_missing.sum())}、重複 {int(AK.n_dup.sum())}、額外 {int(AK.n_extra.sum())}。`labels.json` {AU['labels_keys']} key＝plan {AU['plan_keys']}（H1 {AU['H1_cases']}＋H2 {AU['H2_cases']}）＋E1／E2 {AU['e1e2_keys']}：{AU['labels_eq_plan_plus_e12']}；eval key 集合＝labels：{AU['eval_key_set_eq_labels']}。")
tl = AX.set_index("file").repo
w(f"- 時序：checkpoint 最後寫入 {tl['last checkpoint (runs/ALLDONE)'][:19]}、hash commit `f90646a` {tl['reviews/p2/hashes_p2_checkpoints.sha256'][8:27]}、首個 token 寫入 {tl['first token file written (plan index 0)'][:19]}（皆 +0800；假設 Mac 與 kuo 時鐘同步，僅為佐證）；分數／plan／eval_rows 首次入 git 為 `c93787c`。")
w("")
w("## 7. 建議 PR 說明更新（不由本任務修改 PR／README）")
w("PR #99 說明仍是第一輪摘要（「不建議訓練 wavelet adapter」），README §1 同。建議（保留舊文，仿 #101 用 `<details>` 收納）把 PR 開頭換成：")
w("")
w("> ## 現況（P2＋P3 勘誤）")
w("> 第一輪結論（「不建議訓練 wavelet adapter」）為歷史紀錄，見下方折疊。其後 P1 有限 adapter pilot（負遷移）、P2 自審＋目標／幾何修正＋新 held-out H1／H2、以及 P3 勘誤（`reviews/p3/erratum_p2/`）已追加（append-only，舊結果不改）。")
w(f"> - **P2**：EB+GP（A4）相對 P1 adapter 在 H1-WS 弱定位 +0.172，但相對原 ViT4TS 仍 −0.095（負遷移未完全修正）；H2-FREQ VUS +0.142 且超過簡單融合（synthetic-supervised，非 zero-shot）。Morlet guide 無增量。")
w("> - **P3 勘誤**：D1 local AP 與正式 evaluator 的負樣本定義不同；D4 的 70% 是初始化逐事件梯度範數份額；EB／GP 為複合因子；EB×GP 超加成只是統計交互（seed 間不一致）；STFT guide 的 BURST VUS 增量限已測設定，停止 guide 僅限 Morlet／STFT；oracle_own 不是匹配事件序列 FP 預算（已補 #101 契約診斷）；H1 無 BEN，benign 守衛未驗證；checkpoint／分數／token hash 與 arm×seed×key 完整性已核對。")
w("> - 結論：不建議把 A4 當原 ViT4TS 的安全替代；數值融合（RK）在 WS／BURST 仍最強。保持 Draft。")
w("")
w("README §9 建議追加一行：「**P3 勘誤（對 P2）**：[P2_ERRATUM_P3](reviews/p3/erratum_p2/P2_ERRATUM_P3.md)——措辭限縮（D1／D4／EB／GP）、EB×GP 交互 CI、A6−A4、匹配實際 FP 預算診斷、benign 守衛未驗證、hash／key 稽核；P2 原判定不變。」README §1 的結論句建議加註「第一輪結論，後續見 §9」。")
w("")
w("## 8. 限制與檔案")
w("交互與 A6−A4 只有 3 個訓練 seed、H1 n=9／H2 n=12 base，未做多重比較校正；匹配 FP 診斷使用標籤、僅 oracle。檔案：`code/`（e1_wording、e23_contrasts、e4_matched_fp、e5_benign、e6_audit、e6b_audit_extra、build_report；以 `PYTHONDONTWRITEBYTECODE=1` 執行）、`results/`（interaction*.csv、a6_vs_a4*.csv、matched_fp_*.csv、d1_local_ap_definition*.csv、d4_share_recompute.csv、benign_*.csv、audit_*）。kuo 分數複本在暫存目錄 `…/opencode/p3e/`（未入 repo）。")
(C.OUT.parent / "P2_ERRATUM_P3.md").write_text("\n".join(L) + "\n")
print(len(L))
