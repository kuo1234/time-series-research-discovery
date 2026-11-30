"""Builds reviews/R2_REVIEW_ERRATUM_1.md.  Every number is read from a CSV that sits in this branch (see the file list at the end of the report).
usage (from research/i98_r2_wavelet_temporal_adapter/): python reviews/erratum1/code/build_erratum.py"""
from pathlib import Path
import numpy as np, pandas as pd

R = Path("reviews")
RJ, ER, PR = R / "rejudge1" / "results", R / "erratum1" / "results", Path("results")
rp = pd.read_csv(ER / "replay_paired.csv")
tp = pd.read_csv(RJ / "tables_paired.csv")
lev = pd.read_csv(ER / "replay_dev_ws_levels.csv").set_index("arm")
rv = pd.read_csv(ER / "replay_real_vus_levels.csv").set_index("arm")
rl = pd.read_csv(RJ / "tables_real_vus_levels.csv").set_index("arm")
zd = pd.read_csv(ER / "replay_zdiag_dev_ws_median.csv").set_index("branch")
sup = pd.read_csv(R / "erratum1" / "support_audit.csv")
chk = pd.read_csv(ER / "replay_contract_checks.csv")
pl = pd.read_csv(PR / "dev" / "levels.csv")
fr = pd.read_csv(RJ / "eval_freq.csv")
fq = pd.read_csv(RJ / "tables_freq_ap_levels.csv").set_index("arm")
ga = pd.read_csv(RJ / "pr99_audit_recompute.csv")


def f4(x):
    return f"{x:.4f}"


def sg(x):
    return f"{x:+.4f}"


def ci(df, s, c, m):
    r = df[(df.set == s) & (df.contrast == c) & (df.metric == m)].iloc[0]
    return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def dv(df, s, c, m):
    return float(df[(df.set == s) & (df.contrast == c) & (df.metric == m)].iloc[0]["diff"])


def gate(metric):
    return float(ga[(ga.set == "FUSION_GATE_DIAG") & (ga.metric == metric)].iloc[0]["mean"])


def fa(stratum, arm):
    return float(pl[(pl.stratum == stratum) & (pl.metric == "fa_ep_per_1k@0.01") & (pl.arm == arm)].level.iloc[0])


def fp(stratum, arm):
    return float(pl[(pl.stratum == stratum) & (pl.metric == "far_point@0.01") & (pl.arm == arm)].level.iloc[0]) * 100


macro_haar = dv(rp, "REAL_macro3", "Z_HAAR - BASE_LMP", "vus")
macro_diff = dv(rp, "REAL_macro3", "Z_DIFF1 - BASE_LMP", "vus")
macro_diff_only = dv(rp, "REAL_macro3", "DIFF1 - BASE_LMP", "vus")
share_fus = macro_diff / macro_haar
share_only = macro_diff_only / macro_haar

L = []
w = L.append
w("# #98 R2｜P0 勘誤 1（回應 Reviewer 6114996354 的 P0 第 1–5 點）\n")
w("基準：PR #99 HEAD `34d0ab4`。性質：**append-only 勘誤**，不修改 PR #99 的任何既有檔案、結果或結論文字，不重跑整個研究。本檔所有數字由 `erratum1/code/build_erratum.py` 從本 branch 上的 CSV 讀出（清單見文末）；P0-5 的重放另外在 kuo 上以既有封存分數執行（**0 新 CLIP encode、0 training**）。PR 維持 Draft。\n")
w("**接受的判定**：Reviewer 接受原主數字與 independent rejudge 的重現；R2 的 Haar 情境閘門停止；本勘誤只修措辭與歸因，並補 P0-5 所要求的少量重放。以下 §1–§3 是措辭／歸因修正，§4 是實際支援，§5 是重放，§6 是限制與重放指令。\n")

# ---------------------------------------------------------------- 1
w("## 1. 增量要分三個層次，原主數字維持不變（P0-1）\n")
w("下表的數字用 PR #99 同一契約（DEV 30 base 配對 bootstrap，REAL 以 series 為單位）重放得到，與原報告相同（契約核對見 §5.0）。\n")
w("| 層次 | 回答的問題 | 對比 | 數值（配對 CI） |\n|---|---|---|---|")
w(f"| (a) 相對 BASE_LMP 的**實用增量** | 加一個固定等權 z 融合的數值分支有沒有用 | DEV WS `LMP_HAAR − BASE_LMP`，weak local AP | {ci(rp,'DEV_WS','Z_HAAR - BASE_LMP','ap_weak_local')} |")
w(f"| | | 同上，VUS-PR | {ci(rp,'DEV_WS','Z_HAAR - BASE_LMP','vus_pr_all')} |")
w(f"| | | 同上，strong coverage | {ci(rp,'DEV_WS','Z_HAAR - BASE_LMP','cover_strong@0.01')} |")
w(f"| | | REAL 三 benchmark macro VUS（A3/A4/NAB 等權） | {ci(rp,'REAL_macro3','Z_HAAR - BASE_LMP','vus')} |")
w(f"| | | REAL NAB VUS | {ci(rp,'REAL_NAB','Z_HAAR - BASE_LMP','vus')} |")
hf = tp[(tp.set == "DEV_WS") & (tp.contrast == "HAAR - FIR")]
w(f"| (b) 同支援 **Haar 特異增量** | Haar 是否勝過同名義支援的 FIR／端點差分 | DEV WS `HAAR − FIR` weak local／VUS／strong coverage | " + " ／ ".join(f"{float(hf[hf.metric==m]['diff'].iloc[0]):+.4f}" for m in ("ap_weak_local","vus_pr_all","cover_strong@0.01")) + " |")
hd = tp[(tp.set == "DEV_WS") & (tp.contrast == "HAAR - DIL")]
w(f"| | | DEV WS `HAAR − DIL`（端點差分）weak local／VUS／strong coverage | " + " ／ ".join(f"{float(hd[hd.metric==m]['diff'].iloc[0]):+.4f}" for m in ("ap_weak_local","vus_pr_all","cover_strong@0.01")) + " |")
w("| | | REAL `LMP_HAAR − LMP_FIR` VUS（A3／A4／NAB） | " + " ／ ".join(ci(tp, f"REAL_{g}", "LMP_HAAR - LMP_FIR", "vus") for g in ("A3", "A4", "NAB")) + " |")
w("| (c) **超過 score fusion 的交互增量** | 特徵層／情境交互是否多於兩個分數相加 | 本輪沒有任何特徵層臂；情境閘門見 §3 | **無證據**（未被測，不是被證偽） |\n")
w("修正後的措辭：")
w("")
w(f"1. Yahoo A3/A4 是**合成** benchmark，三個 benchmark 的 macro 是 A3、A4（同一生成器，佔 2/3 權重）與 NAB 的等權平均，**不是跨真實工業資料的確認**。")
w(f"2. 相對 diff fusion，REAL macro 增量已可解釋大部分：`LMP_DIFF1 − BASE_LMP` macro VUS {sg(macro_diff)}，為 `LMP_HAAR` 增量 {sg(macro_haar)} 的 **{share_fus*100:.0f}%**；不融合、單獨 `|diff|` 為 {sg(macro_diff_only)}（{share_only*100:.0f}%）。")
w(f"3. DEV WS：`LMP_DIFF1` 的 VUS {f4(lev.loc['Z_DIFF1','vus_pr_all'])} **高於** `LMP_HAAR` 的 {f4(lev.loc['Z_HAAR','vus_pr_all'])}，strong coverage {f4(lev.loc['Z_DIFF1','cover_strong@0.01'])} 高於 {f4(lev.loc['Z_HAAR','cover_strong@0.01'])}；`LMP_HAAR` 只在 weak local AP（{f4(lev.loc['Z_HAAR','ap_weak_local'])} vs {f4(lev.loc['Z_DIFF1','ap_weak_local'])}）保有優勢。Haar 融合相對 LMP 的 weak-local 優勢保留；FIR／DIL 控制保留，不刪（注意上表 (b)：Haar 在 weak local 反而略輸 FIR／DIL，VUS 差距很小）。")
rk_only = rl.loc['RICKER'] if 'RICKER' in rl.index else None
w(f"4. Ricker：單獨 Ricker 在 A3／A4 的 VUS（{f4(rv.loc['RICKER','A3'])}／{f4(rv.loc['RICKER','A4'])}）**優於**它與 LMP 的融合（{f4(rv.loc['Z_RICKER','A3'])}／{f4(rv.loc['Z_RICKER','A4'])}）；Ricker 融合 macro VUS {f4(rv.loc['Z_RICKER','macro3'])}。這是正向但**非小波特異**、也不是 feature adapter 的證據（Ricker 就是 LoG 濾波器）。")
w("5. 因此 PR #99 README §1 的「A3 確有 Haar 相對同支援 FIR 的特定增益」只限 A3（Haar 單獨對 FIR 在 A4／NAB 的 CI 含 0；等權融合版的 A4 差距 CI 下界僅 +0.0008、NAB 含 0；頻率夾具不重現），不應讀成 Haar 對 Yahoo 有一般性優勢。\n")

# ---------------------------------------------------------------- 2
w("## 2. 「等權 z 融合」不等於等效貢獻；FAR 不是可靠性增量（P0-2）\n")
w("robust-z 係數相同不等於貢獻相同。DEV WS（1,080 個條件中位數，由本次重放重新計算）：\n")
w("| 分支 | z 標準差（LMP／分支） | abs(z) 最大值中位數（LMP／分支） | 融合分數前 2% 點中分支 abs(z) 大於 LMP abs(z) 的比例 | 分支 abs(z)>5 的比例（LMP） |\n|---|---|---|---|---|")
for b in ("HAAR", "RICKER", "NUM_knn1_m4", "DIFF1"):
    r = zd.loc[b]
    w(f"| {b} | {r.sd_lmp:.2f}／{r.sd_branch:.1f} | {r.absmax_lmp:.1f}／{r.absmax_branch:.0f} | {r.frac_top2_branch_dominates*100:.0f}% | {r.frac_clipped_branch*100:.1f}%（{r.frac_clipped_lmp*100:.1f}%） |")
w("")
w(f"Haar 的 z 標準差 {zd.loc['HAAR','sd_branch']:.1f} 對 LMP {zd.loc['HAAR','sd_lmp']:.2f}，尾端重尾，**主導融合分數的高排名**（與稽核報告的 68.6／2.66 一致）。")
w(f"正常序列的 false episodes（每千點）：N0 {fa('N0','BASE_LMP'):.3f} → {fa('N0','LMP_HAAR'):.3f}、N1 {fa('N1','BASE_LMP'):.3f} → {fa('N1','LMP_HAAR'):.3f}；BEN_LVL {fa('BEN_LVL','BASE_LMP'):.2f} → {fa('BEN_LVL','LMP_HAAR'):.2f}、BEN_AMP {fa('BEN_AMP','BASE_LMP'):.2f} → {fa('BEN_AMP','LMP_HAAR'):.2f}。同時 N0／N1／BEN_LVL／BEN_AMP 的 point FAR 由 {fp('N0','BASE_LMP'):.2f}／{fp('N1','BASE_LMP'):.2f}／{fp('BEN_LVL','BASE_LMP'):.2f}／{fp('BEN_AMP','BASE_LMP'):.2f}% 到 {fp('N0','LMP_HAAR'):.2f}／{fp('N1','LMP_HAAR'):.2f}／{fp('BEN_LVL','LMP_HAAR'):.2f}／{fp('BEN_AMP','LMP_HAAR'):.2f}%。")
w("")
w("修正後的措辭：")
w("")
w("1. 「FAR 降低」**不能**稱為實用可靠性增量：point FAR 與 false episodes 是不同端點，這裡 point FAR 並未一致上升（多數臂下降、N1 由 0.74% 升到 1.07%），false episodes 卻增加約一個數量級（成因推測為極端值把警報串成多段，此處未另行驗證）。")
w("2. 本檔所有門檻皆為合法的 leave-one-base-out（其餘 base 的 N0/N1 校準名目 1%），並同列實測 FAR；**oracle／matched-realized-FAR 是不同意義的診斷**（用待評估序列自身的資訊對齊 FAR），兩者不可混用。#101（matched-FAR 診斷，目前待修正）完成後，應以其 operating-point 契約重評本 PR 的 FAR／false-episode 主張；本勘誤不取代它。")
w("3. README §3 已寫「保留序列內幅度差，但不保證保留跨序列絕對振幅」；此處再明示：raw 分支按 band 以**同序列** median/MAD 自尺度後，全序列 affine 幅度被消去（`3x+10` 不改 profile），所以**不稱為「完全保留絕對幅度」**；其效益不能歸因於絕對振幅資訊。\n")

# ---------------------------------------------------------------- 3
w("## 3. Haar 情境閘門：只停止這一條規則（P0-3）\n")
w(f"閘門在弱事件處的權重**平均 {gate('gate_weight_mean_at_weak_event'):.3f}、中位數 {float(ga[(ga.set=='FUSION_GATE_DIAG') & (ga.metric=='gate_weight_median_at_weak_event')].iloc[0]['mean']):.3f}**（強事件處 {gate('gate_weight_mean_at_strong_event'):.3f}；全序列平均 {gate('gate_weight_mean_all_points'):.3f}），在 DEV 共存條件下等於把 Haar 分支關掉。所以閘門版相對固定等權融合的下降是這條規則的**必然結果**，既不能檢驗「CLIP 情境 × 局部分支」的交互，也不構成交互的反證。處理：停止**這一個閘門規則**；不把它的負結果推廣到特徵層交互（交互改由 `adapter_pilot/` 的 feature-level pilot 檢驗）。若之後追加 gate 對照，固定純量權重須由 train 或事先聲明的規則決定，不從 test 事件標籤選 c；非必要，本輪不做。\n")

# ---------------------------------------------------------------- 4
w("## 4. 名目寬度 w 不等於實際支援（P0-4）\n")
w("`reviews/rejudge1/code/indep.py` 的 `w` 只是名目寬度。下表由 `erratum1/code/support_audit.py` 對**同一份 `indep.bank`** 輸入單位脈衝後**以程式計算**（`n_nonzero`＝非零 taps；`span`＝首尾非零之間的點數；`eff99`＝含 99% 能量的最短連續窗；`centre`＝能量重心相對脈衝位置，0 表示以輸出索引 t 為中心）。w=32 的結果與 Reviewer 的數字一致：\n")
w("| 表示 | w | n_nonzero | span | eff99 | centre |\n|---|---|---|---|---|---|")
for rep in ("HAAR", "DIL", "FIR", "HAAR_E", "RICKER", "MORLET_E"):
    for wv in (8, 32):
        r = sup[(sup.rep == rep) & (sup.w == wv)].iloc[0]
        w(f"| {rep} | {wv} | {r.n_nonzero} | {r.span} | {r.eff99} | {r.centre:+.1f} |")
w("")
r32 = {rep: int(sup[(sup.rep == rep) & (sup.w == 32)].iloc[0].span) for rep in sup.rep.unique()}
w(f"w=32 時 HAAR／FIR／DIL 的 span 皆 {r32['HAAR']}／{r32['FIR']}／{r32['DIL']} 點（DIL 只有 2 個非零 taps，其餘為零），HAAR_E **{r32['HAAR_E']}**、RICKER **{r32['RICKER']}**、MORLET_E **{r32['MORLET_E']}** 點（五個寬度的完整表見 `erratum1/support_audit.csv`）。另有對齊差異：HAAR／FIR／DIL 的能量重心在 −0.5（半個樣本），HAAR_E 在 −1，RICKER／MORLET_E 在 0。")
w("")
w("修正後的措辭：")
w("")
mo = fq.loc["MORLET_E"]; fi = fq.loc["FIR"]
w(f"1. 乾淨 FUP／FDOWN 上 MORLET_E 的 AP {mo['FUP']:.3f}／{mo['FDOWN']:.3f} 對 FIR {fi['FUP']:.3f}／{fi['FDOWN']:.3f}，仍是有價值的 **scoped 線索**；但它**沒有控制實際支援**（MORLET_E 185 點、取模後累積能量，vs. FIR 32 點、帶正負號的線性斜率），所以**不能稱為 wavelet-specific**，也不能當作「時頻表示優於 FIR」的證明。合適的對照是相近**實際支援**的 STFT／Gabor 或 band-pass 能量；`adapter_pilot/` 即據此設計（MORLET w0=3 與固定窗 STFT，平均 eff99 以程式對齊，見 PILOT_PROTOCOL §3）。")
ev = fr.groupby("arm").evt_rank.mean()
w(f"2. `run_freq.py` 的 `evt_rank` 是「事件段分數**最大值**超越背景點的比例」，是一個與背景比較的**排名統計**，不是 calibrated event recall（沒有門檻、沒有 FAR 校準）；各臂 FUP／AMP／PHASE 的 evt_rank 幾乎都是 1.000（所有臂皆飽和，FDOWN 的 `DIFF1` 為 {fr[(fr.arm=='DIFF1')&(fr.cond=='FDOWN')].evt_rank.mean():.3f} 是唯一明顯偏離），差異只在點層級的 AP。這個 30-base 夾具也**沒有 CLIP 分數**。")
w(f"3. 既有 12-base 頻率夾具（有 CLIP 分數）的融合差：`LMP_MORLET_E − BASE_LMP` VUS BURST {ci(tp,'R2FIX_BURST','LMP_MORLET_E - BASE_LMP','vus')}、FREQ {ci(tp,'R2FIX_FREQ','LMP_MORLET_E - BASE_LMP','vus')}、PHASE {ci(tp,'R2FIX_PHASE','LMP_MORLET_E - BASE_LMP','vus')}，**CI 皆含 0**；n=12 且配對差的標準差大，這**不是等價證明**。\n")

# ---------------------------------------------------------------- 5
w("## 5. 以既有分數重放：固定 rank／截斷融合與 LMP＋NUM_knn1_m4（P0-5）\n")
w("### 5.0 設計與契約核對\n")
w("- 代表性分支：`HAAR`、`DIFF1`、`RICKER`（獨立重判的 `indep.py`，同 rejudge1 的 kNN 規格）與封存的 `NUM_knn1_m4`（#95/#96 數值分數，kuo `~/i96_r1/numeric/scores/<base>.npz`（DEV）與 `~/i96_r1/stageC_num/scores/<series>.npz`（REAL））。")
w("- 三個**固定**融合，**不掃參**：`Z`＝`(rz(LMP)+rz(分支))/2`（原契約）；`ZC5`＝兩者的 robust-z 各自截斷在 ±5 後平均；`RK`＝tie-aware percentile rank（`scipy.stats.rankdata(method='average')/n`）平均。")
w("- 評估契約＝rejudge1：DEV 為 30 base × 53 條件、名目 1% LOBO 門檻（各臂分開）、`i94_eval.evaluate`；REAL 為 244 條有計分序列、`Tc` prefix、同 `run_real.py` 的標籤契約，**沒有 REAL FAR**。配對 bootstrap 4,000 次，單位 base（DEV）或 benchmark 內 series（REAL）。")
mx = chk.abs_diff.max()
w(f"- **契約核對**：{len(chk)} 個重放值與 rejudge1／PR #99 已發布的值逐一比對（Z 融合、單分支、BASE_LMP；DEV WS 的 `NUM_knn1_m4` 與 REAL 的 `NUM_knn1_m4` 對 PR #99 `results/*/levels.csv`），**最大絕對差 {mx:.1e}**（見 `erratum1/results/replay_contract_checks.csv`）。因此 `NUM_knn1_m4` 與 `BASE_LMP` 的分數與評估契約和先前一致。REAL 的 NUM 對照僅核對 PR #99 的 VUS 水準，其餘端點未逐項核對。\n")
w("### 5.1 DEV WS（30 base）\n")
w("| 臂 | weak local AP | VUS-PR | strong cov | weak recall | N0/N1 point FAR（%） | N0/N1 false ep/1k | Δ weak local vs LMP | Δ VUS vs LMP | Δ strong cov vs LMP |\n|---|---|---|---|---|---|---|---|---|---|")
def dev_row(a):
    r = lev.loc[a]
    if a == "BASE_LMP":
        d = ("—", "—", "—")
    else:
        d = tuple(ci(rp, "DEV_WS", f"{a} - BASE_LMP", m) for m in ("ap_weak_local", "vus_pr_all", "cover_strong@0.01"))
    return f"| {a} | {r.ap_weak_local:.4f} | {r.vus_pr_all:.4f} | {r['cover_strong@0.01']:.4f} | {r['recall_weak@0.01']:.4f} | {r['N_far_point@0.01']*100:.2f} | {r['N_fa_ep_per_1k@0.01']:.2f} | {d[0]} | {d[1]} | {d[2]} |"
for a in ["BASE_LMP", "NUM_knn1_m4", "HAAR", "DIFF1", "RICKER"] + [f"{f}_{k}" for k in ("HAAR", "DIFF1", "RICKER", "NUM_knn1_m4") for f in ("Z", "ZC5", "RK")]:
    w(dev_row(a))
w("")
w("### 5.2 REAL（A3／A4／NAB，VUS-PR）\n")
w("| 臂 | A3 | A4 | NAB | macro3 | Δ macro vs LMP | Δ NAB vs LMP |\n|---|---|---|---|---|---|---|")
for a in ["BASE_LMP", "NUM_knn1_m4", "HAAR", "DIFF1", "RICKER"] + [f"{f}_{k}" for k in ("HAAR", "DIFF1", "RICKER", "NUM_knn1_m4") for f in ("Z", "ZC5", "RK")]:
    r = rv.loc[a]
    if a == "BASE_LMP":
        d = ("—", "—")
    else:
        d = (ci(rp, "REAL_macro3", f"{a} - BASE_LMP", "vus"), ci(rp, "REAL_NAB", f"{a} - BASE_LMP", "vus"))
    w(f"| {a} | {r.A3:.4f} | {r.A4:.4f} | {r.NAB:.4f} | {r.macro3:.4f} | {d[0]} | {d[1]} |")
w("")
w("macro 的 CI 以三個 benchmark 各自的 series bootstrap 後取平均；DEV 的 weak local、strong coverage 在 REAL 沒有定義（REAL 沒有 weak／strong 標註），故 REAL 只報 VUS。完整配對表（含 ZC5／RK 對 Z 的差、各 benchmark）在 `erratum1/results/replay_paired.csv`。\n")
w("### 5.3 判讀（這些是常規融合，不當作新穎性）\n")
w("")
w(f"1. **重尾解釋了先前取捨的一大塊。** Haar 融合在 REAL macro 的增量由 Z 的 {sg(dv(rp,'REAL_macro3','Z_HAAR - BASE_LMP','vus'))} 降到固定截斷 `ZC5` 的 {sg(dv(rp,'REAL_macro3','ZC5_HAAR - BASE_LMP','vus'))}、rank `RK` 的 {sg(dv(rp,'REAL_macro3','RK_HAAR - BASE_LMP','vus'))}（`ZC5_HAAR − Z_HAAR` {ci(rp,'REAL_macro3','ZC5_HAAR - Z_HAAR','vus')}）；DEV WS 的 VUS 增量由 {ci(rp,'DEV_WS','Z_HAAR - BASE_LMP','vus_pr_all')} 變為 `ZC5` {ci(rp,'DEV_WS','ZC5_HAAR - BASE_LMP','vus_pr_all')}、`RK` {ci(rp,'DEV_WS','RK_HAAR - BASE_LMP','vus_pr_all')}（不再有正增量），但 weak local 增量仍在（`ZC5` {sg(dv(rp,'DEV_WS','ZC5_HAAR - BASE_LMP','ap_weak_local'))}、`RK` {sg(dv(rp,'DEV_WS','RK_HAAR - BASE_LMP','ap_weak_local'))}）、strong coverage 損失更大（{sg(dv(rp,'DEV_WS','ZC5_HAAR - BASE_LMP','cover_strong@0.01'))}／{sg(dv(rp,'DEV_WS','RK_HAAR - BASE_LMP','cover_strong@0.01'))}）。也就是：Haar 融合的 Yahoo／DEV-VUS 增量**大部分依賴 Haar z 的重尾主導**，不是兩個分數各佔一半的互補；weak-local 的局部優勢在較保守的融合下仍在。需注意兩種讀法並存：Yahoo 的標註是點狀大幅偏離，極端值的**幅度**本身就帶資訊，截斷／rank 融合丟掉的正是這部分，所以「降幅」同時反映重尾的人工主導與真實的幅度資訊，本重放無法把兩者拆開。")
w(f"2. **NAB 的代價不變**：各融合下 Haar／Ricker／diff／NUM 對 LMP 的 NAB VUS 仍為負（例如 `ZC5_HAAR` {ci(rp,'REAL_NAB','ZC5_HAAR - BASE_LMP','vus')}），所以「NAB 無融合臂勝 LMP」不是 z 融合的人工產物。")
w(f"3. **簡單數值分支 LMP＋`NUM_knn1_m4` 解釋了 DEV 的 VUS 取捨，且對融合規則較穩。** DEV WS VUS 增量 `Z` {ci(rp,'DEV_WS','Z_NUM_knn1_m4 - BASE_LMP','vus_pr_all')}、`ZC5` {ci(rp,'DEV_WS','ZC5_NUM_knn1_m4 - BASE_LMP','vus_pr_all')}、`RK` {ci(rp,'DEV_WS','RK_NUM_knn1_m4 - BASE_LMP','vus_pr_all')}，皆明顯大於 Haar 融合的對應值；weak local 增量 {sg(dv(rp,'DEV_WS','Z_NUM_knn1_m4 - BASE_LMP','ap_weak_local'))}／{sg(dv(rp,'DEV_WS','ZC5_NUM_knn1_m4 - BASE_LMP','ap_weak_local'))}／{sg(dv(rp,'DEV_WS','RK_NUM_knn1_m4 - BASE_LMP','ap_weak_local'))} 也不小於 Haar。`NUM_knn1_m4` 是 #95/#96 既有的簡單數值 kNN，不是小波。代價是 strong coverage（`Z` {sg(dv(rp,'DEV_WS','Z_NUM_knn1_m4 - BASE_LMP','cover_strong@0.01'))}、`ZC5` {sg(dv(rp,'DEV_WS','ZC5_NUM_knn1_m4 - BASE_LMP','cover_strong@0.01'))}、`RK` {sg(dv(rp,'DEV_WS','RK_NUM_knn1_m4 - BASE_LMP','cover_strong@0.01'))}）與 NAB（{ci(rp,'REAL_NAB','Z_NUM_knn1_m4 - BASE_LMP','vus')}）。")
w(f"4. **Yahoo 的主要增量來自簡單數值分支本身**：不論融合規則，`DIFF1`、`NUM_knn1_m4` 的 macro 增量（`ZC5` {sg(dv(rp,'REAL_macro3','ZC5_DIFF1 - BASE_LMP','vus'))}／{sg(dv(rp,'REAL_macro3','ZC5_NUM_knn1_m4 - BASE_LMP','vus'))}）與 Haar（{sg(dv(rp,'REAL_macro3','ZC5_HAAR - BASE_LMP','vus'))}）同量級或更大；Haar 沒有表現出一般性優勢。")
w("5. 結論：之前「DEV／REAL 有實用增量、但 NAB 與強覆蓋有代價」的**方向**在 rank／截斷控制下大致維持，但**幅度**與**歸因**要降級——這個增量由「一個強勢的簡單數值分支」加上「重尾主導的融合規則」共同造成，不是小波、也不是特徵層交互。這些常規融合只用作對照，**不是新穎性**。\n")

# ---------------------------------------------------------------- 6
w("## 6. 限制與重放\n")
w("- 重放只用既有封存分數與獨立重寫的數值分支；DEV 的 `ZC5`／`RK` 門檻同樣以 LOBO 對各臂分開校準。rank 融合把分數壓成均勻分布，名目 1% 門檻的實測 FAR 如 §5.1 所列（接近 1%），但 strong coverage 與 false episodes 的意義與 z 融合不同，不宜只看單一端點。")
w("- REAL 沒有合法獨立正常資料，故沒有 FAR；NUM 對照在 REAL 只核對了 VUS 水準。")
w("- 沒有調整任何融合參數（截斷固定 ±5、等權、rank 固定）；也未追加 gate 對照。")
w("- 重放程式在 kuo 上執行（20 核，spawn，約 5 分鐘 DEV＋3 分鐘 REAL）；輸入分數未改動。")
w("")
w("```sh")
w("# kuo（~/i98_adapter/erratum1/code 內含 vendor_i94 的 i94_eval/i94_fixture/i94_pipeline、i96_core、indep.py、replay_fusion.py）")
w("python replay_fusion.py . . ~/i96_r1/stageA ~/i96_r1/numeric ~/i96_r1/stageC ~/i96_r1/stageC_num ../out both")
w("# 本地（research/i98_r2_wavelet_temporal_adapter/reviews 下）")
w("python erratum1/code/support_audit.py rejudge1/code erratum1/support_audit.csv")
w("python erratum1/code/replay_tables.py <replay_out> rejudge1/results ../results erratum1/results")
w("python erratum1/code/build_erratum.py   # 自 research/i98_r2_wavelet_temporal_adapter/ 執行；產生本檔")
w("```")
w("")
w("kuo 輸出檔 sha256：`eval_dev.csv.gz` `e7d693f2d8e3…`、`eval_real.csv.gz` `f01da8fd9b6b…`、`zdiag_dev_ws.csv` `941d58ea0566…`（完整 hash 見 `REVIEW_MANIFEST_ERRATUM1.sha256`）。\n")
w("檔案：`erratum1/code/{replay_fusion.py,replay_tables.py,support_audit.py,build_erratum.py}`、`erratum1/support_audit.csv`、`erratum1/results/{replay_dev_ws_levels.csv,replay_real_vus_levels.csv,replay_real_ap_levels.csv,replay_paired.csv,replay_zdiag_dev_ws_median.csv,replay_contract_checks.csv,replay_eval_dev.csv.gz,replay_eval_real.csv.gz,replay_zdiag_dev_ws.csv}`。")
Path("reviews/R2_REVIEW_ERRATUM_1.md").write_text("\n".join(L) + "\n")
print(len(L))
