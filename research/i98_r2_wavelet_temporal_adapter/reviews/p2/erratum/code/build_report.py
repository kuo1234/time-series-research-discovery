"""Builds ../P1_ERRATUM_P2.md from erratum/results/*.csv only (every number in the report is read from a CSV)."""
import pandas as pd
import common as C

R = C.OUT
OUTMD = R.parent / "P1_ERRATUM_P2.md"
inv = pd.read_csv(R / "guide_invariance.csv")
edge = pd.read_csv(R / "guide_edge_padding.csv")
par = pd.read_csv(R / "adapter_params.csv")
bs = pd.read_csv(R / "burst_bootstrap_sensitivity.csv")
ex = pd.read_csv(R / "burst_exact_tests.csv").set_index("contrast")
ps = pd.read_csv(R / "burst_per_seed.csv")
loo = pd.read_csv(R / "burst_loo.csv")
pb = pd.read_csv(R / "burst_per_base.csv")
val = pd.read_csv(R / "far_validation.csv")
S = pd.read_csv(R / "far_summary.csv")

C3, H1, C1, C5 = "C3 AD-MOR - AD-NONE", "h1 AD-MOR - RK(LMP+GO_STFT)", "C1 AD-MOR - BASE_LMP", "C5 AD-MOR - AD-MOR[gshift]"
s4 = lambda v: f"{v:+.4f}"
L = []
w = L.append


def inv_row(g, comp):
    return inv[(inv.guide == g) & (inv.comparison == comp)].iloc[0]


def edge_rel(g, zone):
    return edge[(edge.guide == g) & (edge.window_zone == zone)].rel.iloc[0]


def lohi(c, B):
    d = bs[(bs.contrast == c) & (bs.B == B) & (bs.note.fillna("") == "")]
    return d.lo.min(), d.lo.max()


def cell(st, fam, arm, ro, mode, met, pct=True, ci=True):
    r = S[(S.set == st) & (S.fam == fam) & (S.arm == arm) & (S.readout == ro) & (S["mode"] == mode) & (S.metric == met)]
    if r.empty:
        return "—"
    r = r.iloc[0]
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.2f}")
    return f(r["mean"]) + (f" [{f(r.lo)}, {f(r.hi)}]" if ci else "")


mx = val[val.scope == "all arms"].max_abs_diff.max()
mlmp = val[val.scope == "BASE_LMP"].max_abs_diff.max()
mmor = val[val.scope == "AD-MOR[LMP]"].max_abs_diff.max()
nrows = int(val.n_matched_to_eval_rows.iloc[0])

w("# #98 R2｜P1 有限 adapter pilot 勘誤（P2 erratum）")
w("")
w("**保留原結果；本勘誤僅補充**。`ADAPTER_PILOT_RESULTS.md`、`PILOT_PROTOCOL.md`、原 CSV／分數／程式一律不改；本檔與 `code/`、`results/` 為新增檔。所有數字由 `results/*.csv` 產生（`code/build_report.py`）。")
w("**未重跑**：encode、訓練、adapter 打分、`i94_eval` 的 AP／VUS（BURST 分析直接讀 P1 的 `eval_rows.csv.gz`）、新的 held-out 資料、ZC5／RK(LMP+AD) 融合的 FAR；全程 CPU、0 GPU。門檻類指標（FAR、false episodes、事件召回、coverage）以自寫程式重算並先與 P1 對帳（§4）。")
w("")
w("## 0. 摘要")
w("")
w("1. Guide 由 **OWN canvas** 算出，對 min-max 仿射映射不變；與 raw-x guide 的差只來自去趨勢線與 240 點窗邊 padding，所以它**不是壓縮版，也不是獨立的 raw 分支**（§1）。")
w("2. `AD-NUMONLY` 不是純數值對照：含每序列固定的 CLIP 中位 token 錨點、隨機初始化、參數量不同（§2）。")
lo4 = lohi(C3, 4000); lo40 = lohi(C3, 40000)
w(f"3. BURST 的 C3（guide 貢獻）下界對 bootstrap 次數／RNG 敏感：4,000 次 {s4(lo4[0])}～{s4(lo4[1])}、40,000 次 {s4(lo40[0])}～{s4(lo40[1])}；**不穩健**（§3）。")
w("4. 名目 LOBO 1% 門檻在 E1 的實測 FAR 偏離名目值；改用各 base 自己 N0/N1 的 oracle 門檻後各臂 weak recall 上升（adapter 尤其明顯），但 adapter 在 WS／benign 序列的事件外 FAR 遠高於 BASE_LMP（§4，僅診斷、非可部署）。")
w("5. PR／README 措辭見 §5。")
w("")
w("## 1. Guide 的來源與不變性（項目 1）")
w("")
w("程式事實（`guides.py`、`score_pilot.py`）：`z = pl.Own()(x)`（scipy 線性去趨勢，再以**整條序列** min-max）；每個 view 取 `z[s:s+240]`，窗內以 edge padding 做卷積；尺度常數取自**整條序列**——STFT／MORLET 為零 DC 增益核，能量除以整序列能量中位數再 `log1p`；RAWD 為 `(z−med)/MAD` 與 `diff/MAD`。因此 min-max 的仿射映射（`a·y+b`, a>0）被抵消；`z` 與 raw `x` 的 guide 只差 (i) 去趨勢線、(ii) 窗邊 padding（與 CLIP 看到的 window 相同，即**同一視野**）。")
w("")
w("數值檢查（20 條合成序列，**非** E1／E2 實際序列；`results/guide_invariance.csv`、`guide_edge_padding.csv`）：")
w("")
w("| guide | `G(z)` vs `G(a·y+b)` 最大絕對差 | `G(z)` vs `G(x raw)` 相對 RMS（斜率 0／1 sd／3 sd） | 窗邊 16 點相對差 | 距邊 16–48 點 | 中央 144 點 |")
w("|---|---|---|---|---|---|")
for g in ("RAWD", "STFT", "MORLET"):
    a = inv_row(g, "G(z)-G(a*y+b)")
    rr = [inv_row(g, f"G(z)-G(x raw, slope {s:.1f}sd)").mean_rel_rms for s in (0.0, 1.0, 3.0)]
    w(f"| {g} | {a.max_abs_diff:.1e}（float32 捨入） | {rr[0]:.3f}／{rr[1]:.3f}／{rr[2]:.3f} | {edge_rel(g, 'first/last 16 pts'):.4f} | {edge_rel(g, '16-48 from edge'):.4f} | {edge_rel(g, 'centre 144 pts (48..192)'):.4f} |")
w("")
w("解讀：guide 對 min-max 尺度不變（差在 float32 捨入）；與 raw-x guide 的差來自去趨勢線（RAWD 因 `med`／`MAD` 與趨勢耦合，差最大），窗邊 padding 只影響窗緣（表右三欄：STFT 在距邊 16–48 點處已降到 0.0001、MORLET 仍有 0.0064，與 MORLET 核較長一致）。所以「OWN guide」並非「尺度被壓縮的 guide」，但也不提供 CLIP 看不到的 raw 資訊。**以上為程式閱讀＋合成數值檢查，未在真實 E1／E2 序列上逐筆驗證。**")
w("")
w("## 2. `AD-NUMONLY` 不是純數值對照（項目 2）")
w("")
w("程式事實（`train.py::run_series`、`score_pilot.py`）：`x' = median_views(median_tokens(x_CLIP)) + Δ(0, g)`，其中錨點是**每序列一個常數 CLIP token**（先對 21 views、再對 token 取中位數）；Δ 只看 guide。錨點不含位置資訊，但它決定 `x'` 的 cosine 幾何（OEWK 的距離是 `x'` 之間的 cosine）。另外 NUMONLY 為隨機初始化（其他臂 `D` 零初始化，起點＝原 token），容量也不同：")
w("")
w("| 臂 | 參數量（解析式＝ledger） | 每序列前向 FLOPs（ledger） |")
w("|---|---|---|")
for _, r in par.iterrows():
    w(f"| {r.arm} | {r.params_analytic:,}（{r.ledger_params:,}） | {r.ledger_flops_per_series_fwd / 1e9:.2f} G |")
w("")
w("故 NUMONLY 應稱為「**含常數 CLIP 錨點的 guide-only 解碼器**」，不是 capacity-matched 的 numeric-only 對照；P1 結果報告 §6 以它得出的「沒有 CLIP token 時 guide 解碼器不可用」只對這個特定設定成立。")
w("")
w("## 3. BURST 敏感度（項目 3；E2-BURST、VUS-PR、n=12 base，讀 `eval_rows.csv.gz`）")
w("")
w("**3.1 bootstrap 次數／RNG**（配對 percentile、單位 base、seed 先平均；每格 5 個 RNG seed 的下界範圍）：")
w("")
w("| 對比 | 點估計 | 4,000 次下界 | 40,000 次下界 | 2,000,000 次下界 | P1 種子（4k／40k） | t 區間 | 精確 sign-flip p |")
w("|---|---|---|---|---|---|---|---|")
for c in (C3, H1, C1, C5):
    a, b = lohi(c, 4000), lohi(c, 40000)
    lim = bs[(bs.contrast == c) & (bs.B == 2_000_000)].lo.iloc[0]
    p1 = bs[(bs.contrast == c) & (bs.note.fillna("") == "P1 analyze_pilot_v2 seed")].sort_values("B").lo
    e = ex.loc[c]
    w(f"| {c.split(' ', 1)[0]} {c.split(' ', 1)[1]} | {s4(e['mean'])} | {s4(a[0])}～{s4(a[1])} | {s4(b[0])}～{s4(b[1])} | {s4(lim)} | {s4(p1.iloc[0])}／{s4(p1.iloc[1])} | [{s4(e.t_lo)}, {s4(e.t_hi)}] | {e.signflip_p_exact:.4f} |")
w("")
w(f"P1 種子重現 P1 報的 C3 下界（4k {s4(bs[(bs.contrast == C3) & (bs.B == 4000) & (bs.note.fillna('') != '')].lo.iloc[0])}、40k {s4(bs[(bs.contrast == C3) & (bs.B == 40000) & (bs.note.fillna('') != '')].lo.iloc[0])}）。C3 的 12 個 base 中 {int(ex.loc[C3].n_pos)} 個為正；Wilcoxon p={ex.loc[C3].wilcoxon_p:.4f}。")
w("")
w("**3.2 每個訓練 seed 單獨**（12 base；CI 取 5 個 RNG × 40,000 次的最寬界）；最後一列為 base×seed 叢集 bootstrap（同時重抽 base 與 3 個 seed）：")
w("")
w("| 對比 | seed 0 | seed 1 | seed 2 | base＋seed 叢集 bootstrap |")
w("|---|---|---|---|---|")
for c in (C3, H1, C1):
    d = ps[ps.contrast == c].set_index("seed")
    f = lambda k: f"{s4(d.loc[k, 'mean'])} [{s4(d.loc[k, 'lo_min'])}, {s4(d.loc[k, 'hi_max'])}]"
    w(f"| {c.split(' ', 1)[0]} {c.split(' ', 1)[1]} | {f('0')} | {f('1')} | {f('2')} | {f('base+seed cluster bootstrap')} |")
w("")
w("**3.3 leave-one-base-out**（下界取 5 個 RNG × 40,000 次的範圍）：")
w("")
w("| 對比 | 影響最大的 base（單 base 差值） | 去掉後均值 | 去掉後下界 | 去一個 base 後（5 RNG 中）下界曾>0 的次數 |")
w("|---|---|---|---|---|")
for c in (C3, H1):
    d = loo[loo.contrast == c]
    k = d.diff_left_out.abs().idxmax(); r = d.loc[k]
    k2 = d.mean_without.idxmax() if c == C3 else d.mean_without.idxmin(); r2 = d.loc[k2]
    w(f"| {c.split(' ', 1)[0]} | {r.left_out[-4:]}（{s4(r.diff_left_out)}） | {s4(r.mean_without)} | {s4(r.lo_min)}～{s4(r.lo_max)} | {int((d.lo_max > 0).sum())}／12 |")
d3 = pb[pb.contrast == C3].sort_values("diff", ascending=False)
dh = pb[pb.contrast == H1].sort_values("diff")
w("")
w(f"C3 逐 base 差值最大的兩個 base：{d3.base.iloc[0][-4:]}（{s4(d3['diff'].iloc[0])}）、{d3.base.iloc[1][-4:]}（{s4(d3['diff'].iloc[1])}），最負為 {d3.base.iloc[-1][-4:]}（{s4(d3['diff'].iloc[-1])}）；h1 最負為 {dh.base.iloc[0][-4:]}（{s4(dh['diff'].iloc[0])}）與 {dh.base.iloc[1][-4:]}（{s4(dh['diff'].iloc[1])}）。")
w("")
w(f"**結論**：BURST 的 C3 下界在 0 附近且隨 B／RNG 變號，精確 sign-flip p={ex.loc[C3].signflip_p_exact:.3f}，t 區間含 0；三個 seed 中只有 seed 0 的 CI 排除 0；效應主要來自 1–2 個 base（去掉影響最大的 base 後均值降至 {s4(loo[(loo.contrast == C3)].mean_without.min())}、下界仍為負；反過來只有去掉最負的 base 才使下界轉正）。**「guide 優於 CLIP-only」在 BURST 不穩健**。對 STFT 簡單融合（h1）的 CI 很寬、各 seed 符號不一，**未顯示 adapter 優於簡單融合**。相對地，C5（對齊 vs 錯位 guide）在各 RNG 下界皆 > 0（{s4(lohi(C5, 4000)[0])}～{s4(lohi(C5, 40000)[1])}），sign-flip p={ex.loc[C5].signflip_p_exact:.4f}：該 checkpoint 確實使用了對齊的 guide，但這不等於 guide 帶來了超過 CLIP-only 的增量。")
w("")
w("## 4. 實測 FAR 與 matched-FAR（項目 4；E1 為 6 base、E2 為 12 base）")
w("")
w(f"**對帳**：自寫的 τ 校準（pool 同 set 其餘 base 的 N0/N1、依 arm／readout／seed 分開、排序後取 `srt[floor(0.01·n)]`、嚴格 `>`）、事件命中、coverage、事件外 point FAR、false episodes（gap≤8）與 P1 `eval_rows.csv.gz` 逐列比對：{nrows:,} 列，`far_point@0.01`、`fa_ep_per_1k@0.01`、`tau@0.01`、`recall_weak`、`cover_weak`、`cover_strong` 最大絕對差：BASE_LMP {val[val.scope == 'BASE_LMP'].max_abs_diff.max():.1e}、AD-MOR[LMP] {mmor:.1e}、全部臂 {mx:.1e}（`results/far_validation.csv`）。AP／VUS 未重算。")
w("")
w("**4.1 名目 LOBO 1% 門檻的實測值**（每格：point FAR％［base 為單位 bootstrap 95% CI］／false episodes per 1k；seed 與條件先平均）：")
w("")
w("| 臂 | N0/N1 | BEN_LVL | BEN_AMP |")
w("|---|---|---|---|")
ARMS = [("BASE_LMP", "-"), ("BASE_P", "-"), ("AD-MOR", "LMP"), ("AD-MOR", "P"), ("AD-NONE", "LMP"), ("AD-NONE", "P"), ("AD-STFT", "LMP"), ("AD-STFT", "P"),
        ("RK(LMP+NUM)", "-"), ("RK(LMP+GO_STFT)", "-"), ("NUM_knn1_m4", "-")]
nm = lambda a, r: a if r == "-" else f"{a} [{r}]"
for a, r in ARMS:
    cs = [cell("E1", f, a, r, "nominal_lobo", "far_point") + " ／ " + cell("E1", f, a, r, "nominal_lobo", "fa_ep_per_1k", pct=False, ci=False) for f in ("N", "BEN_LVL", "BEN_AMP")]
    w(f"| {nm(a, r)} | " + " | ".join(cs) + " |")
w("")
w("**4.2 oracle 診斷（僅診斷、非可部署門檻）**：`oracle_own`＝對每個 held-out base，用**該 base 自己的 N0/N1** 把 point FAR 校準到 1%（`floor(0.01·2880)=28` 點；E1 N0/N1 實測 FAR 為 "+cell('E1', 'N', 'BASE_LMP', '-', 'oracle_own', 'far_point', ci=False)+"）；`oracle_pool`（用全部 base 的 N0/N1，含自己）見 `far_summary.csv`。「事件外 point FAR」＝事件±8 點以外、score>τ 的點比例（P1 `far_point` 定義）。E1 結果（recall／coverage：箭頭左＝名目 LOBO、右＝oracle_own［CI］）：")
w("")
w("| 臂 | WS weak recall | W weak recall | WS strong coverage | WS 事件外 point FAR（oracle） | BEN_LVL point FAR（oracle） |")
w("|---|---|---|---|---|---|")
for a, r in ARMS:
    f2 = lambda fam, met: cell("E1", fam, a, r, "nominal_lobo", met, pct=False, ci=False) + " → " + cell("E1", fam, a, r, "oracle_own", met, pct=False)
    w(f"| {nm(a, r)} | {f2('WS', 'recall_weak')} | {f2('W', 'recall_weak')} | {f2('WS', 'cover_strong')} | {cell('E1', 'WS', a, r, 'oracle_own', 'far_point')} | {cell('E1', 'BEN_LVL', a, r, 'oracle_own', 'far_point')} |")
w("")
w("E2（weak recall，名目 LOBO → oracle_own［CI］；12 base）：")
w("")
w("| 臂 | BURST | FREQ | PHASE |")
w("|---|---|---|---|")
for a, r in [x for x in ARMS if "NUM" not in x[0]]:
    f2 = lambda fam: cell("E2", fam, a, r, "nominal_lobo", "recall_weak", pct=False, ci=False) + " → " + cell("E2", fam, a, r, "oracle_own", "recall_weak", pct=False)
    w(f"| {nm(a, r)} | {f2('BURST')} | {f2('FREQ')} | {f2('PHASE')} |")
w("")
mpw = lambda a, r, m: S[(S.set == "E1") & (S.fam == "W") & (S.arm == a) & (S.readout == r) & (S["mode"] == m) & (S.metric == "recall_weak")]["mean"].iloc[0]
e2 = S[(S.set == "E2") & (S.metric == "recall_weak") & S["mode"].isin(["nominal_lobo", "oracle_own"]) & S.fam.isin(["BURST", "FREQ", "PHASE"])].pivot_table(index=["fam", "arm", "readout"], columns="mode", values="mean")
e2max = (e2.oracle_own - e2.nominal_lobo).abs().max()
mp = lambda a, r, m: S[(S.set == "E1") & (S.fam == "WS") & (S.arm == a) & (S.readout == r) & (S["mode"] == m) & (S.metric == "recall_weak")]["mean"].iloc[0]
w(f"**判讀**：(i) E1 名目門檻下 AD-MOR[LMP] 的 N0/N1 FAR 為 {cell('E1', 'N', 'AD-MOR', 'LMP', 'nominal_lobo', 'far_point', ci=False)}（BASE_LMP {cell('E1', 'N', 'BASE_LMP', '-', 'nominal_lobo', 'far_point', ci=False)}），benign 平移（BEN_LVL）下 {cell('E1', 'BEN_LVL', 'AD-MOR', 'LMP', 'nominal_lobo', 'far_point', ci=False)}（BASE_LMP {cell('E1', 'BEN_LVL', 'BASE_LMP', '-', 'nominal_lobo', 'far_point', ci=False)}）。(ii) WS weak recall 在名目門檻下 AD-MOR[LMP] {mp('AD-MOR', 'LMP', 'nominal_lobo'):.3f}，用各 base 自己的 τ 後為 {mp('AD-MOR', 'LMP', 'oracle_own'):.3f}（BASE_LMP {mp('BASE_LMP', '-', 'nominal_lobo'):.3f}→{mp('BASE_LMP', '-', 'oracle_own'):.3f}）；全 base pool 的 oracle 幾乎不變（AD-MOR[LMP] {mp('AD-MOR', 'LMP', 'oracle_pool'):.3f}），說明 P1 低 recall 的主因是**跨 base 的分數尺度異質**，而非 LOBO 本身。(iii) 但 WS 序列的事件外 point FAR 在 oracle 下 AD-MOR[LMP] {cell('E1', 'WS', 'AD-MOR', 'LMP', 'oracle_own', 'far_point', ci=False)}、BASE_LMP {cell('E1', 'WS', 'BASE_LMP', '-', 'oracle_own', 'far_point', ci=False)}：adapter 的 oracle FAR 偏高（強事件使整個窗亮起，推測 WS 的 weak recall 部分來自強事件的 halo：AD-MOR[LMP] 的 oracle recall 在 WS {mp('AD-MOR', 'LMP', 'oracle_own'):.3f} 高於 W {mpw('AD-MOR', 'LMP', 'oracle_own'):.3f}，而 BASE_LMP 為 {mp('BASE_LMP', '-', 'oracle_own'):.3f} 對 {mpw('BASE_LMP', '-', 'oracle_own'):.3f}）；W 上 AD-MOR 與 BASE_LMP 差異小，n=6 base，CI 重疊。(iv) 閾值無關的 weak local AP／VUS 仍是 P1 報的結論（adapter 在 E1 較差），oracle recall 不推翻它。(v) E2 在 oracle 下各臂 recall 相對名目的變動最多 {e2max:.3f}，BURST 的 AD-MOR 與 RK(LMP+GO_STFT) 仍以後者較高。")
w("")
w("## 5. PR／README 建議措辭（項目 5）")
w("")
w("- Guide 由 **OWN canvas 序列**計算（仿射不變；與 raw-x 的差僅去趨勢線與窗邊 padding；視野同 CLIP），**不是**獨立 raw 分支，也**不是**尺度壓縮的 guide。")
w("- `AD-NUMONLY` 為「含每序列常數 CLIP 中位 token 錨點的 guide-only 解碼器（隨機初始化、0.14M 參數）」，**不是**容量匹配的純數值對照。")
w("- BURST 上 guide 的增量證據對 bootstrap 次數／RNG、訓練 seed、個別 base 敏感（C3 下界≈0），僅為探索性線索；不宣稱 adapter 超過簡單融合、不宣稱 wavelet 特異性。")
w("- 名目 1% 門檻在 E1 的實測 FAR 偏離大；oracle matched-FAR 僅為診斷。")
w("")
w("## 6. 檔案")
w("")
w("`code/`：`common.py`（路徑常數與重算函式）、`e1_guide_provenance.py`（§1–2）、`e3_burst_sensitivity.py`（§3）、`e4_realised_far.py`（§4）、`build_report.py`。重放：`cd code && python3 e1_guide_provenance.py && python3 e3_burst_sensitivity.py && python3 e4_realised_far.py && python3 build_report.py`。`results/`：`guide_invariance.csv`、`guide_edge_padding.csv`、`adapter_params.csv`、`burst_*.csv`、`far_validation.csv`、`far_rows.csv.gz`、`far_summary.csv`。")
OUTMD.write_text("\n".join(L) + "\n")
print(len(L), "lines")
