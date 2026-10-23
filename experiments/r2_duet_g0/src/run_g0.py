"""G0.1/G0.2 runner for Issue #1. Usage (from experiments/r2_duet_g0):
    python src/fetch_data.py && python src/test_measures.py && python src/run_g0.py
Outputs in results/: per_window_metrics.csv, window_diagnostics.csv, summary.json,
summary_tables.md, decision.json, run_resources.json
"""
import json
import pickle
import platform
import resource
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g0_measures as gm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CFG = json.load(open(ROOT / "config.json"))
L = CFG["preprocessing"]["lookback_L"]
SEED = CFG["methods"]["M3"]["seed"]
PRIMARY = ["M0", "M1", "M2", "M3"]
SENS = ["M1_48", "M0_noDC"]
ALL = PRIMARY + SENS
BLOCK, NBOOT = 14, 2000


def labels_and_hops(G, ids):
    und = nx.Graph(G.subgraph(ids).to_undirected())
    hop = dict(nx.all_pairs_shortest_path_length(und))
    C = len(ids)
    Y = np.zeros((C, C), bool); H = np.zeros((C, C))
    for a in range(C):
        for b in range(C):
            if a != b:
                Y[a, b] = und.has_edge(ids[a], ids[b]); H[a, b] = hop[ids[a]][ids[b]]
    return Y, H


def window_scores(Xz, Xraw, rng):
    C = Xz.shape[0]
    out = {}
    out["M0"] = gm.m0_duet_style_amplitude_proxy(Xz)
    out["M0_noDC"] = gm.m0_duet_style_amplitude_proxy(Xz, drop_dc=True)
    S1, V1, _ = gm.m1_welch_msc(Xz, 24, 12); out["M1"] = (S1, V1)
    S4, V4, _ = gm.m1_welch_msc(Xz, 48, 24); out["M1_48"] = (S4, V4)
    out["M2"] = gm.m2_lagged_xcorr(Xz)
    out["M3"] = gm.m3_random(C, rng)
    const = Xraw.std(1) == 0
    chan_ok = ~const
    base = chan_ok[:, None] & chan_ok[None, :]
    np.fill_diagonal(base, False)
    common = base.copy()
    for m in PRIMARY:
        common &= out[m][1]
    return out, common, const


def metrics_for(S, Y, H, mask):
    iu = np.triu_indices_from(S, 1)
    sel = mask[iu]
    y = Y[iu][sel]; s = S[iu][sel]; h = H[iu][sel]
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    r = {"auroc": gm.auroc(y, s), "auprc": gm.average_precision(y, s),
         "p_at_k": gm.precision_at_k(y, s, int(y.sum())),
         "spearman_neg_hop": spearmanr(s, -h).statistic if np.ptp(s) > 0 else np.nan}
    hits = []
    for i in range(S.shape[0]):
        row = np.where(mask[i], S[i], -np.inf)
        if np.isfinite(row).any() and (mask[i] & Y[i]).any():
            hits.append(bool(Y[i, int(np.argmax(row))]))
    r["row_hit1"] = float(np.mean(hits)) if hits else np.nan
    return r


def block_bootstrap_median(x, rng, block=BLOCK, nboot=NBOOT):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * block:
        return [np.nan, np.nan]
    nb = int(np.ceil(n / block))
    meds = np.empty(nboot)
    for b in range(nboot):
        st = rng.integers(0, n - block + 1, nb)
        meds[b] = np.median(np.concatenate([x[s:s + block] for s in st])[:n])
    return [float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))]


def run_dataset(name, spec, G):
    df = pd.read_csv(ROOT / spec["file"], parse_dates=["date"])
    cols = [c for c in df.columns if c != "date"]
    ids = [int(c) for c in cols]
    raw = df[cols].to_numpy(float)
    N = len(raw)
    ntr = int(0.7 * N)
    mu, sd = raw[:ntr].mean(0), raw[:ntr].std(0)
    Z = (raw - mu) / sd
    Y, H = labels_and_hops(G, ids)
    rng = np.random.default_rng(SEED)
    nW = N // L
    rows, diag, prev = [], [], {}
    cons = {m: [] for m in ALL}
    pooled = {m: [] for m in ALL}
    for w in range(nW):
        s0 = w * L
        Xr, Xz = raw[s0:s0 + L].T, Z[s0:s0 + L].T
        out, common, const = window_scores(Xz, Xr, rng)
        nuniq = np.array([len(np.unique(x)) for x in Xr])
        iu = np.triu_indices(len(ids), 1)
        d = {"dataset": name, "window": w, "start": str(df.date.iloc[s0]), "heldout": s0 >= ntr,
             "n_const_channels": int(const.sum()), "n_near_const_channels": int((nuniq <= 3).sum()),
             "n_pairs_common": int(common[iu].sum()), "n_pairs_total": len(iu[0])}
        for m in ALL:
            d[f"valid_frac_{m}"] = float(out[m][1][iu].mean())
        S1 = out["M1"][0]
        v = S1[iu][common[iu]]
        d["M1_std_across_pairs"] = float(np.std(v)) if len(v) else np.nan
        d["M1_mean"] = float(np.mean(v)) if len(v) else np.nan
        d["M1_mean_pos"] = float(np.mean(S1[iu][common[iu] & Y[iu]])) if (common[iu] & Y[iu]).any() else np.nan
        d["M1_mean_neg"] = float(np.mean(S1[iu][common[iu] & ~Y[iu]])) if (common[iu] & ~Y[iu]).any() else np.nan
        d["M1_48_std_across_pairs"] = float(np.nanstd(out["M1_48"][0][iu][common[iu] & out["M1_48"][1][iu]])) \
            if (common[iu] & out["M1_48"][1][iu]).any() else np.nan
        diag.append(d)
        for m in ALL:
            mask = common & out[m][1]
            r = metrics_for(out[m][0], Y, H, mask)
            vec = np.where(mask[iu], out[m][0][iu], np.nan)
            pooled[m].append(vec)
            if w - 1 in prev and m in prev[w - 1]:
                a, b = prev[w - 1][m], vec
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() >= 3 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0:
                    cons[m].append(spearmanr(a[ok], b[ok]).statistic)
            prev.setdefault(w, {})[m] = vec
            row = {"dataset": name, "window": w, "start": d["start"], "heldout": d["heldout"], "method": m,
                   "n_pairs": int(mask[iu].sum()), "n_pos": int((mask[iu] & Y[iu]).sum())}
            row.update(r if r else {"auroc": np.nan, "auprc": np.nan, "p_at_k": np.nan,
                                    "spearman_neg_hop": np.nan, "row_hit1": np.nan})
            rows.append(row)
        prev.pop(w - 1, None)
    pw = pd.DataFrame(rows); dg = pd.DataFrame(diag)
    # pooled (time-averaged) score matrix -> one descriptive AUROC per method
    pooled_auc = {}
    yv = Y[np.triu_indices(len(ids), 1)]
    for m in ALL:
        P = np.nanmean(np.vstack(pooled[m]), 0)
        ok = np.isfinite(P)
        pooled_auc[m] = {"auroc": gm.auroc(yv[ok], P[ok]), "auprc": gm.average_precision(yv[ok], P[ok])}
    meta = {"N": N, "n_train_rows_for_scaler": ntr, "n_windows": nW, "ids": ids,
            "n_pos_pairs": int(yv.sum()), "n_neg_pairs": int((~yv).sum()),
            "consecutive_window_spearman_median": {m: float(np.median(cons[m])) if cons[m] else np.nan for m in ALL},
            "pooled_matrix": pooled_auc}
    return pw, dg, meta


def summarise(pw, dg, meta, name, rng):
    out = {"meta": meta}
    W = pw.pivot_table(index="window", columns="method", values="auroc")
    Wp = pw.pivot_table(index="window", columns="method", values="auprc")
    ho = pw.groupby("window").heldout.first()
    per = {}
    for m in ALL:
        x = pw[pw.method == m]
        per[m] = {"n_windows_scored": int(x.auroc.notna().sum())}
        for k in ["auroc", "auprc", "p_at_k", "row_hit1", "spearman_neg_hop"]:
            v = x[k].dropna()
            per[m][k] = {"median": float(v.median()), "q25": float(v.quantile(.25)), "q75": float(v.quantile(.75)),
                         "mean": float(v.mean())}
        per[m]["auroc"]["median_ci95_block_boot"] = block_bootstrap_median(W[m].values, rng)
        per[m]["auroc_heldout_median"] = float(W[m][ho[W.index]].median())
    out["per_method"] = per
    q = pd.qcut(W.index, 4, labels=False)
    comps = {}
    for a, b in [("M1", "M0"), ("M1", "M2"), ("M1", "M3"), ("M1_48", "M0"), ("M1_48", "M2"),
                 ("M2", "M0"), ("M0_noDC", "M0"), ("M1", "M1_48")]:
        dA = (W[a] - W[b]); dP = (Wp[a] - Wp[b])
        okA = dA.dropna()
        comps[f"{a}-{b}"] = {
            "n": int(len(okA)), "median_dAUROC": float(okA.median()), "mean_dAUROC": float(okA.mean()),
            "win_rate": float((okA > 0).mean()), "tie_rate": float((okA == 0).mean()),
            "median_dAUROC_ci95_block_boot": block_bootstrap_median(dA.values, rng),
            "median_dAUPRC": float(dP.dropna().median()),
            "median_dAUROC_by_quarter": [float(dA[q == i].median()) for i in range(4)],
            "median_dAUROC_heldout": float(dA[ho[W.index].values].median()),
        }
    out["paired"] = comps
    out["diagnostics"] = {
        "windows_total": int(len(dg)),
        "windows_with_const_channel": int((dg.n_const_channels > 0).sum()),
        "channel_windows_const": int(dg.n_const_channels.sum()),
        "channel_windows_near_const_le3_unique": int(dg.n_near_const_channels.sum()),
        "common_pair_fraction": float(dg.n_pairs_common.sum() / dg.n_pairs_total.sum()),
        "valid_pair_fraction": {m: float(dg[f"valid_frac_{m}"].mean()) for m in ALL},
        "M1_std_across_pairs_median": float(dg.M1_std_across_pairs.median()),
        "M1_48_std_across_pairs_median": float(dg.M1_48_std_across_pairs.median()),
        "M1_mean_median": float(dg.M1_mean.median()),
        "M1_mean_pos_median": float(dg.M1_mean_pos.median()),
        "M1_mean_neg_median": float(dg.M1_mean_neg.median()),
        "M1_null_bias_approx_1_over_K": {"M1": 1 / 7, "M1_48": 1 / 3},
        "windows_scored_primary": int(W["M1"].notna().sum()),
    }
    return out


def decide(S, g00):
    if g00.get("G00_status") != "PASS":
        return "DATA_BLOCKED", ["G0.0 failed"]
    why = []
    for n in S:
        m3 = S[n]["per_method"]["M3"]["auroc"]["median"]
        if not (0.40 <= m3 <= 0.60):
            return "EVALUATOR_SUSPECT", [f"{n}: median AUROC(M3)={m3:.3f}"]
    D = S["Bavaria-Donau"]
    vf = D["diagnostics"]["valid_pair_fraction"]["M1"]
    a1 = D["per_method"]["M1"]["auroc"]["median"]
    sd = D["diagnostics"]["M1_std_across_pairs_median"]
    un = [f"(a) M1 valid fraction {vf:.3f} < 0.80" if vf < 0.80 else None,
          f"(b) median AUROC(M1) {a1:.3f} < 0.55" if a1 < 0.55 else None,
          f"(c) median within-window std of M1 {sd:.4f} < 0.02" if sd < 0.02 else None]
    un = [u for u in un if u]
    if un:
        return "G0_MEASUREMENT_UNSTABLE", un
    P = D["paired"]
    c = {
        "a_M1-M0>=0.05": P["M1-M0"]["median_dAUROC"] >= 0.05,
        "a_M1-M2>=0.05": P["M1-M2"]["median_dAUROC"] >= 0.05,
        "b_CI_excl0_M0": P["M1-M0"]["median_dAUROC_ci95_block_boot"][0] > 0,
        "b_CI_excl0_M2": P["M1-M2"]["median_dAUROC_ci95_block_boot"][0] > 0,
        "c_quarters_M0": sum(v > 0 for v in P["M1-M0"]["median_dAUROC_by_quarter"]) >= 3,
        "c_quarters_M2": sum(v > 0 for v in P["M1-M2"]["median_dAUROC_by_quarter"]) >= 3,
        "d_M1_48_vs_M0": P["M1_48-M0"]["median_dAUROC"] > 0,
        "d_M1_48_vs_M2": P["M1_48-M2"]["median_dAUROC"] > 0,
        "e_dAUPRC_M0": P["M1-M0"]["median_dAUPRC"] > 0,
        "e_dAUPRC_M2": P["M1-M2"]["median_dAUPRC"] > 0,
    }
    if all(c.values()):
        return "G0_SIGNAL_ONLY", [f"{k}: True" for k in c]
    return "G0_NO_COMPELLING_SIGNAL", [f"{k}: {v}" for k, v in c.items()]


def main():
    t0, c0 = time.time(), time.process_time()
    G = pickle.load(open(ROOT / "data/rivers_bavaria.p", "rb"))
    g00 = json.load(open(RES / "g00_checks.json"))
    rng = np.random.default_rng(SEED)
    PW, DG, S = [], [], {}
    for name, spec in CFG["datasets"].items():
        pw, dg, meta = run_dataset(name, spec, G)
        PW.append(pw); DG.append(dg)
        S[name] = summarise(pw, dg, meta, name, rng)
    pd.concat(PW).to_csv(RES / "per_window_metrics.csv", index=False)
    pd.concat(DG).to_csv(RES / "window_diagnostics.csv", index=False)
    status, reasons = decide(S, g00)
    json.dump(S, open(RES / "summary.json", "w"), indent=2, default=float)
    json.dump({"status": status, "reasons": reasons}, open(RES / "decision.json", "w"), indent=2)
    # markdown tables
    md = []
    for n, s in S.items():
        md.append(f"### {n}  (windows={s['meta']['n_windows']}, pos/neg pairs={s['meta']['n_pos_pairs']}/{s['meta']['n_neg_pairs']})\n")
        md.append("| method | windows scored | AUROC median [IQR] | AUROC median 95% block-boot | AUPRC median | P@k median | row hit@1 median | Spearman(score,-hop) median | held-out AUROC median | pooled-matrix AUROC | consecutive-window rho |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for m in ALL:
            p = s["per_method"][m]; a = p["auroc"]
            md.append(f"| {m} | {p['n_windows_scored']} | {a['median']:.3f} [{a['q25']:.3f}, {a['q75']:.3f}] | "
                      f"[{a['median_ci95_block_boot'][0]:.3f}, {a['median_ci95_block_boot'][1]:.3f}] | {p['auprc']['median']:.3f} | "
                      f"{p['p_at_k']['median']:.3f} | {p['row_hit1']['median']:.3f} | {p['spearman_neg_hop']['median']:.3f} | "
                      f"{p['auroc_heldout_median']:.3f} | {s['meta']['pooled_matrix'][m]['auroc']:.3f} | "
                      f"{s['meta']['consecutive_window_spearman_median'][m]:.3f} |")
        md.append("\n| paired comparison | n | median dAUROC | 95% block-boot | win rate | tie rate | median dAUPRC | median dAUROC by quarter | held-out median dAUROC |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for k, c in s["paired"].items():
            md.append(f"| {k} | {c['n']} | {c['median_dAUROC']:+.3f} | [{c['median_dAUROC_ci95_block_boot'][0]:+.3f}, "
                      f"{c['median_dAUROC_ci95_block_boot'][1]:+.3f}] | {c['win_rate']:.2f} | {c['tie_rate']:.2f} | "
                      f"{c['median_dAUPRC']:+.3f} | {', '.join(f'{v:+.3f}' for v in c['median_dAUROC_by_quarter'])} | "
                      f"{c['median_dAUROC_heldout']:+.3f} |")
        md.append("\nDiagnostics: `" + json.dumps(s["diagnostics"], default=float) + "`\n")
    md.append(f"\n**Decision: `{status}`**\n\n" + "\n".join(f"- {r}" for r in reasons))
    (RES / "summary_tables.md").write_text("\n".join(md))
    ru = resource.getrusage(resource.RUSAGE_SELF)
    json.dump({"wall_s": round(time.time() - t0, 2), "cpu_s": round(time.process_time() - c0, 2),
               "peak_rss_MB": round(ru.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1),
               "platform": platform.platform(), "python": platform.python_version(),
               "numpy": np.__version__, "pandas": pd.__version__, "networkx": nx.__version__,
               "scipy": __import__("scipy").__version__, "gpu": False},
              open(RES / "run_resources.json", "w"), indent=2)
    print("DECISION:", status); print("\n".join(reasons))


if __name__ == "__main__":
    main()
