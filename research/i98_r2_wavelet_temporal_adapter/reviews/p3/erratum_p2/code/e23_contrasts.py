"""Erratum items 2-3 (statistical, NOT causal): EB x GP interaction (A4-A3)-(A2-A1) and the direct A6-A4 contrast, from eval_rows_p2.csv.gz.
Aggregation identical to p2_analyze.py: mean over seeds within (base,cond), then mean over the conditions of the family per base; unit = base;
paired percentile bootstrap 10,000 draws; per-training-seed values use the same seed for every arm.  Writes results/interaction.csv, interaction_per_seed.csv,
a6_vs_a4.csv, a6_vs_a4_per_seed.csv."""
import pandas as pd
import common as C

E = C.load_rows()
M = ["vus_pr_all", "ap_weak_local"]
L = lambda a: f"{a}|LMP"
S = E.groupby(["set", "fam", "base", "cond", "armro"], as_index=False)[M].mean()
BF = S.groupby(["set", "fam", "base", "armro"], as_index=False)[M].mean()
S2 = E.groupby(["set", "fam", "base", "armro", "seed"], as_index=False)[M].mean()


def lv(st, fam, arm, m, df=BF):
    return df[(df.set == st) & (df.fam == fam) & (df.armro == arm)].set_index("base")[m]


inter, a6 = [], []
for sname, (st, fam) in C.SETS.items():
    for m in M:
        a = {k: lv(st, fam, L(k), m) for k in ("A1", "A2", "A3", "A4", "A6")}
        terms = {"interaction (A4-A3)-(A2-A1)": a["A4"] - a["A3"] - a["A2"] + a["A1"],
                 "EB without GP: A2-A1": a["A2"] - a["A1"], "EB with GP: A4-A3": a["A4"] - a["A3"],
                 "GP without EB: A3-A1": a["A3"] - a["A1"], "GP with EB: A4-A2": a["A4"] - a["A2"],
                 "A4-A1 (EB+GP)": a["A4"] - a["A1"]}
        for name, x in terms.items():
            d, lo, hi, npos, n = C.boot(x.dropna().to_numpy(), C.seed_of(sname, name, m))
            inter.append(dict(set=sname, metric=m, term=name, diff=d, lo=lo, hi=hi, n_pos=npos, n=n,
                              base_min=float(x.min()), base_max=float(x.max())))
        x = (a["A6"] - a["A4"]).dropna()
        d, lo, hi, npos, n = C.boot(x.to_numpy(), C.seed_of(sname, "A6-A4", m))
        a6.append(dict(set=sname, metric=m, contrast="A6 - A4 (STFT guide vs no guide)", diff=d, lo=lo, hi=hi, n_pos=npos, n=n))
for sname, (st, fam) in C.SETS.items():       # context for A6-A4 (not pre-registered): A6 vs the original ViT4TS and vs the simple STFT fusion
    for m in M:
        for nm, other in (("A6 - BASE_LMP", "BASE_LMP|-"), ("A6 - RK(LMP+GO_STFT)", "RK(LMP+GO_STFT)|-"), ("A4 - BASE_LMP", "BASE_LMP|-")):
            x = (lv(st, fam, L("A4" if nm.startswith("A4") else "A6"), m) - lv(st, fam, other, m)).dropna()
            d, lo, hi, npos, n = C.boot(x.to_numpy(), C.seed_of(sname, {"A6 - BASE_LMP": "d3 A6 - BASE_LMP", "A4 - BASE_LMP": "K1 A4 - BASE_LMP"}.get(nm, nm), m))   # same seed as p2_analyze
            a6.append(dict(set=sname, metric=m, contrast=nm, diff=d, lo=lo, hi=hi, n_pos=npos, n=n))
I, A6 = pd.DataFrame(inter), pd.DataFrame(a6)
I.to_csv(C.OUT / "interaction.csv", index=False)
A6.to_csv(C.OUT / "a6_vs_a4.csv", index=False)

ps_i, ps_a6 = [], []
for sname, (st, fam) in C.SETS.items():
    for sd in ("0", "1", "2"):
        for m in M:
            g = lambda k: lv(st, fam, L(k), m, S2[S2.seed == sd])
            x = g("A4") - g("A3") - g("A2") + g("A1")
            ps_i.append(dict(set=sname, seed=sd, metric=m, interaction=float(x.mean()), n_bases_pos=int((x > 0).sum()), n=len(x),
                             EB_noGP=float((g("A2") - g("A1")).mean()), EB_GP=float((g("A4") - g("A3")).mean()),
                             GP_noEB=float((g("A3") - g("A1")).mean()), GP_EB=float((g("A4") - g("A2")).mean())))
            y = g("A6") - g("A4")
            ps_a6.append(dict(set=sname, seed=sd, metric=m, diff=float(y.mean()), n_bases_pos=int((y > 0).sum()), n=len(y)))
pd.DataFrame(ps_i).to_csv(C.OUT / "interaction_per_seed.csv", index=False)
pd.DataFrame(ps_a6).to_csv(C.OUT / "a6_vs_a4_per_seed.csv", index=False)
pd.set_option("display.width", 250)
print(I[I.term.str.startswith(("interaction", "EB", "GP"))].round(3).to_string())
print(A6.round(3).to_string())
print(pd.DataFrame(ps_i)[["set", "seed", "metric", "interaction"]].pivot_table(index=["set", "metric"], columns="seed", values="interaction").round(3))
print(pd.DataFrame(ps_a6).pivot_table(index=["set", "metric"], columns="seed", values="diff").round(3))
