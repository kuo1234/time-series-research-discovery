"""Erratum item 5: which sets contain BEN (benign) conditions?  H1/H2 have none; E1 has BEN_LVL/BEN_AMP (already exposed, development only).
Descriptive E1-BEN realised point FAR / false episodes at the nominal LOBO 1% tau, A4 vs BASE_LMP vs P1NONE (seed-mean within base, then mean over bases).
Writes results/benign_coverage.csv, benign_e1_far.csv."""
import pandas as pd
import common as C

E = C.load_rows()
cov = E[E.armro == "BASE_LMP|-"].groupby("set").apply(lambda g: pd.Series(dict(
    n_conds=g.cond.nunique(), n_ben_conds=g[g.cond.str.startswith("BEN")].cond.nunique(),
    n_normal_conds=g[g.cond.isin(["N0", "N1"])].cond.nunique(), n_bases=g.base.nunique())), include_groups=False).reset_index()
cov.to_csv(C.OUT / "benign_coverage.csv", index=False)
print(cov)
B = E[(E.set == "E1") & (E.fam == "BEN") & E.armro.isin(["BASE_LMP|-", "A4|LMP", "P1NONE|LMP"])]
pb = B.groupby(["cond", "armro", "base"], as_index=False)[["far_point@0.01", "fa_ep_per_1k@0.01"]].mean()
S = pb.groupby(["cond", "armro"], as_index=False)[["far_point@0.01", "fa_ep_per_1k@0.01"]].mean()
S["n_bases"] = pb.groupby(["cond", "armro"]).base.nunique().values
S.to_csv(C.OUT / "benign_e1_far.csv", index=False)
print(S.round(4))
