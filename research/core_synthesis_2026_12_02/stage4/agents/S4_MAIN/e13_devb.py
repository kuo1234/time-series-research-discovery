"""E13: DEV-B internal replication (pre-declared in MAIN_LOG.md before any DEV-B score was computed).
(a) all DEV-B UCR-linked-source TSB-AD-U series with T <= 40000; (b) DEV-B non-UCR stratified sample (<=3 distinct groups
per family, T <= 40000, seed 202712060501).  Arms: X12, PW12 (fixed on DEV-A), MP (TSB-AD replica).  lab metrics.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402
from e8_pw_design import pw  # noqa: E402
from e12b_mp import find_length_rank1, mp_score  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent


def build_list():
    d = pd.read_csv(HERE.parent / "S4_DATA/dev_split_v1.csv")
    d = d[(d.split == "DEV-B") & (d.dataset == "TSB-AD-U")].copy()
    d["name"] = d.series_id.str.replace(".csv", "", regex=False)
    d["T"] = [sum(1 for _ in open(lab.DATA / f"{n}.csv")) - 1 for n in d.name]
    d = d[d["T"] <= 40000]
    ucr = d[d.group_family == "UCR-linked-source"].copy()
    ucr["part"] = "UCR"
    rng = np.random.default_rng(202712060501)
    parts = []
    for fam, g in sorted(d[d.group_family != "UCR-linked-source"].groupby("group_family")):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).drop_duplicates("group_id").head(3)
        parts.append(g)
    non = pd.concat(parts)
    non["part"] = "nonUCR"
    out = pd.concat([ucr, non])[["name", "group_id", "group_family", "T", "part"]].sort_values(["part", "T"])
    out.to_csv(HERE / "e13_list.csv", index=False)
    return out


def main():
    lst = build_list()
    print("list", lst.part.value_counts().to_dict(), "groups", lst.group_id.nunique(), flush=True)
    rows = []
    for _, r in lst.iterrows():
        nm = r["name"]
        x, y, tr = lab.load_tsbad(nm)
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E13-DEVB")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "group": r["group_id"], "family": r["group_family"], "part": r["part"], "T": T}
        for a, F_ in (("X12", tok), ("PW12", pw(tok, .1))):
            g_ = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g_, st, T, 240)
            for k, v in lab.metrics(sc, y).items():
                row[f"{a}|{k}"] = v
        for k, v in lab.metrics(mp_score(x, find_length_rank1(x)), y).items():
            row[f"MP|{k}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e13_devb.csv", index=False)


if __name__ == "__main__":
    main()
