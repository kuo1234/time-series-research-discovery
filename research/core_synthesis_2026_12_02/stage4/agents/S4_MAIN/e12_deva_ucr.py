"""E12 (exploratory, DEV-A): all DEV-A UCR-linked TSB-AD-U series with T <= 40000 (label-free inclusion rule fixed before
scoring), arms X12 (raw cosine OEWK-P, anchor-like) and PW12 (per-position centring + ZCA lam .1), R<=400 refs.
Statistic unit: group_id (S4_DATA dev split).  Reuses cached tokens where available (E5 sample).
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

R = 400
HERE = Path(__file__).resolve().parent


def main():
    d = pd.read_csv(HERE.parent / "S4_DATA/dev_split_v1.csv")
    d = d[(d.split == "DEV-A") & (d.dataset == "TSB-AD-U") & (d.group_family == "UCR-linked-source")].copy()
    d["name"] = d.series_id.str.replace(".csv", "", regex=False)
    d["T"] = [sum(1 for _ in open(lab.DATA / f"{n}.csv")) - 1 for n in d.name]
    d = d[d["T"] <= 40000].sort_values("T")
    d.to_csv(HERE / "e12_list.csv", index=False)
    print("n", len(d), "groups", d.group_id.nunique(), flush=True)
    rows = []
    for _, r in d.iterrows():
        nm = r["name"]
        x, y, tr = lab.load_tsbad(nm)
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E12")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "group": r["group_id"], "T": T}
        for a, F_ in (("X12", tok), ("PW12", pw(tok, .1))):
            g_ = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g_, st, T, 240)
            np.save(lab.CACHE / f"e12_{nm[:40]}_{a}.npy", sc.astype(np.float32))
            m = lab.metrics(sc, y)
            for k, v in m.items():
                row[f"{a}|{k}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e12_deva_ucr.csv", index=False)


if __name__ == "__main__":
    main()
