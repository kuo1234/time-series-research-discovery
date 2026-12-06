"""E16 (exploratory, DEV-A): does proportional rarity (RareCLIP / MuSc-style mean of the smallest X% per-reference-window
distances) hurt single-anomaly UCR series or the stratified non-UCR sample, where k=3 OEWK was fine?
Lists: E12 (DEV-A UCR, 76 series / 18 groups) and E5 (DEV-A stratified, 51 series).  Offline, R<=400 refs, overlap
exclusion, i96 readout, lab metrics.  Arms: X_k3, X_x10, X_x30, PCW_k3, PCW_x05, PCW_x10, PCW_x30.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402
from e15_rarity import per_window_dist_stats  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent


def main():
    a = pd.read_csv(HERE / "e12_list.csv")[["name", "group_id"]].assign(src="E12_UCR")
    b = pd.read_csv(HERE / "e5_sample.csv")[["name", "group_id", "group_family"]]
    b = b[~b.group_family.str.startswith("UCR")][["name", "group_id"]].assign(src="E5_nonUCR")
    lst = pd.concat([a, b]).drop_duplicates("name")
    rows = []
    for _, r in lst.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[q:q + 240]) for q in st]).astype(np.uint8)
        tok = lab.tokens(imgs, layers=(12,), tag="E16")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq, sr = np.asarray(st), np.asarray(st)[ref]
        ao = np.abs(stq[:, None] - sr[None, :]) >= 240
        ac = (sr[None, :] + 240) <= stq[:, None]
        row = {"series": r["name"], "group": r["group_id"], "src": r["src"], "T": T}
        for space, F_ in (("X", tok), ("PCW", pw(tok, .1))):
            S = per_window_dist_stats(F_, F_[ref], ao, ac)
            for k in ("k3", "x05", "x10", "x30"):
                if space == "X" and k == "x05":
                    continue
                sc = lab.readout(S[k], st, T, 240)
                m = lab.metrics(sc, y)
                for kk, v in m.items():
                    row[f"{space}_{k}|{kk}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e16_rarity_broad.csv", index=False)


if __name__ == "__main__":
    main()
