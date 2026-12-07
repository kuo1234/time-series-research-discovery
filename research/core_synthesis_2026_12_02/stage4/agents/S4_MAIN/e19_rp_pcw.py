"""E19 (exploratory, DEV-A E18 list: UCR 76 / non-UCR 39 / multi-event 38): combine the blind agent's recurrence-plot
representation (S4_BLINDV) with token geometry (PCW) and the neighbour statistic (k3 / x30).
Rendering: z = Own(x) (same global normalisation as the line plots); per 240-point window (stride 60) a dense soft
recurrence image R_ij = 1 - exp(-|z_i - z_j| / 0.10), stored as uint8 grayscale (round(255 R)).  Same frozen CLIP
layer-12 tokens, same OEWK per-reference-window distances (R<=400 refs, overlap exclusion).  Readout (S4_BLINDV): patch
grid -> 0.5*(row mean + column mean) per 16-point bin -> 240-vector -> stitch (mean over covering windows).
Arms: RP_RAW_k3, RP_RAW_x30, RP_PCW_k3, RP_PCW_x30.  Line-plot references come from e18_split_all.csv (same list).
Usage: python e19_rp_pcw.py <shard> <nshards>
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


def rp_images(z, st):
    out = np.empty((len(st), 240, 240), np.uint8)
    for i, s in enumerate(st):
        w = z[s:s + 240]
        out[i] = np.round(255.0 * (1.0 - np.exp(-np.abs(w[:, None] - w[None, :]) / 0.10))).astype(np.uint8)
    return out


def rowcol_readout(grid, st, T):
    g = np.nan_to_num(np.asarray(grid, float).reshape(-1, 15, 15), posinf=0.0)
    bins = 0.5 * (g.mean(2) + g.mean(1))                       # [n,15]
    vec = np.repeat(bins, 16, axis=1)                           # [n,240]
    out, cnt = np.zeros(T), np.zeros(T)
    for v, s in zip(vec, st):
        out[s:s + 240] += v
        cnt[s:s + 240] += 1
    cnt[cnt == 0] = 1
    return out / cnt


def main():
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    lst = pd.read_csv(HERE / "e18_list.csv")
    lst = lst[lst.index % nsh == shard]
    rows = []
    for _, r in lst.iterrows():
        x, y, tr = lab.load_tsbad(r["name"])
        if bool(r["crop"]):
            x, y = x[:40000], y[:40000]
        if y.sum() == 0:
            continue
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = rp_images(z, st)
        tok = lab.tokens(imgs, layers=(12,), tag="E19-RP")[12].astype(np.float32)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        stq, sr = np.asarray(st), np.asarray(st)[ref]
        ao = np.abs(stq[:, None] - sr[None, :]) >= 240
        ac = (sr[None, :] + 240) <= stq[:, None]
        row = {"series": r["name"], "group": r["group_id"], "src": r["src"], "T": T}
        for space, F_ in (("RP_RAW", tok), ("RP_PCW", pw(tok, .1))):
            S = per_window_dist_stats(F_, F_[ref], ao, ac)
            for k in ("k3", "x30"):
                m = lab.metrics(rowcol_readout(S[k], st, T), y)
                for kk, v in m.items():
                    row[f"{space}_{k}|{kk}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / f"e19_rp_s{shard}.csv", index=False)


if __name__ == "__main__":
    main()
