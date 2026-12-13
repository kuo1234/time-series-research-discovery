"""E21-A1 mechanism control (synthetic; diagnostic only, never decisive).  Same 3 normal 10,000-point DEV-A train
prefixes and the same smoothed-noise 60-point pattern (3 SD, seed per source) as S4_ONLINE's toys
(agents/S4_ONLINE/toy_sources.csv, online_runner.prepare_toys).  Variants per source:
  none    : the normal base
  single  : the pattern added once at t=5700
  repeat5 : the pattern added at t=3300, 4500, 5700, 6900, 8100
Expectation fixed before any number: PCW_RR(repeat5) > PCW_RR(single) for every source.  Also records k3/x30 VUS-PR for
single/repeat5.  Routing statistics from e21a_router.routing_stats (identical code path).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e8_pw_design import pw  # noqa: E402
from e20_equal_count import dist_stats  # noqa: E402
from e21a_router import routing_stats, R  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = [("253_SVDB_id_17_Medical_tr_17803_1st_17903", 17803, 202712070201),
       ("237_SVDB_id_1_Medical_tr_11587_1st_11687", 11587, 202712070202),
       ("172_MITDB_id_3_Medical_tr_27274_1st_27374", 27274, 202712070203)]


def main():
    rows = []
    for name, cut, seed in SRC:
        x, y, tr = lab.load_tsbad(name)
        x, y = x[:cut], y[:cut]
        assert len(x) >= 10000 and not y.any(), name
        base = x[:10000].astype(float).copy()
        scale = float(np.std(base))
        rng = np.random.default_rng(seed)
        pat = np.convolve(rng.normal(size=60), np.ones(7) / 7, mode="same")
        pat -= pat.mean()
        pat *= (3.0 * scale) / (np.std(pat) + 1e-12)
        for variant, starts in (("none", ()), ("single", (5700,)), ("repeat5", (3300, 4500, 5700, 6900, 8100))):
            xx, yy = base.copy(), np.zeros(10000, int)
            for s in starts:
                xx[s:s + 60] += pat
                yy[s:s + 60] = 1
            T = len(xx)
            st = lab.starts_of(T, 240, 60)
            z = lab.own(xx)
            imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
            tok = lab.tokens(imgs, layers=(12,), tag="E21A-toy")[12].astype(np.float32)
            n = len(st)
            ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
            stq = np.asarray(st)
            allowed = np.abs(stq[:, None] - stq[ref][None, :]) >= 240
            c = allowed.sum(1)
            row = {"source": name, "variant": variant}
            sd = int(hashlib.sha256(f"E21A-toy|{name}|{variant}".encode()).hexdigest()[:8], 16)
            for space, F_ in (("RAW", tok), ("PCW", pw(tok, .1))):
                S = dist_stats(F_, F_[ref], allowed)
                for k, v in routing_stats(S, c, stq, sd).items():
                    row[f"{space}_{k}"] = v
                if yy.any():
                    for k in ("k3", "x30"):
                        row[f"{space}_{k}|VUS_PR"] = lab.metrics(lab.readout(S[k], st, T, 240), yy)["VUS_PR"]
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                              if k in ("source", "variant") or k.endswith("_RR") or "VUS" in k}), flush=True)
            rows.append(row)
    pd.DataFrame(rows).to_csv(HERE / "e21a_toy.csv", index=False)


if __name__ == "__main__":
    main()
