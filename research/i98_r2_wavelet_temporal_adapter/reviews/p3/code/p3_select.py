"""P3 alpha selection on VAL only (P3_PROTOCOL §3): VAL_BAL with the LMP readout for x + a*delta, a in {0.25,0.5,0.75,1.0}, per candidate
(A4 = P2 frozen, R4 = P3), seed-mean; argmax, ties -> smaller a.  usage: python p3_select.py <out_json>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import guides as G
import lmp_torch as LT
import p2_lib as L
import train as p1

DEV = "cuda"
HOME = Path.home()
CK = {"A4": HOME / "i98_adapter" / "p2" / "runs", "R4": HOME / "i98_adapter" / "p3" / "runs"}
ALPHAS = (0.25, 0.5, 0.75, 1.0)


def main():
    meta = json.loads((p1.DATA / "events_meta.json").read_text())
    vmeta = [m for m in meta if m["split"] == "val"]
    va = p1.load_events("val", DEV)
    zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=DEV))
    labs, fams = [m["labels"] for m in vmeta], [m["family"] for m in vmeta]
    X = [va.tok[i].float().reshape(21, 225, 896) for i in range(len(vmeta))]
    with torch.no_grad():
        base, base_f = L.val_bal([LT.readout(x).cpu().numpy() for x in X], labs, fams)
    res = {"BASE": dict(val_bal=base, fam=base_f), "candidates": {}}
    for cand, d in CK.items():
        tab = {}
        for s in range(3):
            m = ad.Adapter(din=4 * G.SUB).to(DEV)
            m.load_state_dict(torch.load(d / f"{cand}_s{s}.pt", map_location=DEV))
            m.eval()
            with torch.no_grad():
                D = [L.centre_views(m.delta(x, zero)) for x in X]
                for a in ALPHAS:
                    v, vf = L.val_bal([LT.readout(x + a * dd).cpu().numpy() for x, dd in zip(X, D)], labs, fams)
                    tab.setdefault(str(a), []).append(dict(seed=s, val_bal=v, fam=vf))
        means = {a: float(np.mean([r["val_bal"] for r in rs])) for a, rs in tab.items()}
        best = max(means.values())
        chosen = min(float(a) for a, v in means.items() if v == best)
        res["candidates"][cand] = dict(per_alpha=tab, mean=means, chosen_alpha=chosen)
        print(cand, {a: round(v, 4) for a, v in means.items()}, "->", chosen, "| BASE", round(base, 4), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
