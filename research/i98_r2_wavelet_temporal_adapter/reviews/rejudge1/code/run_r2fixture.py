"""Score PR #99's own frequency fixture (12 bases, FREQ/BURST/PHASE) with the independent numeric arms and the sealed CLIP
LMP/P scores that PR #99 encoded (kuo:~/i98_r2/out/frequency_clip/scores, 0 new encode).

usage: python run_r2fixture.py <vendor_dir> <freq_raw.npz> <frequency_clip_dir> <out_csv>
freq_raw.npz: the 60 fixture series rebuilt on kuo with PR #99 code/frequency_fixture.py (numpy 1.26.4); keys '<base>|<cond>'.
Each raw series is checked against plan.json raw_sha256 and each score NPZ against manifest.json score_hashes."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indep as ip  # noqa: E402

NUM = ("HAAR", "FIR", "DIL", "RICKER", "MORLET_E", "HAAR_E", "DIFF1")
FUSE = ("HAAR", "FIR", "DIL", "RICKER", "MORLET_E", "HAAR_E")


def rsha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def main():
    vendor, raw, fc, out = sys.argv[1:5]
    sys.path.insert(0, vendor)
    import i94_eval as ev
    fc = Path(fc)
    plan = json.loads((fc / "plan.json").read_text())
    man = json.loads((fc / "manifest.json").read_text())
    for b, h in man["score_hashes"].items():
        assert hashlib.sha256((fc / "scores" / f"{b}.npz").read_bytes()).hexdigest() == h, b
    R = np.load(raw)
    rows = []
    for rec in plan["fixture"]:
        b, c = rec["base"], rec["cond"]
        x = R[f"{b}|{c}"]
        assert rsha(x) == rec["raw_sha256"], (b, c)
        y = np.zeros(len(x), bool)
        for e in rec["labels"]["events"]:
            y[e["start"]:e["end"]] = True
        if not y.any():
            continue
        z = np.load(fc / "scores" / f"{b}.npz")
        lmp = z[f"BASE_LMP|{c}"]
        br = ip.branch_scores(x)
        S = {"BASE_LMP": lmp, "BASE_P": z[f"BASE_P|{c}"], **{k: br[k] for k in NUM}}
        S.update({f"LMP_{k}": ip.fuse(lmp, br[k]) for k in FUSE})
        for arm, s in S.items():
            rows.append(dict(base=b, fam=c, arm=arm, ap=ev.ap_tieaware(y, s), vus=ev.vus_pr(y.astype(int), s, 16)))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(len(rows))


if __name__ == "__main__":
    main()
