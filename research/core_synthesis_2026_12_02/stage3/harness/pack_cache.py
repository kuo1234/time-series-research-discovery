#!/usr/bin/env python3
"""Pack the light (label + per-view score) part of a Stage 3 encode split into one npz for local CPU work.
Run on the remote host:  python3 pack_cache.py conf2   ->  ~/core2612/S3_MAIN/cache/conf2.npz"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
sys.path[:0] = [str(HOME / "i96_r1/code_v5/vendor_i94")]
import p2x_numeric as pn  # noqa: E402


def main(split):
    src = HOME / "core2612/S3_MAIN" / split
    files = sorted(src.glob("*/*.npz"))
    keys, X, L, P, GP, GL, GM, NUM, LAB = [], [], [], [], [], [], [], [], []
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta_json"]))
        # file stem = cond with '|'->'__' and '.'->'p'; lowercase 'p' only occurs in amplitude decimals
        cond = meta.get("condition") or f.stem.replace("__", "|").replace("p", ".")
        labels = json.loads(str(z["labels_json"]))
        keys.append([meta["base"], cond])
        X.append(z["x"]); L.append(z["lmp_views"]); P.append(z["p_views"])
        GP.append(z["grid_P"]); GL.append(z["grid_L"]); GM.append(z["grid_M"])
        NUM.append(pn.knn_profile(pn.prep(z["x"]), 4, 1))
        LAB.append(json.dumps(labels))
    out = HOME / "core2612/S3_MAIN/cache" / f"{split}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, keys_json=np.array(json.dumps(keys)), x=np.stack(X), lmp_views=np.stack(L),
                        p_views=np.stack(P), grid_P=np.stack(GP), grid_L=np.stack(GL), grid_M=np.stack(GM),
                        num=np.stack(NUM), labels_json=np.array(LAB))
    print(out, len(keys), hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1])
