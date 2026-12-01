"""tea_run.py -- CPU token-swap factorial over the #97 P1 cache (0 encode, 0 training).

For every base (6) it writes one NPZ with per-window vectors [21,240] (float32, before overlap averaging):
  self|<rule>|<arm>|<cond>              query = reference = cond               rules OEWK (sealed), ALLJ (diagnostic)
  xq|OEWK|<arm>|<cond>                  query = cond, reference = partner(cond)  (partner: S -> N0, WS -> W|weak)
  xr|OEWK|<arm>|<cond>                  query = partner(cond), reference = cond
Together with self|OEWK|<arm>|<partner> this is the 2x2 query x reference factorial for adding the strong event.

usage: python tea_run.py <p1_run_dir> <out_dir> [--bases ...]
"""
import hashlib
import json
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import tea_core as tc


def partner(cond):
    p = cond.split("|")
    if p[0] == "S":
        return "N0"
    if p[0] == "WS":
        return f"W|{p[1]}"
    return None


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bases", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((a.run / "plan.json").read_text())
    cache = json.loads((a.run / "cache_manifest.json").read_text())
    by_base = {}
    for c, e in zip(plan["cases"], cache["entries"], strict=True):
        assert c["index"] == e["index"]
        by_base.setdefault(c["base"], {})[c["cond"]] = e
    log = {}
    for base, entries in by_base.items():
        if a.bases and base not in a.bases:
            continue
        path = a.out / f"{base}.npz"
        if path.exists():
            continue
        t0 = time.time()
        tok = {}
        for cond, e in entries.items():
            f = a.run / e["cache_path"]
            assert file_sha(f) == e["cache_sha256"], f
            with np.load(f) as z:
                tok[cond] = {k: z[k] for k in ("global", "tile")}
        res = {}
        for cond in entries:
            for rule in ("OEWK", "ALLJ"):
                arms = tc.ARMS if rule == "OEWK" else tuple(x for x in tc.ARMS if x != "LMP_M0")
                for arm, v in tc.window_vectors(tok[cond], tok[cond], arms, rule).items():
                    res[f"self|{rule}|{arm}|{cond}"] = v.astype(np.float32)
            p = partner(cond)
            if p:
                for tag, q, r in (("xq", cond, p), ("xr", p, cond)):
                    for arm, v in tc.window_vectors(tok[q], tok[r], tc.ARMS, "OEWK").items():
                        res[f"{tag}|OEWK|{arm}|{cond}"] = v.astype(np.float32)
            print(base, cond, f"{time.time() - t0:.0f}s", flush=True)
        tmp = path.with_suffix(".pending.npz")
        np.savez_compressed(tmp, **res)
        tmp.rename(path)
        log[base] = dict(sha256=file_sha(path), arrays=len(res), seconds=time.time() - t0)
        (a.out / f"log_{base}.json").write_text(json.dumps(log[base], indent=1))


if __name__ == "__main__":
    sys.exit(main())
