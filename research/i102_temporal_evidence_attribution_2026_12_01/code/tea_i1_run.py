"""tea_i1_run.py -- I1 per-window factorial with the renderer-held counterfactual c~ (PROTOCOL_I1.md).

For every event condition c of a base writes [21,240] float32 per arm (LMP_OEWK, LMP_M0, BASE_P):
  i1self|<arm>|<cond>   query = reference = c~
  i1xq|<arm>|<cond>     query = c,  reference = c~
  i1xr|<arm>|<cond>     query = c~, reference = c
(self c and self c- are in the Phase 1 factorial NPZ.)

usage: python tea_i1_run.py <p1_run_dir> <i1_dir> <out_dir> [--bases ...]
"""
import hashlib
import json
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import tea_core as tc

ARMS = ("LMP_OEWK", "LMP_M0", "BASE_P")


def main():
    ap = ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("i1", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--bases", nargs="*")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((a.run / "plan.json").read_text())
    entries = json.loads((a.run / "cache_manifest.json").read_text())["entries"]
    ledger = {}
    for line in (a.i1 / "ledger.jsonl").read_text().splitlines():
        d = json.loads(line)
        ledger[d["key"]] = d
    by_base = {}
    for c, e in zip(plan["cases"], entries, strict=True):
        by_base.setdefault(c["base"], {})[c["cond"]] = e
    for base, ent in by_base.items():
        if a.bases and base not in a.bases:
            continue
        path = a.out / f"{base}.npz"
        if path.exists():
            continue
        t0 = time.time()
        res = {}
        for cond, e in ent.items():
            if cond.split("|")[0] not in ("S", "WS"):
                continue
            with np.load(a.run / e["cache_path"]) as z:
                tok_c = {"global": z["global"]}
            f = a.i1 / "tokens" / f"{base}__{cond.replace('|', '~')}.npz"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == ledger[f"{base}|{cond}"]["file_sha256"], f
            with np.load(f) as z:
                tok_t = {"global": z["global_"]}
            for tag, q, r in (("i1self", tok_t, tok_t), ("i1xq", tok_c, tok_t), ("i1xr", tok_t, tok_c)):
                for arm, v in tc.window_vectors(q, r, ARMS, "OEWK").items():
                    res[f"{tag}|{arm}|{cond}"] = v.astype(np.float32)
            print(base, cond, f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(path, **res)
        (a.out / f"log_{base}.json").write_text(json.dumps(dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), arrays=len(res), seconds=time.time() - t0)))


if __name__ == "__main__":
    main()
