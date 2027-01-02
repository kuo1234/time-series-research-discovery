"""Run from an isolated directory containing both evaluators and the FIX240 index."""
import json
import sys
from pathlib import Path

import numpy as np

import eval_part_v as new
import old_eval as old


def compare(folder, snapshot=None):
    release = new.indexed(Path("pr123_v_fix240.csv"), new.RELEASE_SHA)
    keys = {row["key"]: row for row in release.values()}
    published = (set(snapshot["scores"]) if snapshot else
                 {p.stem for p in folder.glob("*.json")})
    new.require(len(keys) == 450 and published and published <= keys.keys(), "bad score keys")
    result = dict(old=new.r.sha256(old.__file__), new=new.r.sha256(new.__file__),
                  numpy=np.__version__, scores={}, systems=list(new.SYSTEMS), changes=[],
                  candidates=0, budget=0)
    for key in sorted(published):
        ref = keys[key]
        row = dict(id=ref["id"], T=int(ref["T"]), train_end=int(ref["train_end"]))
        path = folder/f"{key}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        identity = meta["run_identity"]
        new.require(new.digest(json.dumps(identity, sort_keys=True).encode()) == new.IDENTITY_SHA
                    and identity["source_sha256"]["run_part_v.py"] == new.r.sha256(new.r.__file__),
                    "wrong scoring version")
        checked = new.verify_one(path, row, meta["x_sha256"], ref["npy_sha256"],
                                 identity, ref["values_sha256"])
        result["scores"][key] = checked["scores_npz_sha256"]
        scores = new.r.load_score_file(path, row["id"])
        cut = row["train_end"]
        starts = new.grid(row["T"], cut)
        result["candidates"] += len(starts)
        result["budget"] += (len(starts)+99)//100
        before, _ = old.systems(scores, cut)
        after, _ = new.systems(scores, cut)
        for name in new.SYSTEMS:
            pool = "max" if name == "B0_max" else "mean"
            a, bad = old.select(before[name], starts, pool)
            b, invalid = new.select(after[name], starts, pool)
            new.require(bad == invalid, f"mask mismatch: {key} {name}")
            if a != b:
                result["changes"].append(dict(key=key, system=name, old=a, new=b))
    return result


if __name__ == "__main__":
    frozen = json.loads(Path(sys.argv[2]).read_text()) if len(sys.argv) == 3 else None
    print(json.dumps(compare(Path(sys.argv[1]), frozen), sort_keys=True, indent=2))
