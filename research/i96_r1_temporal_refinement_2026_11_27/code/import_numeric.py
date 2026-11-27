"""Re-key the archived #95 numeric baseline scores (kuo:~/i94_resume_547f3e9.vZVC7Q/numeric_core, 0 encode) onto the i96
condition set after checking that every label set is identical to the i96 fixture rebuild (same vendored i94_fixture)."""
from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import i96_core  # noqa: F401
import i94_fixture as fx

ARMS = ("num:knn1_m4", "num:knn1_m16", "num:knn_ens", "num:knn3_ens", "num:num_ens", "num:diff1")
STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")


def main():
    ap = ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    (a.output / "scores").mkdir(parents=True, exist_ok=True)
    (a.output / "meta").mkdir(exist_ok=True)
    summary = {"archive": str(a.archive), "bases": {}}
    for base in fx.bases("DEV"):
        cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
        src = a.archive / "scores" / f"{base.name}.npz"
        z = np.load(src)
        old = json.loads((a.archive / "meta" / f"{base.name}.json").read_text())
        res = {}
        for cond, case in cases.items():
            assert old[cond]["labels"] == json.loads(json.dumps(case["labels"])), (base.name, cond)
            for arm in ARMS:
                res[f"{arm.replace('num:', 'NUM_')}|{cond}"] = z[f"{arm}|{cond}"]
        np.savez_compressed(a.output / "scores" / f"{base.name}.npz", **res)
        (a.output / "meta" / f"{base.name}.json").write_text(json.dumps({c: {"labels": v["labels"], "meta": v["meta"]} for c, v in cases.items()}))
        summary["bases"][base.name] = {"src_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "n": len(res)}
    (a.output / "import_summary.json").write_text(json.dumps(summary, indent=2))
    print("ok", len(summary["bases"]))


if __name__ == "__main__":
    main()
