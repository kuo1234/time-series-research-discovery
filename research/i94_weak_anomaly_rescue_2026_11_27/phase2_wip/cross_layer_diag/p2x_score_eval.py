"""Evaluate DEV score stores together using the same out-of-base normal pools."""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

import i94_fixture as fx
from p2x_eval import eval_all


def store_contract(directory):
    bases = {base.name: base for base in fx.bases("DEV")}
    journal = directory / "run_summary.json"
    if journal.exists():
        run = json.loads(journal.read_text())
        if run["split"] != "DEV" or set(run["bases"]) != set(bases):
            raise ValueError(f"incomplete or non-DEV vision manifest: {directory}")
        weak, strong, positions = (run[k] for k in ("weak", "strong", "positions"))
        methods = {f"{mode}:{arm}" for mode in run["modes"]
                   for arm in (("M0", "OEWK", "M0g", "OEWKg") if mode == "RS_SOFT" else ("M0", "OEWK"))}
        return bases, weak, strong, positions, methods, run["bases"]
    # The numeric runner predates manifests. Match its CORE/LITE grid exactly.
    markers = json.loads((directory / "meta" / f"{next(iter(bases))}.json").read_text())
    positions = fx.POS_CORE if any(k.endswith("|NEAR") for k in markers) else fx.POS_LITE
    from p2x_numeric import all_scores
    methods = {f"num:{name}" for name in all_scores(np.zeros(fx.T))}
    return bases, fx.WEAK_CORE, fx.STRONG_CORE, positions, methods, None


def load_stores(directories):
    scores, meta = defaultdict(lambda: defaultdict(dict)), defaultdict(dict)
    for directory in directories:
        bases, weak, strong, positions, methods, manifest = store_contract(directory)
        files = sorted((directory / "scores").glob("*.npz"))
        if {p.stem for p in files} != set(bases):
            raise ValueError(f"incomplete base set: {directory}")
        for path in files:
            base = path.stem
            labels = json.loads((directory / "meta" / f"{base}.json").read_text())
            expected = fx.conditions(bases[base], weak, strong, positions)
            expected_meta = {k: {"labels": v["labels"], "meta": v["meta"]} for k, v in expected.items()}
            if labels != expected_meta:
                raise ValueError(f"fixture contract mismatch: {directory} {base}")
            if manifest and hashlib.sha256(path.read_bytes()).hexdigest() != manifest[base]["sha256"]:
                raise ValueError(f"score digest differs from manifest: {path}")
            expected_keys = {f"{method}|{cond}" for method in methods for cond in expected
                             if not method.startswith("FIX0:") or cond.startswith("WS|")}
            for cond, value in labels.items():
                if cond in meta[base] and meta[base][cond] != value:
                    raise ValueError(f"fixture mismatch at {base}: {cond}")
                meta[base][cond] = value
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != expected_keys:
                    raise ValueError(f"score keys differ from fixture/method contract: {path}")
                for key in archive.files:
                    method, _, cond = key.partition("|")
                    if cond not in labels or cond in scores[base][method]:
                        raise ValueError(f"missing metadata or duplicate score at {base}: {key}")
                    scores[base][method][cond] = archive[key]
    if not scores:
        raise ValueError("no score archives")
    return scores, meta


def evaluate_method(method):
    oracle = method.startswith("FIX0:")
    baseline = method.replace("FIX0:", "OWN:", 1)
    required = (method, baseline) if oracle else (method,)
    selected = {b: {k: per[k] for k in required if k in per} for b, per in SCORES.items()}
    spec = {method: {"calib": baseline, "pair": baseline}} if oracle else None
    frame = eval_all(selected, META, spec, calibs=("pooled_other_bases_normal",),
                     with_vus=WITH_VUS, methods=(method,))
    if frame.empty:
        raise ValueError(f"no calibrated rows for {method}")
    return frame


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stores", type=Path, nargs="+")
    parser.add_argument("--skip-vus", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    global SCORES, META, WITH_VUS
    SCORES, META = load_stores(args.stores)
    WITH_VUS = not args.skip_vus
    methods = sorted({method for per in SCORES.values() for method in per})
    # The read-only score arrays are shared copy-on-write on the Linux runner.
    with mp.get_context("fork").Pool(min(args.workers, len(methods))) as pool:
        frames = pool.map(evaluate_method, methods)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(args.output, index=False)
    print(f"{len(SCORES)} bases, {len(methods)} methods, {len(frame)} calibrated rows", flush=True)


if __name__ == "__main__":
    main()
