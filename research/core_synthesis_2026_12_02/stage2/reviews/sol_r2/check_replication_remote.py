"""Rebuild all 24 gate/tau vectors from archived normals; emit no data arrays."""
import csv
import importlib
import json
from pathlib import Path
import sys

import numpy as np

root = Path.home() / "core2612/S2_S2B_routing"
sys.path.insert(0, str(root))
r = importlib.import_module("run_replication24")
manifest = json.loads((root / "manifest.json").read_text())
assert r.sha_file(r.PREREG) == r.PREREG_SHA == manifest["prereg_sha256"]
assert r.sha_file(Path(r.__file__)) == manifest["source_hashes"]["core2612/S2_S2B_routing/run_replication24.py"]
bases = sorted(manifest["replication_bases"])
data = {}
with np.load(root / "raw_num_cache.npz", allow_pickle=False) as cache:
    for base in bases:
        with np.load(r.STAGE_A / "scores" / f"{base}.npz", allow_pickle=False) as archive:
            for c in ("N0", "N1"):
                data[base, c] = {arm: archive[f"{arm}|{c}"].astype(float) for arm in r.SCORE_ARMS}
                data[base, c]["raw"] = cache[f"RAW|{base}|{c}"]
                data[base, c]["NUM_knn1_m4"] = cache[f"NUM_knn1_m4|{base}|{c}"]
with (root / "thresholds.csv").open() as handle:
    recorded = {(s["held_base"], s["method"]): s for s in csv.DictReader(handle)
                if s["dataset"] == "REPLICATION24"}
gates = r.fold_gates(bases, data)
for held, gate in gates.items():
    rest = [case for (b, c), case in data.items() if b != held]
    def cutoff(vectors, far):
        points = np.concatenate(vectors)
        allowed = int(far * len(points))
        return np.sort(points)[-1 - allowed]
    assert gate["n_calibration_bases"] == 23 and len(rest) == 46
    for k, arm in (("lmp_hi", "BASE_LMP"), ("num_hi", "NUM_knn1_m4"), ("tile_hi", "TILE_P")):
        assert gate[k] == cutoff([case[arm] for case in rest], .001)
    routed = [r.make_scores(case, gate)[0] for case in rest]
    for m in r.METHODS:
        row = recorded[held, m]
        for k, v in gate.items():
            assert float(row[k]) == v
        assert cutoff([case[m] for case in routed], .01) == float(row["tau_1pct"])
print("All 216 recorded replication gates/tau rows rebuilt exactly from other-23 archived normals")
with (root / "score_hashes.csv").open() as handle:
    hashes = {(s["base"], s["cond"]): s["score_sha256"] for s in csv.DictReader(handle)
              if s["dataset"] == "REPLICATION24" and s["method"] == r.CANDIDATES[0]}
with np.load(root / "raw_num_cache.npz", allow_pickle=False) as cache:
    for base in bases:
        with np.load(r.STAGE_A / "scores" / f"{base}.npz", allow_pickle=False) as archive:
            for _, c in (key for key in hashes if key[0] == base):
                row = {arm: archive[f"{arm}|{c}"].astype(float) for arm in r.SCORE_ARMS}
                num = cache[f"NUM_knn1_m4|{base}|{c}"]
                row["NUM_knn1_m4"] = num
                scores, _ = r.make_scores(row, gates[base])
                lmp = row["BASE_LMP"]
                selected = np.zeros(r.T, dtype=bool)
                gate = gates[base]
                cut = np.diff(np.r_[False, lmp > gate["lmp_hi"], False].astype(int))
                for a, b in zip(np.flatnonzero(cut == 1), np.flatnonzero(cut == -1)):
                    hits = np.flatnonzero(num[a:b] > gate["num_hi"]) + a
                    if len(hits):
                        selected[hits[0]:hits[-1] + 1] = True
                z_lmp = r.robust_z(lmp)
                expected = 0.5 * (z_lmp + r.robust_z(num))
                expected[selected] = np.maximum(expected[selected], z_lmp[selected])
                np.testing.assert_array_equal(scores[r.CANDIDATES[0]], expected)
                assert r.sha_array(expected) == hashes[base, c]
print("Frozen stitched-only formula exactly reproduces all", len(hashes), "archive score hashes")
