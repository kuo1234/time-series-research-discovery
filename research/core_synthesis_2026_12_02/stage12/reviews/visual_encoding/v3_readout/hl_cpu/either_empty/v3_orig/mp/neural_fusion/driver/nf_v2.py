"""Frozen tri-v2 FULL (f2f88625, Owner-declared frozen and published) as the V2 arm.

Read-only: tri_v2/driver/detect.py and tri_v2/calibration/calibration.csv are loaded
by file path from $NF_WORK/v2 (git archive of f2f88625) under a unique module name.
Nothing is re-implemented except the five-line H construction needed for the
NF_QUIET strength (RUN.md quiet 1); it is checked against v2's own ORIG / X
strengths on every replayed series.
"""
import csv
import importlib.util
from functools import lru_cache

import numpy as np

import legacy
import nf

V2_SHA = "f2f886257e555685bc51ccd8c4da20952566a168"
V2_CAL_SHA = "d68e37578257bca43d1cb7ea0f7e4bbc9cb37e489b057ad7dd8a9fb1fa4cec7b"
V2_CPU_ZIP_SHA = "df0f80c07bd427d9cf1e27ad9ef702d5dcc06994b75986d7b4c3819ca7567907"
V2_RELEASE = "s12-tri-v2-cpu-f2f8862"
V2_PR_COMMENT = 7898876899
# neural-v1 arm name -> tri-v2 method name
ARMS = {"V2": "FULL", "V2_PICK": "PICK"}
QUIET_ARM = "V2_QUIET95"  # v2's own frozen QUIET95_FULL, alpha 0.1 only, segment subset
KEEP = ("FULL", "PICK", "QUIET95_FULL")


def tree():
    return legacy.work() / "v2" / legacy.MP_REL / "tri_v2"


@lru_cache(maxsize=1)
def detect():
    path = tree() / "driver" / "detect.py"
    spec = importlib.util.spec_from_file_location("nf_v2_detect", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def files():
    """Digests of the v2 files this run executes or reads."""
    return {"tri_v2/driver/detect.py": nf.digest(tree() / "driver" / "detect.py"),
            "tri_v2/calibration/calibration.csv": nf.digest(tree() / "calibration" / "calibration.csv"),
            "tri_v2/protocol.json": nf.digest(tree() / "protocol.json")}


@lru_cache(maxsize=1)
def calibration():
    """Same checks as tri-v2 calibrate.load(); returns {(T, method, direction): c}."""
    path = tree() / "calibration" / "calibration.csv"
    if nf.digest(path) != V2_CAL_SHA:
        raise ValueError("v2 calibration digest")
    d = detect()
    table, seen = {}, set()
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = int(r["T"]), r["method"], r["direction"]
            n, k = int(r["n"]), int(r["k"])
            if (key in seen or key[0] not in (1440, 2880, 5760) or float(r["alpha"]) != .1
                    or key[1] not in d.QUIET or key[2] not in d.DIRECTIONS or n < 0 or k != (95 * (n + 1) + 99) // 100):
                raise ValueError("invalid calibration cell")
            seen.add(key)
            if k > n or r["status"] == "INSUFFICIENT":
                if r["status"] != "INSUFFICIENT" or r["c"] != "NA":
                    raise ValueError("invalid missing calibration")
                continue
            table[key] = float(r["c"])
            if r["status"] != "PASS" or not np.isfinite(table[key]):
                raise ValueError("invalid calibration threshold")
    return table


def points29(path):
    with np.load(path, allow_pickle=False) as f:
        names = detect().POINTS
        missing = set(names) - set(f.files)
        if missing:
            raise ValueError(f"missing v2 points {sorted(missing)}")
        return {k: f[k] for k in names}


def run(points, T):
    """-> (full v2 result dict, {(method, direction, alpha): [(start, end, peak, strength, mask_id), ...]})
    for FULL, PICK and QUIET95_FULL. Each list is sorted and disjoint."""
    res = detect().predict(points, int(T), calibration())
    out = {}
    for r in res["alarms"]:
        if r["method"] in KEEP:
            s = r["strength"]
            out.setdefault((r["method"], r["direction"], float(r["alpha"])), []).append(
                (int(r["start"]), int(r["end"]), int(r["peak"]), float(s) if s != "NA" else float("nan"),
                 r["mask_id"]))
    for k, v in out.items():
        v.sort()
        assert all(v[i][1] <= v[i + 1][0] for i in range(len(v) - 1)), ("overlapping v2 alarms", k)
        assert all(a <= p < b for a, b, p, _, _ in v), ("peak outside", k)
    return res, out


def zH(points, direction):
    """Full-length Z(H_A), Z(H_X), Z(H_Y) exactly as tri-v2 detect._predict builds them."""
    d = detect()
    A, B, D = (points[k] for k in ("A", "B", "D000"))
    forward = tuple(map(d.F, (A, B, D)))
    sm = forward if direction == "F" else tuple((x + d.F(y[::-1])[::-1]) / 2 for x, y in zip(forward, (A, B, D)))
    z = tuple(map(d.Z, sm))
    H = dict(A=sm[0], X=z[0] + z[1], Y=z[0] + z[2])
    return {k: d.Z(x) for k, x in H.items()}


def check_zH(points, res):
    """v2's own ORIG and X strengths must equal max Z(H) over each segment (bitwise)."""
    bad = 0
    zz = {direction: zH(points, direction) for direction in nf.DIRECTIONS}
    for r in res["alarms"]:
        if r["method"] in ("ORIG", "X") and float(r["alpha"]) == .1:
            z = zz[r["direction"]]["A" if r["method"] == "ORIG" else "X"]
            bad += float(z[r["start"]:r["end"]].max()) != float(r["strength"])
    return bad


def nf_strength(points, direction, segs, zz=None):
    """NF_QUIET strength for V2: max over final positive positions of
    max(Z(H_A), Z(H_X), Z(H_Y)); -inf without alarms."""
    if not segs:
        return float("-inf")
    zz = zz or zH(points, direction)
    m = np.maximum(np.maximum(zz["A"], zz["X"]), zz["Y"])
    return float(max(m[s[0]:s[1]].max() for s in segs))


def summary(res, direction, alpha):
    """Proposal / split summary of one setting (for v2_replay.csv.gz)."""
    par = [r for r in res["parents"] if r["direction"] == direction and float(r["alpha"]) == alpha]
    dec = [r for r in res["decisions"] if r["direction"] == direction and float(r["alpha"]) == alpha
           and r["method"] == "FULL"]
    props = [r for r in res["proposals"] if r["direction"] == direction and float(r["alpha"]) == alpha
             and r["method"] == "FULL"]
    children = sum(1 for r in res["alarms"] if r["direction"] == direction and float(r["alpha"]) == alpha
                   and r["method"] == "FULL")
    segments = sum(r["reason"] in ("split", "single") for r in dec)
    return dict(parents_A=sum(r["arm"] == "A" for r in par), parents_X=sum(r["arm"] == "X" for r in par),
                parents_Y=sum(r["arm"] == "Y" for r in par),
                guard_kept_X=sum(r["kept"] == 1 and r["reason"] not in ("split", "single") for r in dec),
                guard_deleted_X=sum(r["kept"] == 0 for r in dec),
                proposals=len(props), proposals_qualified=sum(r["qualified"] == 1 for r in props),
                added_components=len({r["component_id"] for r in props if r["reason"] == "added"}),
                segments=segments, split_segments=sum(r["reason"] == "split" for r in dec),
                children=children, final_cuts=children - segments)


DETAIL = {"parents": None, "proposals": ("FULL",), "candidates": ("FULL",), "decisions": ("FULL", "QUIET95_FULL"),
          "cuts": ("FULL",), "alarms": KEEP}


def detail(res, batch, key):
    """FULL-related v2 intermediates (sources, keep/delete, candidates, cuts, alarms) as
    tuples in tri-v2's own column order, prefixed by batch and key."""
    cols = detect().COLUMNS
    out = {}
    for name, methods in DETAIL.items():
        out[name] = [(batch, key) + tuple(r.get(c, "NA") for c in cols[name]) for r in res[name]
                     if methods is None or r["method"] in methods]
    return out


def detail_columns(name):
    return ["batch", "key"] + list(detect().COLUMNS[name])
