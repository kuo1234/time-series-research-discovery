"""Label-free AD v1 predictions, including all parent decisions and peak ties."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))

ALPHAS = (.1, .01, .001)
DIRECTIONS = ("F", "Bi")
AX = tuple(f"A{i:02b}" for i in range(4))
BX = tuple(f"B{i:02b}" for i in range(4))
DX = tuple(f"D{i:03b}" for i in range(8))
ROT = ("rot1", "rot2", "rot3")
POINTS = ("A", *AX, "B", *BX, "C", "D", *DX, "v3_P", "align_MS", "within000",
          "within111", "local_P", "overview_P", *ROT)
FULL = ("A", "D", "A+D", "A+D000")
CONTROLS = ("support", "protect", "top", "trim")
SHIFTS = {"D000_delayed16": -16, "D000_advanced16": 16}
LEGACY = ("A", "B", "D", "B00", "D000", "A+B", "A+D", "B+D", "A+B00",
          "A+D000", "A+overview_P")
MARKS = ("A", "D", "D000", "local_P", "overview_P", "LG", "LM_0", "GM_0",
         "LGM_0", "LGM", "LG_rank", *ROT, "D_delayed16", "D_advanced16")
ALARM_COLUMNS = ("arm direction alpha parent parent_id start end threshold peak_score "
                 "support_A support_D protected rescued action reason new_start new_end").split()
MARKER_COLUMNS = "arm direction alpha parent_id marker candidates score tied peak".split()


def arms(old=False):
    singles = ("A", "B", "D", "overview_P", *BX, *DX, *(() if old else AX))
    pairs = tuple("A+" + k for k in ("D", "B", "overview_P", *DX, *SHIFTS))
    return singles + pairs + (("A+B00", "B+D") if old else ("A00+D", "A00+D000"))


def locators(arm, old=False):
    if arm in CONTROLS:
        return ("LGM_0",)
    names = [arm, "LGM_0"]
    if arm in FULL or (old and arm in LEGACY):
        names.extend(MARKS)
        if old:
            names.extend(("B", "C"))
    if arm == "A+D":
        names.extend("LGM_0_" + rot for rot in ROT)
    return tuple(dict.fromkeys(names))


def Z(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite Z input")
    if x.min() == x.max():
        return np.zeros_like(x)
    return (x - x.mean()) / x.std()


def F(x):
    return pd.Series(x, dtype=float).ewm(span=max(1, len(x) // 100), adjust=True).mean().to_numpy()


def Bi(x):
    return (F(x) + F(x[::-1])[::-1]) / 2


def q(x, alpha):
    return float(x.mean() + ndtri(1 - alpha) * x.std())


def shift(x, k):
    return x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]


def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0])).tolist()
    return list(zip(edges[::2], edges[1::2], strict=True))


def peak(x, a, b):
    part = x[a:b]
    p = a + int(part.argmax())
    ties = np.flatnonzero(part == x[p]) + a
    return p, float(x[p]), ";".join(map(str, ties.tolist()))


def signals(v, methods):
    raw = {**v, **{name: shift(v["D000"], k) for name, k in SHIFTS.items()}}
    z = {k: Z(x) for k, x in raw.items()}
    l, g, m = z["local_P"], z["overview_P"], z["D000"]
    out = dict(raw, LG=l+g, LM_0=l+m, GM_0=g+m, LGM_0=l+g+m, LGM=l+g+z["D"],
               LG_rank=rankdata(l)/len(l) + rankdata(g)/len(g),
               D_delayed16=shift(v["D"], -16), D_advanced16=shift(v["D"], 16))
    for rot in ROT:
        out["LGM_0_" + rot] = z[rot] + g + m
    for arm in methods:
        if "+" in arm:
            a, b = arm.split("+")
            out[arm] = z[a] + z[b]
    return out


def decisions(parents, score, strong, quota):
    top = sorted(parents, key=lambda r: (-r["peak_score"], r["start"]))[:quota]
    selected = {r["parent_id"] for r in top}
    for row in parents:
        a, b = row["start"], row["end"]
        both = row["support_A"] and row["support_D"]
        rescue = not both and row["protected"]
        for arm, keep, reason in (
            ("support", both, "both" if both else "unsupported"),
            ("protect", both or rescue, "both" if both else "short_peak" if rescue else "unsupported"),
            ("top", row["parent_id"] in selected, "equal_quota"),
        ):
            yield dict(row, arm=arm, action="keep" if keep else "delete", reason=reason,
                       rescued=int(arm == "protect" and rescue),
                       new_start=a if keep else "", new_end=b if keep else "")
        core = np.flatnonzero(score[a:b] > strong) + a
        i, j = a, b
        if len(core):
            p = row["_peak"]
            i, j = min(p, int(core[0])), max(p, int(core[-1])) + 1
        yield dict(row, arm="trim", action="trim" if (i, j) != (a, b) else "keep",
                   reason="envelope" if len(core) else "empty_core", new_start=i, new_end=j)


def predict(points: dict[str, np.ndarray], T: int) -> tuple[list[dict], list[dict]]:
    old = set(points) == set(POINTS) - set(AX)
    if T <= 0 or (not old and set(points) != set(POINTS)):
        raise ValueError("wrong point inventory")
    for name, x in points.items():
        if x.shape != (T,) or x.dtype != "<f8" or not np.isfinite(x).all():
            raise ValueError("invalid points: " + name)
    for name, alias in (("A", "A11"), ("B", "B11"), ("D", "D111")):
        if alias in points and not np.array_equal(points[name], points[alias]):
            raise ValueError("alias mismatch: " + name)
    methods = arms(old)
    raw = signals(points, methods)
    short = raw["local_P"] > q(raw["local_P"], .001)
    confirm = ((raw["overview_P"] > q(raw["overview_P"], .01)) |
               (raw["D000"] > q(raw["D000"], .01)))
    alarms, markers = [], []
    keys = tuple(dict.fromkeys(k for arm in methods for k in arm.split("+")))
    forward = {k: F(raw[k]) for k in keys}
    for direction in DIRECTIONS:
        sm = forward if direction == "F" else {
            k: (forward[k] + F(raw[k][::-1])[::-1]) / 2 for k in keys}
        z = {k: Z(x) for k, x in sm.items()}
        support = [sm[k] > q(sm[k], .1) for k in ("A", "D")]
        for arm in methods:
            if "+" in arm:
                x, y = arm.split("+")
                score = z[x] + z[y]
            else:
                score = sm[arm]
            if not np.isfinite(score).all():
                raise ValueError("nonfinite score: " + arm)
            names = locators(arm, old)
            for alpha in ALPHAS:
                threshold = q(score, alpha)
                parents, primary = [], []
                for idx, (a, b) in enumerate(intervals(score > threshold)):
                    protected = any(confirm[max(a, p-4):min(b, p+5)].any()
                                    for p in np.flatnonzero(short[a:b]) + a)
                    row = dict(arm=arm, direction=direction, alpha=alpha, parent=arm,
                               parent_id=idx, start=a, end=b, threshold=threshold,
                               peak_score=float(score[a:b].max()),
                               support_A=int(support[0][a:b].any()), support_D=int(support[1][a:b].any()),
                               protected=int(protected), rescued=0, action="keep", reason="original",
                               new_start=a, new_end=b)
                    alarms.append(row)
                    for name in names:
                        p, value, candidates = peak(raw[name], a, b)
                        mark = dict(arm=arm, direction=direction, alpha=alpha, parent_id=idx,
                                    marker=name, candidates=candidates, score=value,
                                    tied=int(";" in candidates), peak=p)
                        markers.append(mark)
                        if arm == "A+D" and name == "LGM_0":
                            primary.append(mark)
                            parents.append(dict(row, _peak=p))
                if parents:
                    quota = sum((r["support_A"] and r["support_D"]) or r["protected"]
                                for r in parents)
                    for child in decisions(parents, score, q(score, .01), quota):
                        child.pop("_peak")
                        alarms.append(child)
                        if child["action"] != "delete":
                            markers.append(dict(primary[child["parent_id"]], arm=child["arm"]))
    return alarms, markers
