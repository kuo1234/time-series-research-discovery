"""Standard library replay of both frozen decisions from lossless curve text."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parents[1] / "S12_X/P1B_P2A"
PARTS = ("full", "left", "right")
NEG = ("walk", "AR0.5", "AR0.9", "AR0.99", "slow", "drift", "pink", "white")
PERIODS = (33, 35, 37, 40, 44, 48, 55, 79, 126, 183, 259, 347, 453, 520, 587)


def peak(c, neighbor):
    cutoff = max(c[1:]) - .05
    for j in range(1, len(c)):
        if (c[j] >= cutoff
                and (j == 1 and not neighbor or c[j] >= c[j-1])
                and (j+1 == len(c) or c[j] >= c[j+1])):
            return 28+4*j, c[j]
    return 0, -math.inf


def estimate(curves, neighbor):
    peaks = [peak(c, neighbor) for c in curves]
    h = peaks[0][0]
    active = all(v >= .25 and abs(lag-h) <= max(8, .1*h) for lag, v in peaks)
    return (h if active else 0), peaks[1][0], peaks[2][0]


def load():
    idx = json.loads((ROOT/"index.json").read_text())
    path = ROOT/"curves.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == idx["csv"]
    for f in ("run8.py", "validate7.py", "score.py", "encode.py", "run.sh"):
        assert hashlib.sha256(((ROOT if f == "run8.py" else OLD)/f).read_bytes()).hexdigest() == idx["code"][f]
    s = idx["starts"]
    prior = json.loads((OLD/"index7.json").read_text())
    assert s not in prior["starts"].values()
    assert all(idx["code"][name] == sha for name, sha in prior["code"].items())
    assert len(s) == 77 and s[0] == 0 and s[-1] == 4560
    assert all(x % 4 == 0 and abs(x-60*i) <= 24 for i, x in enumerate(s))
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["input_sha"] for r in rows}) == 376
    with (OLD/"validation7.csv").open() as f:
        assert not {r["input_sha"] for r in csv.DictReader(f)} & {r["input_sha"] for r in rows}
    for i, r in enumerate(rows):
        assert int(r["i"]) == i
        r["p"] = int(r["p"] or 0)
        if i < 216:
            assert r["kind"] == ("stable" if i < 180 else "speed")
            assert r["p"] == (PERIODS + (37, 126, 347))[i//12]
            assert float(r["phase"]) == (.19, .73)[i//6 % 2]
            assert float(r["harmonic"]) == (.25, 2.)[i//3 % 2]
            assert float(r["sigma"]) == (.03, .15, .4)[i % 3]
        else:
            assert r["kind"] == NEG[(i-216)//20] and not r["p"]
        curves = [list(map(float, r[k].split())) for k in PARTS]
        assert all(len(c) == 144 and all(map(math.isfinite, c)) for c in curves)
        r["ties"] = sum(c[1:].count(max(c[1:])) > 1 for c in curves)
        r["descending"] = all(c[0] > c[1] for c in curves)
        r["原"] = estimate(curves, False)
        r["修"] = estimate(curves, True)
        assert r["原"][0] == int(r["original"])
    return rows


def close(lag, p):
    return abs(lag-p) <= .1*p


def render(rows):
    lines = ["# PERIOD8｜原法與真左鄰", ""]
    stable = rows[:180]
    near = stable[:72]
    groups = [("全體", stable), ("近界", near), ("格外", [r for r in stable if r["p"] % 4]),
              ("長週期", [r for r in stable if r["p"] >= 347])]
    for key in ("p", "sigma", "harmonic"):
        for v in dict.fromkeys(r[key] for r in stable):
            groups.append((f"{key}={v}", [r for r in stable if r[key] == v]))
    lines += ["穩定組別|臂|N|答對|拒答|倍頻 P/2|半頻 2P|其他錯答|最近格",
              "---|---|---:|---:|---:|---:|---:|---:|---:"]
    for name, group in groups:
        for arm in ("原", "修"):
            pairs = [(r[arm][0], r["p"]) for r in group]
            correct, twice, half = [sum(close(h, p*f) for h, p in pairs) for f in (1, .5, 2)]
            reject = sum(not h for h, p in pairs)
            nearest = sum(abs(h-p) == min(p % 4, -p % 4) for h, p in pairs)
            other = len(group)-correct-reject-twice-half
            lines.append(f"{name}|{arm}|{len(group)}|{correct}|{reject}|{twice}|{half}|{other}|{nearest}")
    lines += ["", "負例|臂|N|誤開|拒答|開且報 32|三段均 28>32", "---|---|---:|---:|---:|---:|---:"]
    passed = all(sum(close(r["修"][0], r["p"]) for r in g)*5 >= 4*len(g)
                 for g in (stable, near))
    for kind in NEG:
        g = [r for r in rows if r["kind"] == kind]
        for arm in ("原", "修"):
            lags = [r[arm][0] for r in g]
            opened = len(g)-lags.count(0)
            descending = sum(r["descending"] for r in g)
            lines.append(f"{kind}|{arm}|{len(g)}|{opened}|{lags.count(0)}|{lags.count(32)}|{descending}")
            if arm == "修" and opened > 1:
                passed = False
    lines += ["", "變速起始 P|臂|N|開|拒答|左峰答對|右峰答對", "---|---|---:|---:|---:|---:|---:"]
    for p in (37, 126, 347):
        for arm in ("原", "修"):
            g = [r[arm] for r in rows[180:216] if r["p"] == p]
            off = sum(not h for h, l, r in g)
            left = sum(close(l, p) for h, l, r in g)
            right = sum(close(r, 1.3*p) for h, l, r in g)
            lines.append(f"{p}|{arm}|{len(g)}|{len(g)-off}|{off}|{left}|{right}")
    lines += ["", f"全域最高並列：{sum(r['ties'] for r in rows)}/{3*len(rows)} 段。",
              f"穩定例全段最終答案改變（含拒答）：{sum(r['原'][0]!=r['修'][0] for r in stable)}/{len(stable)}。",
              f"修正臂聯合判定：{'通過' if passed else '未通過'}。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    # A false endpoint may yield to another near-maximum, or leave no peak.
    assert peak([.9, .6, .3, .58], False)[0] == 32
    assert peak([.9, .6, .3, .58], True)[0] == 40
    assert peak([.9, .6, .3, .51], True)[0] == 0
    assert peak([.6, .6, .3], True)[0] == 32
    table = render(load())
    dest = ROOT/"TABLES.md"
    if args.check:
        if dest.read_text() != table:
            raise SystemExit("TABLES_MISMATCH")
        print("TABLES_MATCH")
    else:
        dest.write_text(table)
