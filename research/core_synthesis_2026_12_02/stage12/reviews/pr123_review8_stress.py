"""Extra cost and tie diagnostics for release v1. Run after pr123_review8.py."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import pr123_review8 as rev


def shape(ix):
    x = np.sort(ix)
    return sorted(
        tuple(np.diff(group))
        for group in np.split(x, np.flatnonzero(np.diff(x) > 4) + 1)
    )


def replay(root, r):
    key = Path(r["file"]).stem
    with np.load(root / r["file"], allow_pickle=False) as src:
        y = src["label"].ravel()
    p = root / "e0_scores" / (key + ".npz")
    c = int(json.loads(p.with_suffix(".json").read_text())["train_end"])
    with np.load(p, allow_pickle=False) as z:
        b = z["L12_B0"]
        o = rev.zscale(z["L12_OM-PERM"], c)
    start = np.arange(c, len(y) // 60 * 60 - 239, 60)
    k = (len(start) + 99) // 100
    ev = np.flatnonzero(np.diff(np.r_[0, y[c:], 0].astype(int))).reshape(-1, 2) + c
    l, u = rev.bounds(start, ev)
    results = {}
    means = [rev.window(x[c : start[-1] + 240]).mean(1, dtype=float) for x in (b, o)]
    original = {}
    for mode, keys in [
        ("early", (start,)),
        ("late", (-start,)),
        ("adverse", (start, u - l)),
    ]:
        a, q = [np.lexsort((*keys, -v)) for v in means]
        base = rev.pick(a, k)
        num = rev.cells(base) // 4
        choices = {
            "B0": base,
            "240": rev.pick(a, k, 4),
            "480": rev.pick(a, k, 8),
            "480.OM": rev.alternate(a, q, k, gap=8),
            "120.OM": rev.alternate(a, q, k),
        }
        for name in ("240", "480", "480.OM"):
            choices["floor." + name] = choices[name][:num]
        for name, b2 in [("run.B0", a), ("run.OM", q)]:
            ix, fallback = rev.relocate(base, a, b2, split_at=5)
            assert shape(ix) == shape(base) and not fallback
            choices[name] = ix
        if mode == "early":
            original = choices
        for name, ix in choices.items():
            events = np.zeros(len(ev), bool)
            points = np.zeros(len(y), bool)
            for t in ix:
                events[l[t] : u[t]] = True
                points[start[t] : start[t] + 240] = True
            assert points.sum() == 60 * rev.cells(ix)
            count = int((points & ~np.r_[False, points[:-1]]).sum())
            results[mode, name] = [
                int(events.sum()),
                int((l[ix] == u[ix]).sum()),
                int((points & (y == 0)).sum()),
                count,
                int(set(ix) != set(original[name])),
            ]
    return r["group"], len(ev), results


def test(root):
    checked = rev.verify(root)
    assert checked == 1495
    data = [
        replay(root, r)
        for r in rev.read(root / "series_index.csv")
        if r["pool"] == "E0"
    ]
    g, n, seq = zip(*data)
    g, n = map(np.asarray, (g, n))
    ok = n > 0
    print(
        "Policy, method, hits, FP, normal points in union, reading runs, IDs differing from early, group gain vs same-tie B0 and marginal 95%"
    )
    values = {}
    for mode, name in seq[0]:
        z = np.array([d[mode, name] for d in seq])
        values[mode, name] = rev.grouped(100 * z[ok, 0] / n[ok], g[ok])
        print(
            mode, name, *z.sum(0), rev.interval(values[mode, name] - values[mode, "B0"])
        )
    print("Early. Paired contrasts, marginal 95%, simultaneous lower over this table")
    pairs = [
        ("floor.240", "B0"),
        ("floor.480", "B0"),
        ("floor.480.OM", "B0"),
        ("floor.480.OM", "floor.240"),
        ("floor.480.OM", "floor.480"),
        ("run.B0", "B0"),
        ("run.OM", "B0"),
        ("run.OM", "run.B0"),
    ]
    x = np.array([values["early", m] - values["early", b] for m, b in pairs]).T
    boot = rev.draws(x)
    sd = boot.std(0)
    q = np.quantile((np.abs(boot - x.mean(0)) / np.maximum(sd, 1e-10)).max(1), 0.95)
    for j, (m, b) in enumerate(pairs):
        print(m, b, rev.interval(x[:, j]), f"{x[:, j].mean() - q * sd[j]:+.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("Do not run with -O")
    with redirect_stdout(io.StringIO()) as log:
        test(a.pack)
    if a.check:
        assert log.getvalue() == Path(__file__).with_suffix(".txt").read_text()
        print("Review 8 stress result reproduced")
    else:
        print(log.getvalue(), end="")


if __name__ == "__main__":
    main()
