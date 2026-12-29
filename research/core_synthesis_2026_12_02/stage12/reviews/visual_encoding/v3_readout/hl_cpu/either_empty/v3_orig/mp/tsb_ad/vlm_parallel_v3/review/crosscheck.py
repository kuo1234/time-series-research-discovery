"""Additional read-only PILOT checks requiring NumPy and Pillow."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import verify


def identifiers(d):
    """Independent stream-4 replay, no synthesis of curves, images or new test data."""
    design = verify.unique(verify.table(d, "probes/design.csv"), "task", "family", "base", "case")
    rows = verify.table(d, "queue.csv.gz")
    questions = verify.unique(rows, "probe", "view")
    for f, b in verify.BASES:
        seed = np.random.SeedSequence([6233201, int(f), int(b), 4])
        rng = np.random.Generator(np.random.PCG64(seed))
        group = rng.bytes(10).hex()
        for t in verify.TASKS:
            for c in verify.probe_gate.CASES[t]:
                r = design[t, f, b, c]
                assert r["group"] == group and r["probe"] == rng.bytes(10).hex()
                for v in "12":
                    assert questions[r["probe"], v]["question"] == rng.bytes(10).hex()
    for t in verify.TASKS:
        ids = [r["question"] for r in rows if r["task"] == t]
        assert ids == sorted(ids, key=lambda q: verify.sha("send|v3|PILOT|" + q))
    print("Matched 16 groups, 432 probe IDs, 864 question IDs and queue orders")


def scores(l, g, r):
    """Per-base indicator vectors. Each element contributes one to the denominator."""
    slots = [l["s" + i] for i in "01234"]
    selected = [int(a) if a == b else -10 for a, b in slots]
    exact = [i == j for i, j in enumerate(selected)]
    l3 = dict(exact=exact, within1=[abs(i - j) <= 1 for i, j in enumerate(selected)],
              abstain_or_split=[j == -10 for j in selected],
              wrong_slot=[j >= 0 and j != i for i, j in enumerate(selected)])
    l3.update({f"slot{i}": [hit] for i, hit in enumerate(exact)})
    for k in ("quiet", "outside", "wide"):
        a, b = l[k]
        l3[k + "_choice"] = [a == b and a.isdigit()]
    l3["negative_choice"] = l3["quiet_choice"] + l3["outside_choice"] + l3["wide_choice"]

    two, joined = ("TWO",) * 2, ("JOINED",) * 2
    recovered = [g[f"two{i}"] for i in verify.GAPS]
    sustained = [g[f"joined{i}"] for i in verify.GAPS]
    both = [a == two and b == joined for a, b in zip(recovered, sustained)]
    g3 = dict(gap_pair=both, two_added=[a == two for a in recovered], sustained_add=[a == two for a in sustained],
              quiet_add=[g["quiet"] == two], wrong_add=[g["wrong"] == two])
    g3.update({f"gap{i}_pair": [hit] for i, hit in zip(verify.GAPS, both)})

    r3 = dict(conflict_action=[r[k] in (("ALL", "ALL"), ("12", "12")) for k in ("110", "010")],
              conflict_relation=[r["110"] == ("1Q",) * 2, r["010"] == ("2Q",) * 2])
    for name, s, o in (("extra", "111", "100"), ("missing", "000", "011")):
        same = r[s] == ("ALL",) * 2
        odd = r[o] == ("12",) * 2
        r3[name + "_same_end"], r3[name + "_odd_end"], r3[name] = [same], [odd], [same and odd]
    return {"L3": l3, "G3": g3, "R3": r3}


def statistics(data, d):
    metrics = [scores(*(data[t][b] for t in verify.TASKS)) for b in verify.BASES]
    rng = np.random.Generator(np.random.PCG64(6233301))
    sample = rng.integers(0, 4, (4, 10000, 4)) + np.arange(4)[:, None, None] * 4
    summary = verify.unique(verify.table(d, "probes/summary.csv"), "task", "capability")
    assert len(summary) == 30
    for (task, name), row in summary.items():
        mat = np.asarray([m[task][name] for m in metrics], dtype=int)
        count = mat.sum(axis=1)
        assert (mat.sum(), mat.size) == (int(row["n"]), int(row["total"]))
        assert mat.sum() / mat.size == float(row["rate"])
        draws = count[sample].sum(axis=(0, 2)) / mat.size
        bounds = np.quantile(draws, [0.025, 0.975])
        drop = (mat.sum() - count.reshape(4, 4).sum(axis=1)) / (12 * mat.shape[1])
        results = [*bounds, min(drop), max(drop)]
        assert np.allclose(results, [float(row[k]) for k in ("lo", "hi", "drop_min", "drop_max")],
                           atol=1e-12, rtol=0), (task, name)
    print("Matched 30 summary rows including intervals and leave-one-family-out ranges")


def pictures(d):
    images = {}
    for e in verify.table(d, "probes/examples.csv"):
        im = Image.open(io.BytesIO(d[e["file"]]))
        assert im.size == (1344, 1008) and im.mode == "RGB"
        images[e["task"], e["case"], e["view"]] = np.asarray(im)
    assert len(images) == 12
    for v in "12":
        def diff(task, case1, case2):
            return np.any(images[task, case1, v] != images[task, case2, v], axis=2)

        l3 = diff("L3", "s4", "quiet")
        assert l3[640:930].any() and not l3[930:].any()
        assert not np.any(images["L3", "s4", "1"][:930] != images["L3", "s4", "2"][:930])
        # Compare the x coordinate of the low spike to five candidate centers.
        y, x = np.nonzero(l3[640:930])
        tip = np.median(x[y == y.max()])
        assert abs(tip - (40 + 1264 * 8.5 / 13)) < 3
        g3 = diff("G3", "two12", "joined12")
        support = np.zeros_like(g3)
        for start, height, pad in ((50, 240, 60), (375, 240, 16), (700, 260, 4)):
            step = 1264 / (18 + 2 * pad)
            # Interpolating segments can extend to samples adjacent to the changed interval.
            left = int(40 + (pad + 2.5) * step) - 4
            right = int(40 + (pad + 15.5) * step) + 5
            support[start:start + height, left:right] = True
            assert g3[start:start + height].any()
        # Preserve every difference. Outside the nominal support the renderer
        # also changes a few pixels by one 8-bit level (see AUDIT.md).
        delta = np.abs(images["G3", "two12", v].astype(int) - images["G3", "joined12", v])
        fringe = (g3 & ~support).sum()
        print(f"G3 outside support: {fringe} pixels, maximum channel delta {delta[~support].max()}")
        assert delta[~support].max() == 1 and fringe == (36 if v == "1" else 24)
        r3 = diff("R3", "100", "111")
        changed = [bool(r3[y:y + 278].any()) for y in (24, 357, 690)]
        assert changed == ([True, False, True] if v == "1" else [False, True, True])
        print(f"view {v}: L3 tip x={tip}, G3 changed pixels={g3.sum()} (detail {g3[700:960].sum()}), R3 rows={changed}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    bundle, pins = verify.package(Path(sys.argv[1]))
    decoded, _ = verify.audit(bundle, pins, lambda *args, **kwargs: None)
    identifiers(bundle)
    statistics(decoded, bundle)
    pictures(bundle)
