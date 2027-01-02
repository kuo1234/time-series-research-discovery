"""Read the published lag curves with the frozen PERIOD12 reader."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from replay import STAGE, args, read, sha


def run(root, z, out):
    for name in ["period12", "period11", "review11"]:
        sys.path.insert(0, str(STAGE / "reviews" / name))
    import reader12

    case = read(z / "period_probe/cases.csv")
    assert len(case) == case.id.nunique() == 183
    ids = case.id.to_numpy(int)
    pack = root / "period12.npz"
    assert (
        sha(pack.read_bytes())
        == "e420c59548ffa806d1db3328924d50c8ac9b00fc7a522aa987d94d8990f2114b"
    )
    with np.load(pack, allow_pickle=False) as f:
        meta = json.loads(f["meta"].tobytes())
        assert tuple(meta["reps"]) == reader12.REPS
        assert [meta["inputs"][k] for k in ids] == case.input_sha.tolist()
        all_curves = f["curves"][ids]
        archive = f["pred"][ids]
    for file, arms in [
        ("line", ["A"]),
        ("jitter", ["B", "C"]),
        ("fixed", ["B60", "C60"]),
    ]:
        with np.load(z / "period_probe" / (file + ".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["ids"], ids)
            for arm in arms:
                curves = all_curves.copy()
                for j, layer in enumerate(["N6", "N12"]):
                    curves[:, reader12.REPS.index(layer)] = data[arm][:, j]
                pred = reader12.predict(curves)
                for layer in ["N6", "N12"]:
                    output = pred[layer + ".new"]
                    np.testing.assert_array_equal(output, case[arm + "_" + layer])
                    if arm == "A":
                        np.testing.assert_array_equal(
                            output, archive[:, meta["names"].index(layer + ".new")]
                        )
    print("183 inputs and 1830 predictions PASS")
    stable = case.task == "D"
    neg = case.task == "negative"
    half = case.task == "ratio"
    ref = read(z / "period_probe/summary.csv")
    groups = {"D": stable, "negative": neg, "true_half": half}
    for w in case[stable].wave.unique():
        groups[w] = stable & (case.wave == w)
    for lo, hi in [(32, 40), (40, 48), (49, 120), (120, 300), (300, 600)]:
        groups[f"{lo}-{hi}"] = stable & case.truth.between(lo, hi, inclusive="left")
    for r in ref.itertuples():
        s = case[groups[r.group]]
        v = s[r.method]
        assert len(s) == r.n and (v == 0).sum() == r.reject
        if r.group == "negative":
            assert (v > 0).sum() == r.false_open
        else:

            def hit(p, t, k=10):
                return int(((p > 0) & (abs(p - t) * k <= t)).sum())

            assert (
                hit(v, s.truth),
                hit(v, s.truth, 50),
                hit(2 * v, s.truth),
                hit(v, 2 * s.truth),
            ) == (r.hit10, r.hit2, r.half, r.double)
    ang = case.A_N6
    pano = case.B60_N6
    combo_policy = ang.where(ang > 0, pano)
    print(
        "A then B60 if A abstains",
        ((abs(combo_policy - case.truth) * 10 <= case.truth) & stable).sum(),
        "negative opens",
        (combo_policy[neg] > 0).sum(),
        "half controls",
        ((abs(combo_policy - case.truth) * 10 <= case.truth) & half).sum(),
    )
    combo = []
    for a, b in [
        ("A_N6", "B60_N6"),
        ("A_N6", "B_N6"),
        ("B60_N6", "C60_N6"),
        ("B60_N6", "B60_N12"),
        ("B_N6", "C_N6"),
        ("A_N6", "A_N12"),
    ]:
        for group, g in groups.items():
            c = case[g]

            def ok(v, group=group, c=c):
                return (
                    v == 0
                    if group == "negative"
                    else (v > 0) & (abs(v - c.truth) * 10 <= c.truth)
                )

            u, v = ok(c[a]), ok(c[b])
            win, loss = int((v & ~u).sum()), int((u & ~v).sum())
            both = c[a].gt(0) & c[b].gt(0)
            agree = both & (abs(c[a] - c[b]) <= 0.10 * np.minimum(c[a], c[b]))
            combo.append(
                {
                    "a": a,
                    "b": b,
                    "group": group,
                    "n": len(c),
                    "first": u.sum(),
                    "second": v.sum(),
                    "win": win,
                    "loss": loss,
                    "union": (u | v).sum(),
                    "miss": (~u & ~v).sum(),
                    "mcnemar": binomtest(win, win + loss).pvalue if win + loss else 1.0,
                    "agree": agree.sum(),
                    "agree_first_correct": (agree & u).sum(),
                }
            )
    t = pd.DataFrame(combo)
    t.to_csv(out / "period_pairs.csv", index=False)
    print(
        t[t.group.isin(["D", "negative", "true_half"])].round(4).to_string(index=False)
    )


if __name__ == "__main__":
    assert __debug__
    run(*args())
