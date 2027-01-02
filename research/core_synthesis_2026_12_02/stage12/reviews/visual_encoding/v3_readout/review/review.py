"""Independent regrouping; never import the producer's experiment code."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from verify import ALPHA, ARMS, COUNTS, YAHOO, same, table, verify


def metrics(s):
    q = s.groupby(["dataset", "arm", "alpha"], as_index=False)[COUNTS].sum()
    q = q.sort_values(["dataset", "arm", "alpha"], ascending=[True, True, False])
    q["precision"] = q.TP / (q.TP + q.FP)
    q["recall"] = q.TP / (q.TP + q.FN)
    q["F1"] = 2 * q.TP / (2 * q.TP + q.FP + q.FN).clip(lower=1)
    q["best"] = ~q.sort_values("F1", ascending=False, kind="stable").duplicated(
        ["dataset", "arm"]
    )
    return q


def grouped(q):
    yield "ALL", q
    yield from q.groupby("dataset")
    for name, mask in [
        ("exA2", q.dataset != "A2"),
        ("Yahoo", q.dataset.isin(YAHOO)),
        ("non_Yahoo", ~q.dataset.isin(YAHOO)),
    ]:
        yield name, q[mask]


def fp_summary(s, q):
    fixed = q.groupby(["arm", "alpha"])
    summary = fixed[["precision", "recall", "F1"]].mean().join(fixed[COUNTS].sum())
    summary["precision_groups"] = fixed.precision.count()
    detail = []
    for ds, g in grouped(s[s.arm.isin(ARMS[:4])]):
        local = g[g.arm == "L"].set_index(["key", "alpha"])[["FP", "FN"]]
        for (arm, alpha), y in g.groupby(["arm", "alpha"]):
            x = y.set_index(["key", "alpha"])
            delta = x[["FP", "FN"]] - local.loc[x.index]
            row = {
                "subset": ds,
                "arm": arm,
                "alpha": alpha,
                **y.drop(columns=["alpha"])
                .sum(numeric_only=True)
                .astype(int)
                .to_dict(),
                "ids": len(y),
                "less_FP": int((delta.FP < 0).sum()),
                "more_FP": int((delta.FP > 0).sum()),
                "less_FP_more_FN": int(((delta.FP < 0) & (delta.FN > 0)).sum()),
                "less_FP_less_FN": int(((delta.FP < 0) & (delta.FN < 0)).sum()),
            }
            detail.append(row)
    return summary.reset_index(), pd.DataFrame(detail)


def locations(e, m, reference):
    out = []
    cross = []
    for ds, g in grouped(e):
        for (alpha, scope), q in g.groupby(["alpha", "scope"]):
            for kind in ["hit", "peak"]:
                for arm in ARMS[1:4]:
                    out.append(
                        change(
                            ds,
                            scope,
                            alpha,
                            kind,
                            arm,
                            q["L_" + kind],
                            q[arm + "_" + kind],
                        )
                    )
            if scope == "long":
                continue
            paired = q.merge(m, on=["key", "event", "scope", "dataset"], validate="1:1")
            for arm in ARMS[:4]:
                mark = paired[arm]
                hit = paired[arm + "_hit"]
                peak = paired[arm + "_peak"]
                old = paired.L_peak
                cross.append(
                    {
                        "subset": ds,
                        "alpha": alpha,
                        "scope": scope,
                        "arm": arm,
                        "n": len(q),
                        "hit": hit.sum(),
                        "peak": peak.sum(),
                        "anchor": mark.sum(),
                        "anchor_and_hit": mark @ hit,
                        "anchor_and_peak": mark @ peak,
                        "L_peak_to_miss": old @ (1 - hit),
                        "L_peak_to_hit_only": old @ (hit - peak),
                        "new_peak_already_L_hit": (paired.L_hit - old) @ peak,
                        "new_peak_new_hit": (1 - paired.L_hit) @ peak,
                        "peak_among_shared_hits": peak @ paired.L_hit,
                        "L_peak_among_shared_hits": old @ hit,
                    }
                )
    transitions = pd.DataFrame(out)
    z = transitions[
        ~transitions.dataset.isin(["ALL", "Yahoo", "non_Yahoo", "exA2"])
    ].copy()
    table(z, reference, ["dataset", "scope", "alpha", "type", "arm"])
    anchors = []
    for ds, g in grouped(m):
        for scope, part in g.groupby("scope"):
            for arm in ["B0", "G", "H", "S"]:
                anchors.append(
                    change(ds, scope, None, "anchor", arm, part.L, part[arm])
                )
    return transitions, pd.DataFrame(anchors).drop(columns="alpha"), pd.DataFrame(cross)


def change(ds, scope, alpha, kind, arm, old, new):
    retained = int(old @ new)
    return {
        "dataset": ds,
        "scope": scope,
        "alpha": alpha,
        "type": kind,
        "arm": arm,
        "events": len(old),
        "retained": retained,
        "lost": old.sum() - retained,
        "gained": new.sum() - retained,
        "neither": len(old) - old.sum() - new.sum() + retained,
    }


def sample_weights(n, rng):
    draw = rng.integers(n, size=(10000, n))
    return np.vstack(
        [np.ones(n), np.apply_along_axis(np.bincount, 1, draw, minlength=n)]
    )


def bootstrap(inv, s, e, m, ref):
    rng = np.random.default_rng(20261219)
    paired = {}
    rows = []
    full = s.set_index(["key", "arm", "alpha"])[COUNTS]
    diag = s[s.alpha == 0.1].pivot(index="key", columns="arm", values=["FP", "FN"])
    diag.columns = [f"{a}_{b}" for a, b in diag.columns]
    for scope in ["one", "two60"]:
        for mode, frame in [
            ("anchor", m),
            ("hit", e[e.alpha == 0.1]),
            ("peak", e[e.alpha == 0.1]),
        ]:
            cols = [a + ("_" + mode if mode != "anchor" else "") for a in ARMS[:4]]
            data = frame[frame.scope == scope].groupby("key")[cols].sum()
            data.columns = [f"{scope}_{mode}_{a}" for a in ARMS[:4]]
            diag = diag.join(data)
    diag = diag.fillna(0)
    obs = {}
    for ds, part in inv.groupby("dataset", sort=False):
        n = len(part)
        w = sample_weights(n, rng)
        ix = pd.MultiIndex.from_product([part.key, ARMS, ALPHA])
        raw = full.loc[ix].to_numpy(dtype=float).reshape(n, -1)
        tp, fp, fn = np.moveaxis((w @ raw).reshape(-1, len(ARMS), 3, 3), -1, 0)
        fm = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        paired[ds] = fm
        obs[ds] = w @ diag.loc[part.key].to_numpy(float)
    scopes = {
        "ALL": list(paired),
        "Yahoo": YAHOO,
        "non_Yahoo": [k for k in paired if k not in YAHOO],
        "non_Yahoo_exArt": [k for k in paired if k not in [*YAHOO, "Art"]],
    }
    scopes.update({"ex" + k: [d for d in paired if d != k] for k in paired})
    scopes.update({ds: [ds] for ds in paired})
    primary = []
    for subset, groups in scopes.items():
        avg = np.mean([paired[ds].max(axis=2) for ds in groups], axis=0)
        for left, right in [
            ("H", "L"),
            ("H", "G"),
            ("H", "S"),
            ("G", "L"),
            ("S", "L"),
            ("G", "S"),
            *[(a, b) for a in ARMS[:4] for b in ["ORIG", "B0"]],
        ]:
            a, b = [avg[:, ARMS.index(i)] for i in [left, right]]
            diff = a - b
            lo, hi = np.percentile(diff[1:], [2.5, 97.5])
            rows.append([subset, left, right, a[0], b[0], diff[0], lo, hi])
        if subset != "ALL":
            continue
        arr = pd.DataFrame(sum(obs.values()), columns=diag.columns)
        avg_fixed = np.mean(list(paired.values()), axis=0)
        for left, right in [
            ("H", "L"),
            ("S", "L"),
            ("G", "L"),
            ("H", "G"),
            ("H", "S"),
            ("H", "ORIG"),
            ("G", "ORIG"),
            ("H", "B0"),
        ]:
            for field in [
                "FP",
                "FN",
                *[
                    f"{scope}_{mode}"
                    for scope in ["one", "two60"]
                    for mode in ["anchor", "hit", "peak"]
                ],
            ]:
                if field not in ["FP", "FN"] and right in ["ORIG", "B0"]:
                    continue
                d = (arr[field + "_" + left] - arr[field + "_" + right]).to_numpy()
                primary.append(
                    [field, left, right, d[0], *np.percentile(d[1:], [2.5, 97.5])]
                )
            for j, alpha in enumerate(ALPHA):
                d = (
                    avg_fixed[:, ARMS.index(left), j]
                    - avg_fixed[:, ARMS.index(right), j]
                )
                primary.append(
                    [
                        "F1_" + str(alpha),
                        left,
                        right,
                        d[0],
                        *np.percentile(d[1:], [2.5, 97.5]),
                    ]
                )
    q = pd.DataFrame(
        rows,
        columns=["subset", "left", "right", "F1_left", "F1_right", "delta", "lo", "hi"],
    )
    idx = ["subset", "left", "right"]
    table(q.merge(ref[idx], on=idx, validate="1:1"), ref, idx)
    for k in ALPHA:
        assert len(s[s.alpha == k]) == len(inv) * len(ARMS)
    return q, pd.DataFrame(
        primary, columns=["field", "left", "right", "delta", "lo", "hi"]
    )


def robustness(s, inv, q):
    rows = []
    by = q[q.best].pivot(index="dataset", columns="arm", values="F1")
    for name, keys in [
        ("all", inv.key),
        ("unmatched", inv[~inv.known].key),
        ("unmatched_exArt", inv[(~inv.known) & (inv.dataset != "Art")].key),
        (
            "exclude_all_duplicate_inputs",
            inv[~inv.input_sha.duplicated(keep=False)].key,
        ),
        ("remove_empty", inv[inv.events > 0].key),
    ]:
        t = metrics(s[s.key.isin(keys)])
        b = t[t.best].groupby("arm").F1.mean()
        rows.append({"subset": name, "ids": len(keys), **b.to_dict()})
    x = by[ARMS[:4]]
    # Oracle is an in-sample upper bound for selecting one complete arm per dataset.
    rows.append(
        {
            "subset": "oracle_4_arms_only",
            "ids": len(inv),
            "oracle": x.max(axis=1).mean(),
        }
    )
    rows.append(
        {
            "subset": "oracle_H_G_only",
            "ids": len(inv),
            "oracle": x[["H", "G"]].max(axis=1).mean(),
        }
    )
    sizes = inv.groupby("dataset").size()
    best = by.join(sizes.rename("ids"))
    best["oracle"] = x.max(axis=1)
    for arm in ARMS:
        best[arm + "_alpha"] = q[q.best & (q.arm == arm)].set_index("dataset").alpha
    fixed = q.pivot(index=["dataset", "alpha"], columns="arm", values="F1")
    baseline = fixed.loc[pd.MultiIndex.from_arrays([best.index, best.L_alpha])]
    best["H_at_L_alpha"] = baseline.H.to_numpy()
    best["H_minus_L"] = best.H - best.L
    best["H_minus_ORIG"] = best.H - best.ORIG
    return pd.DataFrame(rows), best.reset_index()


def transfer(q, inv, s):
    """Held-out choices are exploratory; test F1 still maximizes over paper alpha."""
    best = q[q.best].pivot(index="dataset", columns="arm", values="F1")[ARMS[:4]]
    families = {
        "NAB": ["Art", "AWS", "AdEx", "Traffic", "Tweets"],
        "NASA": ["MSL", "SMAP"],
        "Yahoo": YAHOO,
    }
    records = []
    for mode, folds in [
        ("family", families),
        ("dataset", {ds: [ds] for ds in best.index}),
    ]:
        for name, targets in folds.items():
            chosen = best.drop(targets).mean().idxmax()
            for ds in targets:
                records.append(
                    {
                        "holdout": mode,
                        "fold": name,
                        "dataset": ds,
                        "arm": chosen,
                        "F1_max": best.at[ds, chosen],
                    }
                )
    # Leave all copies of a given input out of the training score.
    selections = []
    for ds, g in inv.groupby("dataset"):
        x = s[(s.dataset == ds) & s.arm.isin(ARMS[:4])]
        mat = (
            x.set_index(["key", "arm", "alpha"])[COUNTS]
            .loc[pd.MultiIndex.from_product([g.key, ARMS[:4], ALPHA])]
            .to_numpy()
            .reshape(len(g), 4, 3, 3)
        )
        hashes = g.input_sha.to_numpy()
        for i, key in enumerate(g.key):
            tp, fp, fn = np.moveaxis(mat[hashes != hashes[i]].sum(axis=0), -1, 0)
            who = ARMS[(2 * tp / np.maximum(1, 2 * tp + fp + fn)).max(axis=1).argmax()]
            selections.append((key, who))
    picked = s.merge(
        pd.DataFrame(selections, columns=["key", "arm"]),
        on=["key", "arm"],
        validate="m:1",
    )
    assert len(picked) == 3 * len(inv)
    m = metrics(picked.assign(arm="mixed"))
    for row in m[m.best].itertuples():
        n = (
            picked[picked.dataset == row.dataset]
            .drop_duplicates("key")
            .arm.value_counts()
        )
        records.append(
            {
                "holdout": "within_dataset_input",
                "fold": row.dataset,
                "dataset": row.dataset,
                "arm": " ".join(f"{a}={n[a]}" for a in ARMS[:4] if a in n),
                "F1_max": row.F1,
            }
        )
    return pd.DataFrame(records)


def main(root, out):
    inv, data = verify(root)
    s, e, m = [data[k] for k in ["series", "events", "anchors"]]
    q = metrics(s)
    table(q, data["per_alpha"], ["dataset", "alpha", "arm"])
    fixed, fp = fp_summary(s, q)
    paired, diag = bootstrap(inv, s, e, m, data["contrasts"])
    trans, anchors, cross = locations(e, m, data["transitions"])
    robust, by = robustness(s, inv, q)
    overall = paired[paired.subset == "ALL"]
    same(overall.F1_left, overall.left.map(q[q.best].groupby("arm").F1.mean()))
    tables = {
        "per_alpha": q,
        "fixed": fixed,
        "fp_trace": fp,
        "f1_max": by,
        "paired": paired,
        "diagnostic_ci": diag,
        "events": trans,
        "anchors": anchors,
        "cross": cross,
        "sensitivity": robust,
        "transfer": transfer(q, inv, s),
    }
    out.mkdir(exist_ok=False)
    for name, x in tables.items():
        x.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    print(
        "7 input tables verified: 198 alpha rows, 360 transitions, 45 bootstrap contrasts"
    )
    print(overall.round(5).to_string(index=False))


if __name__ == "__main__":
    assert __debug__
    main(*map(Path, sys.argv[1:]))
