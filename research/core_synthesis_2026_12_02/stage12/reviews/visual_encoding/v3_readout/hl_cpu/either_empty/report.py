"""Only call after the complete prediction seal has been checked."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import method
from method import PRIMARY as EE


def breakdown(s):
    # fallback always refers to the primary method's trigger, even on control rows.
    q = s[s.alpha == 0.1].copy()
    q["normal"] = q.events.eq(0)
    q["any_fp"] = q.FP.gt(0)
    q["any_alert"] = q.alerts.gt(0)
    p = q.pivot(index="key", columns="arm", values="any_alert")
    assert p.H.equals(p[EE])
    by = q.groupby(
        ["cohort", "source", "normal", "fallback", "arm"], as_index=False
    ).agg(
        series=("key", "size"),
        points=("T", "sum"),
        events=("events", "sum"),
        any_fp=("any_fp", "sum"),
        any_alert=("any_alert", "sum"),
        alerts=("alerts", "sum"),
        TP=("TP", "sum"),
        FP=("FP", "sum"),
        FN=("FN", "sum"),
    )
    by["fp_per_10k"] = 1e4 * by.FP / by.points
    return by


def gates(s, summary, stability, paired):
    rows = []

    def test(name, ok, valid=True):
        rows.append((name, ("pass" if ok else "fail") if valid else "insufficient"))

    x = s[(s.alpha == 0.1) & (s.cohort == "external")]
    valid = len(x.source.unique()) == 6 and x.groupby("source").events.sum().gt(0).all()
    q = summary.set_index("arm")
    st = stability[stability.ref == "ORIG"]
    main = st[st.omitted == "none"].iloc[0]
    test(
        "F1_max_vs_ORIG",
        main.delta > 0
        and main.lo > 0
        and main.wins >= 5
        and st.delta.min() > 0
        and q.at[EE, "F1"] >= q.at["ORIG", "F1"],
        valid,
    )
    for ref in ("H", "ORIG"):
        test(
            "FP_and_precision_vs_" + ref,
            q.at[EE, "FP"] < q.at[ref, "FP"]
            and q.at[EE, "precision"] > q.at[ref, "precision"],
            valid,
        )
    for cohort in ("external", "stress"):
        clean = s[(s.cohort == cohort) & (s.alpha == 0.1) & (s.events == 0)]
        totals = clean.groupby("arm").FP.sum()
        enough = clean.key.nunique() >= 20 and clean.source.nunique() >= 2
        test(
            cohort + "_normal_FP",
            totals.get(EE, 0) < totals.get("H", 0)
            and totals.get(EE, 0) <= totals.get("ORIG", 0),
            enough,
        )
        for scope in ("one", "two60"):
            u = paired[
                (paired.cohort == cohort) & (paired.arm == EE) & (paired.scope == scope)
            ]
            for metric, refs in [
                ("hit", ["H", "ORIG"]),
                ("peak", ["P", "Hraw", "ORIG_raw"]),
            ]:
                for ref in refs:
                    r = u[(u.kind == metric) & (u.ref == ref)].iloc[0]
                    test(
                        f"{cohort}_{scope}_{metric}_vs_{ref}",
                        r.after >= r.before,
                        r.n >= 20 and r.sources >= 2 and r.before > 0,
                    )
    return pd.DataFrame(rows, columns=["test", "status"])


def tables(series, events, alarms):
    s, e = pd.DataFrame(series), pd.DataFrame(events)
    out = {
        "series": s,
        "events": e,
        "alarms": pd.DataFrame(alarms),
        "breakdown": breakdown(s),
    }
    source, overall, paired = [], [], []
    for cohort, part in s.groupby("cohort"):
        per, q, c = method.summarize(part, e[e.cohort == cohort])
        source.append(per.assign(cohort=cohort))
        overall.append(q.assign(cohort=cohort))
        paired.append(c.assign(cohort=cohort))
        if cohort == "external":
            st = method.stability(per)
            st["sign_p_two_sided"] = [
                binomtest(int(r.wins), int(r.wins + r.losses)).pvalue
                if r.wins + r.losses
                else 1.0
                for r in st.itertuples()
            ]
            out["stability"] = st
            primary = q
    out.update(
        per_alpha=pd.concat(source),
        overall=pd.concat(overall),
        paired=pd.concat(paired),
    )
    out["gates"] = gates(s, primary, out["stability"], out["paired"])
    return out


def probe(clean, m, x, y, pred):
    """Overlay the injected interval on both paired predictions after sealing."""
    ref, bg, previous = clean
    assert ref["pair"] == m["pair"] and ref["source"] == m["source"]
    np.testing.assert_array_equal(x != bg, y)
    indices = np.flatnonzero(y)
    a, b = indices[0], indices[-1] + 1
    assert b - a == len(indices)
    delta = (x[a] - bg[a]) / bg.std()
    assert np.isclose(abs(delta), [2.0, 4.0]).any()
    rows = []
    for arm in pred[0.1]:
        row = {
            "source": m["source"],
            "pair": m["pair"],
            "T": len(x),
            "arm": arm,
            "width": b - a,
            "signed_sigma": round(delta),
        }
        for label, block in [("clean", previous), ("injected", pred)]:
            ix, marks = block[0.1][arm]
            row[label + "_hit"] = int(((ix[:, 0] < b) & (ix[:, 1] > a)).any())
            row[label + "_peak"] = int(((marks >= a) & (marks < b)).any())
        rows.append(row)
    return rows
