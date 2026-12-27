"""Offline verification of anonymous ADD1 tables, including all frozen contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def read(name):
    return json.loads(Path(name).read_text())


def interval(x, n):
    rng = np.random.default_rng(4218402)
    idx = rng.integers(x.shape[1], size=(10000, *x.shape))
    def sums(a):
        return np.take_along_axis(a[None], idx, axis=2).sum(axis=(1, 2))
    lo, hi = np.percentile(sums(x)/sums(n), [2.5, 97.5])
    dx, dn = x.sum(), n.sum()
    group = ((dx-x)/(dn-n)).min()
    family = ((dx-x.sum(1))/(dn-n.sum(1))).min()
    return dict(N=dn, net=dx, diff=dx/dn, lo=lo, hi=hi, leave_group=group,
                leave_family=family, stable=min(dx/dn, lo, group, family) > 0)


def verify():
    assert __debug__
    dec = read("decision.json")
    audit = read("checks.json")
    early = read("early_totals.json")
    times = read("truth_opened.json")
    assert times["check_seal"] < times["early_check"] < times["shift_seal"] < times["formal"] <= dec["utc"]
    gates = {k: True for k in read("freeze.json")["required_primary_checks"]}
    base = pd.read_csv("baseline.csv.gz", dtype={"alpha":str})
    assert len(base) == audit["readouts"] and not base.duplicated(["panel","key","smooth","alpha"]).any()
    for name in ("LOCK", "LONG_COVER", "EXTRA"):
        gates[name] = audit[name] and audit["readouts"] == 1344*9
    for panel, count in [("CHECK2", 896), ("SHIFT2", 448)]:
        # The frozen scorer grouped the original CSV strings ("10" before "2").
        f = pd.read_csv(panel+"_files.csv.gz", dtype={"alpha": str, "family": str, "base": str})
        e = pd.read_csv(panel+"_events.csv.gz")
        assert len(f) == count*36 and not f.duplicated(["key","smooth","alpha","arm"]).any()
        assert not e.duplicated(["key","smooth","event"]).any()
        safe = f[f.arm.isin(["ADD1","HEIGHT"])]
        joint = safe.merge(base[base.panel==panel],on=["key","smooth","alpha"],validate="many_to_one")
        assert len(joint)==len(safe) and (joint.boxes==joint.n_main).all() and (joint.matched_slots==joint.n_extra).all()
        gates["LONG_HIT"] &= not safe[["short_lost","long_lost","parent_long_lost"]].any().any()
        assert not safe.groupby(["key","smooth","alpha"]).n_extra.nunique().ne(1).any()
        assert (safe.n_extra == safe.extra_new+safe.extra_normal+safe.extra_already+safe.extra_duplicate).all()
        for sm in ("Bi", "CAP240"):
            rows = f[(f.smooth == sm) & (f.alpha == "0.1")]
            ev = e[e.smooth == sm]
            z = rows.groupby("arm").sum(numeric_only=True)
            assert rows.groupby(["family","base","arm"]).size().eq(14).all()
            for arm in z.index:
                orig = rows[rows.arm == arm].set_index("key")
                for kind in ("single","two60","long"):
                    sub = ev[ev.band == kind].groupby("key")[arm].agg(["count","sum"])
                    assert np.array_equal(sub.reindex(orig.index,fill_value=0).values,
                                          orig[[kind+"_N",kind+"_P"]].values)
                if panel == "CHECK2":
                    for key, value in early[sm]["total"][arm].items():
                        assert z.loc[arm,key] == value
            for path, expected in dec["contrasts"].items():
                if not path.startswith(panel+"/"+sm+"/"):
                    continue
                _, _, pair, col = path.split("/")
                a,b = pair.split("-")
                def matrix(arm, field):
                    return rows[rows.arm == arm].groupby(["family","base"])[field].sum().unstack().values
                denominator = {"extra_normal":"n_extra","both":"pair_N"}.get(col,col.replace("_P","_N"))
                values = interval(matrix(a,col)-matrix(b,col), matrix("ADD1",denominator))
                assert values.keys() == expected.keys()
                assert all(np.isclose(v,expected[k],atol=1e-13,rtol=0) for k,v in values.items())
            main = dec["contrasts"][panel+"/"+sm+"/ADD1-HEIGHT/short_P"]
            if panel == "CHECK2":
                assert main == early[sm]["contrast"] and all(early["safety"].values())
                for kind, expected in early[sm]["events"].items():
                    sub = ev[ev.band != "long"] if kind=="short" else ev[ev.band == kind]
                    assert [sub.covered.sum(),(sub.ADD1>sub.HEIGHT).sum(),(sub.ADD1<sub.HEIGHT).sum(),
                            (sub.ADD1<sub.KEEP).sum()] == expected
            if sm == "Bi":
                gates[panel+"_BI_STABLE"] = main["stable"]
            else:
                gates["CAP240_NONNEGATIVE"] &= main["diff"] >= 0
            a,h = z.loc["ADD1"],z.loc["HEIGHT"]
            gates["MATCHED_SLOTS_PRESENT"] &= a.n_extra == h.n_extra > 0
            gates["SINGLE_NONDECREASE"] &= a.single_N > 0 and a.single_P >= h.single_P
            gates["SHORT_2_60_NONDECREASE"] &= a.two60_N > 0 and a.two60_P >= h.two60_P
            gates["NORMAL_EXTRA_NONINCREASE"] &= a.extra_normal <= h.extra_normal
            print(panel, sm, "net short", main["net"], "normal", h.extra_normal, a.extra_normal)
    assert len(dec["contrasts"]) == 32 and len(gates) == 11 and gates == dec["checks"]
    assert all(gates.values()) and dec["decision"] == "SYNTH_ADD1_PASS"
    print("Verified 32 contrasts, 11 gates, early CHECK2 and chronology")


if __name__ == "__main__":
    verify()
