"""On-site cross-checks on frozen material. Write only panel-level supplements."""
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host18 import H, Batch, NEW, m, np, read, s, save
from report18 import head, avg, totals
from blind18 import rank17


def fixed_parent(meta, y):
    """Each intersection of a reference parent and a true event is one edge."""
    lo, hi = rank17.runs(y.astype(bool)).T
    results = {}
    for mode in ("Bi", "CAP240"):
        plans = meta["alarm"]
        base = plans[mode+"/0.1/M2"]["boxes"]
        edges = [(max(l, lo[i]), min(r, hi[i]), hi[i]-lo[i] > 60)
                 for l, r in base for i in range(hi.searchsorted(l, side="right"), lo.searchsorted(r))]
        for policy in ("0.1", "points"):
            for a in ["M2", "J14", *NEW]:
                key = f"{mode}/{policy}/{a}"
                mask = np.zeros(len(y), bool)
                for l, r in plans[key]["boxes"]:
                    mask[l:r] = True
                row = Counter(parents=len(base), edges=len(edges), lost=0, shortened=0, long=0,
                              lost_long=0, shortened_long=0, original=0, kept=0, lost_parents=0)
                row["lost_parents"] = sum(not mask[l:r].any() for l, r in base)
                for l, r, long in edges:
                    kept = int(mask[l:r].sum())
                    row.update(original=int(r-l), kept=kept, long=int(long), lost=int(not kept),
                               shortened=int(kept < r-l), lost_long=int(long and not kept),
                               shortened_long=int(long and kept < r-l))
                if a == "M2":
                    assert row["original"] == row["kept"] and not row["lost_parents"]
                results[key] = row
    return results


def additions(meta, y, loc, centers):
    """Check extra scanning cost and losses across all previously paid events."""
    c = meta["ctx"]
    plans = c["plans"]
    old = plans["W0_M0"]
    ids = y * np.cumsum(np.diff(y, prepend=0) > 0)
    lengths = np.bincount(ids)
    initial = set(ids[centers+meta["h"]["case"]["anchors"]]) - {0}
    was = initial | (set(ids[old["marks"]]) - {0})
    assert c["reason"] in ("ok", "infeasible", "no_slot")
    results = {}
    for arm, plan in plans.items():
        z = loc["outside"][arm]["metrics"]
        got = initial | (set(ids[plan["marks"]]) - {0})
        lost, gain = was-got, got-was
        fixed = set(c["old"][:4])
        assert set(plan["starts"][:4]) == fixed
        if arm == "W2_LOCK":
            assert all({t for t in plan["marks"] if l <= t < l+61} ==
                       {t for t in old["marks"] if l <= t < l+61} for l in fixed)
        n = z["added_windows"]
        targets = z["targets"]
        results[arm] = dict(targets=targets, positive=int(targets > 0),
                            recall=z["single"]/targets if targets else 0.,
                            extra_windows=n, extra_positions=61*n,
                            extra_starts=c["legal"] if arm.startswith(("W2", "SHIFT", "RAND")) else 0,
                            old_pool=len(c["old"]), changed_to_fresh=int(plan["starts"][-1] not in c["old"]),
                            fallback=int(arm == "W2_LOCK" and c["reason"] != "ok"),
                            original=len(was), retained=len(got & was), final=len(got),
                            lost=len(lost), gained=len(gain), lost_long=sum(lengths[i] > 60 for i in lost),
                            lost_single=sum(lengths[i] == 1 for i in lost))
    return results


def stress(panel, ix, data, sources):
    labels = sources[ix]
    test = np.array([d["group"] for d in data])
    dup = np.array([d["duplicate"] for d in data])
    small = np.array([d["n"] < 2640 for d in data])
    if panel == "New472":
        assert np.array_equal(labels == "YAHOO", dup) and np.array_equal(dup, small)
    groups = dict(no_YAHOO=labels != "YAHOO", one_scale=small, two_scales=~small,
                  duplicate_short=dup & small, duplicate_large=dup & ~small,
                  distinct_short=~dup & small, distinct_large=~dup & ~small,
                  long=test == "long", mixed=test == "mixed", short=test == "short")
    for a in NEW:
        for group, use in groups.items():
            subset = [r for r, take in zip(data, use) if take]
            n = len(subset)
            changed = [r["changes"][a] for r in subset]
            delta = [r["values"][a]["VUS-PR"]-r["values"]["J14"]["VUS-PR"] for r in subset]
            yield dict(head(panel, a, n, "J14", "NONE", group, "OK" if n else "NA"),
                       sources=len(set(labels[use])), delta=avg(delta),
                       changed=sum(r["changed"] for r in changed),
                       lowered_long=sum(r["lowered_long"] for r in changed),
                       lowered_files=sum(r["lowered_long"] > 0 for r in changed),
                       declined_no_long_cut=sum(r["declined_without_long_cut"] for r in changed),
                       short_declined=sum(r["short_peak_declined"] for r in changed),
                       short_total=sum(r["short_peak_n"] for r in changed))


def run(name, pin):
    audit = read(H/(name+"_audit.json"), pin)
    ledger = read(H/(name+"_ledger.json"), audit["ledger"])
    batch = Batch(audit["s2"])
    tables = defaultdict(list)
    edges, paid, records = [], [], []
    for k in batch.keys:
        def receipt(job):
            row = read(H/job/(k+".json"), ledger["files"][job][k])
            assert row["key"] == k and row["pin"] == batch.pin and row["meta"] == batch.files[k]["meta"]
            return row["data"]
        y = batch.labels(k)[0]
        obj = batch.meta(k)
        z = fixed_parent(obj, y)
        alarm = receipt("alarm")["alarm"]
        for key, r in z.items():
            base = alarm[key.split("/")[0]+"/0.1/M2"]
            assert r["edges"] == base["edges"] and r["original"] == base["tp_points"]
            assert r["lost_long"] >= alarm[key]["lost_long"]
        edges.append(z)
        paid.append(additions(obj, y, receipt("loc"), batch.items[k]["centers"]))
        records.append(receipt("rank"))
    for panel, ix in batch.panels.items():
        for key in edges[0]:
            mode, policy, arm = key.split("/")
            tables["fixed_parent"].append(dict(head(panel, arm, len(ix), "M2", mode, policy),
                                                **totals(edges[i][key] for i in ix)))
        for arm in paid[0]:
            r = totals(paid[i][arm] for i in ix)
            r["recall"] = r["recall"]/r["positive"] if r["positive"] else "NA"
            tables["paid_events"].append(dict(head(panel, arm, len(ix), "W0_M0", "Bi", "K5"), **r))
        tables["stress"].extend(stress(panel, ix, [records[i] for i in ix], batch.src))
    dest = H/(name+"_supplement")
    save(dest, tables)
    for f in sorted(dest.iterdir()):
        print(f.name, len(tables[f.stem]), s.digest(f))


if __name__ == "__main__":
    assert __debug__
    os.umask(0o077)
    run(*sys.argv[1:])
