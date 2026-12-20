"""AD v1 cross-batch contrasts and decisions. CLI: stats.py ROOT [SUMMARY_DIR]."""
from functools import lru_cache
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detect as d
import evaluate as ev

S_BATCHES = ("S1","S2","S3")
PAIR_SEED = 4217301
NBOOT = 10000
METRICS = ("author","one_to_one")
LEVELS = ("0.1","0.01","0.001","max")
METHOD = ["arm","direction"]


def paired_boot(series, draws=NBOOT):
    # Each matrix row is one resampled set of pairs. Integer-valued float64
    # matrix products give all methods exactly the same trial multiplicities.
    keys = ["source","seed","batch","T","pair"]
    cols = ["TP","FP","FN","tp11","fp11","fn11"]
    g = series.groupby(keys+METHOD+["alpha"], sort=True)
    assert g.size().eq(2).all() and g.side.nunique().eq(2).all()
    sums = g[cols].sum()
    methods = sorted(set(zip(series.arm,series.direction)))
    order = pd.MultiIndex.from_tuples([(*k,a) for k in methods for a in d.ALPHAS], names=METHOD+["alpha"])
    rng = np.random.Generator(np.random.PCG64(PAIR_SEED))
    shape = (draws,len(methods),3,2,3)
    batches = sorted(series.batch.unique())
    n = series.source.nunique()
    means = {b:np.zeros((draws,len(methods),4,2)) for b in [*batches,"S"]}

    def accumulate(batch, x):
        tp, fp, fn = x[...,0], x[...,1], x[...,2]
        f = 2*tp / np.maximum(1, 2*tp+fp+fn)
        means[batch][:,:,:3] += f/n
        means[batch][:,:,3] += f.max(axis=2)/n

    for source, background in sums.groupby(level="source", sort=True):
        pooled = np.zeros(shape)
        for (_, batch), subset in background.groupby(level=["seed","batch"], sort=True):
            counts = np.zeros(shape)
            for _, block in subset.groupby(level="T", sort=True):
                pairs = block.index.get_level_values("pair").unique().sort_values()
                block = block.droplevel(["source","seed","batch","T"])
                full = pd.MultiIndex.from_tuples([(i,*k) for i in pairs for k in order],
                                                  names=["pair",*order.names])
                x = block.loc[full].to_numpy(dtype=float).reshape(len(pairs),-1)
                ix = rng.integers(len(pairs), size=(draws,len(pairs)))
                bins = ix + np.arange(draws)[:,None]*len(pairs)
                freq = np.bincount(bins.ravel(), minlength=ix.size).reshape(ix.shape)
                counts += (freq.astype(float) @ x).reshape(shape)
            accumulate(batch, counts)
            pooled += counts
        accumulate("S", pooled)
    return {b:{method:x[:,i] for i,method in enumerate(methods)} for b,x in means.items()}


@lru_cache(maxsize=5)
def enumeration(n):
    assert 2 <= n <= 6
    return np.array(list(itertools.product(range(n),repeat=n)))


def stability(v, names):
    n = len(v)
    row = dict(groups=n, delta=float(v.mean()), win=int((v>0).sum()), tie=int((v==0).sum()),
               loss=int((v<0).sum()), source_delta=json.dumps(dict(zip(names,v)), sort_keys=True),
               losers=";".join(k for k,x in zip(names,v) if x<0), draws=0)
    if n > 1:
        idx = enumeration(n)
        loo = (v.sum()-v)/(n-1)
        lo, hi = np.quantile(v[idx].mean(1),[.025,.975],method="linear")
        row.update(low=lo, high=hi, drop_min=loo.min(), drop_max=loo.max(), draws=len(idx),
                   drop=json.dumps(dict(zip(names,loo)),sort_keys=True))
    return row


def comparisons():
    for direction in d.DIRECTIONS:
        for arm in d.arms()+d.CONTROLS:
            if arm != "A":
                yield (arm,direction), ("A",direction)
        for arm in ("A00+D","A00+D000","B00"):
            yield (arm,direction), ("A00",direction)
        for arm in (*d.CONTROLS,"A+D000","A+B","A+overview_P"):
            yield (arm,direction), ("A+D",direction)
        for arm in ("support","protect"):
            yield (arm,direction), ("top",direction)
        for shift in d.SHIFTS:
            for ref in ("A+D","A+D000"):
                yield ("A+"+shift,direction), (ref,direction)
    for arm in ("A","A+D"):
        yield (arm,"Bi"), (arm,"F")
    yield ("delta_AD","Bi"), ("delta_AD","F")


def contrasts(t, boot=None):
    batch, = t.batch.unique()
    names = sorted(t.source.unique())
    rows = []
    for j, metric in enumerate(METRICS):
        col = ("F1","match_F1")[j]
        for i, level in enumerate(LEVELS):
            x = t[t.alpha == (.1 if i == 3 else d.ALPHAS[i])]
            y = x.pivot(index="source",columns=METHOD,values=col+("max" if i==3 else "")).loc[names]
            assert not y.isna().any().any()
            values = {k:y[k].to_numpy() for k in y}
            samples = {} if boot is None else {k:v[:,i,j] for k,v in boot.items()}
            for table in [values, samples] if samples else [values]:
                for direction in d.DIRECTIONS:
                    table["delta_AD",direction] = table["A+D",direction] - table["A",direction]
            for arm, ref in comparisons():
                a, b = values[arm], values[ref]
                row = dict(batch=batch, metric=metric, alpha=level, arm=arm[0], direction=arm[1],
                           ref=ref[0], ref_direction=ref[1], units="percentage_points",
                           target_F1=a.mean(), ref_F1=b.mean(), unit="background" if len(names)>1 else "none",
                           **stability(100*(a-b), names))
                if samples:
                    delta = 100*(samples[arm]-samples[ref])
                    lo,hi = np.quantile(delta,[.025,.975],method="linear")
                    row.update(pair_unit="pair within seed/source/T", pair_seed=PAIR_SEED,
                               pair_draws=len(delta), pair_low=lo, pair_high=hi)
                rows.append(row)
    return pd.DataFrame(rows)


def decisions(comp, series, markers):
    out = []
    main = comp[(comp.metric=="author") & (comp.alpha=="max")]
    totals = series.groupby(["direction","arm","alpha"])[ev.COUNTS].sum()
    m = markers[markers.alpha==.1].groupby(["direction","arm","marker","length"])[
        ["events","covered","peak"]].sum()

    def put(test, direction, arm, ref, status, reason, denom, scope="S", alpha="0.1"):
        out.append(dict(scope=scope,test=test,direction=direction,arm=arm,ref=ref,
                        alpha=alpha,status=status,reason=reason,denominator=denom))

    def delta(direction, arm="A+D", ref="A"):
        block = main[(main.arm==arm) & (main.direction==direction) & (main.ref==ref)
                     & (main.ref_direction==direction)]
        assert set(block.batch) >= {"S",*S_BATCHES}
        return block.set_index("batch")

    def decision(ok):
        return "PASS" if ok else "FAIL"

    for direction in d.DIRECTIONS:
        x = delta(direction)
        checks = {b:x.loc[b,"delta"] for b in S_BATCHES}
        checks.update(x.loc["S",["delta","low","drop_min","pair_low"]].to_dict())
        put("stable_F1max",direction,"A+D","A",decision(min(checks.values())>0),
            "all must exceed 0 pp: "+json.dumps(checks), "3 seeds; 4 backgrounds; 864 pairs", alpha="max")
        sensitivity = {}
        for arm, ref in (("A+D000","A"),("A00+D000","A00")):
            sensitivity[arm] = delta(direction,arm,ref).loc["S",["delta","low","drop_min","pair_low"]].to_dict()
        ok = all(r["delta"]>0 for r in sensitivity.values())
        strong = all(min(r.values())>0 for r in sensitivity.values())
        label = "positive bounds" if strong else "direction only" if ok else "index sensitive or no gain"
        put("index",direction,"A+D000;A00+D000","A;A00",decision(ok),
            label+" pp: "+json.dumps(sensitivity), "4 backgrounds; 864 pairs", alpha="max")
        for arm, ref in [("A+D","A"), *((a,b) for a in d.CONTROLS for b in ("A+D","A"))]:
            risk = {}
            for alpha in (.1,.001):
                a,b = (totals.loc[direction,k,alpha] for k in (arm,ref))
                changes = {k:int(a[k]-b[k]) for k in ("FP","FN","outside","normal_fp","normal_alerted")}
                assert a.normal_n == b.normal_n > 0
                ok = changes["FP"]<0 and max(changes.values())<=0
                risk[alpha] = ok
                reason = "delta "+json.dumps(changes)+f"; normal triggered {a.normal_alerted}/{a.normal_n}"
                if a.normal_alerted == a.normal_n:
                    reason += "; all normal series triggered"
                if changes["FP"] < 0 and changes["outside"] > 0:
                    reason += "; fewer intervals but more outside points"
                if alpha == .001 and risk[.1] and not ok:
                    reason += "; claim limited to 0.1"
                put("fp" if alpha==.1 else "strict_risk",direction,arm,ref,decision(ok), reason,
                    f"{a.normal_n} normal; {a.events} events; {a.normal_points} normal points",alpha=str(alpha))
            base = "A" if ref=="A" else "LGM_0"
            changes, den = {}, {}
            for length in ev.SIZES[:2]:
                a = m.loc[direction,arm,"LGM_0",length]
                b = m.loc[direction,ref,base,length]
                assert a.events == b.events
                changes[length] = [int(a.covered-b.covered),int(a.peak-b.peak)]
                den[length] = int(a.events)
            ok = min(min(v) for v in changes.values()) >= 0
            put("retain_short",direction,arm,ref,decision(ok) if min(den.values()) else "INSUFFICIENT",
                "coverage and peak deltas; ties only show retention: "+json.dumps(changes),json.dumps(den))
        changes, den = {}, {}
        for ref in ("A","local_P"):
            changes[ref] = []
            for length in ev.SIZES:
                a = m.loc[direction,"A+D","LGM_0",length]
                b = m.loc[direction,"A+D",ref,length]
                assert a.events == b.events and a.covered == b.covered
                changes[ref].append(int(a.peak-b.peak))
                den[length] = int(a.events)
        ok = all(min(v[:2])>=0 and max(v[:2])>0 for v in changes.values())
        text = "same A+D intervals; one/two60/long peak deltas: "+json.dumps(changes)
        if min(v[2] for v in changes.values()) < 0:
            text += "; short/long trade-off"
        put("localization",direction,"LGM_0","A;local_P",
            decision(ok) if den["one"] and den["two60"] else "INSUFFICIENT",text,json.dumps(den))
        for test in ("stable_F1max","fp","retain_short","localization","index"):
            put(test,direction,"A+D","A","NOT_RUN","no registered independent R sources",
                "0 eligible groups","R","max" if test in ("stable_F1max","index") else "0.1")
    put("cross_domain","F","A+D","A","NOT_RUN","R unavailable; S alone cannot qualify",
        "0 eligible R groups","S+R","max")
    return pd.DataFrame(out)


def load(root, batch):
    work = root/batch
    checks = json.loads((work/"checks.json").read_bytes())
    assert checks["status"] == "PASS" and checks["batch"] == batch
    assert ev.digest(work/"seal.json") == checks["actual_sha256"]
    expected = 544 if batch == "Q" else 576
    assert checks["series"] == expected and checks["pairs"] == expected//2
    assert not checks["failed"] and not checks["excluded"]
    for name, info in checks["tables"].items():
        assert ev.digest(work/"tables"/name) == info["sha256"]
    series, markers, thresholds = (
        pd.read_csv(work/"tables"/(name+".csv.gz"), float_precision="round_trip",
                    dtype={"key":str,"pair":str,"F1_ties":str,"match_F1_ties":str})
        for name in ("per_series","markers","thresholds"))
    assert series.batch.eq(batch).all()
    assert series.key.nunique() == expected and series.pair.nunique() == expected//2
    assert not series.duplicated(["key","arm","direction","alpha"]).any()
    assert series.groupby("key").size().eq((len(d.arms())+4)*6).all()
    if batch != "Q":
        assert set(series.source) == {"sin","chirp","ar","square"}
        assert series.groupby(["source","T"]).pair.nunique().eq(24).all()
        assert series.groupby("width").pair.nunique().eq(48).all()
    pd.testing.assert_frame_equal(ev.thresholds(series), thresholds, check_exact=True, check_dtype=False)
    coverage = dict(batch=batch, expected=expected, actual=checks["series"], pairs=checks["pairs"],
                    npz=checks["series"], arrays=checks["arrays"], missing=0, failed=0, excluded=0,
                    resumed=len(checks["resumed"]), status="PASS", seal_sha256=checks["actual_sha256"])
    return series, markers, thresholds, coverage


def summarize(series, markers, per_batch, draws=NBOOT):
    combined = ev.thresholds(series.assign(batch="S"))
    boot = paired_boot(series, draws)
    parts = []
    for t in [*per_batch,combined]:
        batch, = t.batch.unique()
        parts.append(contrasts(t, boot.get(batch)))
    comp = pd.concat(parts, ignore_index=True)
    return dict(contrasts=comp, decisions=decisions(comp,series,markers),
                pooled_thresholds=combined, pooled_index=ev.index_table(combined))


def run(root, dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Summary already exists")
    dest.mkdir(parents=True,exist_ok=True)
    coverage, series, markers, per_batch = [], [], [], []
    for batch in (*S_BATCHES,"Q"):
        try:
            s, m, t, c = load(root,batch)
        except Exception as exc:
            coverage.append(dict(batch=batch,status="INCOMPLETE",reason=type(exc).__name__))
            pd.DataFrame(coverage).to_csv(dest/"coverage.csv",index=False,na_rep="NA")
            raise
        coverage.append(c)
        per_batch.append(t)
        if batch in S_BATCHES:
            series.append(s)
            markers.append(m)
    s = pd.concat(series, ignore_index=True)
    assert s.key.nunique() == 1728 and s.pair.nunique() == 864
    out = summarize(s, pd.concat(markers,ignore_index=True), per_batch)
    coverage.append(dict(batch="R",status="NOT_RUN",reason="no registered independent sources"))
    out["coverage"] = pd.DataFrame(coverage)
    for name, frame in out.items():
        frame.to_csv(dest/(name+".csv"), index=False, na_rep="NA")
    print("summary PASS",len(out["contrasts"]),"contrasts",len(out["decisions"]),"decisions")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, Path(sys.argv[2]) if len(sys.argv)>2 else root/"summary")
