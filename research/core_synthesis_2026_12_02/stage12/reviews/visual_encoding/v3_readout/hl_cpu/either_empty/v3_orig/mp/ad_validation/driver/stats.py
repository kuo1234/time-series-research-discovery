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
import paper

S_BATCHES = ("S1","S2","S3")
PAIR_SEED = 4217301
GROUP_SEED = 4217302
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


@lru_cache(maxsize=None)
def enumeration(n):
    assert n >= 2
    if n > 6:
        rng = np.random.Generator(np.random.PCG64(GROUP_SEED))
        return rng.integers(n, size=(NBOOT,n))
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


def decisions(comp, series, markers, real=None):
    out = []
    main = comp[(comp.metric=="author") & (comp.alpha=="max")]
    totals = series.groupby(["direction","arm","alpha"])[ev.COUNTS].sum()
    m = markers[markers.alpha==.1].groupby(["direction","arm","marker","length"])[
        ["events","covered","peak"]].sum()

    def put(test, direction, arm, ref, status, reason, denom, scope="S", alpha="0.1"):
        out.append(dict(scope=real or scope,test=test,direction=direction,arm=arm,ref=ref,
                        alpha=alpha,status=status,reason=reason,denominator=denom))

    def delta(direction, arm="A+D", ref="A"):
        block = main[(main.arm==arm) & (main.direction==direction) & (main.ref==ref)
                     & (main.ref_direction==direction)]
        if real:
            return block.set_index("population")
        assert set(block.batch) >= {"S",*S_BATCHES}
        return block.set_index("batch")

    def decision(ok):
        return "PASS" if ok else "FAIL"

    for direction in d.DIRECTIONS:
        x = delta(direction)
        if real:
            groups = series.source.nunique()
            active = series.loc[series.events>0,"source"].nunique()
            denom = f"{groups} datasets; {active} with events"
            fields = ["delta","low","drop_min"]
            checks = x.reindex(columns=fields+["losers"])
            status = "INSUFFICIENT" if active<4 else decision((checks[fields]>0).all().all())
            put("stable_F1max",direction,"A+D","A",status,
                "all must exceed 0 pp; >=4 event datasets: "+checks.to_json(orient="index",double_precision=15),
                denom,alpha="max")
        else:
            checks = {b:x.loc[b,"delta"] for b in S_BATCHES}
            checks.update(x.loc["S",["delta","low","drop_min","pair_low"]].to_dict())
            put("stable_F1max",direction,"A+D","A",decision(min(checks.values())>0),
                "all must exceed 0 pp: "+json.dumps(checks), "3 seeds; 4 backgrounds; 864 pairs", alpha="max")
            denom = "4 backgrounds; 864 pairs"
        sensitivity = {}
        for arm, ref in (("A+D000","A"),("A00+D000","A00")):
            if real:
                sensitivity[arm] = delta(direction,arm,ref).loc["all"].reindex(fields).to_dict()
            else:
                sensitivity[arm] = delta(direction,arm,ref).loc["S",["delta","low","drop_min","pair_low"]].to_dict()
        ok = all(r["delta"]>0 for r in sensitivity.values())
        strong = all(v>0 for r in sensitivity.values() for v in r.values())
        label = "positive bounds" if strong else "direction only" if ok else "index sensitive or no gain"
        put("index",direction,"A+D000;A00+D000","A;A00",decision(ok) if not real or active else "INSUFFICIENT",
            label+" pp: "+json.dumps(sensitivity).replace("NaN","null"), denom, alpha="max")
        for arm, ref in [("A+D","A"), *((a,b) for a in d.CONTROLS for b in ("A+D","A"))]:
            risk = {}
            for alpha in (.1,.001):
                a,b = (totals.loc[direction,k,alpha] for k in (arm,ref))
                changes = {k:int(a[k]-b[k]) for k in ("FP","FN","outside","normal_fp","normal_alerted")}
                assert a.normal_n == b.normal_n and (real or a.normal_n>0)
                ok = changes["FP"]<0 and max(changes.values())<=0
                risk[alpha] = ok
                reason = "delta "+json.dumps(changes)+f"; normal triggered {a.normal_alerted}/{a.normal_n}"
                if not a.normal_n:
                    reason += "; no pure normal series"
                elif a.normal_alerted == a.normal_n:
                    reason += "; all normal series triggered"
                if changes["FP"] < 0 and changes["outside"] > 0:
                    reason += "; fewer intervals but more outside points"
                if a.normal_n and alpha == .001 and risk[.1] and not ok:
                    reason += "; claim limited to 0.1"
                put("fp" if alpha==.1 else "strict_risk",direction,arm,ref,
                    decision(ok) if a.normal_n else "INSUFFICIENT", reason,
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
        if real:
            continue
        for test in ("stable_F1max","fp","retain_short","localization","index"):
            put(test,direction,"A+D","A","NOT_RUN","no registered independent R sources",
                "0 eligible groups","R","max" if test in ("stable_F1max","index") else "0.1")
    if real:
        return pd.DataFrame(out).assign(exposure=paper.EXPOSURE[real])
    put("cross_domain","F","A+D","A","NOT_RUN","R unavailable; S alone cannot qualify",
        "0 eligible R groups","S+R","max")
    return pd.DataFrame(out)


def real_summary(series, markers, t):
    batch, = t.batch.unique()
    parts = []
    for population, block in [("all",t),("event_groups",t[t.events>0])]:
        if block.empty:
            continue
        groups = block.source.nunique()
        c = contrasts(block) if not parts or groups != t.source.nunique() else parts[0].copy()
        c["unit"] = "dataset"
        c["population"] = population
        c["group_seed"] = str(GROUP_SEED) if groups>6 else ""
        c["exposure"] = paper.EXPOSURE[batch]
        parts.append(c)
    comp = pd.concat(parts,ignore_index=True)
    return comp, decisions(comp,series,markers,batch)


def load(root, batch):
    work = root/batch
    checks = json.loads((work/"checks.json").read_bytes())
    assert checks["status"] == "PASS" and checks["batch"] == batch
    assert ev.digest(work/"seal.json") == checks["actual_sha256"]
    real = batch in ev.REAL_COUNTS
    expected = ev.REAL_COUNTS.get(batch,544 if batch == "Q" else 576)
    assert checks["series"] == expected and checks["pairs"] == (0 if real else expected//2)
    assert not checks["failed"] and not checks["excluded"]
    for name, info in checks["tables"].items():
        assert ev.digest(work/"tables"/name) == info["sha256"]
    series, markers, thresholds = (
        pd.read_csv(work/"tables"/(name+".csv.gz"), float_precision="round_trip",
                    dtype={"key":str,"pair":str,"F1_ties":str,"match_F1_ties":str})
        for name in ("per_series","markers","thresholds"))
    assert series.batch.eq(batch).all()
    assert series.key.nunique() == expected
    if real:
        assert series.pair.equals(series.key) and series.side.eq("real").all()
        assert series.source.equals(series.group)
        assert series.source.nunique() == (11 if batch=="R_P11" else 6)
    else:
        assert series.pair.nunique() == expected//2
    assert not series.duplicated(["key","arm","direction","alpha"]).any()
    assert series.groupby("key").size().eq((len(d.arms())+4)*6).all()
    if batch in S_BATCHES:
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


def cross_domain(dec):
    primary = dec[(dec.test=="stable_F1max") & (dec.direction=="F")].set_index("scope")
    status = primary.status.reindex(["S","R_P11"],fill_value="NOT_RUN").to_dict()
    result = next((s for s in ("NOT_RUN","INSUFFICIENT","FAIL") if s in status.values()),"PASS")
    return dict(scope="S+R_P11",test="cross_domain",direction="F",arm="A+D",ref="A",alpha="max",
                status=result,reason="numeric criteria only: "+json.dumps(status),
                denominator="S and R_P11",exposure=paper.EXPOSURE["R_P11"] if "R_P11" in primary.index else "")


def run(root, dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Summary already exists")
    dest.mkdir(parents=True,exist_ok=True)
    coverage, series, markers, per_batch = [], [], [], []
    out, real_comp, real_dec = {}, [], []
    for batch in (*S_BATCHES,"Q",*ev.REAL_COUNTS):
        if not (root/batch).exists():
            continue
        try:
            s, m, t, c = load(root,batch)
        except Exception as exc:
            coverage.append(dict(batch=batch,status="INCOMPLETE",reason=type(exc).__name__))
            pd.DataFrame(coverage).to_csv(dest/"coverage.csv",index=False,na_rep="NA")
            raise
        coverage.append(c)
        if batch in ev.REAL_COUNTS:
            c.update(reason="",exposure=paper.EXPOSURE[batch])
            comp, dec = real_summary(s,m,t)
            real_comp.append(comp)
            real_dec.append(dec)
            if batch=="R_P11":
                out["paper_table"] = paper.table(t)
            continue
        per_batch.append(t)
        if batch in S_BATCHES:
            series.append(s)
            markers.append(m)
    if not coverage:
        raise ValueError("No evaluated batches")
    if len(per_batch)==4:
        s = pd.concat(series, ignore_index=True)
        assert s.key.nunique() == 1728 and s.pair.nunique() == 864
        out.update(summarize(s, pd.concat(markers,ignore_index=True), per_batch))
    else:
        out["contrasts"] = pd.concat([contrasts(t) for t in per_batch],ignore_index=True) if per_batch else pd.DataFrame()
        out["decisions"] = pd.DataFrame([dict(scope="S",test="stable_F1max",direction=k,arm="A+D",
            ref="A",alpha="max",status="NOT_RUN",reason="S1 S2 S3 Q required",denominator=f"{len(per_batch)}/4 batches")
            for k in d.DIRECTIONS])
    if real_comp:
        out["contrasts"] = pd.concat([out["contrasts"],*real_comp], ignore_index=True)
        synth = out["decisions"]
        dec = pd.concat([synth[synth.scope=="S"],*real_dec],ignore_index=True)
        dec.loc[len(dec)] = cross_domain(dec)
        out["decisions"] = dec
    else:
        coverage.append(dict(batch="R",status="NOT_RUN",reason="no registered independent sources"))
    out["coverage"] = pd.DataFrame(coverage)
    for name, frame in out.items():
        frame.to_csv(dest/(name+".csv"), index=False, na_rep="NA")
    print("summary PASS",len(out["contrasts"]),"contrasts",len(out["decisions"]),"decisions")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    run(root, Path(sys.argv[2]) if len(sys.argv)>2 else root/"summary")
