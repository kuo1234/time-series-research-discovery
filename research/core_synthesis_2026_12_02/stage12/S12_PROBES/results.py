import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from period import SRC, load, sha
from probes import SEED, rows, rebounds


def stat(frame, key):
    d = frame.dropna(subset=[key])
    g = d.groupby("group_id")[key].mean().to_numpy()
    result = dict(n=len(d), groups=len(g))
    if len(g):
        draws = np.random.default_rng(SEED).choice(g, (10000, len(g))).mean(1)
        result.update(mean=float(g.mean()), ci=np.quantile(draws, [.025, .975]).tolist())
    return result


def strata(df):
    yield "all", df
    yield from df.groupby("stratum")


def ranges():
    decisions = json.loads(Path("decisions.json").read_text())
    metadata = {r["id"]: r for r in csv.DictReader((SRC/"core/S7/inputs/dev_series_v1.csv").open())}
    records, changes = [], []
    for r in rows():
        sid, c = r["id"], int(r["train_end"])
        y = load(sid, "label")[c:].astype(bool)
        starts, ends = np.where(np.diff(np.r_[False,y,False]))[0].reshape(-1,2).T
        base = dict(id=sid, group_id=r["group_id"], test=len(y),
                    stratum="UCR" if sid.startswith("UCR") else
                    "TSB-MULTI" if int(metadata[sid]["event_count"]) >= 2 else "TSB-SINGLE")
        for band, mask in zip((0,5), np.load("ranges/"+sha(sid)+".npy")):
            hits = [mask[a:b].any() for a,b in zip(starts, ends)]
            records.append(dict(**base, band=band, outside=mask.mean(),
                event=mask[y].mean() if y.any() else None, normal=mask[~y].mean() if (~y).any() else None,
                hit=np.mean(hits) if hits else None, events=len(hits), hits=sum(hits)))
        for setting, switches in decisions[sid]["changes"].items():
            e = int(y[[t-c for t,_,_ in switches]].sum())
            n, b = len(switches), rebounds(switches)
            changes.append(dict(**base, setting=setting, count=n, switched=int(n>0),
                frequency=n*10000/len(y), event=e, normal=n-e, returns=b, rebound=b/n if n else None))
    output = {}
    for name, data, split, metrics, counts in [
        ("P2", records, "band", ["outside","event","normal","hit"], ["events","hits"]),
        ("P3", changes, "setting", ["switched","frequency","rebound"], ["count","normal","event","returns","switched","test"])]:
        df = pd.DataFrame(data)
        df.to_csv(name+".csv", index=False)
        output[name] = {}
        for layer, subset in strata(df):
            output[name][layer] = {str(opt): dict(**{k: stat(part,k) for k in metrics},
                totals={k:int(part[k].sum()) for k in counts}) for opt,part in subset.groupby(split)}
        print(name, output[name]["all"])
    Path("P23.json").write_text(json.dumps(output, indent=2, allow_nan=False))


def measure(s, d):
    c, a = d["c"], d["a"]
    b = a+d["target"]
    cal, event, normal = s[c//2:c], s[a:b], np.r_[s[c:a],s[b:]]
    cal, event, normal = (v[np.isfinite(v)] for v in (cal,event,normal))
    out = dict(cal_n=len(cal), valid=len(event), normal_n=len(normal))
    if len(cal) and len(normal):
        threshold = np.quantile(cal,.999)
        out.update(threshold=threshold, fpr=(normal>threshold).mean(),
                   detected=int(len(event)>0 and event.max()>threshold))
        if len(event):
            out["auc"] = ((normal<event.max()).mean()+.5*(normal==event.max()).mean())
    return out


def matrix(cpu_only=False):
    records = []
    experts = ["T","D","LEFT_MP"]
    if not cpu_only:
        experts += ["V0-PREF","V0-PER","V0-OFF"]
    for i,d in enumerate(json.loads(Path("design.json").read_text())):
        scores = {}
        if d["a"] is not None:
            for folder in (["cpu"] if cpu_only else ["cpu","gpu"]):
                with np.load(f"{folder}/{i}.npz") as f:
                    scores.update({k:measure(f[k],d) for k in f.files if k in experts})
        flags = [scores.get(k,{}).get("detected") for k in experts]
        for k in experts:
            r = scores.get(k,{})
            if not cpu_only and None not in flags:
                r["only"] = int(r["detected"] and sum(flags)==1)
            records.append(dict(**d, expert=k, **r))
    df = pd.DataFrame(records)
    prefix = "P4_cpu" if cpu_only else "P4"
    df.to_csv(prefix+".csv",index=False)
    metrics = ["detected","auc","fpr"] + ([] if cpu_only else ["only"])
    out = {k:{kind:{m:stat(d,m) for m in metrics}
              for kind,d in part.groupby("kind")} for k,part in df.groupby("expert")}
    Path(prefix+".json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__ == "__main__":
    {"ranges":ranges, "matrix":matrix, "cpu":lambda:matrix(True)}[sys.argv[1]]()
