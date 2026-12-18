"""Run only the frozen E0 paired recall after both G120 shards arrive."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from engine import rows, ev, v, L, cost, ledger, e1, preprocess, code_sha
from provenance import record
from identity import checked, expected_z, fused, fingerprint, require
from preprocessing_id import sha
from run_cpu import s4_metrics


def score(sid):
    r = rows[sid]
    T, cut, key = r["T"], r["cut"], L.key(sid)
    x, y = L.load(sid)
    file = Path("scores")/(key+".npz")
    require(len(x)==len(y)==T and sha(x)==json.loads(file.with_suffix(".json").read_text())["x_sha256"],sid)
    require(L.sha_file(file)==cost[sid]["npz_sha256"],sid)
    base = v.load_score_file(file,sid)["L12_B0"]
    z = expected_z(sid,r,x,e1,preprocess)
    local,m = checked(Path("full/points"),sid,key,T,cut,z,"G120",120,30)
    name,signal,reason = next(fused(base,local,cut,"G120",m))
    require(name=="G120/mean",name)
    events = s4_metrics.events_from_label(y[cut:])
    grid = ev.grid(T,cut)
    a,b = [ev.select(s,grid,"mean")[0] for s in (base,signal)]
    ref = ledger[sid]
    require(a==json.loads(ref["starts"]) and len(a)==len(b)==int(ref["K"]),sid)
    h,k = [v.window_event_hits(s,cut,events) for s in (a,b)]
    require(len(h)==int(ref["events"]) and h.sum()==int(ref["event_hits"]),sid)
    return dict(id=sid,group=r["group"],events=len(h),base=int(h.sum()),main=int(k.sum()),
                z=z,code_sha=code_sha,**fingerprint(signal,base,m["points_sha256"],reason))


if __name__ == "__main__":
    data = []
    for sid in sorted(cost):
        try:
            data.append(score(sid))
        except Exception as exc:
            Path("primary_failure.json").write_text(json.dumps(dict(id=sid,error=repr(exc))))
            raise
    groups = defaultdict(list)
    for r in data:
        if r["events"]:
            groups[r["group"]].append((r["main"]-r["base"])/r["events"])
    require((len(data),sum(map(len,groups.values())),len(groups))==(450,449,216),"incomplete")
    result = {k:v*100 for k,v in ev.bootstrap(groups).items()}
    info = record(__file__,["B0","G120/mean"])
    info["parameters"].update(render_width=120,render_stride=30,cohort="E0",metric="event_recall")
    Path("primary.json").write_text(json.dumps(dict(pp=result,rows=data,**info),indent=2)+"\n")
    print(result)
