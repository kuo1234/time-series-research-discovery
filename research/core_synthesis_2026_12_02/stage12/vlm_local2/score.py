"""Read sealed predictions in a separate process. All truth-dependent operations live here."""
import csv
import gzip
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import numpy as np
import pandas as pd
from predict import PRIVATE, OUT, STAGES, U, L, load, parent


def length(n):
    return next((str(x) for x in (1,5,60,240) if n<=x),"over240")


def event_id(k,i):
    return U.sha(f"{k}|event|{i}")[:16] if i>=0 else "normal"


class Scorer:
    def __init__(self, key, y):
        self.key = key
        self.y = y
        self.events = U.runs(y)
        self.ids = np.full(len(y),-1,int)
        self.pairs = L.pairs(self.events)
        self.groups = dict(single=set(),two60=set(),short=set(),long=set())
        for i,(l,r) in enumerate(self.events):
            self.ids[l:r] = i
            self.groups["single" if r-l==1 else "two60" if r-l<=60 else "long"].add(i)
            if r-l <= 60:
                self.groups["short"].add(i)
        self.tables = defaultdict(list)

    def emit(self,name,**fields):
        self.tables[name].append(dict(key=self.key,**fields))

    def hits(self,pts):
        return set(self.ids[pts].tolist())-{-1}

    def stats(self,old,pts,extra):
        before,main = self.hits(old),self.hits(pts)
        added = self.ids[extra].tolist()
        now = main | (set(added)-{-1})
        already,normal = sum(x in main for x in added),added.count(-1)
        new = len(now-main)
        dup = len(added)-already-normal-new
        assert len(set(pts+extra))==len(pts)+len(extra) and dup>=0
        h = dict(n_main=len(pts),n_extra=len(extra),n_total=len(pts)+len(extra),distinct_events=len(now),
                 extra_new=new,extra_normal=normal,extra_already=already,extra_duplicate=dup,
                 normal_main=int((self.ids[pts]<0).sum()),moves=sum(a!=b for a,b in zip(old,pts)),
                 parent_long_lost=sum(self.ids[a] in self.groups["long"] and self.ids[a]!=self.ids[b]
                                      for a,b in zip(old,pts)),pair_N=len(self.pairs),
                 both=sum(i in now and i+1 in now for i in self.pairs))
        for g,ids in self.groups.items():
            h[g+"_N"],h[g+"_P"] = len(ids),len(ids & now)
            h[g+"_gain"],h[g+"_lost"] = len(ids & (now-before)),len(ids & (before-now))
        return {k:int(v) for k,v in h.items()}

    def thresholds(self,records):
        flags = {}
        for r in records:
            boxes = r["boxes"]
            for rule,b in boxes.items():
                flags[r["smooth"],r["arm"],rule] = {i for i,(a,z) in enumerate(self.events)
                    if any(l<z and a<h for l,h,_ in b)}
        for r in records:
            boxes = r.pop("boxes")
            s,arm = r["smooth"],r["arm"]
            fixed,base = flags[s,arm,"fixed"],flags[s,arm,"base"]
            for rule in ("fixed","refit","equal"):
                now = flags[s,arm,rule]
                if arm.startswith("UP") and rule=="fixed":
                    assert not base-now
                selected = boxes[rule]
                self.emit("thresholds",**r,rule=rule,boxes=len(selected),
                          FP=sum(not self.y[a:b].any() for a,b,_ in selected),
                          outside=sum(int((self.y[a:b]==0).sum()) for a,b,_ in selected),
                          points=sum(b-a for a,b,_ in selected),
                          prior=len(base),kept=len(base&now),lost=len(base-now),
                          gained=len(now-base),FN=len(self.events)-len(now),new_loss=len((base&fixed)-now),
                          rescued=len((base-fixed)&now),interaction=len((base & flags[s,"UP",rule] &
                          flags[s,"DOWN",rule])-now))

    def legacy(self,r):
        boxes = r["boxes"]
        for name,pts in r["modes"].items():
            self.emit("legacy",smooth=r["smooth"],arm=name,**self.stats(r["modes"]["old"],pts,[]))
        for name in ("extra","high"):
            self.emit("legacy",smooth=r["smooth"],arm=name,**self.stats(r["modes"]["old"],
                      r["modes"]["micro_first"],r[name]))
        assert len(boxes)==len(r["modes"]["old"])

    def fixed(self,r,evidence):
        parents = r["parents"]
        desc = dict(smooth=r["smooth"],alpha=r["alpha"])
        detail = r["alpha"]=="0.1" and r["smooth"]!="NONE"
        boxes = [v["b"] for v in parents]
        old = [b[2] for b in boxes]
        prior = self.hits(old)
        counts,flags = U.count(self.y, boxes)
        # Legacy Counter omits this field for series with no singleton events.
        counts.setdefault("single_C",0)
        self.emit("baseline",**desc,**r["hashes"],**counts)
        dummy = parents[0] if parents else parent((0,1,0),[0],[0],[],[],{},[None]*20,True)
        if not parents:
            dummy["modes"].update(CERT61_PARENT=0,CERT61_SET=0)
        moves = {k:[v["modes"][k] for v in parents] for k in dummy["modes"]}
        more = {k:[q for v in parents for q in v["extras"][k]] for k in dummy["extras"] if k!="UNION"}
        assert old==moves["old"] and len(more["ADD1"])==len(more["HEIGHT"])
        for arm,pts in moves.items():
            h = self.stats(old,pts,[])
            self.emit("fixed_boxes",**desc,arm=arm,**h)
            if arm.startswith("CERT"):
                m = self.stats(old,moves["M4"],[])
                assert not h["long_lost"]
                self.emit("cert61",**desc,arm=arm,requests=m["moves"],accepted=h["moves"],
                          windows=r["windows"],lost_windows=0,prevented=m["long_lost"],
                          short_gains_blocked=len(self.groups["short"] & (self.hits(moves["M4"])-prior-self.hits(pts))))
        for arm,x in more.items():
            self.emit("extras",**desc,arm=arm,**self.stats(old,old,x))
        if not detail:
            return
        hitsets = {k:self.hits(old+more[k]) for k in ("ADD1","HEIGHT")}
        hitsets.update(P=prior,M4=self.hits(moves["M4"]))
        for j,v in enumerate(parents):
            l,h,p = v["b"]
            pid = U.sha(f"{self.key}|{r['smooth']}|{j}")[:16]
            m = v["modes"]["M4"]
            info = dict(**desc,parent_id=pid,width=length(h-l),pool=len(v["pool"]),
                        P=event_id(self.key,self.ids[p]),M4=event_id(self.key,self.ids[m]),
                        displacement=next((k for k in (0,2,4) if abs(m-p)<=k),">4"))
            for arm in ("ADD1","HEIGHT"):
                q = v["extras"][arm]
                info[arm] = event_id(self.key,self.ids[q[0]]) if q else "unused"
            info["reason"] = ("accepted" if v["extras"]["ADD1"] else "no_height" if any(x!=p for x in v["pool"])
                              else "P0" if v["pool"] else "no_Q")
            self.emit("parents",**info)
            for i in self.groups["long"]:
                a,b = self.events[i]
                if a<h and l<b:
                    self.emit("long_guard",**desc,parent_id=pid,event=event_id(self.key,i),
                              covered=min(h,b)-max(l,a),lost_points=0,P=int(a<=p<b),M4=int(a<=m<b),
                              ADD1=int(a<=p<b),HEIGHT=int(a<=p<b))
        for i,(a,b) in enumerate(self.events):
            gap = min(a-self.events[i-1][1] if i else 240,
                      self.events[i+1][0]-b if i+1<len(self.events) else 240)
            level = int(flags[i][0])
            for v in parents:
                l,h,p = v["b"]
                x,z = max(l,a),min(h,b)
                if x>=z:
                    continue
                for t in evidence:
                    if t["W"]!=60 or not t["asked"] or 60*t["j"]>=z or 60*t["j"]+60<=x:
                        continue
                    level = max(level,2)
                    if t["sign"]!=1:
                        continue
                    level = max(level,3)
                    s,m = t["start"],t["micro"]
                    if s is None or s>=z or s+5<=x:
                        continue
                    level = max(level,4)
                    if type(m) is int and x<=m<z:
                        level = max(level,5)
                        if m in v["pool"] and m!=p and v["extras"]["HEIGHT_ALL"]:
                            level = max(level,7 if m in v["extras"]["ADD1"] else 6)
            self.emit("transitions",**desc,event=event_id(self.key,i),width=length(b-a),
                      gap=60 if gap<60 else 240 if gap<240 else "far",C=int(flags[i][0]),level=level,
                      **{k:int(i in a0) for k,a0 in hitsets.items()})
        for i in self.pairs:
            a,b = self.events[i]
            c,d = self.events[i+1]
            shared = [v for v in parents if v["b"][0]<b and v["b"][1]>c]
            def reachable(v):
                pts = [v["b"][2]]+v["extras"]["UNION"]
                return any(a<=x<b for x in pts) and any(c<=x<d for x in pts)
            self.emit("dense_pairs",**desc,left=event_id(self.key,i),right=event_id(self.key,i+1),
                      same_parent=int(bool(shared)),reachable=int(any(map(reachable,shared))),
                      **{k:int(i in h and i+1 in h) for k,h in hitsets.items()})
        self.shadows(desc,parents,counts,dummy)

    def shadows(self,desc,parents,base,dummy):
        views = {k:[] for k in [*dummy["trims"],*dummy["cuts"]]}
        baseline = [v["b"] for v in parents]
        once = Counter(i for l,r,_ in baseline for i in set(self.ids[l:r]) if i>=0)
        for v in parents:
            l,r,p = v["b"]
            for k,b in v["cuts"].items():
                views[k].append(b or [v["b"]])
            for k,(a,z) in v["trims"].items():
                views[k].append([[a,z,p]])
        views["KEEP"] = [[b] for b in baseline]
        for arm,parts in views.items():
            vals = Counter(dict.fromkeys(["moved","valid","wrong","removed","long_removed","empty_children",
                                          "unique","error","iou","strict","new_long_fragments"],0))
            valid = set()
            for box,part in zip(baseline,parts):
                l,r,p = box
                vals["moved"] += int(part != [box])
                if len(part)==2:
                    s = L.split_score(self.events,box,part)
                    vals["wrong"] += s["wrong_split"]
                    vals["removed"] += s["removed_anomaly_points"]
                    vals["long_removed"] += s["removed_long_points"]
                    vals["empty_children"] += sum(not self.y[a:z].any() for a,z,_ in part)
                    (_,a,x),(b,_,z) = part
                    vals["new_long_fragments"] += sum(t<a and b<u and u-t>60 for t,u in self.events)
                    if s["valid_split"]:
                        i = int(self.ids[x])
                        if i not in valid:
                            valid.add(i)
                            vals["strict"] += int(not s["removed_anomaly_points"] and
                                all(len(set(self.ids[g:h])-{-1})==1 for g,h,_ in part))
                    continue
                a,z,_ = part[0]
                removed = np.r_[self.ids[l:a],self.ids[z:r]]
                vals["removed"] += int((removed>=0).sum())
                vals["long_removed"] += sum(i in self.groups["long"] for i in removed)
                ids = set(self.ids[l:r])-{-1}
                if len(ids)==1 and once[next(iter(ids))]==1:
                    t,u = self.events[next(iter(ids))]
                    vals["unique"] += 1
                    vals["error"] += (abs(t-a)+abs(u-z))/2
                    vals["iou"] += max(0,min(u,z)-max(t,a))/(max(z,u)-min(t,a))
            vals["valid"] = len(valid)
            # Only need the intersection counts here; no per-point allocation per shadow.
            boxes = [b for part in parts for b in part]
            tp = fp = match = 0
            seen = set()
            matched = set()
            for a,z,_ in boxes:
                ids = set(self.ids[a:z])-{-1}
                seen.update(ids)
                tp += len(ids)
                fp += int(not ids)
                if ids-matched:
                    matched.add(min(ids-matched))
                    match += 1
            self.emit("boundary",**desc,arm=arm,**vals,TP=tp,FP=fp,FN=len(self.events)-len(seen),
                      match=match,boxes=len(boxes),released=base["points"]-sum(z-a for a,z,_ in boxes)-vals["removed"])


def score(job):
    key,h,st,truth = job
    path = PRIVATE/(key+".json.gz")
    assert U.digest(path)==h
    with gzip.open(path) as f:
        pred = json.load(f)
    if st=="u":
        y = np.load(U.versus.U/f"private/truth/{key}.npy").astype(int)
        assert U.sha(y.astype("int8").tobytes())==truth
    else:
        n,ev = truth
        y = np.zeros(n,int)
        for a,b,_ in ev:
            y[a:b] = 1
    s = Scorer(key,y)
    if st!="u":
        safety = Counter(dict.fromkeys(["legacy_N","legacy_lower","length_N","length_lower"],0))
        for t in pred["evidence"]:
            if t["asked"]:
                a,b = t["j"]*t["W"],(t["j"]+1)*t["W"]
                for name,ok in [("legacy",any(k.startswith("long") and l<b and a<r for l,r,k in ev)),
                                ("length",L.kind(s.events,a,b)=="long")]:
                    if ok:
                        safety[name+"_N"] += 1
                        safety[name+"_lower"] += int(t["sign"]<0)
        s.emit("safety",**safety)
    for r in pred["records"]:
        s.fixed(r,pred["evidence"])
    for r in pred["changed"]:
        s.legacy(r)
    s.thresholds(pred["thresholds"])
    return s.tables


def main():
    seal = OUT/"pred_seal.json"
    pred = load(seal)
    assert pred["inputs"]==U.digest(OUT/"input_seal.json")
    opened = OUT/"truth_opened.json"
    if opened.exists():
        assert load(opened)["predictions"] == U.digest(seal) and not (OUT/"score_seal.json").exists()
    else:
        U.save(opened,predictions=U.digest(seal),historical=True)
    roster = pd.read_csv(U.BASE/"roster.csv")
    truth = dict(zip(roster.key,roster.label_sha256))
    roster = [roster[["key","source","T"]].assign(u279=~roster.overlap,split="u")]
    for st in STAGES:
        if st=="u":
            continue
        folder = U.W/f"private/synth/{st}"
        m = pd.read_csv(folder/"map.csv")
        roster.append(m.assign(split=st))
        ev = defaultdict(list)
        for t in pd.read_csv(folder/"events_T.csv").itertuples():
            ev[t.key].append((t.start,t.end,t.kind))
        truth.update({k:(n,ev[k]) for k,n in zip(m.key,m["T"])})
    roster = pd.concat(roster,ignore_index=True)
    roster.to_csv(OUT/"roster.csv",index=False)
    assert set(roster.key)==set(pred["files"])==set(truth)
    jobs = [(k,pred["files"][k],st,truth[k]) for k,st in zip(roster.key,roster.split)]
    writers = {}
    with ExitStack() as stack, ProcessPoolExecutor(6) as pool:
        for result in pool.map(score,jobs):
            for name,rows in result.items():
                if name not in writers:
                    f = stack.enter_context(gzip.open(OUT/(name+".csv.gz"),"xt",compresslevel=3))
                    writers[name] = csv.DictWriter(f,fieldnames=list(rows[0]))
                    writers[name].writeheader()
                writers[name].writerows(rows)
    U.save(OUT/"score_seal.json",truth=U.digest(OUT/"truth_opened.json"),
           files={p.name:U.digest(p) for p in OUT.glob("*.csv*")})


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    main()
