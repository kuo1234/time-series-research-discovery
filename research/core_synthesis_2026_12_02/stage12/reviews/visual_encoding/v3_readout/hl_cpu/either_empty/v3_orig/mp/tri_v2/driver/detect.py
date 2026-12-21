"""tri-v2. Anonymous unsmoothed point scores only. All intervals are half open."""
from collections import Counter, defaultdict
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import ndtri

ALPHAS = (.1,.01,.001)
DIRECTIONS = ("F","Bi")
POINTS = tuple(("A A00 A01 A10 A11 B B00 B01 B10 B11 C D D000 D001 D010 D011 "
                "D100 D101 D110 D111 v3_P align_MS within000 within111 "
                "local_P overview_P rot1 rot2 rot3").split())
METHODS = tuple(("ORIG A3P X Y UNION GUARD QUOTA TRIM ADD PICK4 PICK MULTI_ONLY FULL "
                 "NO_A NO_Y NO_BOTH NO_Araw NO_A3 NO_ADD NO_TRIM NO_GUARD A_MAIN").split())
QUIET = ("ORIG","X","FULL")
SETTINGS = (*product(METHODS,DIRECTIONS,ALPHAS),*product(
    ("QUIET95_"+m for m in QUIET),DIRECTIONS,(.1,)))
REMOVED = {"NO_A":("Araw","A3"),"NO_Y":("Y3",),"NO_BOTH":("Araw","A3","Y3"),
           "NO_Araw":("Araw",),"NO_A3":("A3",)}
PRED_FILES = ("parents","proposals","candidates","decisions","cuts","alarms")
COLUMNS = {name:("method direction alpha "+fields).split() for name,fields in zip(PRED_FILES,(
    "arm parent_id start end H_peak peak_score threshold core_threshold A_peak U_peak core agree support strong medium nearby rescue guard rank budget quota reason protected trim_start trim_end",
    "proposal_id arm parent_id origin start end t source_max beta_threshold source_pass value threshold peak_pass E qualified enabled IA IY R inside revived_deleted distance clip_start clip_end component_id merged_start merged_end merged_length budget rank best_center reason",
    "pool_id start end t sources platforms A B L G D000 U u l R E IA IY strong tied rank C4 rank4 multi selected_rank",
    "arm parent_id start end kept reason protected trim_start trim_end component_id pool_id mask_id strength c",
    "pool_id attempt t p r forbidden valley value drop pair_pass reason accepted final final_cuts",
    "mask_id arm parent_id component_id pool_id child_id start end peak U_peak strength"),strict=True)}


def ids(xs):
    return ";".join(map(str,xs)) or "-"


def Z(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite score")
    return np.zeros_like(x) if x.min()==x.max() else (x-x.mean())/x.std()


def F(x):
    return pd.Series(x,dtype=float).ewm(span=max(1,len(x)//100),adjust=True).mean().to_numpy()


def Bi(x):
    return (F(x)+F(x[::-1])[::-1])/2


def q(x,alpha):
    return float(x.mean()+ndtri(1-alpha)*x.std())


def intervals(mask):
    e = np.flatnonzero(np.diff(np.r_[0,mask,0])).tolist()
    return list(zip(e[::2],e[1::2],strict=True))


def peak(x,a,b):
    return a+int(x[a:b].argmax())


def local(x,a,b):
    """Return the top four maximal plateaus; boundaries are local to [a,b)."""
    y = x[a:b]
    edges = [0,*(np.flatnonzero(y[1:]!=y[:-1])+1).tolist(),b-a]
    maxima = [(a+i,a+j) for i,j in zip(edges,edges[1:])
              if (not i or y[i]>y[i-1]) and (j==b-a or y[i]>y[j])]
    return sorted(maxima,key=lambda z:-x[z[0]])[:4]


def evidence(t,a,b,masks):
    strong,medium,near = masks
    return bool(strong[t] or (medium[t] and near[max(a,t-4):min(b,t+5)].any()))


def merge(bounds):
    out = []
    for a,b in sorted(bounds):
        if out and a<=out[-1][1]:
            out[-1] = out[-1][0],max(out[-1][1],b)
        else:
            out.append((a,b))
    return out


def clip(t,a,b,main):
    lo,hi,dist = max(t-4,a),min(t+5,b),float("inf")
    for l,r in main:
        if l<=t<r:
            return 0,None
        if r<=t:
            dist,lo = min(dist,t-r+1),max(lo,r+1)
        else:
            dist,hi = min(dist,l-t),min(hi,l-1)
            break
    return dist,(lo,hi) if dist>=2 else None


def split(u,ranked,ban,strong):
    chosen,cuts,log = ranked[:1],[],[]
    if not strong(chosen[0]):
        return chosen,cuts,log
    for attempt,t in enumerate(ranked[1:],1):
        if len(chosen)==4:
            break
        if not strong(t):
            continue
        trial = sorted([*chosen,t])
        rows = []
        for p,r in zip(trial,trial[1:]):
            v = min((i for i in range(p+1,r) if i not in ban),key=u.__getitem__,default=None)
            drop = min(u[p],u[r])-u[v] if v is not None else None
            reason = ("distance" if r-p<2 else "protected" if v is None else
                      "shallow" if drop<1 else "pass")
            rows.append(dict(attempt=attempt,t=t,p=p,r=r,forbidden=ids(sorted(ban)),
                             valley=v,value=u[v] if v is not None else None,drop=drop,
                             pair_pass=int(reason=="pass"),reason=reason))
        ok = all(x["pair_pass"] for x in rows)
        if ok:
            chosen,cuts = trial,[x["valley"] for x in rows]
        for x in rows:
            log.append(dict(x,accepted=int(ok)))
    for x in log:
        x.update(final=int(x["accepted"] and (x["p"],x["r"],x["valley"]) in
                 zip(chosen,chosen[1:],cuts)),final_cuts=ids(cuts))
    return chosen,cuts,log


def children(a,b,chosen,cuts):
    return list(zip([a,*(v+1 for v in cuts)],[*cuts,b],chosen,strict=True))


def parents(h,alpha,arm,A,U,bits,masks,base):
    threshold,core = q(h,alpha),q(h,.01)
    names = {3:"A+B",5:"A+D000",6:"B+D000",7:"A+B+D000"}
    rows = []
    for idx,(a,b) in enumerate(intervals(h>threshold)):
        p = peak(h,a,b)
        support = [names[k] for k in sorted(set(bits[a:b])) if k in names]
        strong,medium,near = masks
        centers = np.flatnonzero(medium[a:b])+a
        nearby = any(near[max(a,t-4):min(b,t+5)].any() for t in centers)
        rescue = strong[a:b].any() or nearby
        reasons = [s for s,v in (("core",h[p]>core),("agree",support),("rescue",rescue)) if v]
        rows.append(dict(base,method="ORIG" if arm=="A" else arm,arm=arm,parent_id=idx,start=a,end=b,
            H_peak=p,peak_score=h[p],threshold=threshold,core_threshold=core,A_peak=peak(A,a,b),
            U_peak=peak(U,a,b),core=int(h[p]>core),agree=int(bool(support)),support=ids(support),
            strong=int(strong[a:b].any()),medium=int(bool(len(centers))),nearby=int(nearby),
            rescue=int(rescue),guard=int(bool(reasons)),reason=ids(reasons) if reasons else "unsupported"))
    budget = sum(r["guard"] for r in rows)
    for i,r in enumerate(sorted(rows,key=lambda r:-r["peak_score"]),1):
        r.update(rank=i,budget=budget,quota=int(i<=budget))
        if alpha!=.1:
            assert r["core"]==r["guard"]==r["quota"]==1
    return rows


def proposals(raw,A,U,qa,qu,masks):
    rows = []
    for origin in ("Araw","A3","Y3"):
        for r in raw[origin[0]]:
            a,b = r["start"],r["end"]
            t,x,h = (r["A_peak"],A,qa) if origin=="Araw" else (r["U_peak"],U,qu)
            beta = max(r["core_threshold"],r["threshold"])
            source = r["peak_score"]>beta
            e = evidence(t,a,b,masks)
            ok = source and x[t]>h and (origin=="Araw" or e)
            rows.append(dict(proposal_id=len(rows),arm=r["arm"],parent_id=r["parent_id"],
                origin=origin,start=a,end=b,t=t,source_max=r["peak_score"],beta_threshold=beta,
                source_pass=int(source),value=x[t],threshold=h,peak_pass=int(x[t]>h),E=int(e),qualified=int(ok)))
    return rows


def rank_at(t,origins,u,l):
    ia,iy = int("Araw" in origins or "A3" in origins),int("Y3" in origins)
    return dict(IA=ia,IY=iy,R=u[t]+.5*min(4,max(0,l[t]))+.5*ia+.5*iy)


def additions(rows,main,kept,deleted,budget,enabled):
    legal = []
    for r in rows:
        t = r["t"]
        inside = any(a<=t<b for a,b in kept)
        dist,part = clip(t,r["start"],r["end"],main)
        r.update(inside=int(inside),revived_deleted=int(any(a<=t<b for a,b in deleted)),
                 distance="inf" if dist==float("inf") else dist,budget=budget)
        if not r["enabled"]:
            r["reason"]="disabled"
        elif not r["source_pass"]:
            r["reason"]="weak_source"
        elif not r["qualified"]:
            r["reason"]="weak_peak" if not r["peak_pass"] else "no_E"
        elif inside:
            r["reason"]="inside"
        elif not enabled:
            r["reason"]="no_add"
        elif part is None:
            r["reason"]="touch_blocked"
        else:
            r.update(clip_start=part[0],clip_end=part[1])
            legal.append(r)
    ranked = []
    for i,(a,b) in enumerate(merge((r["clip_start"],r["clip_end"]) for r in legal)):
        group = [r for r in legal if a<=r["t"]<b]
        best = min(group,key=lambda r:(-r["R"],r["t"]))
        ranked.append((-best["R"],best["t"],a,b,i,group))
    out = []
    for rank,(_,center,a,b,i,group) in enumerate(sorted(ranked),1):
        for r in group:
            r.update(component_id=i,merged_start=a,merged_end=b,merged_length=b-a,rank=rank,best_center=center,
                     reason="added" if rank<=budget else "budget_drop")
        if rank<=budget:
            out.append((a,b,"ADD",None,i,group))
    return out


def predict(points:dict,T:int,calibration=None):
    return _predict(points,T,calibration,False)


def _predict(points,T,calibration,midpoint):
    if T<=0 or set(points)!=set(POINTS):
        raise ValueError("wrong point inventory")
    for name,x in points.items():
        if x.shape!=(T,) or x.dtype.str!="<f8" or not np.isfinite(x).all():
            raise ValueError("invalid points: "+name)
    for k,alias in (("A","A11"),("B","B11"),("D","D111")):
        if not np.array_equal(points[k],points[alias]):
            raise ValueError("alias mismatch: "+k)
    out = {k:[] for k in PRED_FILES}
    A,B,L,G,D = (points[k] for k in ("A","B","local_P","overview_P","D000"))
    l = Z(L)
    U = l+Z(G)+Z(D)
    u,qu,qa = Z(U),q(U,.01),q(A,.001)
    masks = L>q(L,.001),L>q(L,.01),(G>q(G,.01))|(D>q(D,.01))
    signals = dict(L=L,G=G,D000=D,U=U)
    maxima = {}

    def tops(k,a,b):
        if (k,a,b) not in maxima:
            maxima[k,a,b] = local(signals[k],a,b)
        return maxima[k,a,b]

    forward = tuple(map(F,(A,B,D)))
    for direction in DIRECTIONS:
        sm = forward if direction=="F" else tuple((x+F(y[::-1])[::-1])/2 for x,y in zip(forward,(A,B,D)))
        z = tuple(map(Z,sm))
        H = dict(A=sm[0],X=z[0]+z[1],Y=z[0]+z[2])
        zh = {k:Z(x) for k,x in H.items()}
        bits = sum((1<<i)*(x>q(x,.1)) for i,x in enumerate(sm))
        for alpha in ALPHAS:
            base = dict(direction=direction,alpha=alpha)
            raw = {k:parents(x,alpha,k,A,U,bits,masks,base) for k,x in H.items()}
            for rows in raw.values():
                out["parents"].extend(rows)
            props = proposals(raw,A,U,qa,qu,masks)
            pools = {}
            masks_used = {}

            def alarm(method,a,b,t,arm,parent_id=None,component_id=None,pool_id=None,child_id=0,strength=None):
                row = dict(base,method=method,start=a,end=b,peak=t,U_peak=peak(U,a,b),arm=arm,
                           parent_id=parent_id,component_id=component_id,pool_id=pool_id,
                           child_id=child_id,strength=strength)
                out["alarms"].append(row)
                return row

            def pool(a,b,group,method):
                key = a,b,tuple(r["proposal_id"] for r in group)
                if key in pools:
                    return pools[key]
                pid = len(pools)
                sources,platforms,origins = defaultdict(list),defaultdict(list),defaultdict(list)
                c4 = set()
                for k in signals:
                    top = tops(k,a,b)
                    c4.add(top[0][0])
                    for j,(t,end) in enumerate(top):
                        sources[t].append(f"{k}:{j+1}")
                        platforms[t].append(f"{k}:{t}:{end}")
                for r in group:
                    t = r["t"]
                    assert a<=t<b
                    origins[t].append(r["origin"])
                    sources[t].append(f'{r["origin"]}:{r["proposal_id"]}')
                ranks = {t:rank_at(t,origins[t],u,l) for t in sources}
                order = sorted(sources,key=lambda t:(-ranks[t]["R"],t))
                four = [t for t in order if t in c4]
                es = {t:evidence(t,a,b,masks) for t in order}
                strong = {t:es[t] and U[t]>qu for t in order}
                ban = {peak(U,a,b),*(r["t"] for r in group)}
                chosen,cuts,log = split(u,order,ban,strong.__getitem__)
                count = Counter(r["R"] for r in ranks.values())
                selected = [t for t in order if t in chosen]
                for j,t in enumerate(order,1):
                    out["candidates"].append(dict(base,method=method,pool_id=pid,start=a,end=b,t=t,
                        sources=ids(sources[t]),platforms=ids(platforms[t]),A=A[t],B=B[t],L=L[t],G=G[t],
                        D000=D[t],U=U[t],u=u[t],l=l[t],E=int(es[t]),strong=int(strong[t]),rank=j,
                        tied=int(count[ranks[t]["R"]]>1),C4=int(t in c4),rank4=four.index(t)+1 if t in c4 else None,
                        multi=int(t in chosen),selected_rank=selected.index(t)+1 if t in chosen else None,**ranks[t]))
                out["cuts"].extend(dict(base,method=method,pool_id=pid,**r) for r in log)
                pools[key] = pid,four[0],order[0],chosen,cuts,ban
                return pools[key]

            begin = len(out["alarms"])
            decision_begin = len(out["decisions"])
            for m,k in (("ORIG","A"),("A3P","A"),("X","X"),("Y","Y"),("GUARD","X"),("QUOTA","X")):
                for r in raw[k]:
                    keep = r.get(m.lower(),1)
                    a,b = r["start"],r["end"]
                    if m in ("GUARD","QUOTA"):
                        out["decisions"].append(dict(base,method=m,arm=k,parent_id=r["parent_id"],
                            start=a,end=b,kept=keep,reason=r["reason"] if m=="GUARD" else "quota_rank"))
                    if keep:
                        alarm(m,a,b,r["A_peak" if m=="ORIG" else "U_peak"],k,r["parent_id"],
                              strength=zh[k][a:b].max() if m in QUIET else None)
            for j,(a,b) in enumerate(merge((r["start"],r["end"]) for rows in raw.values() for r in rows)):
                alarm("UNION",a,b,peak(U,a,b),"UNION",j)
            for method in METHODS[METHODS.index("FULL"):]:
                arm = "A" if method=="A_MAIN" else "X"
                rows = [dict(base,method=method,enabled=int(r["origin"] not in REMOVED.get(method,())),**r)
                        for r in props]
                active = [r for r in rows if r["enabled"] and r["qualified"]]
                origins = defaultdict(list)
                for r in active:
                    origins[r["t"]].append(r["origin"])
                for r in rows:
                    r.update(rank_at(r["t"],origins[r["t"]],u,l))
                out["proposals"].extend(rows)
                kept,deleted,main = [],[],[]
                for r in raw[arm]:
                    a,b,i = r["start"],r["end"],r["parent_id"]
                    keep = method=="NO_GUARD" or r["guard"]
                    dec = dict(base,method=method,start=a,end=b,arm=arm,parent_id=i,kept=int(keep),
                               reason="bypass" if method=="NO_GUARD" else r["reason"])
                    out["decisions"].append(dec)
                    if not keep:
                        deleted.append((a,b))
                        continue
                    kept.append((a,b))
                    group = [x for x in active if a<=x["t"]<b]
                    h = r["threshold"]
                    K = set((np.flatnonzero(H[arm][a:b]>=h+.5*(r["peak_score"]-h))+a).tolist())
                    K.update((r["H_peak"],r["U_peak"]))
                    K.update(x["t"] for x in group)
                    K.update(t for k in ("U","L") for t,_ in tops(k,a,b) if evidence(t,a,b,masks))
                    lo,hi = (a,b) if method=="NO_TRIM" else (max(a,min(K)-4),min(b,max(K)+5))
                    assert peak(U,lo,hi)==r["U_peak"]
                    coords = dict(protected=ids(sorted(K)),trim_start=lo,trim_end=hi)
                    dec.update(coords)
                    if method in ("FULL","A_MAIN"):
                        r.update(coords)
                    main.append((lo,hi,arm,i,None,group))
                extra = additions(rows,[x[:2] for x in main],kept,deleted,min(2,1+len(deleted)),method!="NO_ADD")
                for a,b,k,i,c,group in sorted(main+extra):
                    pid,p4,p,chosen,cuts,ban = pool(a,b,group,method)
                    out["decisions"].append(dict(base,method=method,arm=k,parent_id=i,component_id=c,
                        start=a,end=b,kept=1,reason="split" if cuts else "single",pool_id=pid))
                    if method=="FULL":
                        for m,t in (("TRIM",peak(U,a,b)),("ADD",peak(U,a,b)),("PICK4",p4),
                                    ("PICK",p),("MULTI_ONLY",p)):
                            if m!="TRIM" or k!="ADD":
                                alarm(m,a,b,t,k,i,c,pid)
                        if midpoint:
                            mid = [min((v for v in range(x+1,y) if v not in ban),key=lambda v:abs(2*v-x-y))
                                   for x,y in zip(chosen,chosen[1:])]
                            for j,(s,e,t) in enumerate(children(a,b,chosen,mid)):
                                alarm("MIDPOINT",s,e,t,k,i,c,pid,j)
                    for j,(s,e,t) in enumerate(children(a,b,chosen,cuts)):
                        strength = None
                        if method=="FULL":
                            vals = [zh[r["arm"]][r["t"]] for r in group if s<=r["t"]<e and k=="ADD"]
                            strength = max(vals) if vals else zh["X"][s:e].max()
                        alarm(method,s,e,t,k,i,c,pid,j,strength)
            if alpha==.1:
                for m in QUIET:
                    c = (calibration or {}).get((T,m,direction))
                    name = "QUIET95_"+m
                    if c is None:
                        out["decisions"].append(dict(base,method=name,reason="unavailable"))
                        continue
                    for r in out["alarms"][begin:]:
                        if r["method"]!=m:
                            continue
                        ok = int(r["strength"]>c)
                        out["decisions"].append(dict(base,method=name,start=r["start"],end=r["end"],
                            strength=r["strength"],c=c,kept=ok,reason="strict_threshold",arm=r["arm"],
                            parent_id=r["parent_id"],component_id=r["component_id"],pool_id=r["pool_id"]))
                        if ok:
                            out["alarms"].append(dict(r,method=name))
            grouped = defaultdict(list)
            for r in out["alarms"][begin:]:
                grouped[r["method"]].append(r)
            for m,rows in grouped.items():
                bounds = tuple((r["start"],r["end"]) for r in rows)
                mask = masks_used.setdefault(bounds,f"{direction}:{alpha}:{len(masks_used)}")
                for r in rows:
                    r["mask_id"]=mask
            for r in out["decisions"][decision_begin:]:
                rows = grouped.get(r["method"])
                r["mask_id"] = rows[0]["mask_id"] if rows else "empty"
    for name,rows in out.items():
        for r in rows:
            for field in COLUMNS[name]:
                if r.get(field) is None:
                    r[field]="NA"
    return out
