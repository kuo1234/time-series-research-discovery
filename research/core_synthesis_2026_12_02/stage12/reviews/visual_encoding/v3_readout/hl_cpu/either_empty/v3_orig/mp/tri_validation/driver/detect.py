"""tri-v1: anonymous unsmoothed scores in, immutable segments and decisions out."""
import numpy as np
import pandas as pd
from scipy.special import ndtri

ALPHAS = (.1,.01,.001)
DIRECTIONS = ("F","Bi")
POINTS = tuple(("A A00 A01 A10 A11 B B00 B01 B10 B11 C D D000 D001 D010 D011 "
                "D100 D101 D110 D111 v3_P align_MS within000 within111 "
                "local_P overview_P rot1 rot2 rot3").split())
MAIN = ("A","A+B","A+D000")
FULL = (*MAIN,"A+D111")
SHIFTS = {"D000_delayed16":-16, "D000_advanced16":16}
ARMS = (*FULL,"B","A00","B00","A00+B00","A00+D000")
AUDIT_ARMS = (*ARMS,*("A+"+s for s in SHIFTS))
POLICIES = ("raw","weak","guard","quota")
MARKS = ("A","L","G","M_0","LG","LM_0","GM_0","LGM_0","D111","LGM111")
ROT = ("LGM_0_rot60","LGM_0_rot120","LGM_0_rot180")
ID = "arm direction alpha parent_id".split()
ALARM_COLUMNS = ID + "start end threshold peak_score".split()
MARKER_COLUMNS = ID + "marker candidates score tied peak".split()
DECISION_COLUMNS = ID + ("core agree support strong medium nearby rescue rescued budget rank "
                         "raw weak guard quota cal95 c max_Z reason").split()


def Z(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite score")
    if x.min()==x.max():
        return np.zeros_like(x)
    return (x-x.mean())/x.std()


def F(x):
    return pd.Series(x,dtype=float).ewm(span=max(1,len(x)//100),adjust=True).mean().to_numpy()


def Bi(x):
    return (F(x)+F(x[::-1])[::-1])/2


def q(x, alpha):
    return float(x.mean()+ndtri(1-alpha)*x.std())


def intervals(mask):
    e = np.flatnonzero(np.diff(np.r_[0,mask,0])).tolist()
    return list(zip(e[::2],e[1::2],strict=True))


def shift(x,k):
    return x[np.clip(np.arange(len(x))+k,0,len(x)-1)]


def peak(x,a,b):
    part = x[a:b]
    p = a+int(part.argmax())
    ties = np.flatnonzero(part==x[p])+a
    return p,float(x[p]),";".join(map(str,ties.tolist()))


def locators(arm,alpha):
    names = (*MARKS,*(ROT if alpha==.1 else ())) if arm in FULL else ("L","G","M_0","LGM_0")
    return tuple(dict.fromkeys((*names,arm)))


def smooth(v,arms):
    keys = tuple(dict.fromkeys(k for arm in arms for k in arm.split("+")))
    forward = {k:F(v[k]) for k in keys}
    for direction in DIRECTIONS:
        sm = forward if direction=="F" else {k:(forward[k]+F(v[k][::-1])[::-1])/2 for k in keys}
        z = {k:Z(sm[k]) for k in keys}
        for arm in arms:
            if "+" in arm:
                a,b = arm.split("+")
                sm[arm] = z[a]+z[b]
        yield direction,sm


def supports(a,b,core,bits,strong,medium,global_medium):
    names = {3:"A+B",5:"A+D000",6:"B+D000",7:"A+B+D000"}
    support = ";".join(names[k] for k in sorted(set(bits[a:b])) if k in names)
    centers = np.flatnonzero(medium[a:b])+a
    nearby = any(global_medium[max(a,p-4):min(b,p+5)].any() for p in centers)
    strong = strong[a:b].any()
    rescue = strong or nearby
    weak = core or bool(support)
    reasons = [s for s,flag in (("core",core),("agree",support),("strong",strong),
                              ("medium_nearby",nearby)) if flag]
    return dict(core=int(core),agree=int(bool(support)),support=support or "-",
                strong=int(strong),medium=int(bool(len(centers))),nearby=int(nearby),
                rescue=int(rescue),rescued=int(rescue and not weak),weak=int(weak),
                guard=int(weak or rescue),reason=";".join(reasons) or "unsupported")


def rank(rows):
    budget = sum(r["guard"] for r in rows)
    for i,r in enumerate(sorted(rows,key=lambda r:(-r["peak_score"],r["start"])),1):
        r.update(rank=i,budget=budget,quota=int(i<=budget))


def predict(points:dict,T:int,calibration=None):
    return _predict(points,T,calibration,ARMS)


def _predict(points,T,calibration,arms):
    if T<=0 or set(points)!=set(POINTS):
        raise ValueError("wrong point inventory")
    for name,x in points.items():
        if x.shape!=(T,) or x.dtype.str!="<f8" or not np.isfinite(x).all():
            raise ValueError("invalid points: "+name)
    for k,alias in (("A","A11"),("B","B11"),("D","D111")):
        if not np.array_equal(points[k],points[alias]):
            raise ValueError("alias mismatch: "+k)
    l,g,m = (points[k] for k in ("local_P","overview_P","D000"))
    raw = dict(points,L=l,G=g,M_0=m)
    if arms==AUDIT_ARMS:
        raw.update({k:shift(m,s) for k,s in SHIFTS.items()})
    zl,zg,zm = Z(l),Z(g),Z(m)
    raw.update(LG=zl+zg,LM_0=zl+zm,GM_0=zg+zm,LGM_0=zl+zg+zm,LGM111=zl+zg+Z(raw["D111"]))
    for i,name in enumerate(ROT,1):
        raw[name] = Z(raw[f"rot{i}"])+zg+zm
    for arm in arms:
        if "+" in arm:
            x,y = arm.split("+")
            raw[arm] = Z(raw[x])+Z(raw[y])
    rescue = (l>q(l,.001),l>q(l,.01),(g>q(g,.01))|(m>q(m,.01)))
    alarms,markers,decisions = [],[],[]
    for direction,sm in smooth(raw,arms):
        bits = sum((1<<i)*(sm[k]>q(sm[k],.1)) for i,k in enumerate(("A","B","D000")))
        for arm in arms:
            h = sm[arm]
            zh,core = Z(h),q(h,.01)
            for alpha in ALPHAS:
                threshold = q(h,alpha)
                c = (calibration or {}).get((T,arm,direction)) if alpha==.1 and arm in MAIN else None
                parents = []
                for idx,(a,b) in enumerate(intervals(h>threshold)):
                    key = dict(arm=arm,direction=direction,alpha=alpha,parent_id=idx)
                    score = float(h[a:b].max())
                    alarms.append(dict(key,start=a,end=b,threshold=threshold,peak_score=score))
                    for name in locators(arm,alpha):
                        p,value,ties = peak(raw[name],a,b)
                        markers.append(dict(key,marker=name,candidates=ties,score=value,
                                            tied=int(";" in ties),peak=p))
                    z = float(zh[a:b].max())
                    decision = dict(key,raw=1,max_Z=z,c=c if c is not None else "NA",
                                    cal95=int(z>c) if c is not None else "NA",
                                    start=a,peak_score=score,**supports(a,b,score>core,bits,*rescue))
                    parents.append(decision)
                rank(parents)
                for r in parents:
                    del r["start"],r["peak_score"]
                    if alpha!=.1:
                        assert r["core"]==r["weak"]==r["guard"]==r["quota"]==1
                    if arm not in MAIN:
                        r.update(weak="NA",guard="NA",quota="NA",rank="NA",budget="NA",
                                 rescued=0,reason="diagnostic_raw")
                decisions.extend(parents)
    return alarms,markers,decisions
