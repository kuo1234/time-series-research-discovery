"""Offline review of two public releases, Python 3.11+ and NumPy. No archive code imported."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

FULL = "Full822"
PINS = {"night18_results_v1": "245591f797157f6124135188a1e5c2b6a35dac768c9a7be26767a46afa627db2",
        "vlm_rel3_results_v1": "7c9f1e50d369f2e59736067efb68df141cb2974d1170da3eb02292ff25114650"}


def need(ok, error):
    if not ok:
        raise ValueError(error)


def close(a, b):
    need(math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=0), (a, b))


def read(root, name):
    path = root / (name+".zip")
    pin = Path(str(path)+".sha256").read_text().split()[0]
    need(pin == PINS[name] == hashlib.sha256(path.read_bytes()).hexdigest(), "zip digest")
    with ZipFile(path) as z:
        names = z.namelist()
        need(len(names) == len(set(names)) and z.testzip() is None, "integrity")
        data = {s[len(name)+1:]: z.read(s) for s in names if not s.endswith("/")}
        lines = data.pop("SHA256SUMS").decode().splitlines()
        hashes = {p.removeprefix("./"): h for h,p in (x.split(None,1) for x in lines)}
        need(len(lines) == len(hashes) and hashes ==
             {p:hashlib.sha256(b).hexdigest() for p,b in data.items()}, "members")
    print(name, "verified", len(lines))
    return data


def table(data, name, **sel):
    for r in csv.DictReader(io.StringIO(data[name+".csv"].decode("utf-8-sig"))):
        if all(r[k] == v for k,v in sel.items()):
            yield r


def one(*a, **kw):
    row, = table(*a, **kw)
    return row


def vit(v):
    p = {}
    for key in ("R18","B18","C18"):
        rows = sorted(table(v,"cluster",comparison=key), key=lambda t:int(t["group"]))
        n = np.array([int(r["n"]) for r in rows])
        d = np.array([float(r["total"]) for r in rows])
        need([int(r["group"]) for r in rows] == list(range(23)) and n.sum()==822, key)
        w = np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,size=10000)
        dist = (w@d)/(w@n)
        mean = d.sum()/822
        lo,hi = np.percentile(dist,[2.5,97.5])
        p[key] = (1+np.count_nonzero(abs(dist-mean)>=abs(mean)))/10001
        row = one(v,"paired",comparison=key)
        for a,x in dict(estimate=mean,lo=lo,hi=hi,p=p[key]).items():
            close(row[a],x)
        print(key, "mean CI p",*(f"{x:.9f}" for x in (mean,lo,hi,p[key])))
    adjusted = 0.
    for i,k in enumerate(sorted(p,key=p.get)):
        adjusted = min(1.,max(adjusted,(3-i)*p[k]))
        close(adjusted,one(v,"paired",comparison=k)["holm3"])
        print(k,"Holm",f"{adjusted:.8f}")

    def rank(arm, panel=FULL):
        return float(one(v,"ranking",arm=arm,panel=panel)["VUS-PR"])
    j = rank("J14")
    for arm in ("J14","R18","R18_BAND","R_TAPER"):
        close(rank(arm), (350*rank(arm,"U350")+472*rank(arm,"New472"))/822)
    print("R18 fraction of .70 gap filled",f"{(rank('R18')-j)/(.70-j):.6%}")
    for arm in ("R18","R18_SMALL","R18_BAND","R18_WRONG"):
        t = one(v,"rank_change",panel=FULL,arm=arm)
        print(arm, "changed fraction / top1% lost fraction",
              f"{int(t['positions'])/int(t['points']):.6%}",f"{int(t['top_lost'])/int(t['top_size']):.6%}")
        if arm=="R18":
            m = np.array([[int(t.get(f"up{i}_down{k}","0").replace("NA","0")) for k in range(4)] for i in range(4)])
            need(m.sum()==int(t["exchanges"]) and m[:,3].sum()==int(t["lowered_long"]), "matrix")
            print("up / down [normal,single,short2,long]",m.tolist())
            print("normal to normal",f"{m[0,0]/m.sum():.6%}")
    for g in ("under2640","middle","large","short","mixed","long"):
        t = one(v,"sensitivity",panel=FULL,arm="R18",policy=g)
        mu = float(t["score"])-float(t["delta"])
        print("J14",g,t["n"],f"{mu:.8f}", "conditional gain needed alone for .70",
              f"{(.70-j)*822/int(t['n']):.8f}")
    def upper(arm):
        return float(one(v,"oracle",panel=FULL,arm=arm,policy="coverage")["upper"])
    print("protected file oracle increment R18 / BAND / both",
          *(f"{upper(a)-upper('old18'):.9f}" for a in ("addR","addB","both20")))
    for mode in ("Bi","CAP240"):
        for policy in ("0.1","points"):
            def alarm(arm):
                return one(v,"alarm",panel=FULL,mode=mode,policy=policy,arm=arm)
            for arm in ("J14","R18","R18_BAND"):
                r,b = alarm(arm),alarm("M2")
                print(mode,policy,arm,"vs M2 author/1:1/normal/empty; lost long/less",
                      *(f"{float(r[k])-float(b[k]):.6f}" for k in ("author_macro","one_macro")),
                      *(int(r[k])-int(b[k]) for k in ("normal","empty")),r["lost_long"],r["less_long"])


def vlm(m):
    data = {}
    for r in table(m,"cluster",panel=FULL,table="rank_ceiling",measure="vus"):
        data.setdefault(r["source"], {})[r["arm"]] = (int(r["n"]),float(r["total"]))
    ids = sorted(data)
    n = np.array([data[i]["J14"][0] for i in ids])
    need(len(n)==23 and n.sum()==822,"sources")
    draws = np.random.Generator(np.random.PCG64(4218430)).integers(23,size=(10000,23))
    for arm in ("swap","swap_max","shift_max"):
        delta = np.array([data[i][arm][1]-data[i]["J14"][1] for i in ids])
        lo,hi = np.percentile(delta[draws].sum(1)/n[draws].sum(1),[2.5,97.5])
        r = one(m,"paired",panel=FULL,table="rank_ceiling",arm=arm,measure="vus")
        for k,x in dict(lo=lo,hi=hi,mean=delta.sum()/822,source_mean=np.mean(delta/n)).items():
            close(r[k],x)
        print("C3",arm,"mean CI source_mean",*(f"{x:.9f}" for x in (delta.sum()/822,lo,hi,np.mean(delta/n))))
    stats = {}
    for r in table(m,"cluster",panel=FULL,table="outer"):
        if (r["arm"],r["measure"]) in (("absolute_all","ctx_flexible"),("ctx","single"),("ctx","normal"),("ctx","k")):
            stats.setdefault(r["source"],dict(n=int(r["n"])))[r["measure"]]=int(float(r["total"]))
    moves = sorted(((s,x["n"],x["ctx_flexible"]-x["single"],x["normal"],x["k"])
                    for s,x in stats.items()),key=lambda t:-t[2])
    need(len(stats)==23 and sum(t[2] for t in moves)==139, "opportunities")
    print("source,n,fixed-window oracle gain,normal,paid", [t for t in moves if t[2]])
    print("top three opportunities",sum(t[1] for t in moves[:3]),sum(t[2] for t in moves[:3]))
    for p in (FULL,"Full_noY","U350","New472","New248","Mixed49"):
        ref = one(m,"outer",panel=p,arm="ctx")
        z = one(m,"outer",panel=p,arm="absolute_all")
        print(p,"CTX fixedWindow+freePoints / freeFifth+fixedPoints / both, headroom",
              *(int(float(z[k])-float(ref["single"])) for k in ("ctx_flexible","fixed","flexible")))
    r = one(m,"h18_funnel",panel=FULL,arm="strict")
    keys = ("stay_only","other_only","both","neither")
    need(sum(float(r[k]) for k in keys)==float(r["k"]),"H18 partition")
    print("new events: stay only/other only/both/neither",*(int(float(r[k])) for k in keys))
    print("short2 + single at each stage, before payment",[sum(int(float(r[f"{stage}_{k}"]))
          for k in ("short2","single")) for stage in ("before","all","double","first","two")])


def match(v,m):
    a,b = [json.loads(z["h18_summary.json"]) for z in (v,m)]
    need(a["shared"]==b["H18"],"shared digest")
    print("H18",a["shared"])
    common = ("U350","New472","New248",FULL,"Tuning48","All870")
    cells = 0
    for p in common:
        for r in table(v,"intersections",panel=p):
            arm = "/".join(r[k] for k in ("arm","d0","raw","smooth","keep"))
            close(r["events"],one(m,"intersections",panel=p,arm=arm)["events"])
            cells += 1
            if r["raw"]=="1" and r["d0"]=="0":
                close(r["events"],0)
            if p==FULL and r["keep"]=="0" and r["smooth"]=="1":
                print("smooth not kept",arm,r["events"])
        for r in table(v,"h18_paid",panel=p):
            z = one(m,"h18_ceiling",panel=p,arm="strict/"+r["arm"]+"/"+r["policy"])
            for k in ("new","single","short2","short","long","min_normal","switch_second","second_short"):
                close(r[k],z[k])
            if p==FULL and r["policy"]=="all":
                print(r["arm"],"protected max short / second gain / min normal",r["short"],r["switch_second"],r["min_normal"])
        for arm,name in (("W0_M0","ctx"),("W1_M0","vote")):
            u,t = one(v,"outside",panel=p,arm=arm),one(m,"outer",panel=p,arm=name)
            for k,l in (("paid","k"),("new","new"),("single","single"),("normal","normal"),
                        ("repeat_global","repeat"),("visible_single","visible")):
                close(u[k],t[l])
    need(cells==288,"cell count")
    print("cross-release",cells,"intersection cells, 90 capacity rows and 12 window rows checked")


if __name__=="__main__":
    v,m = [read(Path(sys.argv[1]),p) for p in PINS]
    vit(v)
    vlm(m)
    match(v,m)
