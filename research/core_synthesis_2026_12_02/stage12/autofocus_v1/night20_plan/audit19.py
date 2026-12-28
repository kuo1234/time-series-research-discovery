"""Reproduce findings from the unmodified public NIGHT19 ZIP. Python 3 + NumPy."""
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np

SHA = "507c083476bef874fc16fe04cdfba7986b3d120b2cbe12739387157a0a884c76"
OLD = "M2 J14 R_IN R_OUT R15 R_TAPER R_ALL R_FLOOR L8 L30 L60 R16 R17 R17_SHORT R17_LONG T17 RT17 A17 R18 R18_BAND".split()
ADDED = "O19 S19 O_ONLY S_ONLY19 O19_L4 O19_L8".split()
FULL = "Full822"


def check(b):
    if not b:
        raise ValueError("inconsistent NIGHT19 table")


def close(x, y):
    check(np.allclose(x, np.asarray(y, dtype=float), atol=1e-12, rtol=0))


def load(path):
    check(hashlib.sha256(Path(path).read_bytes()).hexdigest() == SHA)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and z.testzip() is None)
        def read(name):
            return z.read("night19_results_v1/" + name)
        for row in read("SHA256SUMS").decode().splitlines():
            h, name = row.split("  ", 1)
            check(hashlib.sha256(read(name)).hexdigest() == h)
        tables = {}
        for name in "cluster paired ranking f1_source alarm layers oracle status diagnostics overlap strata stress gain_loss dense parent_edges".split():
            tables[name] = list(csv.DictReader(io.StringIO(read(name + ".csv").decode("utf-8-sig"))))
    return tables


def audit(path):
    tables = load(path)

    def rows(table, panel=FULL, **kw):
        return [r for r in tables[table] if r["panel"] == panel and all(r[k] == v for k, v in kw.items())]

    def one(*args, **kwargs):
        r, = rows(*args, **kwargs)
        return r

    def score(arm, panel=FULL):
        return float(one("ranking", panel, arm=arm)["VUS-PR"])

    def grouped(table, **kw):
        data = sorted(rows(table, **kw), key=lambda r: int(r["group"]))
        check([int(r["group"]) for r in data] == list(range(23)))
        return data

    def summary(d, counts, arm, ref, mode, policy, metric):
        avg = d.sum()/counts.sum()
        boot = (draws @ d)/(draws @ counts)
        ci = np.quantile(boot, [.025, .975])
        p = (1 + np.count_nonzero(np.abs(boot-avg) >= abs(avg))) / (len(boot)+1)
        r = one("paired", arm=arm, reference=ref, mode=mode, policy=policy, metric=metric)
        close([avg, *ci, p], [r[k] for k in ("estimate", "lo", "hi", "p")])
        print(arm, ref, mode, policy, metric, "delta/lo/hi/p", *(f"{x:.9f}" for x in (avg, *ci, p)))
        return p

    draws = np.random.Generator(np.random.PCG64(16)).multinomial(23, [1/23]*23, size=10000)
    totals = {}
    n = None
    for r in rows("ranking"):
        a = r["arm"]
        q = grouped("cluster", metric="VUS-PR", arm=a, reference="absolute", policy="native")
        units = np.array([int(v["n"]) for v in q])
        check(units.sum() == 822 and (units > 0).all() and (n is None or np.array_equal(n, units)))
        n = units
        totals[a] = np.array([float(v["total"]) for v in q])
        close(totals[a].sum()/822, r["VUS-PR"])
    check(len(totals) == 40)
    j = score("J14")
    print("Full822 J14 and best single", f"{j:.9f}", max(totals, key=score), f"{max(map(score, totals)):.9f}")
    ps = {}
    for a in ("O19", "S19"):
        d = totals[a] - totals["J14"]
        ps[a] = summary(d, n, a, "J14", "NONE", "native", "VUS-PR")
        loo = (d.sum()-d)/(822-n)
        print("positive sources", sum(d > 0), "omit range", f"{min(loo):.9f}", f"{max(loo):.9f}")
    adj = 0.
    for i, a in enumerate(sorted(ps, key=ps.get)):
        adj = max(adj, min(1., (2-i)*ps[a]))
        close(adj, one("paired", arm=a, reference="J14", metric="VUS-PR", policy="native")["holm2"])
        print("Holm", a, f"{adj:.9f}")
    for pool in (["J14", "O19", "S19"], ["J14"]+ADDED, OLD, OLD+ADDED, list(totals)):
        m = np.stack([totals[a] for a in pool])
        gain = m.max(axis=0) - totals["J14"]
        g = gain.argmax()
        chosen = (m.sum(1, keepdims=True)-m).argmax(0)
        print("source oracle", len(pool), f"{m.max(0).sum()/822:.9f}",
              "max group/size/arm/share", g, n[g], pool[m[:, g].argmax()], f"{gain[g]/gain.sum():.6f}",
              "others-pick-one", f"{m[chosen, np.arange(23)].sum()/822:.9f}")
    for panel in (FULL, "U350", "New472", "UCR152"):
        r = one("layers", panel, arm="O19", reference="S19", policy="mix")
        k = int(r["n"])
        hits = sum(int(r[v]) for v in ("both", "first", "second"))
        check(hits + int(r["neither"]) == k)
        best, both = float(r["with_j"]), float(r["upper"])
        base = score("J14", panel)
        print(panel, "J14/O/S", *(f"{score(a,panel):.9f}" for a in ("J14","O19","S19")),
              "file oracle OS/JOS", f"{both:.9f}", f"{best:.9f}", "wins", hits,
              "mean best gain", f"{(best-base)*k/hits:.9f}",
              "mean forced cost on neither", f"{(best-both)*k/(k-hits):.9f}")
        if panel == FULL:
            print("fraction of oracle gain needed for .69 and .70",
                  *(f"{(t-base)/(best-base):.6f}" for t in (.69,.70)))

    for a in ("add_S", "add_both", "add_six"):
        mass = {}
        sizes = {}
        for panel in (FULL,"U350","New472","New248","Stock10","WSD86","UCR152","YAHOO224"):
            r = one("oracle", panel, arm=a, policy="coverage")
            k = sizes[panel] = int(r["n"])
            delta = float(r["upper"])-float(one("oracle",panel,arm="old20",policy="coverage")["upper"])
            mass[panel] = k*delta
            print(a, panel, "coverage oracle", f"{float(r['upper']):.9f}", "increase", f"{delta:.9f}",
                  "new winners", sum(int(r["wins_"+v]) for v in ADDED))
        for parent, parts in ((FULL, ["U350","New472"]), ("New472", ["New248","YAHOO224"]),
                              ("New248", ["Stock10","UCR152","WSD86"])):
            close(mass[parent], sum(mass[t] for t in parts))
            check(sizes[parent] == sum(sizes[t] for t in parts))
        for panel in (FULL, "New472"):
            print(a, panel, "share from UCR152", f"{mass['UCR152']/mass[panel]:.9f}",
                  "increase excluding UCR152", f"{(mass[panel]-mass['UCR152'])/(sizes[panel]-152):.9f}")

    for panel in (FULL, "U350", "New472", "UCR152"):
        r = one("overlap", panel)
        print(panel, "long/targets/shared/pairs", r["large"], r["targets"], r["both"], r["paired"])
        if panel in (FULL, "U350"):
            t = one("diagnostics", panel, policy="length", group="large")
            req = (.70-score("J14", panel))*int(r["n"])/int(t["n"])
            close(req, t["need70"])
            print("required long-only gain", f"{req:.9f}")
    s = one("strata", policy="length/source", source="22", length="small")
    check(int(s["n"]) == n[22] == 254)
    for a in ("O19", "S19"):
        dy = totals[a][22]-totals["J14"][22]
        close((totals[a].sum()-totals["J14"].sum()-dy)/568, one("stress", arm=a, policy="no_YAHOO")["delta"])
        t = one("stress", arm=a, policy="length/small")
        print(a,"small 273, group22 254, rest 19", f"{float(t['delta']):.9f}",
              f"{dy/254:.9f}", f"{(273*float(t['delta'])-dy)/19:.9f}")

    for mode in ("Bi","CAP240"):
        for policy in ("0.1","points"):
            stats = {}
            for a in ("M2","J14","O19","S19"):
                sr = grouped("f1_source", arm=a, mode=mode, policy=policy)
                r = one("alarm", arm=a, mode=mode, policy=policy)
                for key in ("edges","missed","normal","empty","tp_points","fn_points","tp11","fp11","fn11"):
                    check(sum(int(t[key]) for t in sr) == int(r[key]))
                for key, tp, fp, fn in [("author","edges","empty","missed"),("one","tp11","fp11","fn11"),
                                        ("point","tp_points","normal","fn_points")]:
                    f = np.array([2*int(t[tp])/max(1,2*int(t[tp])+int(t[fp])+int(t[fn])) for t in sr])
                    close(f,[t[key] for t in sr])
                    close(f.mean(), r[key+"_macro"])
                    if key == "author":
                        stats[a] = f
                if policy == "points":
                    check(int(r["points"]) == int(one("alarm",arm="M2",mode=mode,policy="0.1")["points"]))
                print(mode, policy, a, "author/one/point", *(f"{float(r[k+'_macro']):.6f}" for k in ("author","one","point")),
                      "normal/empty/lost1/lost2-60/lost61+", *(r[k] for k in ("normal","empty","lost_single","lost_short2","lost_long")))
                if a in ("O19","S19"):
                    summary(stats[a]-stats["M2"], np.ones(23), a, "M2", mode, policy,"author")
                    for ref in ("M2","J14"):
                        key = dict(arm=a, mode=mode, policy=policy, reference=ref)
                        gain = one("gain_loss", **key)
                        init = one("gain_loss", arm=ref, reference="M2", mode=mode, policy=policy)
                        origin = one("alarm", arm=ref, mode=mode, policy=policy)
                        edge = one("parent_edges", **key)
                        dense = one("dense", **key)
                        for f in ("contact","peak","raw"):
                            for g in ("single","short2","short","long"):
                                k = f+"_"+g
                                check(int(init[k])-int(gain["lost_"+k])+int(gain["gain_"+k]) == int(gain[k]))
                            check(int(dense[f+"_old"])-int(dense[f+"_lost"])+int(dense[f+"_gain"]) == int(dense[f+"_new"]))
                        check(int(origin["normal"])-int(gain["normal_drop"])+int(gain["normal_add"]) == int(r["normal"]))
                        check([edge[t] for t in ("parents","edges","original")] ==
                              [origin[t] for t in ("boxes","edges","tp_points")])
                        if ref == "M2":
                            check(gain["less_long"] == r["less_long"] and gain["lost_contact_long"] == r["lost_long"])
                        print(" vs", ref, "single smooth +/- raw +/-",
                              *(gain[q+"_"+f+"_single"] for f in ("peak","raw") for q in ("gain","lost")),
                              "lost long contact/edges/less coverage/dense groups",
                              gain["lost_contact_long"],edge["lost_long"],gain["less_long"],dense["contact_lost"])
    check(len(rows("status", status="FAIL_CELL")) == 84)
    print("PASS public aggregate checks only")


if __name__ == "__main__":
    audit(sys.argv[1])
