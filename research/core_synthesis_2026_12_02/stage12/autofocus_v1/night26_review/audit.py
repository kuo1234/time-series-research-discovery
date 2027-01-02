"""Independent NIGHT26 aggregate audit. Reads only the pinned public ZIP.
Usage: python3 -IB audit.py /path/to/night26_results_v1.zip  (NumPy 1.26.4).
Does not import or execute the released verifier, or read individual series.
"""
import csv
import io
import json
import math
import sys
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PIN = "ea5a7938ad4ce8efbe1f7835df09ce5dbe7f7352e36400227366f06b023dadf9"
VERIFIER = "f32beaa0d969c0655efe0c7085f56cf62628c69fa1376862e64c957d62cf59df"
BASE, ALL = "W_RX", "All870"
BINS = ("1", "2-15", "16-60", "61-240", "241-960", "961+")
BUDGETS = ("floor", "ceil", "late_floor", "late_ceil", "half", "double")
AXES = ("All_longfile", "Other735")
MAIN = ("L", "S", "J")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def near(a, b, msg):
    if not np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-9, rtol=0):
        raise ValueError((msg, a, b))


def read(path):
    blob = path.read_bytes()
    check(sha256(blob).hexdigest() == PIN, "unexpected archive")
    with ZipFile(io.BytesIO(blob)) as z:
        check(len(z.namelist()) == 27 and z.testzip() is None, "CRC/roster")
        items = {p.split("/")[-1]: z.read(p) for p in z.namelist()}
    check(sha256(items["verify_public.py"]).hexdigest() == VERIFIER, "verifier")
    for row in items["SHA256SUMS"].decode().splitlines():
        digest, key = row.split()
        check(sha256(items[key]).hexdigest() == digest, key)
    manifest = json.loads(items["manifest.json"])
    check(manifest["plan"].startswith("15b7cf017df2") and manifest["exposed"], "plan")
    tables = {}
    for k, digest in manifest["tables"].items():
        payload = items[k+".csv"]
        check(sha256(payload).hexdigest() == digest, k)
        rows = list(csv.DictReader(io.StringIO(payload.decode())))
        check(len(rows) == manifest["rows"][k], k)
        for row in rows:
            check(int(row["units"])+int(row["missing"]) == int(row["expected"]), k)
        tables[k] = [r for r in rows if r["status"] == "OK"]
    print("ZIP", PIN, "tables", len(tables), "rows", sum(manifest["rows"].values()))
    return tables


def index(rows, fields):
    data = {}
    for row in rows:
        key = tuple(row[c] for c in fields.split())
        check(key not in data, key)
        data[key] = row
    return data


def vals(row, keys, cast=float):
    return [cast(row[k]) for k in keys.split()]


def ranks(t):
    scores = index(t["ranking"], "arm panel")
    p = index(t["paired"], "arm panel base")
    groups = index(t["clusters"], "arm group")
    arms = sorted(a for a, panel in scores if panel == ALL)
    check(len(arms) == 22, "ranking coverage")
    new = [r for r in t["cache"] if r["job"] == "E26" and r["fresh42"] == "42"]
    check(len(new) == 15 and sum(int(r["new_calls"]) for r in new) == 6513, "native")
    check(all(float(scores[r["arm"], ALL]["mean"]) <= .71 for r in new), "threshold")
    w = np.random.default_rng(16).multinomial(20, np.repeat(.05, 20), size=10000)
    size = np.array([int(groups[BASE, str(i)]["units"]) for i in range(20)])
    check(size.sum() == 870, "public blocks")
    sums = {}
    for a in arms:
        g = [groups[a, str(i)] for i in range(20)]
        check(all(int(x["units"]) == n for x, n in zip(g, size)), "different blocks")
        sums[a] = np.array([vals(r, "vus_sum ap_sum f1_sum") for r in g])
        key = "mean ap std_f1"
        observed = vals(scores[a, ALL], key)
        near(sums[a].sum(0)/870, observed, a)
        for panels in (AXES, ("All_960valid","All_960absent"), ("All_long","All_short","All_mixed")):
            rows = [scores[a, panel] for panel in panels]
            n = [int(r["units"]) for r in rows]
            check(sum(n) == 870, panels)
            near(np.average([vals(r, key) for r in rows], weights=n, axis=0), observed, panels)
    print("22 native triples, three partitions, 15 x 42 checks. Best new %.9f" %
          max(float(scores[r["arm"], ALL]["mean"]) for r in new))
    print("vs W_RX: arm, delta, official lo hi, replayed public lo hi, public worst drop1/2")
    for a in arms:
        if a == BASE:
            continue
        r = p[a, ALL, BASE]
        diff = sums[a]-sums[BASE]
        near(diff.sum(0)/870, vals(r,"delta ap_delta std_delta"), a)
        d = diff[:, 0]
        ci = np.quantile((w @ d)/(w @ size), [.025,.975])
        one = min((d.sum()-d)/(870-size))
        two = min((d.sum()-d[i]-d[j])/(870-size[i]-size[j])
                  for i in range(20) for j in range(i))
        near([*ci,one,two], vals(r,"block_lo block_hi block_omit1 block_omit2"), a)
        if a in (*MAIN, "RES_RX", "WIDE_RX", "J_KEEP"):
            print(a, *(f"{x:+.9f}" for x in [d.sum()/870,*vals(r,"lo hi"),*ci,one,two]))
    running = 0.
    for j, r in enumerate(sorted([p[a,ALL,BASE] for a in MAIN],key=lambda x:float(x["p"]))):
        raw = (1+int(r["exceed"]))/10001
        running = min(1.,max(running, (3-j)*raw))
        near([raw,running], vals(r,"p holm3"), "Holm from supplied exceedance counts")
    for r in t["density"]:
        if r["thresholds"] == "250-all":
            near(float(r["delta250"])-float(r["delta_all"]),
                 sum(vals(r,"band0 band1 band2 band3 band4")), "quadrature")
    need = (.71-float(scores[BASE,ALL]["mean"]))*870
    print(f"gap sum {need:.9f}, long-only required >{need/135:.9f}")
    # Panel-weighted upper bounds only. No ID joins or individual reconstructions.
    axis2 = next(r for r in t["long"] if r["arm"] == BASE and r["panel"] == "axis2"
                 and r["scope"] == "cross_support_1")
    check(int(axis2["units"]) == 135, "long subset must have wide support")
    def mass(a, label):
        if label == "other_valid":
            return mass(a,"All_960valid") - mass(a,"All_longfile")
        r = scores[a,label]
        return int(r["units"])*float(r["mean"])
    for parts in (AXES, ("All_960valid","All_960absent"),
                  ("All_longfile","other_valid","All_960absent"),
                  ("All_long","All_short","All_mixed")):
        best = [max(mass(a,label) for a in arms) for label in parts]
        print("POST HOC group ceilings", "/".join(parts), f"{sum(best)/870:.9f}",
              [",".join(a for a in arms if abs(mass(a,k)-m)<1e-9) for k,m in zip(parts,best)])
    for route in (("RES","S","S"),("RES","S","RX")):
        labels = ("All_long","All_short","All_mixed")
        picked = [scores[a,k] for a,k in zip(route,labels)]
        val = np.average([vals(r,"mean ap std_f1") for r in picked], axis=0, weights=[345,473,52])
        print("LABEL DIAGNOSTIC",route,*(f"{x:.9f}" for x in val),
              "margin over .71 in sum %.9f"%((val[0]-.71)*870))
    for a in ["S","RES_RX","WIDE_RX"]:
        share = max(sums[a][:,0]-sums[BASE][:,0])/(sums[a][:,0]-sums[BASE][:,0]).sum()
        print(a, "largest public block / net %.2f%%" % (100*share))
    return scores


def cases(t, scores):
    games = defaultdict(dict)
    phi = index((r for r in t["effects"] if int(r["players"]) in (4,6)),
                "arm panel scope factor")
    for r in t["cf"]:
        if int(r["players"]) in (4,6):
            games[r["arm"],r["panel"],r["scope"]][int(r["coalition"])] = r
    # Alternative calculation: average each player's marginal over permutations.
    for key, rows in games.items():
        a,panel,scope = key
        h = int(rows[0]["players"])
        check(set(rows) == set(range(1<<h)), key)
        v = np.array([vals(rows[i],"vus ap std_f1") for i in range(1<<h)])
        near(v[0], vals(scores[a,panel],"mean ap std_f1"), key)
        out = np.zeros((h,3))
        for perm in permutations(range(h)):
            k = 0
            for i in perm:
                other = k | (1<<i)
                out[i] += v[other]-v[k]
                k = other
        out /= math.factorial(h)
        labels = "ABCD" if h == 4 else BINS
        for i, label in enumerate(labels):
            r = phi[*key,label]
            near(out[i], vals(r,"delta ap std_f1"), (key,label))
            near([v[1<<i,0]-v[0,0],v[-1,0]-v[-1-(1<<i),0]], vals(r,"solo marginal"), key)
        if panel == ALL and (a,AXES[0],scope) in games:
            for i in range(1<<h):
                expected = sum(n*np.array(vals(games[a,q,scope][i],"vus ap std_f1"))
                               for q,n in zip(AXES,(135,735)))/870
                near(v[i], expected, (key,i))
    for panel in [p for a,p,s in games if s=="floor/length/all" and a==BASE]:
        for g,h in [(0,0),(15,63)]:
            near(vals(games[BASE,panel,"floor/hist/all"][g],"vus ap std_f1"),
                 vals(games[BASE,panel,"floor/length/all"][h],"vus ap std_f1"), panel)
    print("Games rederived from permutations:",len(games))
    for scope,labels in [("floor/hist/all","ABCD"),("floor/length/all",BINS)]:
        for label in labels:
            def effect(panel):
                return float(phi[BASE,panel,scope,label]["delta"])
            print(label, "phi (All,135,735)",*(f"{effect(p):+.8f}" for p in (ALL,*AXES)))
            if scope == "floor/length/all":
                print("  shares of signed total (YAHOO, UCR, 135)",
                      *("%.3f%%" % (100*(1-effect(p)*n/(effect(ALL)*870)))
                        for p,n in [("AllNoYAHOO",611),("AllNoUCR",642),("Other735",735)]))
    for band in BINS:
        v = [float(phi[BASE,ALL,"floor/hist/"+band,x]["delta"]) for x in "ABCD"]
        near(sum(v),phi[BASE,ALL,"floor/length/all",band]["solo"],band)
        print(band,"within-bin A/B/C/D",*(f"{x:+.8f}" for x in v))
    for scope in ("common","strict"):
        m = next(r for r in t["long"] if r["arm"]==BASE and r["scope"]==scope)
        delta = sum(float(r["delta"]) for r in t["effects"]
                    if r["arm"]==BASE and r["scope"]=="matched_"+scope)
        print(scope,"matched diagnostic gap after all four %+.8f"%(float(m["delta"])+delta))


def events(t):
    ev = index(t["events"],"arm scope base size")
    strata = index(t["strata"],"arm scope panel")
    seen = ("J14",BASE,*MAIN)
    for a in seen:
        for code in BUDGETS:
            for b in BINS:
                g = [strata[a,code+"_"+b,"axis"+str(j)] for j in range(3)]
                r = ev[a,code,BASE,b]
                for f,k in [("events","total"),("missed","missed")]:
                    check(sum(int(q[f]) for q in g) == int(r[k]),(a,b,code,f))
                for q in g:
                    count,lost,partial = vals(q,"events missed partial",int)
                    check(0 <= partial <= count-lost, b)
            points = sum(int(strata[a,code+"_"+b,"axis"+str(j)]["selected_true"])
                         for j in range(3) for b in BINS[3:])
            check(points == int(ev[a,code,BASE,"61+"]["points"]), "selected long")
    print("Events checked across 5 arms x 6 lists x 6 bins x 3 file lengths")
    for b in BINS:
        e = ev[BASE,"floor",BASE,b]
        r = strata[BASE,"floor_"+b,"axis2"]
        print(b,"all_n/all_miss",e["total"],e["missed"],"135 n/miss/partial/selected/true",
              *vals(r,"events missed partial selected_true true_points",int))
    axis = index((r for r in t["long"] if r["arm"]==BASE), "panel scope")
    for a in MAIN:
        total = 0
        for j in range(3):
            panel = "axis"+str(j)
            def summed(arm, field):
                return sum(int(strata[arm,"floor_"+b,panel][field]) for b in BINS)
            recovered = int(axis[panel,"overlap"][a+"_A_events"])
            total += recovered
            if j == 2:
                net = summed(BASE,"missed") - summed(a,"missed")
                print("135",a,"new/lost, delta selected true",recovered, recovered-net,
                      summed(a,"selected_true")-summed(BASE,"selected_true"))
        check(total == sum(int(ev[a,"floor",BASE,b]["gain"]) for b in BINS), a)
    for i in range(3):
        r = axis["axis"+str(i),"background_floor"]
        check(int(r["k"]) == sum(vals(r,"selected_true inside competitor other_normal",int)), "K")
        print("axis",i,"empty runs %, far share of selected normals %",
              "%.2f %.2f" % (100*int(r["empty_runs"])/int(r["top_runs"]),
                              100*int(r["far_selected"])/(int(r["k"])-int(r["selected_true"]))))
    arms = sorted(set(r["arm"] for r in t["alarm"] if r["job"]=="E26"))
    alarm = index((r for r in t["alarm"] if r["job"]=="E26"),"arm scope base group")
    for a in arms:
        for smooth in ("Bi","CAP240"):
            for cond in ("0.1","points","boxes_points"):
                c = smooth+"/"+cond
                z = alarm[a,c,"M2",""]
                for k in "boxes normal empty points tp_points fn_points".split():
                    check(int(z[k])==sum(int(alarm[a,c+"_group","pooled",str(j)][k])
                                         for j in range(20)), (a,c,k))
                if cond.endswith("points"):
                    check(z["points"] == alarm["M2",c,"M2",""]["points"], "aggregate budget")
                if cond != "boxes_points" and a in MAIN:
                    check(z["pass_cell"] == "0", "no main alert gate should pass")
    print("Checked aggregate alarms",len(arms),"arms x 6 cells, not per-file equal payment")


def regions(t):
    pool = index(t["regions"],"scope arm")
    for code in BUDGETS:
        for name in ("real","pair","shift"):
            area = code+"_"+name
            p = pool[area,"point"]
            for method in ("point","one","two","two_one","one_only"):
                r = pool[area,method]
                ref = pool[area,{"two_one":"one","one_only":"same"}.get(method,"point")]
                check(r["paid"] == ref["paid"], area)
                if method != "one_only":
                    check(int(r["paid"]) == int(p["k"]), area)
                for field,plus,minus in (("first_hit","gain","lost"),("hit1","gain1","lost1"),
                                         ("hit2_60","gain2_60","lost2_60"),
                                         ("hitlong","gainlong","lostlong")):
                    check(int(r[field])-int(ref[field]) == int(r[plus])-int(r[minus]),
                          (area,method,field))
                check(int(r["net"])+int(r["normal_delta"])+int(r["duplicate"])
                      -int(ref["duplicate"])==0, (area,method))
        for a in ("two","two_one","X_two_random"):
            group = [pool[code+"_block"+str(i),a] for i in range(20)]
            for k in "net gain lost decline normal_delta".split():
                check(sum(int(z[k]) for z in group)==int(pool[code+"_real",a][k]),(code,a,k))
    for name in ("real","shift","pair"):
        for a in ("one","two","two_one"):
            r = pool["floor_"+name,a]
            print(name,a,"net / normal delta / decline / duplicate / normal runs",
                  *vals(r,"net normal_delta decline duplicate normal_runs",int))
    cap = index(t["capacity"],"scope arm protection")
    zz = index(t["zoom"],"panel scope arm")
    base = pool["floor_reference","J14"]
    for w in ("15","30","60"):
        for part in ("payments","reduced"):
            z = [zz[ALL,w+"_"+part,k] for k in ("image","old","shift")]
            if part=="reduced":
                check(len({r["entered"] for r in z})==1,"same width")
                print("width",w,"exchanges",z[0]["entered"],"new exact",*[r["new_exact"] for r in z])
            for r in z:
                check(sum(vals(r,"first_hit normal duplicate",int)) == int(base["k"]), "paid K")
                for f,k in (("first_hit","net"),("normal","normal_delta")):
                    check(int(r[f])-int(base[f]) == int(r[k]), (w,part,k))
                for level in ("AE","all","coverage"):
                    check(int(cap["zoom/"+w,r["arm"],level]["max_new"]) -
                          int(cap["floor/real","J14",level]["max_new"]) ==
                          int(r["extra_"+level]), "capacity")
    keys = "units proposals new_exact entered gain1 lost1 normal_delta decline"
    for panel in (ALL,"gap"):
        print("W30",panel,keys,*vals(zz[panel,"30_reduced","image"],keys,int))
    print("W30 outside gap (post hoc)",keys,
          *(np.array(vals(zz[ALL,"30_reduced","image"],keys,int)) -
            np.array(vals(zz["gap","30_reduced","image"],keys,int))))


if __name__ == "__main__":
    t = read(Path(sys.argv[1]))
    native = ranks(t)
    cases(t, native)
    events(t)
    regions(t)
    print("PASS: published aggregates only. Private 23-source draws and raw predictions not replayed.")
