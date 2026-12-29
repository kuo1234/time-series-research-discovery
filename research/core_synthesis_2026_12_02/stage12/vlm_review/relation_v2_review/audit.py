"""Public evidence only, Python 3.10+. Read no private inputs and execute no ZIP code."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from zipfile import ZipFile

PINS = {
    "vlm_rel2_results": "b7fd756350b1d6a91b739a93e17dc16b4da1d0eaa629d71877b39217ce88407f",
    "rel2_risk": "65be1e8b9f6a4e496468c05cf6a2ca044587b34578ab9c4f652e689fc1cb0361",
    "vlm_box_veto": "4b23ffa459d87c2cba06c0541df2ab43766a0f1d56edf0c89e23fbf6ec5f96ee",
    "vlm_crosscheck1": "687060ba0f84e529407f39bb0581babc8a687874aae703d6ec90b5eb9530c657",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def package(root, name, pin):
    p = root / (name + ".zip")
    require(sha256(p.read_bytes()).hexdigest() == pin
            == p.with_suffix(".zip.sha256").read_text().split()[0], name)
    with ZipFile(p) as z:
        require(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "CRC")
        manifest = z.read("SHA256SUMS").decode().splitlines()
        files = {n.removeprefix("./"): h for h, n in (s.split(None, 1) for s in manifest)}
        require(len(manifest) == len(files) and files == {
            n: sha256(z.read(n)).hexdigest() for n in z.namelist() if n != "SHA256SUMS"
        }, "inner checksums")
    print(name, len(files), "verified members")
    return p


def rows(p, key, **filters):
    with ZipFile(p) as z:
        src = StringIO(z.read(key + ".csv").decode("utf-8-sig"))
    return [r for r in csv.DictReader(src) if all(r[k] == v for k, v in filters.items())]


def totals(data, fields):
    return tuple(sum(int(r[k]) for r in data) for k in fields.split())


def unique(data, field="file"):
    out = {r[field]: r for r in data}
    require(len(data) == len(out), "duplicate " + field)
    return out


def events(s):
    return set() if s in ("-", "NA") else set(s.split(";"))


def bounds(h):
    # After discarding positions forbidden by long edges, process each box once.
    # Track only events in the published lock and target sets, with a skip-free transition.
    pool = defaultdict(lambda: defaultdict(dict))
    for r in rows(h, "matching", arm="F"):
        pos = pool[r["panel"], r["file_id"]][r["parent_id"]]
        require(r["position"] not in pos, "duplicate position")
        pos[r["position"]] = r
    checks = Counter()
    results = rows(h, "bounds")
    require(len(results) == 8400, "bounds")
    for r in results:
        panel, arm = r["panel"], r["arm"]
        boxes = pool[panel, r["file_id"]]
        lock, target = events(r["locked_ids"]), events(r["target_ids"])
        require(len(boxes) == int(r["k"]) and len(target) == int(r["targets"]), "sizes")
        states = {frozenset()}
        witness = dict(x.split(":") for x in events(r["witness"]))
        chosen = set()
        for name, pos in boxes.items():
            legal = {k: v["event_id"] for k, v in pos.items() if float(v["allowed"])
                     and (not arm.endswith("_cert") or float(v["cert"]))}
            options = {frozenset({e} & (lock | target)) for e in legal.values()}
            states = {x | y for x in states for y in options}
            if r["status"] == "optimal":
                chosen.add(legal[witness[name]])
        best = max((len(s & target) for s in states if s >= lock), default=None)
        if best is None:
            require(r["status"] == "infeasible" and not witness, "feasibility")
            checks[panel, arm, "infeasible"] += 1
        else:
            require(r["status"] == "optimal" and set(witness) == set(boxes) and
                    chosen >= lock and len(chosen & target) == best == int(r["upper"]), "witness")
            checks[panel, arm, "total"] += best
    for p in ("Bi_0.1", "CAP240_0.1"):
        print(p, "upper long/strict/long_cert/strict_cert", *[
            checks[p, "all35_" + a, "total"] for a in
            ("long_actual", "strict_actual", "long_cert", "strict_cert")])
        print(p, "infeasible diff20+HEIGHT / diff20_cert", checks[p, "diff_20_plus_HEIGHT_actual", "infeasible"],
              checks[p, "diff_20_cert", "infeasible"])


def history(h, risk):
    bounds(h)
    ids = []
    for mode in ("Bi", "CAP240"):
        p = mode + "_0.1"
        gap = rows(h, "gap", panel=p)
        groups = Counter("micro" if int(i["original20"]) else
                         "already" if int(i["EXTRA_SEC_MAX"]) else "excluded" for i in gap)
        require(all(i["ADD1"] == "1" and i["HEIGHT"] == "0" and
                    i["ADD1_L61"] == i["cert"] for i in gap), "gap")
        ids.append({(v["file_id"], v["event_id"], v["original20"], v["cert"]) for v in gap})
        print(mode, "35 partition", dict(sorted(groups.items())))
        for arm in ("ADD1", "ADD1_L61", "EXTRA_MICRO"):
            ev = rows(h, "losses", stage="H", arm=arm, panel=p, kind="single", change="gain")
            print(arm, "single gains by role", dict(sorted(Counter(i["role"] for i in ev).items())))
        for name in ("true","plain","sham"):
            pairs = []
            for j in range(8):
                d=rows(h,"counts",panel=p,stage="DEV1",arm=f"{name}_{j:03b}")
                require(len(d)==4 and totals(d,"extra")== (16,), "C1")
                pairs.append(sum(totals(d,"single two60")))
            print(mode,name,"DEV1 short hits 000..111",*pairs)
        for arm in ("F", "REAL3_pool", "fixed", "pool"):
            items = rows(h, "opportunities", arm=arm, panel=p)
            if items:
                print(mode, arm, "short/covered/P0-miss/available/second1/second2/competition",
                      *totals(items,"short covered_short unhit_short available_short second_1 second_2 long_and_short"))
        ref = unique(rows(h, "counts", panel=p, arm="HEIGHT"), "file_id")
        for limit in ("0","1","4","60","61"):
            riskrows = unique(rows(risk, "files", panel=mode, limit=limit))
            require(len(ref) == 350 and ref.keys() == riskrows.keys(), "roster")
            if limit in ("0", "61"):
                name = "ADD1_L61" if limit == "0" else "ADD1"
                counted = unique(rows(h,"counts",panel=p,arm=name),"file_id")
                guard = unique(rows(h,"guard",panel=p,arm=name),"file_id")
            for f, t in riskrows.items():
                require(t["k"] == ref[f]["k"] and t["source"] == ref[f]["source_id"], "link")
                d = {k:int(t["gain_"+k])-int(t["loss_"+k]) for k in ("single","two60","long")}
                require(sum(d.values()) == -int(t["normal"])-int(t["repeat"])
                        == int(t["repair"])+int(t["second"]), "payment")
                if limit in ("0","61"):
                    for k in ("normal","repeat","repair","second"):
                        d[k] = int(t[k])
                    require(all(int(counted[f][k])-int(ref[f][k]) == v for k,v in d.items())
                            and guard[f]["lost_edges"] == t["edges_lost"]
                            and guard[f]["lost_long"] == t["loss_long"], "risk endpoint")
            print(mode, limit, "move/1+/1-/M+/M-/L-/edge-/normal/repeat/repair/second",
                  *totals(riskrows.values(),"move gain_single loss_single gain_two60 loss_two60 loss_long "
                          "edges_lost normal repeat repair second"))
    require(ids[0] == ids[1] and len(ids[0]) == 35, "paired histories")


def veto(box):
    for m in sorted({r["mode"] for r in rows(box,"files")}):
        quota = None
        for method in ("negative","low"):
            data = unique(rows(box,"files",mode=m,policy=method))
            n = {k:v["removed"] for k,v in data.items()}
            require(len(n)==350 and (quota is None or quota==n),"veto payments")
            quota = n
            print("veto",m,method,"removed/empty/1-/M-/L-/peak-/file-",
                  *totals(data.values(),"removed correct single two60 long peak_lost only_alarm_lost"))


def transfer(c):
    def ledger(table, **kw):
        d = unique(rows(c, table, group="B20", **kw))
        require(len(d)==350,"B20")
        return d
    e = ledger("expanded")
    g = ledger("funnel")
    by_source = defaultdict(list)
    for f, r in g.items():
        require(r["source"]==e[f]["source"] and
                int(r["visible"])==sum(s.startswith("S") for s in events(e[f]["visible"])), "single totals")
        require(int(r["asked"])==sum(int(r[k]) for k in ("positive","negative","undecided")), "funnel")
        if int(r["visible"]):
            by_source[r["source"]].append(r)
    for src, data in sorted(by_source.items()):
        print(src,"files/frames/multi/visible/scheduled/asked/undecided/positive/grid/exact",len(data),
              *totals(data,"frames multi visible scheduled asked undecided positive grid_contains micro_exact"))
    visible, multi, frames = totals(g.values(),"visible multi frames")
    print("singletons in multiple-singleton frames",visible-(frames-multi),"of",visible)
    # Every one-singleton box consumes at most one useful slot. Others at most cap.
    for cap in (1, 2, 3, 5):
        def upper(rr):
            return sum(min(int(t["visible"]), int(t["frames"])+(cap-1)*int(t["multi"])) for t in rr)
        print("per-frame cap", cap, "relaxed upper by source / total",
              *(upper(data) for _,data in sorted(by_source.items())), upper(g.values()))
    for access in ("seen","ASKED"):
        a=ledger("ceiling",arm="RAW",access=access)
        print("RAW",access,"seen/true/low/low_true/swaps/frozen/reviewed/spare/unavoidable",
              *totals(a.values(),"seen seen_true low low_true swaps frozen_true reviewed_true spare_empty unavoidable_events"))
    for policy in ("selected", "raw", "smooth", "absolute"):
        review = unique(rows(c, "review", panel="Bi",arm="AGREE",policy=policy))
        require(len(review)==350, "AGREE")
        paid = {f:int(v["k"]) for f,v in review.items()}
        found = {(f,x) for f,v in review.items() for x in events(v["exact"])}
        if policy == "selected":
            primary, billing = found,paid
        if policy != "absolute":
            require(paid==billing,"AGREE matched files")
        require(sum(paid.values())==41,"AGREE total")
        print("AGREE",policy,"exact/AGREE gains/losses",len(found),len(primary-found),len(found-primary))
    losses={}
    for arm in ("RAW","GUARD","APPEAL","SAME","SHIFT","ASKED"):
        q=ledger("queue",quota="3",arm=arm)
        loss={f:events(v["lost"]) for f,v in q.items()}
        losses[arm]=loss
        require(all(loss[f]<=events(e[f]["visible"]) for f in q),"lost ID")
        types=Counter(x[0] for items in loss.values() for x in items)
        print(arm,"deferred/wrong/points/lost S M L/peak",*totals(q.values(),"k wrong points"),
              *[types[k] for k in "SML"],sum(len(events(v["lost_peak"])) for v in q.values()))
    for base in ("GUARD","RAW"):
        delta={f:len(v)-len(losses[base][f]) for f,v in losses["APPEAL"].items()}
        print("APPEAL vs",base,"net extra lost by file",sorted((f,n) for f,n in delta.items() if n))
    for kind in ("boxes","cells"):
        for method in ("LONG","SHORT","CROSS","PEAK","SPREAD"):
            d=ledger("routing",budget="64",kind=kind,method=method)
            print(kind,method,"boxes/cells/reachable/recoverable",*totals(d.values(),"boxes cells reachable recoverable"))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    h,r,b,c = [package(root,n,v) for n,v in PINS.items()]
    history(h,r)
    veto(b)
    transfer(c)
