"""Read-only cross-check of the three published archives. Python 3.11+, no model calls."""
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PINS = {
    "ADD1": "86c7f41fc53a907bd877dc5b900147e60d899f4f81c86299a2769143d61feb1d",
    "H": "1a1703410c8b09b5d10a08d09c88cf5be81c16dfff37e6fc931fbe9988933fed",
    "DEV": "3da25cce3faa3a6ceabbfbdb09f93aa84934d1b750a4b881d1a89cdb163a15db",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def archive(label, path):
    raw = Path(path).read_bytes()
    check(digest(raw) == PINS[label], "unexpected release " + label)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        check(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())), "zip")
        data = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    sums = data.pop("SHA256SUMS").decode().splitlines()
    expected = {name.removeprefix("./"): h for h, name in map(str.split, sums)}
    check(len(sums) == len(expected) and expected == {n: digest(b) for n, b in data.items()}, label)
    print(label, "archive_and_members_OK", len(data))
    return data


def rows(data, name):
    b = data[name]
    if name.endswith(".gz"):
        b = gzip.decompress(b)
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


def synthetic(data):
    # Event-by-event swap against HEIGHT. *_lost in summary compares against KEEP.
    summary = rows(data, "summary.csv")
    for panel in ("CHECK2", "SHIFT2"):
        records = rows(data, panel + "_events.csv.gz")
        for mode in ("Bi", "CAP240"):
            table = {r["arm"]: r for r in summary if (r["panel"], r["smooth"], r["alpha"]) ==
                     (panel, mode, "0.1")}
            a, b = table["HEIGHT"], table["ADD1"]
            check(a["n_extra"] == b["n_extra"], "synthetic budget")
            sub = [r for r in records if r["smooth"] == mode]
            check(len({(r["key"],r["event"]) for r in sub}) == len(sub) > 0, "event keys")
            for arm in ("KEEP", "HEIGHT", "ADD1"):
                rec = table[arm]
                for kind in ("single", "two60", "long"):
                    hit = sum(int(r[arm]) for r in sub if r["band"] == kind)
                    check(hit == int(rec[kind+"_P"]), "synthetic event mismatch")
                check(int(rec["n_extra"]) == sum(int(rec["extra_"+s]) for s in
                      ("new","normal","already","duplicate")), "extra ledger")
            check(all(int(r["ADD1"]) >= int(r["KEEP"]) for r in sub), "P0 loss")
            changes = Counter(("long" if r["band"] == "long" else "short",
                               "gain" if r["ADD1"] == "1" else "loss")
                              for r in sub if r["ADD1"] != r["HEIGHT"])
            print(panel, mode, "vs HEIGHT", sorted(changes.items()),
                  "normal/already/duplicate/new", [[int(t["extra_"+f]) for f in
                   ("normal","already","duplicate","new")] for t in (a,b)])


def ledger(data, label):
    def key(r):
        return r["panel"], r["file_id"], r["arm"]
    def index(name):
        table = rows(data, name+".csv")
        values = {key(r): r for r in table}
        check(len(values) == len(table), name)
        return values
    c, g = index("counts"), index("guard")
    check(c.keys() == g.keys() and len(c) == {"H":7190,"DEV":120}[label], "arm coverage")
    changes = defaultdict(Counter)
    seen = set()
    for row in rows(data, "losses.csv"):
        k = key(row)
        event = k, row["event_id"]
        check(k in g and row["reference"] == g[k]["reference"] and event not in seen, "loss key")
        seen.add(event)
        changes[k][row["kind"],row["change"]] += 1
    totals = defaultdict(Counter)
    for k, row in c.items():
        panel, fid, arm = k
        guard = g[k]
        base = c[panel,fid,guard["reference"]]
        check(row["source_id"] == guard["source_id"] == base["source_id"], "source")
        v = {s:int(row[s]) for s in ("k","extra","normal","repeat","new","repair","second",
                                       "single","two60","long")}
        check(v["extra"] == (0 if arm == "P0" else v["k"]) and row["k"] == base["k"], "budget")
        check(v["extra"] == v["normal"]+v["repeat"]+v["new"] and
              v["new"] == v["repair"]+v["second"], "credit")
        check(guard["missing_primary"] == guard["changed_alarms"] == "0", "guard flags")
        p0 = c[panel,fid,"P0"]
        check(v["new"] == sum(v[s]-int(p0[s]) for s in ("single","two60","long")), "new")
        for s in ("single","two60","long"):
            check(v[s]-int(base[s]) == changes[k][s,"gain"]-changes[k][s,"loss"], "gross")
        check(int(guard["lost_long"]) == changes[k]["long","loss"] <= int(guard["lost_parent_long"]),
              "long loss")
        v["lost_edges"] = int(guard["lost_parent_long"])
        v["lost_long"] = int(guard["lost_long"])
        totals[panel,arm].update(v)
    print(label, "public_ledger_OK", len(c))
    for (panel,arm), z in sorted(totals.items()):
        if panel.startswith("U350") or panel == "REAL3_178" or label == "DEV":
            if arm in {"HEIGHT","ADD1","EXTRA_SEC_MAX","EXTRA_MICRO","HEIGHT_GRID","V4",
                       "DIVERSE","REFUSE","PREFIX","CENTER","true_micro"}:
                print(panel, arm, "extra/short/long/normal/repeat/lost_long/lost_edges",
                      z["extra"], z["single"]+z["two60"], z["long"], z["normal"], z["repeat"],
                      z["lost_long"], z["lost_edges"])
    return c


def historical_overlap(data):
    # rel1_history.py indexes both panels by the same file key and the same
    # contiguous label-run number. A gain is always relative to that arm's ref.
    changes = rows(data, "losses.csv")
    ids = {}
    for panel in ("Bi", "CAP240"):
        for which, arm, ref in (("GRID","EXTRA_MICRO","EXTRA_SEC_MAX"),("ADD1","ADD1","HEIGHT")):
            subset = [r for r in changes if r["panel"]=="U350_"+panel+"_"+which
                      and r["arm"]==arm and r["reference"]==ref and r["change"]=="gain"]
            for kind in ("single","two60"):
                records = [r for r in subset if r["kind"]==kind]
                ids[panel,arm,kind] = {(r["file_id"],r["event_id"]) for r in records}
                if panel=="Bi" and arm=="EXTRA_MICRO":
                    print("Bi MICRO",kind,"source and role",sorted(Counter(
                        (r["source_id"],r["role"]) for r in records).items()))
        for kind in ("single","two60"):
            a,b = (ids[panel,arm,kind] for arm in ("ADD1","EXTRA_MICRO"))
            print(panel,kind,"ADD1 gain/MICRO gain/shared",len(a),len(b),len(a&b))
    for arm in ("ADD1","EXTRA_MICRO"):
        a,b = (ids[panel,arm,"single"] for panel in ("Bi","CAP240"))
        check(a==b, "directional singleton overlap")
        print(arm, "Bi and CAP240 identical singleton gains",len(a))


def dev(data, counts):
    frozen = json.loads(data["freeze.json"])
    check(all(digest(data["code/"+k]) == pin for k,pin in frozen["code"].items()), "frozen code")
    seals = json.loads(data["checks.json"])["seals"]
    check(digest(data["freeze.json"]) == seals["freeze"]["sha256"], "freeze pin")
    times = [seals[k]["utc"] for k in ("selection","base","freeze","queues","predictions","opened")]
    check(times == sorted(set(times)), "order")
    files = rows(data,"files.csv")
    check(len(files)==8, "DEV files")
    rel, receipts = rows(data,"relations.csv"), rows(data,"receipts.csv")
    used, per_file = set(), defaultdict(list)
    for r in receipts:
        rid = r["request_id"]
        check((r["status"],r["finish"],r["retries"]) == ("200","stop","0"), "response")
        check(int(r["cache"]) == int(rid in used), "reuse")
        used.add(rid)
        per_file[r["panel"],r["file_id"]].append(rid)
    check(len(used)==430 and len(receipts)==560, "receipt inventory")
    print("views/requests/tokens",len(receipts),len(used),sum(int(r["tokens"]) for r in receipts))
    lo, hi = "Bi_0.1", "CAP240_0.1"
    check(len(per_file[lo,"F03"]) == 80 and per_file[lo,"F03"] == per_file[hi,"F03"],
          "F03 request identity")
    print("F03 identical ordered requests",len(per_file[lo,"F03"]))
    # Only these pinned CSV bytes have this order: evaluate.relation_rows iterates
    # each parent's A,B slots in sequence. No public stable parent id is supplied.
    exchange = {(r["panel"],r["file_id"]): int(r["exchanged"]) for r in rows(data,"allocation.csv")}
    local = rows(data,"localization.csv")
    for panel in (lo,hi):
        group = [r for r in files if r["panel"]==panel]
        check([r["file_id"] for r in group if int(r["single"])+int(r["two60"])]==["F03"],
              "short file roster")
        check(counts[panel,"F03","P0"]["single"] == counts[panel,"F03","P0"]["two60"] == "0",
              "short P0")
        gains = [(r["file_id"],r["event_id"],r["role"]) for r in rows(data,"losses.csv")
                 if r["panel"]==panel and r["arm"]=="V4" and r["change"]=="gain"]
        check(gains == [("F03","E873","repair")], "V4 event")
        fixed = [r for r in local if r["panel"]==panel and r["fixed"]=="1"]
        check(len(fixed)==sum(int(f["k"]) for f in group)==16,"fixed roster")
        print(panel, "V4 gains",gains, "fixed base usable",sum(r["fallback"]=="0" for r in fixed))
        for arm in ("true","plain","sham"):
            mixed = Counter()
            pairs, new, same_kind = Counter(), Counter(), Counter()
            for f in group:
                fid = f["file_id"]
                q = [r for r in rel if (r["panel"],r["file_id"],r["arm"])==(panel,fid,arm)]
                check(len(q)==2*int(f["pool"]), "slot roster")
                k = int(f["k"])
                accepted, rejected = [], []
                for i,(a,b) in enumerate(zip(q[::2],q[1::2])):
                    check(a["fixed"] == b["fixed"] == str(int(i<int(f["k"]))), "prefix")
                    x,y = a["decoded"],b["decoded"]
                    check((x=="SPLIT")== (y=="SPLIT"), "split")
                    pairs[x,y] += 1
                    u,v = ({"NEW":2,"FIX":1}.get(t,0) for t in (x,y))
                    (accepted if max(u,v) else rejected).append(i+1)
                    if a["kind"] != b["kind"]:
                        mixed["split" if x=="SPLIT" else "tied" if u==v else "decisive"] += 1
                    if u!=v:
                        same_kind[a["kind"]==b["kind"]] += 1
                    for r in (a,b):
                        if r["decoded"]=="NEW":
                            new[r["kind"]] += 1
                if fid=="F03" and arm=="true":
                    check(all(r["kind"] in {"BG","FIX"} for r in q), "short opportunity")
                    print(panel,"F03 A/B in rank order",[(a["kind"]+"/"+b["kind"],a["decoded"]+"/"+b["decoded"])
                                                       for a,b in zip(q[::2],q[1::2])])
                if arm=="true":
                    chosen=(accepted+rejected)[:k]
                    check(sum(t>k for t in chosen)==exchange[panel,fid],"allocation")
                    check(min(len(accepted),k)==int(counts[panel,fid,"REFUSE"]["extra"]),"accepted K")
                    if fid=="F03":
                        print(panel,"F03 V4 ranks",chosen)
            print(panel,arm,"different proxy kinds",sorted(mixed.items()))
            print(panel,arm,"pairs",sorted(pairs.items()),"NEW by proxy kind",sorted(new.items()),
                  "unequal priorities by same kind", sorted(same_kind.items()))


if __name__ == "__main__":
    if len(sys.argv)!=4:
        sys.exit("python3 audit.py ADD1.zip H.zip DEV.zip")
    add,h,d = [archive(label,path) for label,path in zip(PINS,sys.argv[1:])]
    synthetic(add)
    ledger(h,"H")
    historical_overlap(h)
    dev(d,ledger(d,"DEV"))
