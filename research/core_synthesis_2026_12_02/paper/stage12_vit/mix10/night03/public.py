"""Read pinned public archives as data. No imports from either ZIP."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import comb, prod
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SHA = {"night03": "c4a017e2500500ae5bdc6103fdab8bb345d8b6f6b37d2bcb16358272be01b59f",
       "cloud03": "674f579c708e4ece4772fc74a348e8da8db21ab081b71fc81e4bb6be8f16d4de"}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def archive(path, name):
    p = path/(name+"_v1.zip")
    h = sha256(p.read_bytes()).hexdigest()
    check(h == SHA[name] and (path/(p.name+".sha256")).read_text().split() == [h, p.name], name)
    with ZipFile(p) as z:
        expected = {line[66:]: line[:64] for line in z.read("SHA256SUMS").decode().splitlines()}
        check(len(z.namelist()) == len(expected)+1 and set(z.namelist()) == set(expected) | {"SHA256SUMS"},
              "manifest members")
        for f, digest in expected.items():
            check(sha256(z.read(f)).hexdigest() == digest, f)
        return {n[:-5]: json.loads(z.read(n)) for n in expected if n.endswith(".json")}, expected


def read(name):
    with (ROOT.parent/"real_cpu"/"results"/name).open() as f:
        return list(csv.DictReader(f))


def write(folder, name, rows):
    with (folder/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identity(d, r):
    check(r["K"] == r["hit_s"]+r["hit_l"]+r["normal"]+r["dup"], "budget")
    for g in "sil":
        check(r["hit_"+g]-d["hit_"+g] == r["gain_"+g]-r["lost_"+g], "event accounting")
    check(r["hit_i"] <= r["hit_s"] and not r["lost_l"], "retention")


def quota(gain, vote):
    # Enumerate all nonzero per-file count vectors compatible with the aggregates.
    denoms = set()
    for n in product(range(1, 5), repeat=gain["active"]):
        if sum(n) != gain["moves"]:
            continue
        for m in product(*(range(k+1) for k in n)):
            if sum(m) == vote["moves"] and sum(t > 0 for t in m) == vote["active"]:
                denoms.add(prod(comb(k, t) for k, t in zip(n, m)))
    return denoms


def fixed(report):
    panels = report["panels"]
    check(set(panels) == {"MIX10-C", "SINGLE10-B"} and report["decision"] == "STOP", "fixed")
    result = []
    for panel, z in panels.items():
        a = z["arms"]
        b, d, c, m = z["base"], a["D"], a["CONSENSUS"], a["MATCH_PIX"]
        check(len(a) == 24 and b["windows"] == b["n"]-60*b["files"], "fixed size")
        for r in a.values():
            identity(d, r)
            check(b["K"] == r["K"] and not r["D61"] and r["D1"] <= r["moves"] <= b["capped"],
                  "anchor certificate")
            check(r["min_loss"] <= r["lost_s"] and r["normal"]-d["normal"] ==
                  r["added_normal"]-r["removed_normal"], "donor accounting")
            for field in ("gain_", "lost_"):
                check(r[field+"s"] == sum(r[field+k] for k in ("i", "small", "mid")), "duration")
        for name, contrast in z["paired"].items():
            for g in "sil":
                check(c["hit_"+g]-a[name]["hit_"+g] == contrast["plus_"+g]-contrast["minus_"+g],
                      "paired events")
        check(quota(a["GAIN"], c) == {1} and z["support"]["n"] == 1, "degenerate support")
        check(all(a["MATCH_"+j] == c for j in ["PIX", "FIRST", "NET"]), "matched controls")
        safety = c["gain_s"] > 0 and not (c["lost_s"] or c["lost_l"] or c["normal_up"])
        safety &= panel != "SINGLE10-B" or c["gain_i"] > 0
        check(safety == z["safety"] and not z["matched"] and m["hit_s"] == c["hit_s"], "fixed gate")
        result.append(dict(panel=panel, proposals=a["GAIN"]["moves"], proposing=a["GAIN"]["active"],
                           accepted=c["moves"], accepting=c["active"], possible=1,
                           net=c["hit_s"]-d["hit_s"], singleton=c["gain_i"], safe=int(safety),
                           relax_lost=a["RELAX"]["lost_s"], relax_min=a["RELAX"]["min_loss"]))
    return result


def cloud(doc, panels):
    original = {r["panel"]: r for r in read("extension.csv") if r["arm"] == "RUN_90_G_APPEND"}
    influence = {(r["panel"], r["base"]): r for r in read("influence.csv")}
    mapping = dict(K="K", moves="moved", hit_s="short", hit_i="one", hit_l="long", normal="normal",
                   dup="dup", normal_up="up_normal", gain_s="new_s", gain_i="new_one", gain_l="new_l",
                   lost_s="lost_s", lost_i="lost_one", lost_l="lost_l")
    check(set(doc) == set(original) | set(panels), "panel identity")
    rows = []
    for panel, z in doc.items():
        a = z["arms"]
        d, t, raw = a["D"], a["RUN"], a["RAW"]
        check(set(a) == {"D", "GAIN", "RUN", "RAW"}, "ported arms")
        for r in a.values():
            identity(d, r)
            check(d["K"] == r["K"], "port K")
        check(raw["moves"] == t["moves"] and t["hit_s"]-raw["hit_s"] ==
              z["paired"]["only_run"]-z["paired"]["only_raw"], "paired RAW")
        loo = z["loo_min"]
        if panel in original:
            r = original[panel]
            checks = [int(r[local]) == t[key] for key, local in mapping.items()]
            checks.extend([int(r["raw_net"]) == raw["hit_s"]-d["hit_s"],
                           int(r["raw_dn"]) == raw["normal"]-d["normal"],
                           int(r["raw_lost"]) == raw["lost_s"]])
            checks.extend(int(influence[panel, k]["loo_min"]) == loo[k] for k in ("D", "RAW"))
            check(len(checks) == 19 and all(checks), "57-cell replication")
        else:
            for name in ("GAIN", "D"):
                check(all(panels[panel]["arms"][name][k] == v for k, v in a[name].items()), "new panels")
        net = t["hit_s"]-d["hit_s"]
        passed = (not (t["lost_s"] or t["lost_l"] or t["normal_up"]) and net > max(0, z["random_net"])
                  and t["hit_s"] > raw["hit_s"] and min(loo.values()) > 0)
        check(passed == z["passed"] and not passed, "CLOUD03 gate")
        rows.append(dict(panel=panel, replay=int(panel in original), moves=t["moves"], gain=net,
                         gain_i=t["gain_i"], normal_delta=t["normal"]-d["normal"],
                         random_mean=z["random_net"], ge=z["ge"], raw_delta=t["hit_s"]-raw["hit_s"],
                         loo_D=loo["D"], loo_RAW=loo["RAW"], passed=int(passed)))
    return rows


def extra(data):
    rows, decisions = [], {}
    aliases = dict(windows="extra", short="gain_s", single="gain_i", long="gain_l",
                   normal="cost", normal5="normal5", empty="empty")
    for panel, z in data["side_report"]["panels"].items():
        base = data["report"]["panels"][panel]["arms"]["D"]
        a, pref = z["arms"], data["prefix"][panel]
        check(len(a) == 35 and len(z["paired"]) == 70, "arms")
        for name, r in a.items():
            identity(base, r)
            check(r["normal"] == base["normal"]+r["cost"] and r["K"] == base["K"]+r["extra"]
                  and r["gain_i"] <= r["cap_i"] <= r["cap_s"] <= min(r["touch_s"], r["extra"])
                  and r["gain_s"] <= r["cap_s"] and not r["lost_s"], "added accounting")
            last = dict.fromkeys(aliases, 0)
            for k in range(1, 5):
                part = pref["prefix"][str(k)][name]
                delta = {f: part[f]-last[f] for f in aliases}
                check(min(delta.values()) >= 0 and delta["windows"] == 10, "prefix")
                check(delta["single"] <= delta["short"] and
                      delta["short"]+delta["long"]+delta["normal"] <= 10 and
                      delta["empty"] <= delta["normal"] and
                      4*delta["empty"]+delta["normal"] <= delta["normal5"] <= 40+delta["empty"],
                      "marginal cost")
                rows.append(dict(panel=panel, arm=name, cap=k, **part,
                                 **{"next_"+key: value for key, value in delta.items()}))
                last = part
            check(all(last[f] == r[k] for f, k in aliases.items()), "prefix total")
            for g in "sil":
                diff = pref["vs_edge"][name]
                check(diff["plus_"+g]-diff["minus_"+g] ==
                      r["gain_"+g]-a["EDGE/EDGE"]["gain_"+g], "vs EDGE")
        for pair, diff in z["paired"].items():
            left, right = pair.split(" vs ")
            for g in "sil":
                check(a[left]["gain_"+g]-a[right]["gain_"+g] ==
                      diff["only_left_"+g]-diff["only_right_"+g], "side pairs")
        for key, avg in z["random_mean"].items():
            check(avg == sum(a[f"R{i}/EDGE"][key] for i in range(20))/20, "random")
        decisions[panel] = {}
        t = a["NET/EDGE"]
        for name in ("AGREE/EDGE", "PIX/EDGE"):
            c = a[name]
            pair = z["paired"]["NET/EDGE vs "+name]
            ok = (t["gain_s"] > c["gain_s"] and pair["only_right_l"] == 0 and t["cost"] <= c["cost"]
                  and (panel != "SINGLE10-B" or t["gain_i"] > c["gain_i"]))
            strict = ok and t["normal5"] <= c["normal5"]
            decisions[panel][name] = dict(center_policy=ok, also_window_cost=strict)
            check(strict == z["gate"][name], "original stricter gate")
    overall = all(r["center_policy"] for a in decisions.values() for r in a.values())
    check(data["decision"] == dict(by_panel=decisions, overall="PASS" if overall else "STOP"), "correction")
    return rows


def audit(folder, dest):
    n, entries = archive(folder, "night03")
    c, extras = archive(folder, "cloud03")
    check(len(entries) == 59 and len(extras) == 11 and c["report"] == n["report"], "package overlap")
    for key in ("freeze", "side_freeze"):
        check(all(entries[path] == h for path, h in n[key]["code"].items()), "source freeze")
    check(n["side_freeze"]["previous"] == entries["freeze.json"], "freeze chain")
    dest.mkdir(exist_ok=True)
    write(dest, "fixed_check.csv", fixed(n["report"]))
    write(dest, "port_check.csv", cloud(c["cloud_report"], n["report"]["panels"]))
    write(dest, "prefix_check.csv", extra(n))
    print("PASS 57 replicated values, 48 fixed, 20 port, 70 added, 280 prefixes, 140 paired contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    audit(args.folder, args.dest)
