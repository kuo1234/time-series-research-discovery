"""Verify NIGHT04 public release without executing any code from the archive."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ZIP_SHA = "f432ed8bae863930d299ce1f4d577a0b5b8f199deeb4fa8521ea5ac3ddad02f6"
REFILL_SHA = "9f3b0fe02abf965fc5c204a3c69fefc2749c6a88abf77ce3fa1c397ca619a8a9"
PANELS = ("MIX10-C", "SINGLE10-B", "CLEAN", "PULSE")
EVENTS = {"s": "short", "i": "single", "l": "long"}
COST = ("normal", "empty", "normal5")
EDGE = "EDGE/ALL/2"
MEM = "MEM/ALL/2"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def archive(path):
    blob = path.read_bytes()
    assert sha(blob) == ZIP_SHA == Path(str(path)+".sha256").read_text().split()[0]
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        assert len(set(z.namelist())) == len(z.namelist()) == 63
        data = {name: z.read(name) for name in z.namelist()}
    hashes = {k: v for v, k in (s.split() for s in data["SHA256SUMS"].decode().splitlines())}
    assert hashes == {k: sha(v) for k, v in data.items() if k != "SHA256SUMS"}
    assert sha(data["refill/panels.json"]) == REFILL_SHA
    checks = json.loads(data["refill/panels.json"])["checks"]
    for prefix, pins in [("", json.loads(data["freeze.json"])["code"]),
                         ("refill/", checks["implementation"])]:
        for k, v in pins.items():
            assert sha(data[prefix+k]) == v
    assert sha(data["refill/correct_loo.py"]) == checks["loo_correction"]
    return data


def cost(x, w):
    assert 0 <= x["single"] <= x["short"] <= w-x["long"]-x["normal"]
    e, n = x["empty"], x["normal"]
    assert 0 <= e <= n <= w and n+4*e <= x["normal5"] <= 4*w+e


def geometry(x, base):
    w = x["sent"]
    cost(x, w)
    assert x["active"] <= w <= 2*x["active"] <= 2*base["files"]
    assert x["long"] <= base["long"]
    for letter in "si":
        metric = EVENTS[letter]
        assert x[metric] <= x["cap_"+letter] <= min(w, x["touch_"+letter])
        assert x["touch_"+letter] <= base[metric]
    for name, total in (("files_i", "single"), ("files_s", "short"), ("files_fp", "normal")):
        assert x[name] <= x[total] <= 2*x[name] <= 2*x["active"]


def comparison(x, ref, diff, style="short"):
    for code, key in EVENTS.items():
        if style == "short":
            plus, minus = diff["plus_"+key], diff["minus_"+key]
        else:
            minus = diff["lost_"+code]
            plus = diff.get("gain_"+code, x[key]-ref[key]+minus)
        assert 0 <= minus <= ref[key] and 0 <= plus <= x[key]
        assert x[key]-ref[key] == plus-minus


def matched(x, test):
    n1 = 2*x["active"]-x["sent"]
    assert test["n"] == 2**n1 and test["mean"]["sent"] == x["sent"]
    assert 0 <= test["informative_files"] <= n1
    assert 1 <= test["as_good"] <= test["n"]


def check_refill(p, z, orig):
    files = z["base"]["files"]
    primary = z["totals"]
    assert len(primary) == 37 and len(z["loo"]) == (37 if p in "AB" else 0)
    assert z["read"]["points"] == orig["base"]["n"]
    for key, v in z["base"].items():
        assert orig["base"]["covered" if key == "in_frame" else key] == v
    for k in (1, 2):
        for metric in (*EVENTS.values(), *COST):
            assert primary[f"EDGE{k}"][metric] == orig["arms"][f"EDGE/ALL/{k}"][metric]
    for name, x in primary.items():
        w = x["w"]
        cost(x, w)
        assert x["positions"] == 5*w
        for field, prefix, maximum in (("w", "w", 2), ("normal", "normal", 2),
                                       ("empty", "empty", 2), ("normal5", "n5_", 10)):
            counts = [x[f"{prefix}{i}_files"] for i in range(maximum+1)]
            assert sum(counts) == files and sum(i*n for i, n in enumerate(counts)) == x[field]
        assert x["subset_count"] == files+x["w1_files"]  # sum, not joint support!
        if name not in z["location"]:
            assert z["subset_mean"][name]["w"] == w
            assert z["random200"][name]["w"]["equal"] == 200
            for metric, test in z["random200"][name].items():
                assert 0 <= test["below"]+test["equal"] <= 200
                assert sorted(test["q05_q50_q95"]) == test["q05_q50_q95"]
        for kind in ("prefix", "fixed", "location"):
            if kind == "location" and name not in z[kind]:
                continue
            delta = z[kind][name]
            prefix = kind == "prefix"
            if prefix:
                baseline = None
                if files in (x["w0_files"], x["w1_files"], x["w2_files"]):
                    baseline = primary[("D", "EDGE1", "EDGE2")[w//files]]
                assert delta["delta_w"] == delta["delta_positions"] == 0
            else:
                baseline = primary["EDGE2" if kind == "fixed" else name.rsplit("_", 1)[0]]
            for field in (*EVENTS.values(), *COST, "w", "positions"):
                if field in EVENTS.values():
                    diff = delta["gain_"+field]-delta["loss_"+field]
                    assert 0 <= delta["gain_"+field] <= x[field]
                else:
                    diff = delta["delta_"+field]
                    assert 0 <= delta["up_"+field] <= files
                if baseline is not None:
                    assert x[field]-diff == baseline[field], (p, name, field, kind)
        if p in "AB":
            loo = z["loo"][name]
            assert loo["groups"] == files == 10
            for field, arr in loo.items():
                if field == "groups":
                    continue
                d = z["prefix"][name]
                total = d["gain_"+field]-d["loss_"+field] if field in EVENTS.values() else d[field]
                assert len(arr) == files and sorted(arr) == arr and sum(arr) == (files-1)*total
                if name == "T1_REFILL2" and field == "short":
                    assert sorted(total-v for v in arr) == ([0]*10 if p == "A" else [-1]*2+[0]*8)


def check_csv(data, refill):
    rows = list(csv.DictReader(io.StringIO(data["refill/comparison.csv"].decode())))
    assert len(rows) == len({(r["panel"], r["arm"]) for r in rows}) == 52
    for row in rows:
        p, name = row.pop("panel"), row.pop("arm")
        z = refill["panels"][p]
        x = z["totals"][name]
        values = dict(x, files=z["base"]["files"])
        for kind in ("prefix", "fixed"):
            values.update({kind+"_"+j: n for j, n in z[kind][name].items()})
        d = z["prefix"][name]
        for j in (*EVENTS.values(), *COST):
            values["matched_prefix_"+j] = x[j] - (
                d["gain_"+j]-d["loss_"+j] if j in EVENTS.values() else d["delta_"+j])
            values["subset_mean_"+j] = z["subset_mean"][name][j]
            values["random_mean_"+j] = z["random200"][name][j]["mean"]
        for j, val in row.items():
            assert abs(values[j]-float(val)) < 1e-8, (p, name, j)


def flex(u, b, arms, base):
    edge, mem = arms[EDGE], arms[MEM]
    assert len(u["arms"]) == len(b["arms"]) == 27
    assert u["arms"]["E_ONLY"] == edge and u["arms"]["M_ONLY"] == mem
    h, g = u["oracle"], b["oracle"]
    for k in "si":
        j = EVENTS[k]
        assert h["common_"+k]+h["union_"+k] == edge[j]+mem[j]
        assert max(edge[j], mem[j]) <= h["two_"+k] <= h["union_"+k]
    assert edge["short"] <= h["keep_e_s"] <= h["cost_long_s"] <= h["two_s"] == g["fixed"]
    assert edge["short"] <= g["keep"] <= g["cost"] <= g["free"] <= h["union_s"]
    assert g["fixed"] <= g["free"] and h["two_i"] <= g["single"] <= h["union_i"]
    for pool in (u, b):
        for name, x in pool["arms"].items():
            assert x["sent"] == 2*base["files"]
            if pool is u:
                geometry(x, base)
                comparison(x, edge, pool["vs_edge"][name], "abbr")
                assert x["short"] <= h["two_s"] and x["single"] <= h["two_i"]
            else:
                cost(x, x["sent"])
                comparison(x, edge, x, "abbr")
                assert x["short"] <= g["free"] and x["single"] <= g["single"]
                assert sum(x[f"quota{i}"] for i in range(5)) == base["files"]
                assert sum(i*x[f"quota{i}"] for i in range(5)) == x["sent"]
                if not x["up"] and not x["lost_l"] and not x["lost_s"]:
                    assert x["short"] <= g["keep"]
        for key, value in pool["random_mean"].items():
            assert abs(value-mean(pool["arms"]["R"+str(j)][key] for j in range(20))) < 1e-8



def infer_histograms(r, union, budget):
    """Necessary anonymized histograms. Conditional on the published oracle values."""
    from itertools import combinations, combinations_with_replacement
    for panel in PANELS[:2]:
        arms = r["panels"][panel]["arms"]
        e, m = arms[EDGE], arms[MEM]
        h, g = union[panel]["oracle"], budget[panel]["oracle"]
        robust = budget[panel]["arms"]["ROBUST"]
        assert h["union_s"] == g["free"] and e["short"] == g["fixed"]
        # All union identities simultaneously feasible -> min(2,u_i) attainable per file.
        # EDGE attains sum of these per-file maxima, hence saturates each file.
        possible = []
        slots = sorted(j for j in range(5) for _ in range(robust[f"quota{j}"]))
        for hist in combinations_with_replacement(range(1, 5), e["files_s"]):
            if sum(hist) != h["union_s"] or sum(min(j, 2) for j in hist) != e["short"]:
                continue
            if robust["short"] == sum(hist) and any(x > y for x, y in
                    zip(hist, slots[-len(hist):])):
                continue
            possible.append(hist)
        if panel == PANELS[0]:
            assert possible == [(1, 2, 2, 2, 3, 3)]
        else:
            assert possible == [(3, 4, 4, 4, 4)]
            assert e["files_s"] == m["files_s"] == robust["files_s"] == 5
            assert e["short"] == m["short"] == 10
            assert e["normal"] == m["normal"] == 10
            assert robust["short"]+robust["normal"] == 20 and robust["up"] == 0
            # Five productive files have only positive candidates. The other five
            # have only normals (both pools exhaust the budgets). No cost increase.
            feasible = set()
            for ix in combinations(range(10), 5):
                active = tuple(slots[i] for i in ix)
                donors = tuple(slots[i] for i in range(10) if i not in ix)
                if min(active) and max(donors) <= 2 and sum(active) == robust["short"]:
                    feasible.add((active, donors))
            assert feasible == {((1, 3, 3, 3, 4), (0, 1, 1, 2, 2))}
            active, donors = next(iter(feasible))
            assert sum(max(0, 2-n) for n in active) == robust["lost_s"] == robust["lost_i"] == 1
            assert sum(max(0, n-2) for n in active) == robust["gain_s"] == 5
            print("SINGLE10-B productive quotas", active, "others", donors)
        print(panel, "union per productive file, sorted", possible[0])


def audit(path):
    data = archive(path)
    r, f, union, budget, attr, batch, old, refill = [
        json.loads(data[k+".json"]) for k in ("report", "follow_report", "union_report",
        "budget_report", "attr_report", "batch_report", "audit", "refill/panels")]
    after = refill["checks"]
    assert after["replicates"] == 200 and after["replay"] == [52, 52]
    assert after["old_hits"] is after["K"] is None and after["old_deletions"] == 0
    assert set(r["panels"]) == set(PANELS)
    assert sum(z["read"]["W60"] for z in refill["panels"].values()) == r["cost"]["views"]
    assert f["real_distinct"] == f["replayed"] == 20 and f["paired"] == 16
    for name, four in r["paired"].items():
        assert sum(four.values()) == 16
        for panel in PANELS[2:]:
            assert four["both"]+four["only_"+panel.lower()] == r["panels"][panel]["arms"][name]["active"]
    previous = (HERE.parent/"night03/results/prefix_check.csv").read_bytes()
    assert sha(previous) == "a0b9a2f5dbdf9ac622588fcd975b9f1f22d01bf366a1d07328b7231e7dd3165d"
    for p, panel in zip("ABCD", PANELS):
        z, more = r["panels"][panel], f["panels"][panel]
        base, arms = z["base"], z["arms"]
        edge = arms[EDGE]
        assert base["short"]+base["long"]+base["covered"] == base["events"]
        assert base["single"] <= base["short"] and edge["long"] == 0
        assert len(arms) == 72 and len(more["arms"]) == 26 and len(z["contrasts"]) == 144
        for x in [*arms.values(), *more["arms"].values()]:
            geometry(x, base)
        for key, d in z["contrasts"].items():
            left, right = key.split(" vs ")
            comparison(arms[left], arms[right], d)
        for report in (z, more):
            for key, test in report["matched"].items():
                matched((arms | more["arms"])[key], test)
        for name, bound in more["bounds"].items():
            x = (arms | more["arms"])[name]
            assert x["sent"] == bound["sent_cap"]
            total = min(x["sent"], edge["short"])
            assert x["short"] <= bound["max_short_per_file"] <= total
            assert bound["keep_long_feasible"]
            assert bound["max_short_total"] == bound["max_short_total_keep_long"] == total
            assert bound["min_sent_keep_all"] == edge["short"] and bound["min_normal_keep_all"] == 0
            assert bound["min_normal5_keep_all"] == edge["normal5"]-5*edge["empty"]
        for method in ("EDGE", "MEM", "AGREE", "L4", "RAW", "DENSE", "HALF", "SHIFT"):
            x = arms[method+"/ALL/2"]
            for alt in (more["arms"][method+"/FIVE"], arms[method+"/CENTER/2"]):
                for key in ("sent", "empty", "normal5", "touch_i", "touch_s", "cap_i", "cap_s"):
                    assert x[key] == alt[key]
        if panel in old:
            audit_old = old[panel]
            assert audit_old["totals"]["checks"] == len(arms)*base["files"]
            baseline_normals = set()
            for name, x in arms.items():
                d = audit_old["contrasts"][name]
                assert d["K"] == audit_old["totals"]["old_K"]+x["sent"]
                assert d["added_normal"] == x["normal"]
                baseline_normals.add(d["normal"]-x["normal"])
                for j, field in EVENTS.items():
                    assert d["vs_D_"+j] >= d["outside_"+j] == x[field]
            assert len(baseline_normals) == 1
            for row in csv.DictReader(io.StringIO(previous.decode())):
                if row["panel"] == panel and row["arm"] == "EDGE/EDGE" and row["cap"] in ("1", "2"):
                    x = arms["EDGE/ALL/"+row["cap"]]
                    assert all(x[j] == int(row[j]) for j in (*COST, *EVENTS.values()))
            for name, x in attr[panel].items():
                assert x["sent"] == 20 and x["short"] == edge["short"]+x["gain_s"]-x["lost_s"]
                if name in ("BASE", "NEURAL"):
                    y = budget[panel]["arms"]["BASE" if name == "BASE" else "ROBUST"]
                    assert all(x[j] == y[j] for j in x.keys() & y.keys())
        flex(union[panel], budget[panel], arms, base)
        oracle = union[panel]["oracle"]
        d = z["contrasts"][MEM+" vs "+EDGE]
        for letter in "is":
            field = EVENTS[letter]
            assert oracle["common_"+letter] == edge[field]-d["minus_"+field]
        check_refill(p, refill["panels"][p], z)
        print(panel, "uncovered", base["short"], base["single"], base["long"],
              "intersection/union", oracle["common_s"], oracle["union_s"],
              "fixed/flex", oracle["two_s"], budget[panel]["oracle"]["free"])
    infer_histograms(r, union, budget)
    check_csv(data, refill)
    for key, n in batch["original"].items():
        assert n == sum(r["panels"][p]["arms"][EDGE][key] for p in PANELS[:2])
    for result in batch["results"].values():
        one, splits = result["one_batch"], result["splits"]
        for row in (one, {k: v["mean"] for k, v in splits.items()}):
            assert row["sent"] == 40
            assert abs(row["short"]-21-row["gain_s"]+row["lost_s"]) < 1e-8
        for stat in splits.values():
            assert stat["min"] <= stat["mean"] <= stat["max"]
        if splits["lost_s"]["min"] > 0:
            assert result["zero_loss"] == 0
    print("OK: 63 files, 4 panels, geometry and cost bounds, contrasts, REFILL and corrected LOO")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    audit(Path(sys.argv[1]))
