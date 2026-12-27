"""Independent standard-library audits of public aggregates only. No upstream code execution."""
import base64
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
REV = ("b8c7002c4f46212f9f32d7298298bebbd86fef10", "5f08140dec1a1bbf599851b53dac8a21d61b4d38")
KEYS = ("short", "long", "single")
BASIC = ("sent", "normal", "empty", "normal5", "extension", "repeat")+KEYS


def read(folder, download=False):
    data = {}
    for name, pins in json.loads((HERE/"PUBLIC.json").read_text()).items():
        file = folder/name
        if download and not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            url = "repos/kuo1234/time-series-research-discovery/git/blobs/"+pins["git_blob"]
            blob = json.loads(subprocess.check_output(["gh", "api", url]))
            f = base64.b64decode(blob["content"])
            assert hashlib.sha256(f).hexdigest() == pins["sha256"]
            file.write_bytes(f)
        f = file.read_bytes()
        assert hashlib.sha1(b"blob "+str(len(f)).encode()+b"\0"+f).hexdigest() == pins["git_blob"]
        assert hashlib.sha256(f).hexdigest() == pins["sha256"]
        data[name] = json.loads(f)
    return data


def same(a, b):
    for k in BASIC:
        assert a[k] == b[k], (k, a[k], b[k])


def balance(x):
    w = x["sent"]
    assert sum(x[k] for k in ("short", "long", "extension", "repeat", "normal")) == w
    assert 0 <= x["single"] <= x["short"]
    assert 0 <= x["empty"] <= x["normal"] <= w
    assert x["normal"] <= x["normal5"] <= 4*w+x["empty"]


def compare(a, b, prefix="", suffix=""):
    for k in KEYS:
        gain, loss = a[prefix+"gain_"+k+suffix], a[prefix+"lost_"+k+suffix]
        assert 0 <= gain <= a[prefix+k] and 0 <= loss <= b[prefix+k]
        assert a[prefix+k]-gain == b[prefix+k]-loss


def history(data):
    n5, n6, n7, n8 = [data[f"night0{k}/summary.json"] for k in range(5, 9)]
    extra = data["night05/extra.json"]
    for panel, arms in n5["panels"].items():
        base = arms["EDGE2"]
        n = base["sent"]//2
        assert extra[panel]["minimum"] == [{"2": n}]*4
        same(base, arms["SAFE"])
        for key, x in arms.items():
            balance(x)
            compare(x, base)
            assert x["sent"] == 2*n
        for key, x in extra[panel]["rows"].items():
            balance(x)
            compare(x, base)
            assert not x["lost_all"] and not x["removed"]
            assert x["sent"] == 2*n+(int(key[-1]) if key != "EDGE2" else 0)
    assert n5["stress"]["FREE"]["retain"] == 0
    for stage, ctrl in [(n6, "CAL"), (n7, "FUSE")]:
        assert len(stage["tables"]) == 12
        for key, arms in stage["tables"].items():
            n = arms["BASE"]["sent"]//2
            cap = min(n, 20)*int(key[-1])//5
            for name, x in arms.items():
                balance(x)
                assert x["sent"] == 2*n+x["extra"] and x["clean_extra"] <= x["extra"] <= cap
                for ref in ("RAW", ctrl):
                    compare(x, arms[ref], suffix="_"+ref)
                if stage is n7 and name != "BASE":
                    assert x["extra"] == cap
            if stage is n6:
                assert arms["G_CAL"]["extra"] == arms["TRUNC"]["extra"]
        for modes in stage["stress"].values():
            for x in modes.values():
                assert x["low"] <= x["avg"] <= x["high"]
                assert x["wins"]+x["losses"]+x["ties"] == 100
    for k in n6["tables"]:
        for arm in ("BASE", "RAW"):
            same(n6["tables"][k][arm], n7["tables"][k][arm])
    for j in (1, 2):
        same(extra["MIXED20"]["rows"][f"FOUR{4*j}"], n6["tables"][f"REAL:{j}"]["RAW"])
    same(n7["tables"]["REAL:2"]["RAW"], n8["tables"]["OLD20"]["arms"]["RAW"])
    for dist in data["night06/reserve.json"]["stress"].values():
        assert sum(dist.values()) == 100
    diag = data["night06/diagnostic.json"]
    arm = n6["tables"]["REAL:2"]
    assert diag["union_short"] == arm["RAW"]["short"]+arm["CAL"]["gain_short_RAW"]
    split = data["night07/splits.json"]
    splits = math.comb(20, 10)//2
    for name, s in split.items():
        for k in KEYS:
            d = s[k]
            assert sum(d["hist"].values()) == splits
            assert sum(int(j)*v for j, v in d["hist"].items()) == d["total"]
            assert d["wins"]+d["losses"] <= splits
            assert d["gained"] >= d["wins"] and d["dropped"] >= d["losses"]
    for panel, table in n8["tables"].items():
        n = table["den"]["files"]
        arms = table["arms"]
        for name, x in arms.items():
            balance(x)
            slots = (0 if name == "BASE" else 2*n//5)
            if name in ("EXTRA", "MORE_RAW"):
                slots += slots//4
            assert x["sent"] == 2*n+slots
            if name in ("EXTRA", "MORE_RAW", "SAFE"):
                assert x["lost_long"] == x["lost_touched_long"] == 0
            compare(x, arms["RAW"])
        if panel in data["night08/attribution.json"]["rows"]:
            z = data["night08/attribution.json"]["rows"][panel]
            for k in KEYS:
                assert (z["added_branch_"+k]+z["added_filler_"+k]-z["displaced_"+k]
                        == arms["L_RAW"][k]-arms["RAW"][k])
                assert z["extra_gain_"+k]-z["extra_loss_"+k] == arms["EXTRA"][k]-arms["MORE_RAW"][k]
    for g, z in data["night08/audit.json"].items():
        z = {**dict.fromkeys(("base", "legal", "uncovered", "cache", "deep", "edge", "both", "union"), 0), **z}
        assert z["base"]+z["legal"] <= z["uncovered"]
        assert max(z["edge"], z["deep"]) <= z["both"] <= z["edge"]+z["deep"]
        assert max(z["both"],z["cache"]) <= z["union"] <= z["uncovered"]-z["base"] and z["deep"] <= z["legal"]
    for z in n8["stress"].values():
        for k in KEYS:
            assert math.isclose(z[k]-z["gain_"+k]+z["lost_"+k], n8["stress"]["RAW"][k])
        assert z["dropped_long"] <= round(100*z["lost_long"])
    print("NIGHT05–08 cost and cross-stage identities OK; balanced splits", splits)
    return n8


def current(data, n8):
    summary = data["night09/summary.json"]
    panels = summary["panels"]
    matched = data["night09/matched.json"]
    assert summary["baseline_error"] == 0
    real = panels["REAL30"]
    groups = [panels[x] for x in ("MIX10-C", "SINGLE10-B", "LONG10")]
    for tag, panel in panels.items():
        arms, ranks, info = panel["events"], panel["rank"], panel["chars"]
        assert not info["base_disagree"] and len(arms) == 32
        assert len({arms["full_"+k]["long_slots"] for k in ("A2","A3","A4")}) == 1
        for name, x in arms.items():
            balance(x)
            assert x["active"] <= x["files"] == info["files"]
            assert x["sent"] <= x["active"]*x["max_sent"]
            ref = ("A1" if name.startswith(("A1", "add_", "cap_")) else
                   "full_A2" if name.startswith("mask_") else "A0")
            for pre in ("", "all_"):
                compare(x, arms[ref], pre)
            assert x["all_long"]+x["all_short"] == x["long"]+x["short"]+x["extension"]
            if name.startswith("merged_"):
                inc = arms["add_"+name[7:]]
                for k in ("sent", "normal", "normal5", "empty"):
                    assert x[k] == arms["A0"][k]+inc[k]
                for k in KEYS:
                    assert not x["all_lost_"+k] and x[k] == inc[k]
            if name.startswith("cap_"):
                assert x["sent"] <= min(arms["A1"]["sent"], arms["add_"+name[4:]]["sent"])
        for q in ranks.values():
            assert q["empty"] <= q["alarms"] and q["normal"] <= info["length"]-info["positives"]
            for k in KEYS:
                assert q["covered_"+k]-ranks["M2"]["covered_"+k] == q["gain_"+k]-q["lost_"+k]
            if not q["valid"]:
                assert tag == "CLEAN" and "ap" not in q and "vus" not in q
        if tag in matched:
            z = matched[tag]
            assert z["M2"]["points"] == z["PTS"]["points"]
            assert z["M2"]["normal"] == z["FP"]["normal"]
            for arm in ("M2", "C3", "PTS", "FP"):
                a = z[arm]
                assert a["normal"] <= a["points"] <= a["normal"]+info["positives"]
                for k in KEYS:
                    assert a["covered_"+k]-z["M2"]["covered_"+k] == a["gain_"+k]-a["lost_"+k]
            for arm in ("M2", "C3"):
                assert all(v == ranks[arm][k] for k, v in z[arm].items() if k != "points")
            assert z["A4"]["sent"] == z["A2"]["sent"]
            compare(z["A4"], z["A2"], "all_")
    same(real["events"]["A1"], n8["tables"]["REAL30"]["arms"]["L_RAW"])
    same(panels["CLEAN"]["events"]["A1"], n8["tables"]["CLEAN"]["arms"]["L_RAW"])
    for name, row in real["events"].items():
        for k, value in row.items():
            f = max if k == "max_sent" else sum
            assert value == f(g["events"][name][k] for g in groups)
    for arm, row in real["rank"].items():
        for k, value in row.items():
            if k in ("vus", "ap"):
                total = sum(g["rank"][arm][k]*g["rank"][arm]["valid"] for g in groups)
                assert math.isclose(value, total/row["valid"], abs_tol=1e-12)
            else:
                assert sum(g["rank"][arm][k] for g in groups) == value
    for k in ("vus", "ap"):
        delta = real["rank"]["C3"][k]-real["rank"]["M2"][k]
        assert math.isclose(delta, matched["REAL30"][k]["mean"])
        changes = [g["rank"]["C3"][k]-g["rank"]["M2"][k] for g in groups]
        print(k, "delta", delta, "share SINGLE10-B", changes[1]/sum(changes),
              "without SINGLE10-B", (changes[0]+changes[2])/2)
    assert json.loads((OUT/"repeated.json").read_text()) == data["night09/simulation.json"]
    print("NIGHT09 A/B/C; all panels, 36 simulation counts and two matched cost checks OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    dataset = read(Path(sys.argv[1]), "--download" in sys.argv)
    current(dataset, history(dataset))
