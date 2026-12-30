"""NIGHT25. Use only immutable public aggregates, no model or participant data."""
import argparse
import csv
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HASHES = {
    "results": "a8fea91af8d51b4ed73e851ab1df519fd4c7b8b7767c5d5bc6fd4c72aa9f6634",
    "image_y": "66942e55fa4b0cb9cf7b8565a8099d0061ee8504194f76909f7d2f25bf9ecfc1",
    "y_review": "a05f4f1c1c2ad3118ef0a9866f1b199cc6c1858ee0406702e569bf6625b59c2b",
    "image_ac": "5c60c3524ea93714df10cfeea4371d8364d9cda59a68b2b0a9f32efa8404124c",
}
MAIN = ("CACHE5", "REVIEW5", "BRIDGE5")
CELLS = ("Bi/0.1", "Bi/points", "CAP240/0.1", "CAP240/points")
TYPES = ("single", "short2", "long")
MODES = ("half", "floor", "ceil", "late_floor", "late_ceil", "double")
METRICS = ("mean", "AP", "standard_f1")


def require(condition, *details):
    if not condition:
        raise ValueError(details)


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float),
                               rtol=0, atol=1e-10, equal_nan=False)


def read(root, name):
    stem = f"night25_{name}_v1"
    path = root / (stem + ".zip")
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    require(h == HASHES[name] == Path(str(path) + ".sha256").read_text().split()[0], name)
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(set(names)) == len(names) and archive.testzip() is None, stem)
        files = {s.removeprefix(stem + "/"): archive.read(s) for s in names}
    for line in files["SHA256SUMS"].decode().splitlines():
        digest, file = line.split(maxsplit=1)
        require(hashlib.sha256(files[file]).hexdigest() == digest, file)
    return files if name == "results" else json.loads(files["results.json"])


def table(files, name, *keys, panel="All870", **criteria):
    index = {}
    for r in csv.DictReader(io.StringIO(files[name + ".csv"].decode())):
        if panel and panel != r["panel"]:
            continue
        if all(r[k] == v for k, v in criteria.items()):
            key = tuple(r[k] for k in keys)
            require(key not in index, name, key)
            index[key] = r
    return index


@lru_cache(None)
def weights(m):
    return np.random.Generator(np.random.PCG64(16)).multinomial(m, [1 / m] * m, 10000)


def cluster(n, sums):
    n, sums = np.array(n, int), np.array(sums, float)
    require(sum(n) == 870 and min(n) > 0 and np.isfinite(sums).all(), n)
    w = weights(len(n))
    b = (w * sums).sum(axis=1) / (w @ n)
    mu = sums.sum() / n.sum()
    return [mu, *np.quantile(b, [.025, .975]), (1 + (abs(b - mu) >= abs(mu)).sum()) / 10001]


def fmt(values):
    return " ".join(f"{float(x):.6f}" for x in values)


def ranking(files):
    rr = table(files, "ranking", "panel", "arm", panel=None)
    r = {a: row for (p, a), row in rr.items() if p == "All870"}
    pairs = {a: row for (a,), row in table(files, "paired", "arm", base="J14").items()}
    groups = table(files, "clusters", "arm", "group")
    require((len(rr), len(r), len(pairs), len(groups)) == (4346, 82, 81, 1640), "rank size")
    replay = table(files, "replay", "arm", scope="native_recheck")
    require({a for a, in replay} == set(r) and set(pairs) == set(r) - {"J14"}, "replay arms")
    require(all(int(x["units"]) == 42 and x["mismatches"] == "0" for x in replay.values()), "replay")
    print("Recorded uncached calls:", len(replay) * 42, "max drift:", max(float(x["maximum"]) for x in replay.values()))
    group_n = [int(groups["J14", str(i)]["units"]) for i in range(20)]
    data = {}
    for a in ["J14", *sorted(pairs)]:
        rows = [groups[a, str(i)] for i in range(20)]
        require([int(x["units"]) for x in rows] == group_n, a)
        require(sum(int(x["members"]) for x in rows) == 23, a)
        data[a] = np.array([[float(x[k]) for x in rows] for k in ("score_sum", "ap_sum", "f1_sum")])
        close(data[a].sum(axis=1) / 870, [r[a][k] for k in METRICS])
        close(sum(float(x["macro_sum"]) for x in rows) / 23, r[a]["equal"])
        close(cluster(group_n, data[a][0])[:3], [r[a][k] for k in ("mean", "block_lo", "block_hi")])
        if a == "J14":
            continue
        p = pairs[a]
        dif = data[a][0] - data["J14"][0]
        close(dif, [x["diff_sum"] for x in rows])
        close(cluster(group_n, [x["diff_sum"] for x in rows])[:3],
              [p[k] for k in ("mean", "block_lo", "block_hi")])
        close((1 + int(p["exceed"])) / 10001, p["p"])
        for k in ("wins", "ties", "losses"):
            require(sum(int(x[k]) for x in rows) == int(p[k]), a, k)
    adjusted = 0
    for i, a in enumerate(sorted(MAIN, key=lambda k: float(pairs[k]["p"]))):
        adjusted = min(1, max(adjusted, (3 - i) * float(pairs[a]["p"])))
        close(adjusted, pairs[a]["holm3"])
    passed = sorted((a for a in r if float(r[a]["mean"]) > .70),
                    key=lambda a: -float(r[a]["mean"]))
    print("Native panel / All870. 82 absolute & 81 paired public intervals checked, Holm3 checked.")
    print("observed > .70:", len(passed), "absolute lower > .70:", sum(float(x["lo"]) > .70 for x in r.values()))
    print("arm VUS AP StdF1 abs_lo Full822 Distinct805 AllNoUCR AllNoYAHOO | vs J14 delta CI equal_lo omit2 top2_share Holm3")
    for a in ["J14", *MAIN, "X_960", "SUSTAIN61", "CROSS", "RES_ORDER", *passed]:
        p = pairs.get(a)
        print(a, fmt([r[a][k] for k in (*METRICS, "lo")]),
              fmt([rr[s, a]["mean"] for s in ("Full822", "Distinct805", "AllNoUCR", "AllNoYAHOO")]),
              "|" if p else "", fmt([p[k] for k in ("mean", "lo", "hi", "equal_lo", "omit2", "share")]) if p else "",
              (p["holm3"] or "-") if p else "-")
    for k in ("AP", "standard_f1"):
        print("at least J14", k, "among > .70:", [a for a in passed if float(r[a][k]) >= float(r["J14"][k])])
    print("Exploratory 20-public-group paired differences, mean [lo hi] for VUS, AP, StdF1")
    for a, b in [("RES", "J14"), ("RES", "RES_BARE"), ("RES", "RES_ORDER"),
                 ("RES_ORDER", "J14"), ("RES_ORDER", "CROSS"), ("HALF_SET", "J14"),
                 ("CROSS", "J14"), ("SUSTAIN61", "X_960"), ("CROSS", "W_SHUFFLE"),
                 ("RMS", "RMS_SHIFT"), ("RX", "RX_SHIFT"), ("MORPH", "MORPH_SHIFT"),
                 ("SUSTAIN_UP", "J14"), ("SUSTAIN_DOWN", "J14"), ("REVIEW5", "CACHE5")]:
        print(a, b, " | ".join(fmt(cluster(group_n, d)[:3]) for d in data[a] - data[b]))
    print("VUS delta by panel, relative to J14")
    panels = ("All_single", "All_long", "All_mixed", "All_short", "All_960absent", "All_960valid", "UCR152")
    print(" ".join(p + "/" + rr[p, "J14"]["units"] for p in panels))
    for a in [*MAIN, "CROSS", "RES", "RES_ORDER", "HALF_SET", "RMS", "RX", "MORPH"]:
        print(a, fmt([float(rr[p, a]["mean"]) - float(rr[p, "J14"]["mean"]) for p in panels]))
    return r, passed


def events(files, passed, y, nat):
    ev = table(files, "events", "arm", "scope", "size")
    top = table(files, "top", "arm", "scope")
    lng = table(files, "long", "arm", "scope")
    require(len(ev) == 79 * 6 * 5 and len(top) == len(lng) == 79 * 6, "events")
    for (a, s, t), row in ev.items():
        old = ev["J14", s, t]
        require(int(row["kept"]) + int(row["gain"]) == int(row["hit"])
                and int(row["kept"]) + int(row["lost"]) == int(old["hit"])
                and row["total"] == old["total"], a, s, t)
    for (a, s), row in lng.items():
        x = top[a, s]
        require(int(x["positive"]) + int(x["normal"]) == int(top["J14", s]["budget"])
                and int(row["points"]) - int(lng["J14", s]["points"])
                == int(row["gain_points"]) - int(row["lost_points"]), a, s)
    print("1% early floor then ceil: single, 2-60, long (gain/lost), long coverage declines, normal delta")
    for a in [*MAIN, "CROSS", "RES_ORDER", *passed]:
        for s in ("floor", "ceil"):
            print(a, s, *(ev[a, s, t]["gain"] + "/" + ev[a, s, t]["lost"] for t in TYPES),
                  lng[a, s]["decline"], int(top[a, s]["normal"]) - int(top["J14", s]["normal"]))
    print("J14 budget, exact/near1/near2, 2-60, long, long mean coverage; Y gain/lost & changes")
    require(y["events"]["VERT"] == y["events"]["VERT_COUNT"], "Y events")
    for s in MODES:
        d = y["events"]["VERT"][s]
        prev = lng["J14", s]
        j = top["J14", s]
        for i, t in enumerate(TYPES):
            require(d["kept"][i] + d["lost"][i] == int(ev["J14", s, t]["hit"])
                    and d["kept"][i] + d["gain"][i] == d["hit"][i], t, s)
        delta = np.subtract(d["entered"], d["left"])
        require(sum(delta) == 0 and d["k"] == int(j["budget"])
                and d["positive"] == int(j["positive"]) - delta[0]
                and d["long_points"] == int(prev["points"]) + delta[2]
                and delta[2] == d["long_gain"] - d["long_loss"], s)
        for a in nat["arms"]:
            yt = nat["arms"][a]["top"][s]
            require(yt["positive"] == d["positive"] and yt["budget"] == d["k"]
                    and yt["entered"] == sum(d["entered"]) == yt["left"], a, s)
        print(s, j["budget"], *(ev["J14", s, t]["hit"] for t in ("single", "near1", "near2", "short2", "long")),
              fmt([prev["mean_coverage"]]), "|", d["gain"], d["lost"], "delta normal/short/long", *delta,
              "coverage", fmt([d["coverage"] / int(prev["events"])]), "declines", d["long_decline"],
              "interior", d["interior"], "dense", d["dense"])


def alerts(files, y, nat, z):
    totals = table(files, "alarm", "arm", "scope", kind="totals", base="absolute")
    changes = table(files, "alarm", "arm", "scope", kind="gain_loss", base="M2")
    fs = table(files, "f1", "arm", "scope", "metric", base="M2")
    fg = table(files, "f1", "arm", "scope", "group", base="absolute")
    require(len(totals) == 23 * 6, "alarm grid")
    for (a, s), row in totals.items():
        groups = [fg[a, s, str(i)] for i in range(20)]
        for k in ("normal", "points", "edges", "empty", "missed", "tp11", "boxes"):
            require(sum(int(x[k]) for x in groups) == int(row[k]), k)
        for k in ("author", "one", "point"):
            close(sum(float(x[k + "_sum"]) for x in groups) / 23, row[k])
            close(float(row[k]) - float(totals["M2", s][k]), fs[a, s, k]["mean"])
        if a == "M2":
            for k, val in y["alarm"][a][s].items():
                close(val, row[k])
        if s.endswith("/points"):
            require(row["points"] == totals["M2", s]["points"] and int(row["same_points"]) == 870, a, s)
    print("M2: boxes, points, single touch/smooth/near2, long touch/full, author, 1:1, point")
    for s in CELLS[::2]:
        print(s, *(totals["M2", s][k] for k in
                    ("boxes", "points", "single", "peak_single", "within2_single", "long", "full_long")),
              fmt([totals["M2", s][k] for k in ("author", "one", "point")]))
    print("main and diagnostic arms vs M2. author delta [lo hi], normal/empty, lost single contact/peak, long contact/decline")
    for a in (*MAIN, "J14", "CROSS", "RES", "RES_ORDER", "HALF_SET"):
        for s in CELLS:
            r = fs[a, s, "author"]
            print(a, s, fmt([r[k] for k in ("mean", "lo", "hi")]),
                  *(int(totals[a, s][k]) - int(totals["M2", s][k]) for k in ("normal", "empty")),
                  *(changes[a, s]["value_" + k] for k in ("lost_contact_single", "lost_peak_single",
                                                            "lost_contact_long", "less_long")))
    print("Y vs M2. author delta [lo hi], 1:1, point, boxes/points/normal/empty/missed/tp11, Y peak matches")
    for s, old in y["alarm"]["M2"].items():
        d = y["alarm"]["VERT"][s]
        require(d == y["alarm"]["VERT_COUNT"][s], s)
        delta = {k: v - old[k] for k, v in d.items()}
        for a in nat["arms"]:
            r = nat["arms"][a]["alarms"][s]
            close(delta["author"], r["author_delta"])
            close([d[k] for k in ("points", "normal", "empty", "boxes")],
                  [r[k] for k in ("points", "normal", "empty", "boxes")])
        print(s, fmt([delta["author"], r["lo"], r["hi"], delta["one"], delta["point"]]),
              *(delta[k] for k in ("boxes", "points", "normal", "empty", "missed", "tp11")), y["match"][s])
    g = table(files, "guard", "arm")["O",]
    for k, v in z["guard"].items():
        require(int(g[k]) == v, k)
        if k in nat["guard"]:
            require(nat["guard"][k] == v, k)
    print("locked", z["guard"], "raw loss", y["match"]["raw_loss"])
    for a in nat["arms"]:
        print(a, "any event loss by criterion, files", nat["arms"][a]["loss_files"])


def sensitivity(y, nat, z, ranks):
    for a in ("J14", *nat["arms"]):
        row = nat["panel"]["All870"][a]
        if a == "J14":
            close([ranks[a][k] for k in METRICS], [row[k] for k in METRICS])
        else:
            for key, field in zip(METRICS, ("VUS-PR", "AP", "Standard-F1")):
                stat = nat["arms"][a]["vs_J14"][field]
                close(row[key] - float(ranks["J14"][key]), stat["mean"])
                close((stat["exceed"] + 1) / 10001, stat["p"])
        close(row["mean"], y["scores"][a][1])
        print("native Y", a, fmt([row[k] for k in (*METRICS, "lo", "hi")]),
              "Full822/U350", fmt([nat["panel"][p][a]["mean"] for p in ("Full822", "U350")]))
    print("125/250/500/1000/distinct, first gate n, positive, pooled precision")
    for arm, scores in y["scores"].items():
        close([sum(scores[5:10]), sum(scores[10:])], [scores[1], scores[4]])
        n, hit = y["gates"][arm][:2]
        print(arm, fmt(scores[:5]), n, hit, fmt([hit / n]))
    public = 0
    print("Y paired 250 and all [lo hi], difference, first step 0->1, order counts")
    for pair, cells in y["pairs"].items():
        a, b = pair.split("/")
        diff = np.subtract(y["scores"][a], y["scores"][b])
        means = np.r_[diff, diff[1] - diff[4], diff[5:10] - diff[10:]]
        close(means, [c["mean"] for c in cells])
        close(sum(means[16:]), means[15])
        require(sum(y["order"][pair].values()) == 870, pair)
        for c in cells:
            if c["original"]:
                close(c["mean"], c["original"][0])
            if "public" in c:
                close(cluster(c["sizes"], c["sums"]), c["public"])
                public += 1
        print(pair, *[fmt(cells[i]["original"][:3]) if cells[i]["original"] else "-" for i in (1, 4)],
              fmt([means[15], means[17]]), y["order"][pair])
    require(public == 55, public)
    v = y["pairs"]["VERT/J14"]
    t = y["pairs"]["VERT/VERT_SPLIT"]
    print("VERT tie contrast / total delta at 250", fmt([t[1]["mean"] / v[1]["mean"]]))
    for a in nat["arms"]:
        p = y["pairs"][a + "/J14"]
        print(a, "step 0->1 share of difference", fmt([p[17]["mean"] / p[15]["mean"]]),
              "four-group difference", fmt(p[15]["public"]))
    # Only these public group totals have a shared grouping. No individual source reconstruction.
    for i in (1, 4):
        require(t[i]["sizes"] == v[i]["sizes"], i)
        residual = cluster(v[i]["sizes"], np.subtract(v[i]["sums"], t[i]["sums"]))
        close(residual[0], y["scores"]["VERT_SPLIT"][i] - y["scores"]["J14"][i])
        print("VERT_SPLIT/J14 four-group", i, fmt(residual[:3]))
    for a in ("J14", "VERT", "VERT_SPLIT"):
        close(y["scores"][a][:5], z["density"][a])
    require(z["loss"]["GAP_EQUAL"] == nat["arms"]["VERT"]["loss_files"], "Y/Z")
    for a, val in y["ac"].items():
        require(val["kept"] + val["lost"] == 806 and val["kept"] + val["rescue"] == val["total"], a)
        if a in z["joint"]["extra"]:
            require(val["rescue"] == z["joint"]["extra"][a], a)
    require(z["joint"]["original"] - y["ac"]["union"]["rescue"] == z["joint"]["remaining"], "union")
    print("AC", y["ac"]["LIST"], y["ac"]["union"], "unresolved with old arms", z["joint"]["remaining"])
    for a in ("GAP_EQUAL", "GAP", "SMOOTH", "POOL", "POOL_SHIFT", "LIST", "TAIL"):
        print(a, "loss files", z["loss"][a], "250 FAST", z["density"].get(a, [None, "-"])[1])


def diagnostics(files, y):
    synth = table(files, "synthetic", "arm", panel="Synthetic48", scope="all", mode="main")
    for (k,), row in synth.items():
        counts = [int(row[i]) for i in ("keep", "half", "full")]
        require(sum(counts) == int(row["units"]) == 288, k)
        close((counts[1] + 2 * counts[2]) / 288, row["average"])
        print("G25S", k, *counts)
    u = table(files, "upper", "scope", arm="J14")
    require(u["Q5",]["exact"] == "0", "U25 package state")
    print("J14 label-only FAST (pending native)", *(s[0] + "=" + fmt([r["upper"]]) for s, r in u.items() if r["upper"]))
    for (a,), row in table(files, "oracle_sources", "source", arm="J14", scope="Q5").items():
        if a in ("UCR", "TOP2"):
            close(float(row["upper"]) - float(row["source_delta"]) / 870, row["hold_base"])
            print("Q5", a, "hold vs remove, required fraction", fmt([row[k] for k in ("hold_base", "remove", "required_fraction")]))
    rv = y["review"]
    n, tied, up, down = rv["pairs"]
    require(tied + up + down == n, "pairs")
    close((tied / 2 + up) / n, rv["pair_auc"])
    print("review pairs", rv["pairs"], "pair/file AUC", fmt([rv["pair_auc"], rv["file_auc"]]))
    true = sum(np.array(x["counts"]) for k, x in rv["types"].items() if k != "empty")
    empty = rv["types"]["empty"]["counts"]
    print("review hold/half/full, true", *true, "empty", *empty)
    actions = table(files, "actions", "arm", scope="sealed_contact")
    for prefix, counts in (("true", true), ("empty", empty)):
        close([actions["REVIEW5",][prefix + str(j)] for j in range(3)], counts)
    for name, d in rv["types"].items():
        print(name, *d["counts"], "single undo sum", d["undo_sum"])
    rep = table(files, "repair", "arm", "fill_level", "undo_true", "fill_missed", scope="FACTORIAL")
    for a in MAIN:
        for level in ("1", "2"):
            rows = [rep[a, level, i, j] for i, j in ("00", "01", "10", "11")]
            f = [float(r["vus_pr"]) for r in rows]
            close((f[3] - f[2] - f[1] + f[0]) * 870, rows[0]["interaction_sum"])
            if a == "REVIEW5":
                close([sum(true[1:]), sum(empty[1:])], [rows[0]["true_rejected"], rows[0]["empty_rejected"]])
            print("label-only FAST, actual/fill/undo/both", a, level, fmt(f))
    grid = table(files, "risk", "level", "p", "q", scope="Q5_INDEPENDENT")
    for p in ("0.75", "1"):
        print("full, independent p", p, "q=0/.001/.005/.01/.02/.05/.1",
              fmt([grid["2", p, q]["vus_pr"] for q in ("0", "0.001", "0.005", "0.01", "0.02", "0.05", "0.1")]))
    for (a, s), row in table(files, "exchange", "arm", "scope").items():
        print("A25 supply, tried, paid, normal delta, edges +/-", a, s,
              *(row[k] or "-" for k in ("action2", "tried", "paid", "normal_delta", "edge_gain", "edge_loss")))



def partitions(files):
    """Post hoc file-weighted scores only. Never join source ids across panels."""
    valid, absent = "All_960valid", "All_960absent"
    rr = table(files, "ranking", "panel", "arm", panel=None)
    pp = table(files, "paired", "panel", "arm", panel=None, base="J14")

    def avg(a, p):
        return np.array([rr[p, a][k] for k in METRICS], dtype=float)

    def size(p):
        return int(rr[p, "J14"]["units"])

    def mass(a, p):
        return size(p) * (avg(a, p) - avg("J14", p))

    require((size(valid), size(absent)) == (573, 297), "support counts")
    split = ("All_long", "All_short", "All_mixed")
    print("Sums of paired VUS differences: total | long short mixed | UCR YAHOO (separate decomposition)")
    for (p, a) in rr:
        if p != "All870":
            continue
        for panels in ((valid, absent), split):
            require(sum(size(s) for s in panels) == 870, panels)
            for s in panels:
                require(int(rr[s, a]["units"]) == size(s) and rr[s, a]["missing"] == "0", a, s)
            close(sum(size(s) * avg(a, s) for s in panels), 870 * avg(a, p))
        if a in (*MAIN, "CROSS", "RES", "RES_ORDER", "HALF_SET", "RX", "RMS", "MORPH"):
            tot = mass(a, p)[0]
            print(a, fmt([tot]), "|", fmt([mass(a, s)[0] for s in split]), "|",
                  fmt([tot - mass(a, s)[0] for s in ("AllNoUCR", "AllNoYAHOO")]))
    print("Original support panel: arm, panel, units, sources, VUS AP StdF1")
    for a in ("J14", "HALF_SET", "HALF_WIDE", "RX", "RMS", "MORPH"):
        for p in (valid, absent):
            print(a, p, size(p), rr[p, a]["sources"], fmt(avg(a, p)))
    print("Paired vs J14: VUS delta [lo hi], AP & StdF1 delta, source W/L/T")
    for a in ("HALF_SET", "HALF_WIDE", "RX", "RX_SHIFT", "RMS", "MORPH"):
        for p in (valid, absent):
            d = pp[p, a]
            close(d["mean"], mass(a, p)[0] / size(p))
            print(a, p, fmt([d[k] for k in ("mean", "lo", "hi")]), fmt(mass(a, p)[1:] / size(p)),
                  *(d["source_" + k] for k in ("wins", "losses", "ties")))
    print("Post hoc W960 availability routing, arithmetic only. Valid / absent, VUS AP StdF1 | file W/T/L vs J14")
    for a in ("CROSS", "RES", "RES_ORDER", "HALF_SET", "HALF_WIDE"):
        for b in ("MORPH", "RMS", "RX", "RMS_SHIFT", "RX_SHIFT"):
            score = (size(valid) * avg(a, valid) + size(absent) * avg(b, absent)) / 870
            counts = [int(pp[valid, a][k]) + int(pp[absent, b][k]) for k in ("wins", "ties", "losses")]
            require(sum(counts) == 870, a, b)
            print(a, b, fmt(score), "|", *counts)
            if a == "HALF_SET" and b == "RX":
                print("post hoc delta vs J14", fmt(score - avg("J14", "All870")))
    print("RX/RMS/MORPH whole-arm 1% floor: single/short2/long (gain/lost), long coverage decline")
    ev = table(files, "events", "arm", "size", scope="floor")
    lg = table(files, "long", "arm", scope="floor")
    for a in ("RX", "RMS", "MORPH", "RX_SHIFT", "RMS_SHIFT", "MORPH_SHIFT"):
        print(a, *(ev[a, t]["gain"] + "/" + ev[a, t]["lost"] for t in TYPES), lg[a,]["decline"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="four original NIGHT25 ZIPs and their .sha256 sidecars")
    root = parser.parse_args().folder
    files, nat, y, z = (read(root, k) for k in ("results", "image_y", "y_review", "image_ac"))
    ranks, passed = ranking(files)
    events(files, passed, y, nat)
    alerts(files, y, nat, z)
    sensitivity(y, nat, z, ranks)
    diagnostics(files, y)
    partitions(files)
    print("PASS: public-aggregate consistency, not a native replay or model acceptance.")


if __name__ == "__main__":
    main()
