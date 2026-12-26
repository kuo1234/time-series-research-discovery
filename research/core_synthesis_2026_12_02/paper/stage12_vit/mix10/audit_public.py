"""Check MIX10/BDT01.1 public archives without executing or extracting ZIP code."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile
from geometry import require

PINS = {
    "bdt01_blind_v1.zip": "6ba13533f9f47c3462a3206365b5d72207ef3136d85eafaa2069b95790efc7f5",
    "bdt01_erratum_v1.zip": "740868a516dcbf1b4760f97df023af31f67778384e47018ec4f6e5897d825f42",
    "mix10_v1.zip": "48e136b812aae0e347ba97d722d69842b6d3935f067c33601c99f02783232b3c",
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive(folder, name):
    p = folder/name
    require(sha(p.read_bytes()) == PINS[name], "archive digest")
    require((folder/(name+".sha256")).read_text().split() == [PINS[name], name], "external digest")
    with ZipFile(p) as z:
        checks = [line.split() for line in z.read("SHA256SUMS").decode().splitlines()]
        require(len(z.namelist()) == len(set(z.namelist())) == len(checks)+1, "inventory")
        require({f for h, f in checks} == set(z.namelist())-{"SHA256SUMS"}, "missing digest")
        for h, f in checks:
            require(sha(z.read(f)) == h, "member digest")
        return {f: z.read(f) for h, f in checks}


def audit(release, original):
    old = archive(original, "bdt01_blind_v1.zip")
    new = archive(release, "bdt01_erratum_v1.zip")
    mix = archive(release, "mix10_v1.zip")
    before, after = [list(csv.DictReader(io.StringIO(d["random_controls.csv"].decode())))
                     for d in (old, new)]
    require(len(before) == len(after) == 600, "control rows")
    changed = 0
    seen = set()
    for a, b in zip(before, after, strict=True):
        key = b["panel"], b["arm"], int(b["rep"])
        require(key not in seen and 0 <= key[-1] < 100, "replicate")
        seen.add(key)
        u = ("R-MOVE", "R-POS", "R-ALT").index(b["arm"])
        expected = {"U350": [957, 960, 955], "U279": [840, 843, 839]}[b["panel"]][u]
        x, y = int(a.pop("unpermutable")), int(b.pop("unpermutable"))
        require(a == b and y == expected == int(b["strata"])-int(b["draw_units"])+int(b["fixed_units"]),
                "erratum scope or stratum count")
        changed += x != y
    require(changed == 400, "change count")
    first, second = (json.loads(mix[f]) for f in ("summary.json", "summary2.json"))
    b = first["base"]
    require([b[f] for f in ("files", "K", "short", "long", "single", "exact_s", "exact_l",
                            "dup", "normal", "budget")] == [10, 184, 138, 41, 0, 37, 28, 56, 63, 10],
            "old sample totals")
    require(second["base"]["max_drop"] == second["base"]["cap4"] == 10 and
            b["T"]-60*b["files"] == second["base"]["windows"] == 377622, "old-only certificate")
    for k, data in enumerate((first, second)):
        require(len(data["arms"]) == (34, 132)[k], "lab inventory")
        for arm, r in data["arms"].items():
            budget = 224 if arm.startswith("plus_") else 184
            prefix = ("new_", "gain_")[k]
            require(r["hit_s"] == 37+r[prefix+"s"]-r["lost_s"] and r["lost_l"] == 0 and
                    r["hit_l"] == 28+r[prefix+"l"], "event arithmetic")
            require(budget == r.get("K", 184) == r["hit_s"]+r["hit_l"]+r["normal"]+r["dup"],
                    "point arithmetic")
            if k:
                require(r["moves"] == data["arms"][arm.split(":")[0]]["moves"] <= 10,
                        "paired move count")
    for name, expected in [("GAIN", [2, 39, 28, 0, 63, 0]), ("TWO", [4, 40, 29, 0, 63, 0])]:
        row = second["arms"][name]
        require([row[k] for k in ("moves", "hit_s", "hit_l", "lost_s", "normal", "norm_up")] == expected,
                "lab results")
        require(all(second["arms"][name+":"+str(i)]["net"] == 0 for i in range(10)), "lab random")
    print("166 aggregate arms checked. 600 BDT rows, 400 changes in one field. No real-event replay.")


def parity(directory):
    """Optional: use only a trusted fixed Git checkout, never an archive import."""
    import numpy as np
    from rules import Pool
    from proxy import scene, perturb
    allowed = {"method": "2015985979ca403b7508e1bec4e53476894d135e254c35d4bfb6c9c23cbc9571",
               "selective": "540b6ca18fe7afb1d33992124e4c3ad951056e08192f6115a0d05a3436b797d3"}
    for module, pin in allowed.items():
        require(sha((directory/(module+".py")).read_bytes()) == pin, "trusted source mismatch")
    sys.path.insert(0, str(directory.resolve()))
    import method
    import selective
    cfg = json.loads(Path(__file__).with_name("config.json").read_bytes())
    tested = 0
    for variant in cfg["stress"]:
        for i in range(10):
            v = perturb(scene(cfg, i)[0], variant)
            u = Pool(v, cfg)
            args = dict(d=v.visual[0], fine=v.visual[1], local=v.visual[2],
                        starts=np.arange(0, u.n, 60), dual=np.zeros((u.n//60, 60)),
                        pts=np.array(v.old), p0=np.array(v.locks), boxes=np.array(v.boxes))
            p = method.predict(**args, ordinal=i)
            s = selective.run(args, i)
            for name in ("RAW", "AGREE", "BRAID", "GAIN", "TWO"):
                if name in ("GAIN", "TWO"):
                    drop, take = s["arms"][name]
                else:
                    drop, take = p["drop"], p["Q"][name][:len(p["drop"])]
                require(u.lab(name) == u.d.difference(drop).union(take), "proxy mismatch")
                tested += 1
    print(tested, "proxy outputs agree with 9347106c. No INK claims.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("release", type=Path)
    cli.add_argument("original", type=Path)
    cli.add_argument("--trusted-lab", type=Path)
    opts = cli.parse_args()
    audit(opts.release, opts.original)
    if opts.trusted_lab:
        parity(opts.trusted_lab)
