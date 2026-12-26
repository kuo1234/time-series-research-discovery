"""Audit BDT01's sealed public tables. No ZIP extraction or imports from archives.

Run with --release DIR (bdt01_blind_v1.zip and its .sha256), --capacity ZIP
(CAPACITY02) and --e6 ZIP. Use --check to check the report's generated tables.
This audit expects the published random-stratum defect and reports it explicitly.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ZIP = "bdt01_blind_v1.zip"
DIGEST = "6ba13533f9f47c3462a3206365b5d72207ef3136d85eafaa2069b95790efc7f5"
E6 = "56e8f5ca0ae7d830a95a26c5aa57b87d793b3a59d8d65ed987bbd18b4654ccb0"
CAP = "417bc2b83ee6485930f9327b24eb4d85f81dc4949f1d93deabbfb88b26c3c457"
PLAN = "1a09652011b80746f6964e74e14fd52da7b3cca7"
PRE = "42e4737584ba6eee7f0da7af995fcebe1d5cd38f"
PANELS = ("U350", "U279")
CONTROL = ("R-MOVE", "R-POS", "R-ALT")
STAGES = "O0 O1 O2 O3 O4 P BD_ONLY D_NORMAL_ONLY".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def expect(row, **values):
    for k, v in values.items():
        require(str(row[k]) == str(v), f"{k} mismatch ({row.get('panel')}, {row.get('arm')})")


def nums(row, *fields):
    return sum(int(row[k]) for k in fields)


def digest(path, expected):
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "archive digest")


def rows(z, name):
    with z.open(name) as raw:
        stream = gzip.GzipFile(fileobj=raw) if name.endswith(".gz") else raw
        with io.TextIOWrapper(stream, encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)


def index(records, fields):
    out = {}
    for r in records:
        key = tuple(r[k] for k in fields.split())
        require(key not in out, f"duplicate {fields}")
        out[key] = {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
    return out


def release(root):
    digest(root / ZIP, DIGEST)
    require((root / (ZIP + ".sha256")).read_text().split() == [DIGEST, ZIP], "sidecar")
    with ZipFile(root / ZIP) as z:
        files = set(z.namelist())
        require(len(files) == len(z.infolist()) == 43, "member inventory")
        hashes = [line.split() for line in z.read("SHA256SUMS").decode().splitlines()]
        require(len(hashes) == 42 and {f for h, f in hashes} == files - {"SHA256SUMS"}, "list")
        for h, f in hashes:
            require(hashlib.sha256(z.read(f)).hexdigest() == h, "member digest")
        cfg, m, fz, seal, opened = (json.loads(z.read(n + ".json")) for n in
                                    ("config", "manifest", "freeze", "pred_seal", "opened"))
        expect(m, implementation=PRE, plan=PLAN, E6_zip=E6, capacity_zip=CAP,
               status="PASS", research_goal="NO", extra_panels="NOT_RUN")
        expect(cfg, plan=PLAN, primary="P", reps=100, random=list(CONTROL),
               thresholds=[2.5, 1, 1.5], LOOSE=[1.5, .5, 2.5])
        digest(HERE / "BDT01_BLIND_PLAN.md", cfg["plan_sha256"])
        for name, h in m["code"].items():
            require(hashlib.sha256(z.read("src/" + name)).hexdigest() == h, "code digest")
        for r in (fz, seal, opened):
            expect(r, files=350, arms=318)
        expect(fz, implementation=PRE, plan=PLAN, config_sha256=hashlib.sha256(z.read("config.json")).hexdigest())
        expect(seal, replays=350, failures=0, freeze_sha256=fz["freeze_sha256"])
        expect(opened, seal_sha256=seal["seal_sha256"], scored_utc=m["end_utc"])
        times = [datetime.fromisoformat(v) for v in (m["export_utc"], fz["utc"], seal["utc"],
                                                     opened["utc"], opened["scored_utc"])]
        require(all(a < b for a, b in zip(times, times[1:])), "receipt order")
        for r in rows(z, "inventory.csv"):
            expect(r, passed=r["expected"], missing=0, conflicts=0)
        keys = {"retention": "baseline length_bin", "ablation": "baseline length_bin",
                "strata": "length_bin", "ceilings": "stage protection", "diagnostics": "stage target",
                "source_summary": "baseline", "uncertainty": "baseline", "random_controls": "rep"}
        tables = {n: index(rows(z, n + ".csv"), "panel arm " + keys.get(n, ""))
                  for n in [*keys, "actual", "actions", "protection", "signals", "targets", "subset"]}
    return cfg["arms"], tables


def prior(e6, cap):
    """Independently reconstruct public B/D hits, effective legal domains and strata."""
    digest(e6, E6)
    digest(cap, CAP)
    with ZipFile(e6) as z:
        keys = {r["key"]: r["panel"].split("|") for r in rows(z, "roster.csv")
                if r["split"] == "REAL" and "U350" in r["panel"].split("|")}
        events = {(r["key"], r["eid"]): r["length_bin"] for r in rows(z, "alarm/events.csv.gz")
                  if r["key"] in keys}
        slots = [r for r in rows(z, "local/slots.csv.gz")
                 if r["key"] in keys and r["arm"] == "L4_LOCK2" and r["split"] == "REAL"]
    with ZipFile(cap) as z:
        actual = index((r for r in rows(z, "actual.csv") if r["scope"] == "panel"), "panel arm")
        prior_cap = index(rows(z, "capacity_retention.csv"), "panel scenario solution baseline")
        cert = index(rows(z, "certificates.csv"), "panel scenario solution")
    for panel in PANELS:
        cohort = {k for k in keys if panel in keys[k]}
        s = [r for r in slots if r["key"] in cohort]
        require(len(cohort) == int(panel[1:]) and
                len({(r["key"], r["box"], r["seed_order"]) for r in s}) == len(s), "roster")
        counts, groups = Counter(), set()
        for r in s:
            primary = int(r["seed_order"]) == 0
            width = 1 if primary else int(r["feasible"])
            moved = int(r["displacement"]) != 0
            t = width - 1 - moved
            require(0 <= t <= 3, "T cardinality")
            counts.update(dict(primary=primary, b_ne_d=moved, movable=width > 1))
            counts[f"T{t}"] += 1
            if width > 1:
                counts["positions"] += width
                groups.add((r["key"], moved, t))
                if r["after"] == "NORMAL":
                    counts.update(dict(normal_movable=1, back_pool=moved, third_pool=t > 0))
        counts["groups"] = len(groups)
        totals = Counter(v for (k, e), v in events.items() if k in cohort)
        hits = {}
        for arm, col in (("B", "before"), ("D", "after")):
            points = [(r["key"], r[col]) for r in s if r[col] != "NORMAL"]
            hits[arm] = set(points)
            lengths = Counter(events[i] for i in hits[arm])
            expect(actual[panel, arm], files=len(cohort), short_total=sum(totals.values())-totals["long"],
                   long_total=totals["long"], short_hits=len(hits[arm])-lengths["long"],
                   long_hits=lengths["long"], total_slots=len(s), normal_peaks=len(s)-len(points),
                   duplicate_peaks=len(points)-len(hits[arm]))
        missing = hits["B"] - hits["D"]
        require(Counter(events[i] for i in missing) == {"one": 1, "2_5": 3}
                and all(events[i] != "long" for i in hits["D"] - hits["B"]), "B/D identities")
        back = [r for r in s if (r["key"], r["before"]) in missing]
        require(len(back) == 4 and all(r["after"] == "NORMAL" for r in back)
                and sorted(int(r["displacement"]) for r in back) == [-2, -1, 1, 2], "rollback")
        d = actual[panel, "D"]
        key = panel, "D_NORMAL_ONLY", "minimum_moves"
        expect(cert[key], lower=d["short_hits"]+16, upper=d["short_hits"]+16, replay_failed=0,
               required_feasible=len(cohort), flow_cut_mismatch=0)
        for base, add in (("LOCK2", 16), ("UNION", 12)):
            expect(prior_cap[key + (base,)], after_short=d["short_hits"]+16, after_long=d["long_hits"],
                   new_short=add, lost_short=0, lost_long=0, recovered_raw=4, novel_vs_union=12,
                   moved_slots=16, normal_peaks=d["normal_peaks"]-16, duplicate_peaks=d["duplicate_peaks"])
        yield panel, counts, actual[panel, "B"], d


def fixed(t, panel, arm, c, b, d):
    key = panel, arm
    x, a, g, y = (t[name][key] for name in ("actual", "actions", "protection", "targets"))
    expect(x, slots=d["total_slots"], files=d["files"], short_total=d["short_total"],
           long_total=d["long_total"], long_hit=d["long_hits"], lost_D_long=0, lost_B_long=0,
           new_D_long=0, net_long_vs_D=0, new_vs_D=x["recovered_B"] + x["novel"],
           net_vs_D=x["short_hit"] - d["short_hits"],
           short_hit=d["short_hits"] + x["new_vs_D"] - x["lost_D_short"],
           lost_B_short=x["lost_D_short"] - x["lost_D_only"] + 4 - x["recovered_B"])
    require(nums(x, "normal", "duplicate", "short_hit", "long_hit") == x["slots"], "slot balance")
    if arm in ("ZB", "ZD"):
        r = b if arm == "ZB" else d
        expect(x, short_hit=r["short_hits"], normal=r["normal_peaks"], duplicate=r["duplicate_peaks"],
               moved=c["b_ne_d"] if arm == "ZB" else 0)
    expect(a, slots=x["slots"], boxes=c["primary"], primary=c["primary"], b_ne_d=c["b_ne_d"],
           b_eq_d=x["slots"]-c["b_ne_d"], movable=c["movable"], valid_movable=c["movable"],
           **{k: c[k] for k in ("T0", "T1", "T2", "T3")}, moved=x["moved"],
           KEEP_D=x["slots"]-x["moved"], distance=sum(j*a[f"distance_{j}"] for j in range(1, 4)))
    require(x["moved"] == a["BACK_B"] + a["OTHER"] ==
            sum(i*a[f"boxes_moved_{i}"] for i in range(5)), "action budget")
    for name, target in (("new", "new_vs_D"), ("recovered_B", "recovered_B"), ("novel", "novel")):
        require(sum(a[name+"_"+k] for k in ("back_only", "other_only", "both")) == x[target],
                "gain attribution")
    expect(g, moved=x["moved"], slots=x["slots"], normal=x["normal"], duplicate=x["duplicate"],
           old_hit_slots_moved=nums(g, "old_normal", "old_different", "old_same"),
           lost_D_short=x["lost_D_short"], lost_D_long=0, lost_UNION_long=0,
           lost_UNION_short=x["lost_D_short"]+4-x["recovered_B"])
    require(nums(g, "lost_back_only", "lost_other_only", "lost_both") == x["lost_D_short"], "loss")
    expect(y, B_only_total=4, B_only_single=1, B_only_2_5=3, B_only_found=x["recovered_B"],
           novel_total=x["novel"], reference12_available="YES", reference12_total=12,
           reference12_missing=12-y["reference12_found"], other_novel=0,
           reference12_found=x["novel"], old_hit_slots_moved=g["old_hit_slots_moved"],
           keep_D="YES" if not x["lost_D_short"] else "NO", keep_union="NO",
           capacity="NO", same_12="NO", minimum_moves="NO")
    require(nums(y, "B_only_found_single", "B_only_found_2_5") == x["recovered_B"], "B split")
    for length in ("short", "long"):
        for base in ("B", "D", "UNION", "P", "L4", "ZD"):
            suffix = length + "_hits"
            if base in ("B", "D", "UNION"):
                r = t["retention"][key + (base, length)]
                before = b[suffix] if base == "B" else d[suffix] + 4*(base == "UNION" and length == "short")
                expect(r, lost=(g if base == "UNION" else x)[f"lost_{base}_{length}"])
            else:
                r = t["ablation"][key + (base, length)]
                before = t["actual"][panel, base][length+"_hit"]
                if base == arm:
                    expect(r, lost=0, new=0)
                if base in ("P", "ZD"):
                    expect(r, lost=x["lost_D_"+length])
            after = x[length+"_hit"]
            expect(r, before=before, after=after, kept=before-r["lost"],
                   new=after-r["kept"], net=after-before)
    bins = [t["strata"][key + (name,)] for name in ("1", "2-5", "6-60", ">60", "dense")]
    for r in bins:
        expect(r, kept=r["before"]-r["lost"], after=r["kept"]+r["new"])
    for name in ("total", "before", "after", "lost", "new"):
        require(sum(r[name] for r in bins[:3]) == t["retention"][key+("D", "short")][name], "bin total")
    expect(bins[3], after=d["long_hits"], lost=0, new=0)
    require(sum(r["old_hit_slots_moved"] for r in bins[:4]) == g["old_hit_slots_moved"], "old slots")
    return [x["moved"], a["BACK_B"], a["OTHER"], x["recovered_B"], y["reference12_found"],
            x["lost_D_short"], x["short_hit"], x["normal"]-d["normal_peaks"], bins[4]["after"]]


def bounds(t, p, d):
    key = p, "P"
    short, long, files = d["short_hits"], d["long_hits"], d["files"]
    prev = {"B_only": 4, "reference12": 12, "D_short": short, "D_long": long}
    out = []
    for i, stage in enumerate(STAGES):
        available = {}
        for target, total in (("B_only", 4), ("reference12", 12), ("D_short", short), ("D_long", long)):
            r = t["diagnostics"][key + (stage, target)]
            expect(r, files=files, total=total, reason="OK")
            left = r["available"]
            if target.startswith("D_"):
                require(left == total, "D support")
            if i < 6:
                lost = prev[target] - left
                require(0 <= left <= prev[target], "nested target availability")
                expect(r, lost_here=lost, single_slot_lost=lost)
                if stage == "O4":
                    expect(r, D_SUPPORTED={"B_only": 2, "reference12": 6}.get(target, 0),
                           WEAK={"B_only": 1, "reference12": 3}.get(target, 0),
                           AMBIGUOUS=0, MIXED=0, UNCLASSIFIED=0)
                    require(lost == r["D_SUPPORTED"] + r["WEAK"], "first failed gate")
            available[target] = left
        prev = available
        b, n = available["B_only"], available["reference12"]
        for protect, extra, missing in (("D", 0, 0), ("BD", 4, 4-b), ("BD12", 16, 16-b-n)):
            r = t["ceilings"][key + (stage, protect)]
            bad = r["infeasible_files"]
            require((bad == 0) == (missing == 0) and 0 <= bad <= missing, "infeasible files")
            cap = short+b+n if not missing else "NA"
            expect(r, files=files, complete_files=files, required_short=short+extra, required_long=long,
                   required_matched=short+extra+long-missing, deficit=missing, no_edge=missing,
                   conflict=0, conflict_files=0, feasible_files=files-bad, feasible="NO" if bad else "YES",
                   lower=cap, upper=cap, replay_checked=files, replay_failed=0, cut_failed=0,
                   cut_checked=2*files-bad)
            if protect == "D" and stage == "P":
                expect(r, moves=t["actual"][key]["moved"], upper=t["actual"][key]["short_hit"])
        out.append([b, n, short+b+n, 4-b, 16-b-n, bad])
    require([(r[0], r[1]) for r in out] ==
            [(4, 12), (4, 12), (4, 9), (3, 9), (0, 0), (0, 0), (4, 0), (4, 12)], "funnel")
    return out


def controls(t, panel, c, d):
    a = t["actions"][panel, "P"]
    lines = []
    for arm in CONTROL:
        rows_ = [t["random_controls"][panel, arm, str(j)] for j in range(100)]
        same = sum(r["changed_vs_P"] == 0 for r in rows_)
        units, fixed_units = rows_[0]["draw_units"], rows_[0]["fixed_units"]
        for r in rows_:
            expect(r, moved=a["moved"], short_hit=d["short_hits"], long_hit=d["long_hits"],
                   lost_D_short=0, lost_D_long=0, new_vs_D=0, new_D_long=0, novel=0, recovered_B=0,
                   zero_loss="YES", keep_union="NO", lost_UNION_short=4, matched_moves="YES",
                   reps=100, identical_reps=same, union_reps=0, union_ge_P_reps=0, zero_loss_reps=100,
                   strata=c["groups"], draw_units=units, fixed_units=fixed_units, status="CONTRAST")
            if arm != "R-ALT":
                expect(r, BACK_B=a["BACK_B"], OTHER=a["OTHER"], matched_types="YES")
            if arm == "R-MOVE":
                expect(r, unpermutable=fixed_units, draw_units=c["groups"])
            else:
                expect(r, changed_slots_vs_P=0, unpermutable=rows_[0]["unpermutable"])
                if arm == "R-POS":
                    expect(r, draw_units=a["OTHER"], fixed_units=a["OTHER"]-a["other_multi_T"])
                else:
                    expect(r, draw_units=a["moved"])
                require(0 <= r["changed_vs_P"] <= units-fixed_units, "random freedom")
        # A stratum can vary only if at least one movable draw in it has >= 2 choices.
        lower = c["groups"] - (units - fixed_units)
        reported = rows_[0]["unpermutable"]
        if arm != "R-MOVE":
            require(reported < lower, "expected published stratum error no longer present")
        lines.append([panel, arm, c["groups"], units, fixed_units, same, reported, lower])
    return lines


def implications(t, p, c, d, arms):
    """Conditional inferences only. Never reconstruct or choose private points."""
    x, g, a = (t[k] for k in ("actual", "protection", "actions"))
    main, loose, off, l4 = [(p, name) for name in ("P", "LOOSE", "NO_VETO", "L4")]
    expect(x[main], recovered_B=0, new_vs_D=0, lost_D_short=0, normal=d["normal_peaks"],
           duplicate=d["duplicate_peaks"])
    expect(g[main], old_same=x[main]["moved"]-5, old_normal=0, old_different=0)
    sig = t["signals"][main]
    expect(sig, valid=c["movable"], invalid=0, candidate_count=c["positions"],
           veto=a[main]["reason_D_SUPPORTED"], consistent=sig["positive"]+sig["negative"])
    require(nums(a[main], "reason_WEAK", "reason_AMBIGUOUS", "reason_D_SUPPORTED", "moved")
            == c["movable"], "gate partition")
    expect(x[off], recovered_B=0, novel=1, lost_D_short=8)
    expect(a[off], novel_other_only=1)
    veto = sum(t["diagnostics"][p, "P", "O4", k]["D_SUPPORTED"] for k in ("B_only", "reference12"))
    require(veto - x[off]["new_vs_D"] == 7, "veto plus another rejection")
    # Intersection = D count - both individual loss counts + common losses + common gains.
    joint = t["ablation"][off + ("L4", "short")]["kept"]
    require(joint == d["short_hits"] - x[l4]["lost_D_short"] - x[off]["lost_D_short"],
            "L4 and NO_VETO common-loss plus common-gain count")
    require({name for name in arms if x[p, name]["novel"]} == {"L4", "LOOSE", "NO_VETO"},
            "arms contributing novel events")
    for key in (l4, loose, off):
        expect(x[key], novel=1)
        expect(t["strata"][key + ("1",)], new=1)
        expect(t["targets"][key], B_only_found_single=0)
    # LOOSE: every D hit that changes ID goes to normal, exactly one per lost
    # event, all via OTHER. All new hits consume one formerly normal slot each.
    loss = x[loose]["lost_D_short"]
    expect(g[loose], old_normal=loss, old_different=0, lost_single_slot=loss,
           lost_other_only=loss, lost_back_only=0, lost_both=0, old_replaced=0)
    expect(a[loose], recovered_B_back_only=1, novel_other_only=1)
    expect(x[loose], new_vs_D=2, duplicate=d["duplicate_peaks"],
           normal=d["normal_peaks"]+loss-2)
    expect(t["targets"][loose], B_only_found_2_5=1)
    for baseline in ("ZD", "B2", "T2"):
        expect(t["source_summary"][main+(baseline,)], files_equal=d["files"], sources_equal=23 if p == "U350" else 21,
               net=0, loo_min=0, loo_max=0)
        expect(t["uncertainty"][main+(baseline,)], draws=10000, zero_denominator=0,
               delta_pp=0.0, q025_pp=0.0, q975_pp=0.0)
    return [p, a[loose]["BACK_B"], d["short_hits"]+1, d["long_hits"], d["normal_peaks"]-1,
            d["duplicate_peaks"], d["short_hits"]+4+3]


def table(headers, records):
    names = headers.split()
    lines = ["|" + "|".join(names) + "|", "|" + "---|"*len(names)]
    for cells in records:
        require(len(cells) == len(names), "table length")
        lines.append("|" + "|".join(map(str, cells)) + "|")
    return "\n".join(lines)


def review(arms, t, priors):
    arm_rows, stages, random, inferred, pools = {}, {}, [], [], []
    require(len(set(arms)) == 18 and len(t["actual"]) == 36 and len(t["random_controls"]) == 600,
            "arm inventory")
    for p, c, b, d in priors:
        pools.append([p, c["movable"], c["positions"], c["normal_movable"], c["back_pool"], c["third_pool"]])
        for arm in arms:
            arm_rows[p, arm] = fixed(t, p, arm, c, b, d)
        stages[p] = bounds(t, p, d)
        random.extend(controls(t, p, c, d))
        inferred.append(implications(t, p, c, d, arms))
    for arm in arms:
        a, b = (t["actual"][p, arm] for p in PANELS)
        diff = t["subset"]["U350-U279", arm]
        expect(diff, same_predictions="YES", added_set_symdiff=0, keep_union="NO")
        for k in diff:
            if k.startswith("complement_"):
                name = k.removeprefix("complement_")
                require(diff[k] == a[name]-b[name] >= 0, "subset totals")
    funnel = []
    for stage, u, v in zip(STAGES, stages["U350"], stages["U279"], strict=True):
        require(u[:2]+u[3:] == v[:2]+v[3:], "panel funnel")
        funnel.append([stage, *u[:2], u[2], v[2], *u[3:]])
    return {
        "pool": table("面板 可動槽 合法點含D D正常可動 可回B且D正常 有T且D正常", pools),
        "funnel": table("階段 B獨有可達 指定可達 保D上限U350 保D上限U279 聯集缺額 加指定後缺額 加指定後無解檔", funnel),
        "arms": table("方案 移動 回B 去T 找回B 指定新增 失D短 短命中 正常峰差 密集雙中 U279短命中 U279失D短",
                      [[name, *arm_rows["U350", name], arm_rows["U279", name][6], arm_rows["U279", name][5]]
                       for name in arms]),
        "derived": table("面板 僅留回B動作 短命中 長命中 正常峰 重複峰 全臂混選短件上界", inferred),
        "control": table("面板 對照 總層 抽樣單位 固定單位 全同回數 已報不可置換層 必要下限", random),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "capacity", "e6"):
        cli.add_argument("--"+arg, type=Path, required=True)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    tables = review(*release(args.release), list(prior(args.e6, args.capacity)))
    if args.check:
        report = (HERE / "BDT01_REVIEW.md").read_text(encoding="utf8")
        for key, text in tables.items():
            require(report.count(text) == 1, f"report mismatch: {key}")
    else:
        for key, text in tables.items():
            print(f"<!-- {key} -->\n{text}\n")
    print("KNOWN ERROR: R-POS/R-ALT unpermutable violates the stratum lower bound in both panels.")
    print("Public cross-checks complete. P keeps D only. No private replay or new experiment.")


if __name__ == "__main__":
    main()
