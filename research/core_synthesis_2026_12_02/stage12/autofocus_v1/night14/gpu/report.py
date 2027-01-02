"""Verify private P3 replay on the worker and export aggregate evidence only."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import p3
from p3 import np

ARMS = ("early", "late", "random", "spread", "recall")
POLICIES = ("pass4", "pass_veto")


def audit(arms, width):
    """Reconstruct each donor vote; attribute first failure in a fixed order."""
    def array(k):
        return np.asarray([a[k] for a in arms], dtype=np.float32)

    real, sham = array("real"), array("sham")
    assert real.shape == sham.shape == (len(arms), 6, 3, 4)

    def contrast(view):
        return np.minimum(view[..., 0], view[..., 1])-view[..., 2]

    def route(x):
        return x[..., 0] if width == 60 else x[..., 1:].all(-1)

    margin = contrast(real)
    net = margin - np.maximum(0, contrast(sham))
    yes = (net > 0) & (real[..., 3] > 0)
    bg_ok = route(margin > 0)
    sham_ok = route(net > 0)
    voted = route(yes)
    sham_only = route((contrast(sham) > 0) & (sham[..., 3] > 0))
    assert np.array_equal(net, array("net")) and np.array_equal(yes, array("passed"))
    assert np.array_equal(voted, array("votes"))
    central = np.array([a["central"] for a in arms])
    copies = (central <= np.maximum(1e-12, np.median(central, axis=1, keepdims=True)*.1)).sum(1)
    assert np.array_equal(copies, array("near_copies"))
    passes = voted.sum(1) >= 4
    assert np.array_equal(passes, array("pass4"))
    assert np.array_equal(passes & (copies < 2), array("pass_veto"))
    routed_net = net[..., 0] if width == 60 else net[..., 1:].min(-1)
    return dict(votes=int(voted.sum()), background_block=int((~bg_ok).sum()),
                sham_block=int((bg_ok & ~sham_ok).sum()), direction_block=int((sham_ok & ~voted).sum()),
                sham_only_pass4=int((sham_only.sum(1) >= 4).sum()), net_median=float(np.median(routed_net)),
                exact_copies=int((central == 0.).sum()), near_copies=int(copies.sum()),
                near_ge2=int((copies >= 2).sum()), pass4_count=int(passes.sum()),
                veto_drop=int((passes & (copies >= 2)).sum()))


def summary(group, arm, policy):
    panel, k, w = (group[0][field] for field in ("panel", "case", "width"))
    valid = [r for r in group if r["status"] == "OK"]
    arms = [r["arms"][arm] for r in valid]
    n, m = len(group), len(valid)
    flags = [a[policy] for a in arms]
    ref = [r["arms"]["early"]["pass4"] for r in valid]
    yes = sum(flags)
    zero = panel == "null" or (panel == "columns" and k == "flat_control")
    primary = panel == "holdout" and k in p3.POS+p3.NEG and f"{arm}.{policy}" == p3.PRIMARY
    status = "DIAGNOSTIC" if m else "NO_SIX"
    if zero or primary:
        status = "PASS" if p3.gate(k, n, m, yes) else "FAIL"
    target = "zero" if zero else "retain" if k in p3.POS else "reject" if k in p3.NEG else "diagnostic"
    result = dict(panel=panel, arm=arm, reference=p3.BASE, mode="W60_L4" if w == 60 else "W240_L8_L12",
                  policy=policy, n=n, status=status, case=k, target=target, matched=m,
                  no_six=n-m, accepted=yes, rejected=m-yes, valid_rate=m/n, donors=m*6,
                  columns_seen=len({r["column"] for r in group}))
    if not m:
        return result
    result.update(accept_matched=yes/m, accept_all=yes/n,
                  false_accept=yes if target in ("reject", "zero") else "NA",
                  false_reject=m-yes if target == "retain" else "NA",
                  missed_all=n-yes if target == "retain" else "NA",
                  ref_accepted=sum(ref), gained=sum(x and not y for x, y in zip(flags, ref)),
                  lost=sum(y and not x for x, y in zip(flags, ref)),
                  selected_flank_ties=sum(len(set(a["flank"])) < 6 for a in arms),
                  negative_polarity_accept=sum(b and r["sign"] == -1 for b, r in zip(flags, valid)),
                  positive_polarity_accept=sum(b and r["sign"] == 1 for b, r in zip(flags, valid)),
                  **audit(arms, w))
    if panel in p3.SEEDS:
        assert Counter(r["seed"] for r in group) == {s: 2 for s in p3.SEEDS[panel]}
        by_seed = Counter(r["seed"] for r, b in zip(valid, flags) if b)
        result.update(seeds=len(p3.SEEDS[panel]), both_accept=sum(v == 2 for v in by_seed.values()),
                      one_accept=sum(v == 1 for v in by_seed.values()),
                      neither_accept=len(p3.SEEDS[panel])-len(by_seed))
    if "visible" in arms[0]:
        copies = [a["visible"] for a in arms]
        result.update(visible=sum(copies), visible_zero=copies.count(0), visible_ge2=sum(x >= 2 for x in copies),
                      visible_ge2_accept=sum(x >= 2 and b for x, b in zip(copies, flags)),
                      visible_zero_accept=sum(x == 0 and b for x, b in zip(copies, flags)),
                      same_target_as_single=sum(r["target"] == r["single"]["target"] for r in valid),
                      same_views_as_single=sum(
                          r["target"] == r["single"]["target"] and
                          sorted(a["views"]) == sorted(r["single"]["arms"][arm]["views"])
                          for r, a in zip(valid, arms)))
    if panel in ("time_reverse", "crop"):
        result["changes_vs_smoke"] = sum(r["smoke"]["arms"][arm][policy] != flag for r, flag in zip(valid, flags))
    return result


def controls(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["panel"], r["case"], r["width"]].append(r)
    for (panel, k, w), group in groups.items():
        if k in ("regular", "late_regular", "regular83", "changed_regular"):
            for r, single in zip(group, groups[panel, "single", w], strict=True):
                assert all(r[key] == single[key] for key in ("seed", "sign", "column"))
                r["single"] = single
        if panel in ("time_reverse", "crop"):
            ref = {s["sign"]: s for s in groups["smoke", k, w]}
            for r in group:
                r["smoke"] = ref[r["sign"]]
        for arm in ARMS:
            for policy in POLICIES:
                yield summary(group, arm, policy)


def cost(receipt):
    for order in ("forward", "reverse"):
        b = receipt["orders"][order]
        yield dict(panel="synthetic", arm="all_five", reference=p3.BASE, mode=order,
                   policy="pass4+pass_veto", n=b["n"], status="PASS", device="cuda",
                   matched=b["matched"], no_six=b["n"]-b["matched"], batch=8,
                   images=b["images"], calls=b["images"]//8, prototype_images=b["prototype_images"],
                   images_per_arm=(b["images"]-b["prototype_images"])//5, renders=b["renders"],
                   seconds=b["seconds"], images_per_second=b["images"]/b["seconds"],
                   peak_allocated_bytes=b["peak_allocated_bytes"], peak_reserved_bytes=b["peak_reserved_bytes"],
                   cpu_renders=b["cpu_renders"], different_pixels=b["different_pixels"],
                   mean_pixel_error=b["sum_pixel_error"]/(b["cpu_renders"]*240**2),
                   max_pixel_error=b["max_pixel_error"],
                   effect_replay_max=b["max_effect_error"] if order == "reverse" else "NA",
                   token_sample_replay_max=b["max_token_error"] if order == "reverse" else "NA",
                   decision_mismatches=0 if order == "reverse" else "NA")
    yield dict(panel="real", arm="recall", reference=p3.BASE, mode="both", policy="pass_veto",
               n=0, status="NOT_RUN", reason="SYNTHETIC_GATE_FAILED" if receipt["status"] == "FAIL" else "HANDOFF")


def write(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, restval="NA", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(path.name, len(records), p3.gpu.digest(path))


def export(root, expected):
    receipt = root/"receipt.json"
    assert p3.gpu.digest(receipt) == expected
    rec = json.loads(receipt.read_bytes())
    assert rec["replay_equal"] and rec["real_files"] == 0
    assert p3.gpu.digest(root/"prelock.json") == rec["prelock_sha256"]
    lock = json.loads((root/"prelock.json").read_bytes())
    assert p3.gpu.digest(p3.__file__) == lock["code"]["p3.py"]
    n = sum(v["n"] for v in lock["inputs"].values())
    for order, b in rec["orders"].items():
        assert p3.gpu.digest(root/(order+".jsonl")) == b["sha256"]
        assert b["n"] == n and b["images"] == b["matched"]*240+b["prototype_images"]
    lines = (root/"forward.jsonl").read_bytes().splitlines()
    assert len(lines) == n
    with (root/"reverse.jsonl").open("rb") as rev:
        errors = []
        for idx, line in zip(reversed(range(n)), rev, strict=True):
            a, b = json.loads(lines[idx]), json.loads(line)
            assert a["idx"] == b["idx"] == idx
            errors.append(p3.compare(a, b))
        assert max(errors) == rec["orders"]["reverse"]["max_effect_error"]
    rows = list(map(json.loads, lines))
    for r, (panel, seed, sign, k, _, _, w) in zip(rows, p3.jobs(), strict=True):
        assert (r["panel"], r["seed"], r["sign"], r["case"], r["width"]) == (panel, seed, sign, k, w)
        assert set(r["arms"]) == (set(ARMS) if r["status"] == "OK" else set())
    assert p3.decide(rows) == rec["checks"]
    table = list(controls(rows))
    assert all(r["status"] != "FAIL" for r in table) == (rec["status"] == "PASS")
    write(root/"gpu_controls.csv", table)
    write(root/"gpu_cost.csv", list(cost(rec)))


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2])
