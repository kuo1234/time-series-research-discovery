"""Aggregate-only exports. No identifiers, time indices, thresholds, or raw scores."""
from collections import defaultdict
import csv
from itertools import product
import math

import numpy as np

from alarm15 import ALPHAS, ARMS, MODES, POLICIES, REFS, STEPS

PRIMARY = ("R15", "R_SAFE")
BUDGETS = ("0.1", "points", "boxes_points")
F1 = {"author": ("edges", "empty", "missed"), "one": ("tp11", "fp11", "fn11"),
      "point": ("tp_points", "normal", "fn_points")}
COUNTS = ("total truth_points normal_total events points normal tp_points fn_points boxes "
          "hit_boxes empty edges missed tp11 fp11 fn11 peak_hits peak_normal split_events "
          "merged_boxes extra_edges triggered zero_den changed same_boxes same_points").split()
EVENTS = [prefix+group for group in ("single", "short2", "short", "long")
          for prefix in ("truth_", "", "gain_", "lost_", "peak_", "gain_peak_", "lost_peak_",
                         "d0_", "gain_vs_d0_", "lost_vs_d0_")]
EVENTS += ("d0_centers repeat_peaks within1_single within2_single within30_single patch60_single "
           "shift61_single dense_groups dense_all dense_one dense_merged dense_exact_all "
           "dense_exact_one dense_gap_alarms dense_gap_total").split()
LONG = ("truth_long long peak_long lost_long gain_long lost_peak_long gain_peak_long "
        "long_points covered_long sum_fraction_long full_long less_long drop_points_long "
        "max_drop_points_long max_drop_fraction_long lost_long_points lost_long_covered "
        "max_lost_long lost_files_long fragments_long fragmented_long more_fragments_long "
        "start_abs_long end_abs_long sum_iou_long sum_gap_long max_gap_long common_long "
        "single_box_full_long increase_points_long more_long drop_le25 drop_25_50 drop_gt50 "
        "max_gap_increase_long max_iou_drop_long lost_files_peak_long common_start_abs_long "
        "old_common_start_abs_long start_signed_long common_end_abs_long old_common_end_abs_long "
        "end_signed_long").split()
LOSS = ("contact_raw contact_smooth contact_fixed_cut contact_threshold contact_recut "
        "contact_recovered_then_lost contact_old peak_raw peak_smooth peak_fixed_cut "
        "peak_threshold peak_recut peak_peak peak_recovered_then_lost peak_old "
        "peak_lost_no_contact peak_lost_still_hit peak_lost_kept_in_fixed_boxes std_down "
        "mean_down cut_down points_up std_down_points_up cut_extra_points possible_loss "
        "lost_long lost_peak_long").split()


class Archive:
    """Pack file metrics incrementally; never hold the whole JSON corpus as Python objects."""
    def __init__(self, n):
        self.n = n
        self.meta = []
        self.arrays = {}
        self.fields = {}

    def append(self, rows, meta):
        index = len(self.meta)
        if index == 0:
            expected = product(MODES, POLICIES, ARMS, REFS)
            if set(rows) != {"/".join(k) for k in expected}:
                raise ValueError("incomplete policies")
            for key, row in rows.items():
                self.fields[key] = tuple(row)
                self.arrays[key] = np.empty((self.n, len(row)))
        if rows.keys() != self.fields.keys():
            raise ValueError("incomplete file")
        for key, row in rows.items():
            if tuple(row) != self.fields[key]:
                raise ValueError("schema drift")
            self.arrays[key][index] = tuple(row.values())
        self.meta.append(meta)

    def __getitem__(self, keys):
        key = "/".join(keys)
        return dict(zip(self.fields[key], self.arrays[key].T))


def select(row, fields):
    return {k: row[k] for k in fields}


def ratio(x, y):
    return x/y if y else "NA"


def f1(d, kind):
    a, b, c = (d[k] for k in F1[kind])
    return 2*a/(2*a+b+c) if a else 0.


def header(panel, mode, policy, arm, ref, n):
    return dict(panel=panel, arm=arm, reference=ref, policy=policy, n=n,
                status="PASS", mode=mode)


def groups(data):
    col = lambda key: np.array([bool(r.get(key)) for r in data.meta])
    real = ~col("clean")
    outside = col("outside")
    panels = dict(U350=real, U279=real & outside, OTHER71=real & ~outside,
                  OMIT30=real & ~col("pilot"), CLEAN16=~real)
    d = data["Bi", "0.1", "M2", "M2"]
    size, lng, sh = d["total"], d["truth_long"], d["truth_short"]
    dense = d["truth_single"]/size
    splits = dict(short=lng == 0, mixed=(sh > 0) & (lng > 0),
                  long1_5=(sh == 0) & (lng <= 5), long6=(sh == 0) & (lng >= 6),
                  zero=dense == 0, below_1pct=(dense > 0) & (dense < .01), at_least_1pct=dense >= .01,
                  substitute=size < 2640, two_scales=size >= 2640,
                  duplicate_scale=col("duplicate_scale"), distinct_scale=~col("duplicate_scale"),
                  T_lt_24100=size < 24100, T_24100_99999=(size >= 24100) & (size < 100000),
                  T_ge_100000=size >= 100000)
    return ({k: np.flatnonzero(v) for k, v in panels.items()},
            {k: np.flatnonzero(real & v) for k, v in splits.items()})


def sources(data, ids):
    names = [data.meta[i]["source"] for i in ids]
    if any(s is None or s == "" for s in names):
        raise ValueError("missing source")
    _, index = np.unique(names, return_inverse=True)
    return [ids[index == j] for j in range(index.max()+1)]


def totals(arrays, ids):
    return {k: (v[ids].max() if k.startswith("max_") else math.fsum(v[ids]))
            for k, v in arrays.items()}


def summary(data, ids, by_source):
    d = totals(data, ids)
    d.update(abstained=len(ids)-d["triggered"], empty_rate=ratio(d["empty"], d["boxes"]),
             normal_per_10k=ratio(10000*d["normal"], d["normal_total"]),
             empty_per_10k=ratio(10000*d["empty"], d["total"]),
             weight_mean=d["weight"]/len(ids), fallback=(data["weight"][ids] < 1).sum(),
             full_fallback=(data["weight"][ids] == 0).sum())
    if not by_source:
        return d, []
    records = []
    fields = ("edges empty missed tp11 fp11 fn11 tp_points normal fn_points points boxes "
              "events hit_boxes single short long peak_single peak_short peak_long "
              "normal_total truth_points truth_long long_points covered_long sum_fraction_long "
              "fragments_long point_f1").split()
    for batch in by_source:
        row = {k: math.fsum(data[k][batch]) for k in fields}
        row.update({k: f1(row, k) for k in F1})
        records.append(row)
    for k, file_key in zip(F1, ("author_file", "one_file", "point_f1")):
        d[k+"_source"] = math.fsum(r[k] for r in records)/len(records)
        d[k+"_micro"] = f1(d, k)
        d[k+"_file"] = d[file_key]/len(ids)
    d.update(sources=len(records), event_coverage=ratio(d["sum_fraction_long"], d["truth_long"]),
             point_coverage=ratio(d["covered_long"], d["long_points"]),
             gap_mean=ratio(d["sum_gap_long"], d["truth_long"]),
             best_iou_mean=ratio(d["sum_iou_long"], d["truth_long"]),
             start_mae=ratio(d["start_abs_long"], d["long"]), end_mae=ratio(d["end_abs_long"], d["long"]))
    return d, records


def weights(out, head, arrays, ids):
    raw = head["policy"] == "0.1"
    for i, w in enumerate(STEPS):
        row = dict(head, level="raw" if raw else "readout", weight=w)
        if raw:
            for k in ("try", "take", "bi", "cap", "both"):
                row[k] = arrays[k+str(i)][ids].sum()
            row["no_increment"] = arrays["no_increment"][ids].sum()
        else:
            v = arrays["weight"][ids]
            row.update({"try": (v <= w).sum(), "take": (v == w).sum(),
                        "bi": "NA", "cap": "NA", "both": "NA", "no_increment": "NA"})
        out.append(row)


def tables(out, data, panels):
    all_metrics = {}
    general = ("abstained empty_rate normal_per_10k empty_per_10k weight_mean fallback full_fallback").split()
    f_scores = ["sources"]+[k+"_"+m for k in F1 for m in ("source", "file", "micro")]
    geom = ("event_coverage point_coverage gap_mean best_iou_mean start_mae end_mae").split()
    for panel, ids in panels.items():
        clean = panel == "CLEAN16"
        blocks = [] if clean else sources(data, ids)
        for mode, arm in product(MODES, ARMS):
            alpha = {}
            for policy, ref in product(POLICIES, REFS):
                a = data[mode, policy, arm, ref]
                head = header(panel, mode, policy, arm, ref, len(ids))
                d, records = summary(a, ids, blocks)
                if ref == "M2" and (policy == "boxes_points" or (policy == "0.1" and arm == "R_SAFE")):
                    weights(out["alarm_weights"], head, a, ids)
                if clean:
                    out["clean"].append(dict(head, **select(d, COUNTS+general)))
                    continue
                out["alarm"].append(dict(head, **select(d, COUNTS+general+f_scores)))
                out["events_paired"].append(dict(head, **select(d, EVENTS)))
                out["long_tail"].append(dict(head, **select(d, LONG+geom)))
                if policy == "0.1":
                    out["alarm_loss"].append(dict(head, **select(d, LOSS)))
                if ref != "M2":
                    continue
                if panel == "U350":
                    all_metrics[mode, policy, arm] = d
                for i, row in enumerate(records):
                    out["f1_source"].append(dict(head, source_group=i+1, **row, n=len(blocks[i])))
                if policy in ALPHAS:
                    alpha[policy] = records
            if not clean:
                for kind in ("author", "one"):
                    best = np.argmax([[r[kind] for r in alpha[p]] for p in ALPHAS], axis=0)
                    value = np.mean([alpha[ALPHAS[j]][i][kind] for i, j in enumerate(best)])
                    out["alarm_alpha_best"].append(dict(header(panel, mode, "retrospective", arm,
                       "absolute", len(ids)), metric=kind, best_source=value, sources=len(blocks),
                       alpha_1=(best == 0).sum(), alpha_01=(best == 1).sum(), alpha_001=(best == 2).sum()))
    return all_metrics


def gates(out, metrics, n):
    for mode, policy, arm in product(MODES, BUDGETS, ARMS):
        d = metrics[mode, policy, arm]
        b = metrics[mode, policy, "M2"]
        checks = dict(zero_contact=d["lost_long"] == 0, zero_peak=d["lost_peak_long"] == 0,
                      event_ok=d["sum_fraction_long"] >= b["sum_fraction_long"],
                      point_cover_ok=d["covered_long"] >= b["covered_long"],
                      fragments_ok=d["fragments_long"] <= b["fragments_long"])
        keep = all(checks.values())
        checks.update(normal_down=d["normal"] < b["normal"], empty_down=d["empty"] < b["empty"],
                      author_up=d["author_source"] > b["author_source"], one_up=d["one_source"] > b["one_source"],
                      point_file_ok=d["point_file"] >= b["point_file"],
                      point_micro_ok=d["point_micro"] >= b["point_micro"],
                      short_ok=d["lost_short"] == 0, short_peak_ok=d["lost_peak_short"] == 0,
                      single_added=d["gain_peak_single"] > 0)
        full = all(checks.values())
        out["alarm_gate"].append(dict(header("U350", mode, policy, arm, "M2", n),
            **{k: int(v) for k, v in checks.items()}, long_pass=int(keep), alarm_pass=int(full),
            status="PASS" if full else "FAIL", reason=";".join(k for k, v in checks.items() if not v)))
    for mode, policy in product(MODES, POLICIES):
        arms = ("R15", "R_IN", "R_OUT", "J14")
        fields = ("normal empty points boxes author_source one_source point_file point_micro "
                  "short long single peak_short peak_long peak_single event_coverage point_coverage "
                  "fragments_long lost_long lost_peak_long").split()
        row = header("U350", mode, policy, "R15", "R_IN+R_OUT-J14", n)
        for k in fields:
            values = [metrics[mode, policy, a][k] for a in arms]
            row[k] = math.fsum(x*w for x, w in zip(values, (1,-1,-1,1))) if "NA" not in values else "NA"
        out["alarm_interaction"].append(row)


def divide(x, y):
    return np.divide(x, y, out=np.full(np.shape(x), np.nan), where=np.asarray(y) > 0)


def effect(x, y, draws):
    a, b = (draws @ x.T).T
    value = divide(a, b)
    if y is not None:
        a, b = (draws @ y.T).T
        value -= divide(a, b)
    return value


def estimates(a, indices, blocks):
    """Each metric supplies file values and additive source numerators and denominators."""
    counts = np.array([len(g) for g in blocks])

    def add(field):
        return np.array([math.fsum(a[field][g]) for g in blocks])

    for name in ("points", "normal", "empty", "boxes", "single", "short", "long",
                 "peak_single", "peak_short", "peak_long", "fragments_long", "point_f1"):
        yield name, (a[name][indices], np.stack([add(name), counts]))
    for kind in ("author", "one"):
        tp, fp, fn = map(add, F1[kind])
        yield kind+"_source", (a[kind+"_file"][indices], np.stack([divide(2*tp, 2*tp+fp+fn),
                                                                   np.ones(len(blocks))]))
    tp, fp, fn = map(add, F1["point"])
    yield "point_micro", (a["point_f1"][indices], np.stack([2*tp, 2*tp+fp+fn]))
    for name, base, den in (("normal_rate", "normal", "normal_total"),
                            ("empty_rate", "empty", "boxes"),
                            ("event_coverage", "sum_fraction_long", "truth_long"),
                            ("point_coverage", "covered_long", "long_points")):
        yield name, (divide(a[base][indices], a[den][indices]), np.stack([add(base), add(den)]))


def finite(x):
    return x[np.isfinite(x)]


def interval(out, head, metric, x, y, weights, blocks, signs):
    row = dict(head, metric=metric)
    n = len(blocks)
    values, left = x
    right = None
    if y is not None:
        values, right = values-y[0], y[1]
    fewer = metric in ("points", "normal", "empty", "boxes", "normal_rate", "empty_rate", "fragments_long")
    direction = -1 if fewer else 1
    v = finite(values)
    dist = finite(effect(left, right, weights))
    source = effect(left, right, np.eye(n))
    loo = effect(left, right, 1-np.eye(n))
    shares = divide(left[0], left[1].sum())
    if right is not None:
        shares -= divide(right[0], right[1].sum())
    positive = np.flatnonzero(direction*shares > 0)
    trim = positive[np.argsort(-direction*shares[positive], kind="stable")[:2]]
    keep = np.ones(n)
    keep[trim] = 0
    lo, hi = np.quantile(dist, [.025, .975]) if len(dist) else (np.nan, np.nan)
    result = dict(row, sources=n, draws=len(weights), valid_draws=len(dist), valid_files=len(v),
                  mean=effect(left, right, np.ones(n)).item(), low=lo, high=hi,
                  source_equal=finite(source).mean() if len(finite(source)) else np.nan,
                  valid_sources=len(finite(source)), loo_min=finite(loo).min(initial=np.inf),
                  loo_max=finite(loo).max(initial=-np.inf), trim_n=len(trim),
                  trim=effect(left, right, keep).item(), direction=direction,
                  win="NA", loss="NA", tie="NA", source_win="NA", source_loss="NA", source_tie="NA")
    if y is not None:
        result.update(win=(direction*v > 0).sum(), loss=(direction*v < 0).sum(), tie=(v == 0).sum(),
                      source_win=(direction*source > 0).sum(), source_loss=(direction*source < 0).sum(),
                      source_tie=(source == 0).sum())
        for i, ids in enumerate(blocks):
            out["alarm_leave"].append(dict(row, n=len(ids), source_group=i+1, contribution=shares[i],
                                           source_delta=source[i], without_delta=loo[i], removed=int(i in trim)))
        for rank, delta in enumerate(v[np.argsort(direction*v, kind="stable")[:10]], 1):
            out["alarm_tail"].append(dict(row, rank=rank, delta=delta, valid_files=len(v)))
        if metric in ("author_source", "one_source"):
            # One predeclared family: 2 arms x 2 refs x 2 modes x 3 budgets x 2 source F1s.
            obs = abs(source.sum())
            p = (1+np.count_nonzero(np.abs(signs@source) >= obs-1e-14))/(len(signs)+1)
            out["alarm_holm"].append(dict(row, p=p, draws=len(signs)))
    out["alarm_ci"].append(result)


def inference(out, data, ids, draws):
    blocks = sources(data, ids)
    n = len(blocks)
    rng = np.random.default_rng(15)
    weights = rng.multinomial(n, [1/n]*n, size=draws).astype(float)
    signs = rng.choice([-1., 1.], (draws, n))
    for mode, policy in product(MODES, BUDGETS):
        metrics = {a: dict(estimates(data[mode, policy, a, "M2"], ids, blocks)) for a in (*REFS, *PRIMARY)}
        for arm in metrics:
            for ref in (("absolute", *REFS) if arm in PRIMARY else ("absolute",)):
                header_row = header("U350", mode, policy, arm, ref, len(ids))
                for metric, x in metrics[arm].items():
                    y = metrics[ref][metric] if ref != "absolute" else None
                    interval(out, header_row, metric, x, y, weights, blocks, signs)
    tests = out["alarm_holm"]
    adjusted = 0
    for j, row in enumerate(sorted(tests, key=lambda d: d["p"])):
        adjusted = min(1., max(adjusted, (len(tests)-j)*row["p"]))
        row.update(family_size=len(tests), holm=adjusted)


def subgroups(out, data, splits, n):
    fields = ("points normal boxes empty long short single peak_long peak_short peak_single "
              "covered_long fragments_long point_f1").split()
    for label, ids in splits.items():
        for mode, policy, arm, ref in product(MODES, BUDGETS, PRIMARY, REFS):
            head = header("U350", mode, policy, arm, ref, len(ids))
            x, y = (data[mode, policy, a, ref] for a in (arm, ref))
            row = dict(head, subgroup=label, denominator=n, reason="")
            for name in fields:
                diff = x[name][ids]-y[name][ids]
                row["delta_"+name] = diff.sum() if len(ids) else "NA"
                row["contribution_"+name] = diff.sum()/n if len(ids) else "NA"
            for kind in ("author", "one"):
                def score(v):
                    return f1({k: v[k][ids].sum() for k in F1[kind]}, kind)
                row[kind+"_micro_delta"] = score(x)-score(y) if len(ids) else "NA"
            for k in ("lost_long", "lost_peak_long", "lost_short", "lost_peak_short"):
                row[k] = x[k][ids].sum() if len(ids) else "NA"
            if not len(ids):
                row.update(status="NOT_RUN", reason="empty subgroup")
            out["alarm_subgroups"].append(row)


def cell(x):
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(x):
            return "NA"
        if x == int(x):
            return int(x)
    return x


def write(root, name, rows):
    with (root/(name+".csv")).open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            if row.keys() != rows[0].keys():
                raise ValueError("column drift")
            writer.writerow({k: cell(v) for k, v in row.items()})


def decision(root, out, metrics):
    gates = [r for r in out["alarm_gate"] if r["arm"] == "R15" and r["policy"] != "boxes_points"]
    ok = lambda value: "通過" if value else "未通過"
    lines = ["# NIGHT15 警報重切與保長", "",
             "U350 的 R15 相對 M2：兩平滑固定保長%s；同點保長%s；四格全面改善的警報條件%s。" % (
                 ok(all(r["long_pass"] for r in gates if r["policy"] == "0.1")),
                 ok(all(r["long_pass"] for r in gates if r["policy"] == "points")),
                 ok(all(r["alarm_pass"] for r in gates))),
             "全面改善另須同一 R15 通過原生排名關。R_SAFE 僅保證固定 α=.1 的長件接觸，各臂不能拼接。",
             "", "## U350 各臂對同讀出 M2 的差異", "",
             "|臂|平滑|政策|長件新增／毛失|長峰新增／毛失|正常點差|空框差|作者 F1 差|一對一 F1 差|檔均點 F1 差|",
             "|---|---|---|---|---|---:|---:|---:|---:|---:|"]
    for arm, mode, policy in product(PRIMARY, MODES, BUDGETS):
        d, b = (metrics[mode, policy, a] for a in (arm, "M2"))
        lines.append(f"|{arm}|{mode}|{policy}|{d['gain_long']:.0f}／{d['lost_long']:.0f}|"
                     f"{d['gain_peak_long']:.0f}／{d['lost_peak_long']:.0f}|"
                     f"{d['normal']-b['normal']:+.0f}|{d['empty']-b['empty']:+.0f}|"
                     f"{d['author_source']-b['author_source']:+.6f}|{d['one_source']-b['one_source']:+.6f}|"
                     f"{d['point_file']-b['point_file']:+.6f}|")
    lines.extend(["", "## 門檻與正常成本", ""])
    for mode in MODES:
        def find(table, arm, ref="M2"):
            return next(r for r in out[table] if r["mode"] == mode and r["arm"] == arm and
                        r["reference"] == ref and r["policy"] == "0.1" and r["panel"] in ("U350", "CLEAN16"))
        d = find("alarm_loss", "R15", "J14")
        x, y = find("clean", "R15"), find("clean", "M2")
        lines.append(f"- {mode}：相對 J14，R15 標準差下降 {d['std_down']:.0f} 檔，同時警報增加 "
                     f"{d['std_down_points_up']:.0f} 檔。相對沿用 M2 門檻，R15 重估門檻後警報點差 "
                     f"{d['cut_extra_points']:+.0f}。CLEAN16 相對 M2 正常點差 {x['normal']-y['normal']:+.0f}，"
                     f"空框差 {x['empty']-y['empty']:+.0f}。")
    audit = [r for r in out["alarm_weights"] if r["panel"] == "U350" and r["level"] == "raw" and r["mode"] == "Bi"]
    lines.extend(["", f"R_SAFE 原分回退 {audit[0]['n']-audit[0]['take']:.0f} 檔，"
                  f"其中回到 w=0 共 {audit[-1]['take']:.0f} 檔；與 M2 逐點相同共 {audit[0]['no_increment']:.0f} 檔。",
                  "本面板已曝光，解讀限於開發驗證。來源區間、逐刪與多重檢定見配套表。"])
    with (root/"alarm_decision.md").open("x", encoding="utf8") as f:
        f.write("\n".join(lines)+"\n")


def publish(root, data, draws=10000):
    if len(data.meta) != data.n:
        raise ValueError("incomplete panel")
    panels, splits = groups(data)
    out = defaultdict(list)
    metrics = tables(out, data, panels)
    n = len(panels["U350"])
    gates(out, metrics, n)
    inference(out, data, panels["U350"], draws)
    subgroups(out, data, splits, n)
    for name, rows in out.items():
        write(root, name, rows)
    decision(root, out, metrics)


def cost(root, data, elapsed, cpu, peak_mib):
    n = data.n
    a = data["Bi", "0.1", "R_SAFE", "M2"]
    extra = 2*(n+sum(a["try"+str(i)].sum() for i in range(5)))
    row = header("U350+CLEAN16", "Bi+CAP240", "all", "ALL13", "M2+J14", n)
    row.update(workers=1, input_points=a["total"].sum(), elapsed_s=elapsed, cpu_s=cpu,
               peak_mib=peak_mib, new_forwards=0, readouts=n*2*len(ARMS),
               safe_audit_readouts=extra, baseline_replays=n, prototype_readouts=2*len(ARMS),
               issue_evaluations=n*2*len(ARMS)*5, diagnostic_evaluations=n*2*len(ARMS)*2,
               windows_checked=sum(not r["clean"] for r in data.meta))
    write(root, "alarm_cost", [row])
