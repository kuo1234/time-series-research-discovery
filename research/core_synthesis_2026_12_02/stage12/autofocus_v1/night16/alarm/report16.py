"""Aggregate-only exports. No identifiers, time indices, thresholds, or raw scores."""
from collections import defaultdict
import csv
from itertools import product
import math

import numpy as np

from alarm16 import ALPHAS, ARMS, MODES, POLICIES, REFS, STEPS

PRIMARY = ("R16", "R_SAFE16")
BUDGETS = ("0.1", "points", "boxes_points")
F1 = {"author": ("edges", "empty", "missed"), "one": ("tp11", "fp11", "fn11"),
      "point": ("tp_points", "normal", "fn_points")}
COUNTS = ("total truth_points normal_total events points normal tp_points fn_points boxes "
          "hit_boxes empty edges missed tp11 fp11 fn11 peak_hits peak_normal split_events "
          "merged_boxes extra_edges triggered zero_den changed identical same_boxes same_points").split()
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
    return dict(version="NIGHT16.1", panel=panel, arm=arm, reference=ref, policy=policy, n=n, missing=0,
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
                  near=col("near"), no_near=~col("near"),
                  high_g=col("high_g"), low_g=~col("high_g"),
                  sparse=d["truth_points"]/size < .01, other_signal=d["truth_points"]/size >= .01,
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
             fpr=ratio(d["normal"], d["normal_total"]), identical_rate=d["identical"]/len(ids),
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
        out["alarm_weights"].append(row)
    if not raw:
        # Sort the anonymous records independently per cell, never by file or source.
        for w, same, changed in sorted(zip(*(arrays[k][ids] for k in ("weight", "identical", "changed")))):
            out["alarm_readout"].append(dict(head, n=1, weight=w, identical=same, changed=changed))


def tables(out, data, panels):
    all_metrics = {}
    general = ("abstained empty_rate fpr identical_rate normal_per_10k empty_per_10k weight_mean fallback full_fallback").split()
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
                if ref == "M2" and (policy == "boxes_points" or (policy == "0.1" and arm == "R_SAFE16")):
                    weights(out, head, a, ids)
                if clean:
                    if ref == "M2":
                        all_metrics[mode, policy, arm, "clean"] = d
                    out["clean"].append(dict(head, **select(d, COUNTS+general)))
                    continue
                out["alarm"].append(dict(head, **select(d, COUNTS+general+f_scores)))
                out["protection"].append(dict(head, **select(d, EVENTS)))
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
        clean, base = (metrics[mode, policy, a, "clean"] for a in (arm, "M2"))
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
                      single_added=d["peak_single"] > b["peak_single"],
                      clean_ok=all(clean[k] <= base[k] for k in ("normal", "empty", "triggered")))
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

    def deleted(num, den):
        return divide(math.fsum(num)-num, math.fsum(den)-den)

    cluster = np.empty(len(a["points"]), int)
    for i, batch in enumerate(blocks):
        cluster[batch] = i
    ix = cluster[indices]
    for name in ("points", "normal", "empty", "boxes", "single", "short", "long",
                 "peak_single", "peak_short", "peak_long", "fragments_long", "point_f1"):
        values = a[name][indices]
        yield name, (values, np.stack([add(name), counts]), deleted(values, np.ones(len(indices))))
    for kind in ("author", "one"):
        tp, fp, fn = map(add, F1[kind])
        scores = divide(2*tp, 2*tp+fp+fn)
        u, v, w = (add(k)[ix]-a[k][indices] for k in F1[kind])
        rest = scores.sum()-scores[ix]
        leave = np.where(counts[ix] == 1, rest/(len(blocks)-1),
                         (rest+divide(2*u, 2*u+v+w))/len(blocks))
        yield kind+"_source", (a[kind+"_file"][indices], np.stack([scores, np.ones(len(blocks))]), leave)
    tp, fp, fn = map(add, F1["point"])
    u, v, w = (a[k][indices] for k in F1["point"])
    yield "point_micro", (a["point_f1"][indices], np.stack([2*tp, 2*tp+fp+fn]), deleted(2*u, 2*u+v+w))
    for name, base, den in (("normal_rate", "normal", "normal_total"),
                            ("empty_rate", "empty", "boxes"),
                            ("event_coverage", "sum_fraction_long", "truth_long"),
                            ("point_coverage", "covered_long", "long_points")):
        u, v = a[base][indices], a[den][indices]
        yield name, (divide(u, v), np.stack([add(base), add(den)]), deleted(u, v))


def finite(x):
    return x[np.isfinite(x)]


def interval(out, head, metric, x, y, weights, blocks):
    row = dict(head, metric=metric)
    n = len(blocks)
    values, left, leave_file = x
    right = None
    if y is not None:
        values, right = values-y[0], y[1]
        leave_file = leave_file-y[2]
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
    result = dict(row, sources=n, draws=len(weights), valid_draws=len(dist), invalid_draws=len(weights)-len(dist), valid_files=len(v),
                  mean=effect(left, right, np.ones(n)).item(), low=lo, high=hi,
                  source_equal=finite(source).mean() if len(finite(source)) else np.nan,
                  valid_sources=len(finite(source)), loo_min=finite(loo).min(initial=np.inf),
                  loo_max=finite(loo).max(initial=-np.inf), trim_n=len(trim),
                  trim=effect(left, right, keep).item(), direction=direction,
                  win="NA", loss="NA", tie="NA", source_win="NA", source_loss="NA", source_tie="NA")
    if y is not None:
        if metric in ("author_source", "one_source"):
            dist = weights @ source / n
            lo, hi = np.quantile(dist, [.025, .975])
            result.update(mean=source.mean(), low=lo, high=hi)
        total = metric in ("points", "normal", "empty", "boxes", "single", "short", "long",
                           "peak_single", "peak_short", "peak_long", "fragments_long")
        sums = weights @ (left[0]-right[0]) if total else None
        valid = finite(direction*leave_file)
        result.update(without_best_file=direction*valid.min() if len(valid) else "NA",
                      total_delta=v.sum() if total else "NA",
                      total_low=np.quantile(sums, .025) if total else "NA",
                      total_high=np.quantile(sums, .975) if total else "NA")
        result.update(win=(direction*v > 0).sum(), loss=(direction*v < 0).sum(), tie=(v == 0).sum(),
                      source_win=(direction*source > 0).sum(), source_loss=(direction*source < 0).sum(),
                      source_tie=(source == 0).sum())
        for i, ids in enumerate(blocks):
            out["alarm_leave"].append(dict(row, n=len(ids), source_group=i+1, contribution=shares[i],
                                           source_delta=source[i], without_delta=loo[i], removed=int(i in trim)))
        for rank, delta in enumerate(v[np.argsort(direction*v, kind="stable")[:10]], 1):
            out["alarm_tail"].append(dict(row, rank=rank, delta=delta, valid_files=len(v)))
        if metric in ("author_source", "one_source") and head["reference"] == "M2" and head["policy"] != "boxes_points":
            # Bootstrap the paired source F1 differences directly (same draws as stats16).
            obs = result["mean"]
            p = (1+np.count_nonzero(abs(dist-obs) >= abs(obs)))/(len(weights)+1)
            out["alarm_holm"].append(dict(row, delta=obs, p=p, draws=len(weights)))
    else:
        result.update(without_best_file="NA", total_delta="NA", total_low="NA", total_high="NA")
    out["alarm_ci"].append(result)


def inference(out, data, ids, draws):
    blocks = sources(data, ids)
    n = len(blocks)
    rng = np.random.default_rng(16)
    weights = rng.multinomial(n, [1/n]*n, size=draws).astype(float)
    for mode, policy in product(MODES, BUDGETS):
        metrics = {a: dict(estimates(data[mode, policy, a, "M2"], ids, blocks)) for a in (*REFS, *PRIMARY)}
        for arm in metrics:
            for ref in (("absolute", *REFS) if arm in PRIMARY else ("absolute",)):
                header_row = header("U350", mode, policy, arm, ref, len(ids))
                for metric, x in metrics[arm].items():
                    y = metrics[ref][metric] if ref != "absolute" else None
                    interval(out, header_row, metric, x, y, weights, blocks)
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
            count = len({data.meta[i]["source"] for i in ids})
            row = dict(head, subgroup=label, denominator=n, sources=count, reason="")
            for name in fields:
                diff = x[name][ids]-y[name][ids]
                row["delta_"+name] = diff.sum() if len(ids) else "NA"
                row["contribution_"+name] = diff.sum()/n if len(ids) else "NA"
                row["win_rate_"+name] = np.mean(diff * (-1 if name in ("points","normal","boxes","empty","fragments_long") else 1) > 0) if len(ids) else "NA"
            for kind in ("author", "one"):
                def score(v):
                    return f1({k: v[k][ids].sum() for k in F1[kind]}, kind)
                row[kind+"_micro_delta"] = score(x)-score(y) if len(ids) else "NA"
            for k in ("lost_long", "lost_peak_long", "lost_short", "lost_peak_short"):
                row[k] = x[k][ids].sum() if len(ids) else "NA"
            if not len(ids):
                row.update(status="NOT_RUN", reason="empty subgroup")
            elif count == 1:
                row.update(status="INSUFFICIENT", reason="single source")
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
    gates = [r for r in out["alarm_gate"] if r["arm"] == "R16" and r["policy"] != "boxes_points"]
    ok = lambda value: "通過" if value else "未通過"
    lines = ["# NIGHT16.1 警報重切與保長", "",
             "U350 的 R16 相對 M2：兩平滑固定保長%s；同點保長%s；四格全面改善的警報條件%s。" % (
                 ok(all(r["long_pass"] for r in gates if r["policy"] == "0.1")),
                 ok(all(r["long_pass"] for r in gates if r["policy"] == "points")),
                 ok(all(r["alarm_pass"] for r in gates))),
             "全面改善另須同一 R16 通過原生排名關。R_SAFE16 僅保證固定 α=.1 的長件接觸，各臂不能拼接。",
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
        d = find("alarm_loss", "R16", "J14")
        x, y = find("clean", "R16"), find("clean", "M2")
        lines.append(f"- {mode}：相對 J14，R16 標準差下降 {d['std_down']:.0f} 檔，同時警報增加 "
                     f"{d['std_down_points_up']:.0f} 檔。相對沿用 M2 門檻，R16 重估門檻後警報點差 "
                     f"{d['cut_extra_points']:+.0f}。CLEAN16 相對 M2 正常點差 {x['normal']-y['normal']:+.0f}，"
                     f"空框差 {x['empty']-y['empty']:+.0f}。")
    audit = [r for r in out["alarm_weights"] if r["panel"] == "U350" and r["level"] == "raw" and r["mode"] == "Bi"]
    lines.extend(["", f"R_SAFE16 原分回退 {audit[0]['n']-audit[0]['take']:.0f} 檔，"
                  f"其中回到 w=0 共 {audit[-1]['take']:.0f} 檔；與 M2 逐點相同共 {audit[0]['no_increment']:.0f} 檔。",
                  "", "## 判讀", "",
                  "作者 F1：各來源以所有事件與框的相交邊為 TP、空框為 FP、漏件為 FN，合計後算 F1，再來源等權。一對一 F1 改用最大匹配。點 F1 同查檔均與微平均。ViT4TS 同協議逐檔收據未核，列 NOT_RUN。",
                  "同點與同框同點均取同檔同模式 M2 α=.1 預算。identical_rate 要求遮罩與峰座標皆同參照。CLEAN16 要求有警報檔、空框、正常點均不增。固定與同點四格任一失敗時維持 M2。",
                  "來源整群配對重抽 10,000 次（PCG64，seed 16）。次族只含 R16、R_SAFE16 對 M2 × 雙平滑 × 固定 .1、同點 × 作者、一對一 F1，16 項 Holm。其他分析僅探索。",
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
    a = data["Bi", "0.1", "R_SAFE16", "M2"]
    extra = 2*(n+sum(a["try"+str(i)].sum() for i in range(5)))
    row = header("U350+CLEAN16", "Bi+CAP240", "all", "ALL17", "M2+J14+R_FLOOR", n)
    row.update(workers=1, input_points=a["total"].sum(), elapsed_s=elapsed, cpu_s=cpu,
               peak_mib=peak_mib, new_forwards=0, readouts=n*2*len(ARMS),
               safe_audit_readouts=extra, baseline_replays=n, prototype_readouts=2*len(ARMS),
               issue_evaluations=n*2*len(ARMS)*5, diagnostic_evaluations=n*2*len(ARMS)*2,
               windows_checked=sum(not r["clean"] for r in data.meta))
    write(root, "alarm_cost", [row])
