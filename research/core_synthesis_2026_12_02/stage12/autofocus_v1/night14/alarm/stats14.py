"""Paired source bootstrap and public alarm tables. No study inputs are read here."""
import csv
import gzip
import math
import secrets
from contextlib import ExitStack
import numpy as np
import alarm13_stats as old
from flow14 import BREAKDOWN
from verify_alarm import ALPHA, GAPS, SIZES, VETOS, EXTRA, keys, reference_key

RATES = dict(old.RATES, **{p+g+"_rate": (p+g, "truth_"+g, 1)
                          for p in ("", "peak_") for g in SIZES})
MEANS = (*old.MEANS, "full_long", "repeat_peaks", "merged_boxes", "split_events")
COSTS = set(("normal empty boxes points peak_normal less_long fragments_long drop_points_long "
             "false_per_10k empty_per_10k empty_rate triggered repeat_peaks merged_boxes split_events").split())


def components(d, baseline=False):
    """Ratios of additive totals, except event F1s which average over sources."""
    zero = np.zeros_like(d["n"])
    for name in MEANS:
        if name in d:
            # Gross changes already compare the requested pair in each file.
            relative = name.startswith(("gain_", "lost_")) or name in ("less_long", "drop_points_long")
            yield name, zero if relative and baseline else d[name], d["n"]
    for name, (x, y, mul) in RATES.items():
        if x in d and y in d:
            yield name, mul*d[x], d[y]
    for name, (tp, fp, fn) in old.F1.items():
        if tp in d:
            yield name, 2*d[tp], 2*d[tp]+d[fp]+d[fn]


class Clusters:
    """NIGHT13 source multiplicities with seed 14 and shared paired draws."""
    def __init__(self, sources, draws=10000):
        self.names, self.ids = np.unique(sources, return_inverse=True)
        self.n = len(self.names)
        picks = np.random.default_rng(14).integers(self.n, size=(draws, self.n))
        self.w = np.zeros((draws, self.n))
        np.add.at(self.w, (np.arange(draws)[:, None], picks), 1.)
        self.counts = np.bincount(self.ids)

    def source_stats(self, d):
        fields = ("n", "points", "boxes", "events", "truth_points",
                  "edges", "empty", "missed", "tp11", "fp11", "fn11", "tp_points", "normal", "fn_points")
        s = {f: np.bincount(self.ids, weights=d[f]).astype(int) for f in fields}
        s.update(old.fcounts(s), point_f1=np.bincount(self.ids, weights=d["point_f1"])/s["n"])
        return s

    def intervals(self, d, ref):
        names, x, y = zip(*components(d))
        other, bx, by = zip(*components(ref, True))
        if names != other:
            raise ValueError("unmatched metrics")
        # [file, metric, candidate/reference, numerator/denominator]
        files = np.array([[x, y], [bx, by]], float).transpose(3, 2, 0, 1)
        src = np.zeros((self.n, *files.shape[1:]))
        np.add.at(src, self.ids, files)
        eq = [i for i, name in enumerate(names) if name in ("author_f1", "one_f1")]

        def aggregate(a, counts):
            z = a.copy()
            # A present zero-denominator source scores 0. An omitted source
            # has no weight. Empty rates elsewhere remain undefined.
            for i in eq:
                z[:, i, :, 0] /= np.maximum(a[:, i, :, 1], 1)
                z[:, i, :, 1] = (counts > 0)[:, None]
            return z

        def rates(z):
            return old.ratio(z[..., 0], z[..., 1])

        def diff(z):
            return z[..., 0]-z[..., 1]

        grouped = aggregate(src, self.counts)
        total = grouped.sum(0)
        observed = rates(total)
        delta = diff(observed)
        per_source = rates(grouped)
        sample = (self.w @ grouped.reshape(self.n, -1)).reshape(len(self.w), *total.shape)
        boot = rates(sample)
        changes = diff(boot)
        absolute, paired = old.limits(boot[..., 0]), old.limits(changes)
        loo = diff(rates(total-grouped))
        minus = diff(rates(total-grouped[self.ids]+aggregate(src[self.ids]-files,
                                                             self.counts[self.ids]-1)))
        contribution = diff(old.ratio(grouped[..., 0], total[..., 1]))
        file_rates = rates(files)
        for i in eq:
            file_rates[:, i] = np.nan_to_num(file_rates[:, i])
        file_deltas = diff(file_rates)
        results = {}
        for i, name in enumerate(names):
            sign = -1 if name in COSTS or name.startswith("lost_") else 1
            c = sign*contribution[:, i]
            top = np.argsort(-c, kind="stable")[:2]
            top = top[c[top] > 0]
            influence = sign*(delta[i]-minus[:, i])
            order = np.argsort(influence, kind="stable")
            order = order[np.isfinite(influence[order])]
            worst = order[:min(10, len(files)-1)]
            # Recompute the source F1 of every affected source after deletion.
            reduced = src[:, i].copy()
            np.add.at(reduced, self.ids[worst], -files[worst, i])
            if i in eq:
                counts = self.counts-np.bincount(self.ids[worst], minlength=self.n)
                reduced[..., 0] /= np.maximum(reduced[..., 1], 1)
                reduced[..., 1] = (counts > 0)[:, None]
            s = per_source[:, i]
            sd = diff(s)
            ok = np.isfinite(sd)
            equal = s[ok].mean(0) if ok.any() else np.full(2, np.nan)
            fd = file_deltas[:, i]
            adverse = sign*np.sort(sign*fd[np.isfinite(fd)])[:10]
            results[name] = dict(
                value=observed[i, 0], baseline=observed[i, 1], delta=delta[i], benefit_sign=sign,
                abs_lo=absolute[0, i], abs_hi=absolute[1, i], lo=paired[0, i], hi=paired[1, i],
                valid_draws=np.isfinite(changes[:, i]).sum(), abs_valid=np.isfinite(boot[:, i, 0]).sum(),
                equal_value=equal[0], equal_reference=equal[1], equal_delta=diff(equal),
                positive=(sd > 0).sum(), negative=(sd < 0).sum(), ties=(sd == 0).sum(),
                file_positive=(fd > 0).sum(), file_negative=(fd < 0).sum(), file_ties=(fd == 0).sum(),
                file_undefined=(~np.isfinite(fd)).sum(),
                undefined=(~ok).sum(), loo=loo[:, i], dropped_sources=len(top),
                drop_top2=diff(rates(total[i]-grouped[top, i].sum(0))),
                worst_source=sd[ok].min() if sign == 1 and ok.any() else sd[ok].max() if ok.any() else np.nan,
                drop_best_file=minus[order[-1], i] if len(order) else np.nan,
                worst_count=len(worst), worst_influence=influence[worst[0]] if len(worst) else np.nan,
                worst10_influence=influence[worst].sum() if len(worst) else np.nan,
                drop_worst10=diff(rates(reduced.sum(0))),
                **{f"worst_file_{j+1:02}": adverse[j] if j < len(adverse) else np.nan for j in range(10)})
        return results


def pack(rows):
    order = list(keys(("Bi", "a0.1", EXTRA[0], "M2") in rows))
    fields = tuple(rows[order[0]])
    if set(order) != set(rows) or any(tuple(r) != fields for r in rows.values()):
        raise ValueError("inconsistent alarm fields")
    arr = np.array([tuple(rows[key].values()) for key in order], float)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite per-file counts")
    return fields, arr


def info(panel, key, n, status="ok"):
    mode, policy, arm, ref = key
    return dict(panel=panel, arm=arm, reference=ref, mode=mode, policy=policy,
                n=n, status=status, domain="alarm")


def rate(x, y):
    return x/y if y else np.nan


def summarize(d, source, oracle):
    row = {}
    for field, a in d.items():
        if field in ("point_f1", "author_file", "one_file", "weight", "n"):
            continue
        value = a.max() if field.startswith("max_") else a.sum()
        row[field] = value if field in ("sum_iou_long", "sum_fraction_long", "max_drop_fraction_long") else int(value)
    row.update(point_f1=d["point_f1"].mean(), author_file=d["author_file"].mean(),
               one_file=d["one_file"].mean(), mean_weight=d["weight"].mean(),
               trigger_rate=d["triggered"].mean(), abstain_rate=d["abstained"].mean(),
               sources=0 if source is None else len(source["n"]), author_oracle=oracle)
    for key in ("author_f1", "one_f1", "point_f1"):
        row["point_equal_source" if key == "point_f1" else key] = (
            source[key].mean() if source is not None else np.nan)
    for key in ("author_f1_zero_den", "one_f1_zero_den", "point_micro_zero_den"):
        row[key] = int(source[key].sum()) if source is not None else np.nan
    for key, f in old.fcounts(row).items():
        if key in old.F1:
            row[{"author_f1":"author_micro", "one_f1":"one_micro"}.get(key, key)] = f
    for name, (x, y, mul) in RATES.items():
        row[name] = mul*rate(row[x], row[y])
    return row


def event_rows(tag, d):
    for size in (*SIZES, "short"):
        for kind, prefix in (("coverage", ""), ("peak", "peak_"), ("peak_vs_D0", "vs_d0_")):
            if kind == "peak_vs_D0" and tag["reference"] in VETOS:
                continue
            if kind == "peak_vs_D0" and tag["reference"] != "M2" and tag["policy"] not in ("parent_cut", "parent_mask"):
                continue
            key = prefix + size
            gain, lost = d["gain_"+key], d["lost_"+key]
            hit = d[key]
            kept = hit-gain
            prior = kept+lost
            if np.any(kept < 0) or np.any(prior > d["truth_"+size]):
                raise ValueError("event accounting")
            yield dict(tag, reference="D0" if kind == "peak_vs_D0" else tag["reference"],
                       size=size, kind=kind, events=int(d["truth_"+size].sum()),
                       old=int(prior.sum()), hit=int(hit.sum()), kept=int(kept.sum()),
                       gain=int(gain.sum()), lost=int(lost.sum()), net=int((gain-lost).sum()),
                       gain_files=int((gain > 0).sum()), lost_files=int((lost > 0).sum()),
                       max_lost=int(lost.max()), max_gain=int(gain.max()),
                       worst10_lost=int(np.sort(lost)[-10:].sum()))


def long_row(tag, row, base):
    out = dict(tag)
    for prefix, item in (("", row), ("old_", base)):
        for metric in ("truth_long", "long", "long_points", "covered_long", "long_fraction", "long_weighted",
                       "full_long", "long_iou", "fragments_long", "fragmented_long", "max_gap_long", "sum_gap_long"):
            out[prefix+metric] = item[metric]
        for name in ("start", "end", "best_start", "best_end"):
            metric = name+"_abs_long"
            out[prefix+"mean_"+metric] = rate(item[metric], item["long"])
            common = prefix+"common_"+metric
            out[common] = row[common]
            out["mean_"+common] = rate(row[common], row["common_long"])
    for metric in ("common_long", "less_long", "drop_points_long", "max_drop_points_long",
                   "max_drop_fraction_long", "lost_long", "lost_long_points", "max_lost_long",
                   "lost_files_long", "lost_long_covered", "more_fragments_long", "drop_le25",
                   "drop_25_50", "drop_gt50", "increase_points_long"):
        out[metric] = row[metric]
    return out


def veto_row(tag, row, base):
    dropped = base["boxes"]-row["boxes"]
    empty = base["empty"]-row["empty"]
    out = dict(tag, status="ok" if dropped else "inactive", dropped=dropped,
               activated_files=row["changed"], removed_points=base["points"]-row["points"],
               removed_true=base["tp_points"]-row["tp_points"], removed_normal=base["normal"]-row["normal"],
               removed_empty=empty, touched=dropped-empty, empty_per_drop=rate(empty, dropped),
               lost_per_drop=rate(row["lost_short"]+row["lost_long"], dropped),
               peak_lost_per_drop=rate(row["lost_peak_short"]+row["lost_peak_long"], dropped))
    for metric in ("points", "boxes", "empty", "empty_rate", "normal", "author_f1", "one_f1", "point_f1"):
        out[metric], out["old_"+metric] = row[metric], base[metric]
    for name in SIZES:
        for prefix in ("lost_", "lost_peak_", "lost_only_contact_", "lost_only_peak_"):
            out[prefix+name] = row[prefix+name]
    out.update({k:v for k,v in row.items() if k.startswith("drop_") and
                k not in ("drop_le25", "drop_25_50", "drop_gt50", "drop_points_long")})
    return out


def inference(emit, tag, c, order, d, ref):
    for metric, result in c.intervals(d, ref).items():
        status = "ok" if result["valid_draws"] == len(c.w) else "undefined_draws"
        if not result["valid_draws"]:
            status = "no_denominator"
        id_ = dict(tag, status=status, metric=metric, sources=c.n, seed=14, draws=len(c.w))
        loo = result.pop("loo")[order]
        valid = loo[np.isfinite(loo)]
        tail = {k: result.pop(k) for k in ("worst_source", "drop_best_file", "worst_count",
                                           "worst_influence", "worst10_influence", "drop_worst10")}
        for j in range(1, 11):
            name = f"worst_file_{j:02}"
            tail[name] = result.pop(name)
        leave = {k: result.pop(k) for k in ("dropped_sources", "drop_top2")}
        for k in ("benefit_sign", "delta"):
            leave[k] = tail[k] = result[k]
        emit("source_ci", dict(id_, **result))
        emit("leave_out", dict(id_, **leave, loo_positive=int((loo > 0).sum()),
                              loo_negative=int((loo < 0).sum()), loo_ties=int((loo == 0).sum()),
                              loo_valid=len(valid), loo_min=valid.min() if len(valid) else np.nan,
                              loo_max=valid.max() if len(valid) else np.nan,
                              **{f"omit_S{i+1:02}": v for i, v in enumerate(loo)}))
        emit("tail", dict(id_, **tail))


def panel_tables(emit, panel, idx, cases, data, fields, draws):
    n = len(idx)
    clean = panel == "CLEAN16"
    if not clean:
        c = Clusters([cases[i]["source"] for i in idx], draws)
        # Independent opaque display order only. All resampling uses sorted groups.
        order = list(range(c.n))
        secrets.SystemRandom().shuffle(order)
    index = {key: i for i, key in enumerate(keys(data.shape[1] != len(list(keys()))))}

    def get(key):
        d = dict(zip(fields, data[idx, index[key]].T, strict=True))
        d["n"] = np.ones(n)
        return d

    summaries, sources, oracles = {}, {}, {}
    for key in index:
        mode, policy, arm, ref = key
        d = get(key)
        s, oracle = None, np.nan
        if not clean:
            s = c.source_stats(d)
            if policy in ALPHA and ref == "M2":
                sources[mode, arm, policy] = s["author_f1"]
        summaries[key] = summarize(d, s, oracle)
    if not clean:
        for mode, arm, _ in sources:
            scores = np.stack([sources[mode, arm, a] for a in ALPHA])
            oracles[mode, arm] = scores.max(0), scores.argmax(0)
    for key, row in summaries.items():
        mode, policy, arm, ref = key
        ref_key = reference_key(*key)
        base = summaries[ref_key]
        tag = info(panel, key, n, "normal_only" if clean else "ok")
        for metric in ("point_f1", "author_f1", "one_f1", "point_micro", "normal", "points", "empty",
                       "boxes", "fragments_long", "long_fraction", "long_weighted", "long_iou"):
            row["delta_"+metric] = row[metric]-base[metric]
        if not clean and (mode, arm) in oracles:
            row["author_oracle"] = oracles[mode, arm][0].mean()
        emit("alarm", dict(tag, **row))
        if policy == "veto" and ref == "M2":
            emit("veto", veto_row(tag, row, base))
        d = get(key)
        if clean:
            emit("clean", dict(tag, total=row["total"], points=row["points"], normal=row["normal"],
                               normal_per_file=row["normal"]/n, false_per_10k=row["false_per_10k"],
                               boxes=row["boxes"], empty=row["empty"], triggered=row["triggered"],
                               abstained=row["abstained"], abstain_rate=row["abstain_rate"],
                               original_peaks=base["boxes"], added_peaks=row["added_peaks"],
                               removed_peaks=row["removed_peaks"], max_points=int(d["points"].max()),
                               max_empty=int(d["empty"].max())))
            continue
        for item in event_rows(tag, d):
            emit("events_paired", item)
        emit("long_tail", long_row(tag, row, base))
        if panel == "U350":
            s = c.source_stats(d)
            for number, i in enumerate(order, 1):
                oracle = oracles.get((mode, arm))
                emit("f1_source", {**tag, "source": f"S{number:02}",
                                   "author_oracle": oracle[0][i] if oracle else np.nan,
                                   "oracle_policy": ALPHA[oracle[1][i]] if oracle else "NA",
                                   **{k: v[i] for k, v in s.items()}})
            inference(emit, tag, c, order, d, get(ref_key))


def publish(dest, cases, data, fields, trace, draws=10000):
    real = [i for i, v in enumerate(cases) if not v["clean"]]
    panels = dict(U350=real, U279=[i for i in real if cases[i]["outside"]],
                  OTHER71=[i for i in real if not cases[i]["outside"]],
                  OMIT30=[i for i in real if not cases[i]["pilot"]],
                  CLEAN16=[i for i, v in enumerate(cases) if v["clean"]])
    with ExitStack() as opened:
        writers = {}
        def emit(table, row):
            if table not in writers:
                stream = opened.enter_context(gzip.open(dest/(table+".csv.gz"), "xt", encoding="utf-8",
                                                        newline="", compresslevel=4))
                writers[table] = csv.DictWriter(stream, fieldnames=tuple(row))
                writers[table].writeheader()
            writers[table].writerow({k: "NA" if isinstance(v, (float, np.floating)) and not math.isfinite(v)
                                     else v for k, v in row.items()})
        for panel, idx in panels.items():
            panel_tables(emit, panel, idx, cases, data, fields, draws)
        for key in sorted(trace.gaps):
            tag = info("U350", key, len(real))
            for j, values in enumerate(trace.gaps[key]):
                size, gap = divmod(j, len(GAPS))
                emit("event_gaps", dict(tag, size=SIZES[size], gap=GAPS[gap],
                                        **dict(zip(BREAKDOWN, values, strict=True))))
        for key, counters in sorted(trace.flow.items()):
            tag = info("U350", key[:4], len(real))
            emit("flow_before_after", dict(tag, group=key[4], **counters))
        for key, count in sorted(trace.margins.items()):
            tag = info("U350", key[:4], len(real))
            emit("peak_margins", dict(tag, group=key[4], metric=key[5], bin=key[6], candidates=count))
