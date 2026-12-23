"""CPU-only, deferred Part V evaluation. See EVAL.md for the opening protocol."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_part_v as r

RELEASE = r.STAGE12 / "reviews/pr123_v_fix240.csv"
RELEASE_SHA = "91b5a5a961f1721e086ff3b9461d2cf14ad25c23a436317ff21e3d07abd84fce"
META_SHA = "63d6aaca1fb4752844c8297a2befbfec74ca5e3cc383259f0da58b38e2a2fa77"
# Frozen out/full run_identity, including model, code, cohort and scoring policy.
IDENTITY_SHA = "4b9ef7c8145a62447db5b019cbdf3bbb062fef2b885124701b81d346d5b5b874"
MAIN = "B0+W6_mean"
SYSTEMS = ("B0", "W6", "B0_max", MAIN, "B0+W6_max", "B0+L12OM_mean", "B0+L6B0_mean")
RANK = ("AUC-PR", "VUS-PR")
METRICS = ("event_recall", *RANK)
SEED = 202712161000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def verify_one(path, row, x_sha, baseline_sha, identity, expected):
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    require(meta["run_identity"] == identity, f"run_identity mismatch: {path}")
    require(r.verified_score(path, sidecar, row, x_sha, baseline_sha, meta["run_identity"]),
            f"incomplete: {path}")
    with np.load(path, allow_pickle=False) as archive:
        require(all(archive[k].dtype == "<f4" for k in r.REQUIRED_ARMS), f"dtype: {path}")
        require(digest(archive["L12_B0"].tobytes()) == expected, f"FIX240 mismatch: {path}")
    return meta


def indexed(path, sha):
    require(r.sha256(path) == sha, f"SHA mismatch: {path}")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({x["id"] for x in rows}) == 450, f"bad cohort: {path}")
    return {x["id"]: x for x in rows}


def validate(run, dry):
    import xlib as lib
    import s4_metrics

    manifest = json.loads((run/"run_manifest.json").read_text())
    identity = manifest["run_identity"]
    require(digest(json.dumps(identity, sort_keys=True).encode()) == IDENTITY_SHA,
            "unexpected full run identity")
    for name, path in [("metadata.csv", r.METADATA), ("run_part_v.py", r.__file__),
                       ("xlib.py", lib.__file__), ("s4_metrics.py", s4_metrics.__file__)]:
        require(r.sha256(path) == identity["source_sha256"][name], f"source changed: {name}")
    rows = r.metadata_rows()
    counts = [len(grid(x["T"], x["train_end"])) for x in rows]
    require((sum(counts), sum((n+99)//100 for n in counts)) == (390812, 4131), "grid mismatch")
    require(rows == manifest["cohort"] and manifest["labels_loaded"] is False
            and manifest["label_evaluation_status"] == "not_started", "unsafe runner state")
    if not dry:
        require(manifest["scoring_status"] == "complete" and manifest["completed_scores"] == 450,
                "runner scoring incomplete")
    metadata = r.EVAL_METADATA
    if dry and not metadata.exists():
        metadata = metadata.with_suffix(".csv.HOLD_REVIEW4")
    groups = indexed(metadata, META_SHA)
    require(len({x["group_id"] for x in groups.values()}) == 217, "group count")
    release = indexed(RELEASE, RELEASE_SHA)
    verified = []
    for row in rows:
        sid = row["id"]
        key = lib.key(sid)
        ref = release[sid]
        for item in (ref, groups[sid]):
            require((int(item["T"]), int(item["train_end"])) == (row["T"], row["train_end"]),
                    f"metadata mismatch: {sid}")
        baseline = lib.STORE/key/"B0.npy"
        values = np.load(baseline, allow_pickle=False)
        require(ref["key"] == key and values.shape == (row["T"],) and values.dtype == "<f4"
                and digest(values.astype("<f4", copy=False).tobytes()) == ref["values_sha256"],
                f"store FIX240 mismatch: {sid}")
        path = run/"scores"/f"{key}.npz"
        if dry and not path.with_suffix(".json").exists():
            continue  # NPZ is published before its sidecar.
        x, x_sha = r.load_x_only(lib, sid)
        require(len(x) == row["T"], f"x length: {sid}")
        meta = verify_one(path, row, x_sha, r.sha256(baseline), identity, ref["values_sha256"])
        verified.append(dict(**row, group=groups[sid]["group_id"], stratum=groups[sid]["stratum"],
                             path=path, raw=lib.DATA/f"S4_BENCH/data/series/{key}.npz",
                             sha=meta["scores_npz_sha256"], timing=meta["timing"], x_sha=x_sha))
    require(len(verified) >= manifest["completed_scores"], "missing completed sidecar")
    total = digest("\n".join(sorted(x["sha"] for x in verified)).encode())
    print(f"store FIX240=450/450; verified NPZ+sidecar+FIX240={len(verified)}/450; "
          f"metadata={metadata.name} SHA OK; scores_sha256={total}", flush=True)
    require(dry or len(verified) == 450, "incomplete scores")
    return verified, total


def now():
    return datetime.now(timezone.utc).isoformat()


def check_complete(out):
    state = out/"state.json"
    if not state.exists():
        return None
    data = json.loads(state.read_text())
    if data["phase"] != "complete":
        require(data["phase"] == "running", "invalid evaluation phase")
        return None
    require(data["outputs"] and "first_open.json" in data["outputs"], "missing output hashes")
    for name, sha in data["outputs"].items():
        require(r.sha256(out/name) == sha, f"output SHA mismatch: {name}")
    require(data["scores_sha256"] == json.loads((out/"first_open.json").read_text())["scores_sha256"],
            "first-open SHA mismatch")
    return data["scores_sha256"]


def once(out, total, reason, work):
    completed = check_complete(out)
    if completed:
        require(total == completed, "completed score SHA mismatch")
        print("Verified complete; read-only exit")
        return
    first = out/"first_open.json"
    state = out/"state.json"
    record = dict(at=now(), version=r.sha256(__file__), scores_sha256=total)
    if first.exists():
        require(json.loads(first.read_text())["scores_sha256"] == total, "score SHA changed")
        require(reason.strip(), "interrupted: --resume-reason required")
        previous = json.loads(state.read_text()) if state.exists() else {}
        with (out/"resumes.jsonl").open("a") as f:
            print(json.dumps(dict(**record, reason=reason, previous=previous)), file=f)
    else:
        require(not any(out.iterdir()), "orphan evaluation files")
        with first.open("x") as f:
            json.dump(record, f)
            f.flush()
            os.fsync(f.fileno())

    def progress(n):
        r.atomic_json(state, dict(**record, phase="running", labels_ever_opened=True, processed=n))

    progress(0)
    files = work(progress) + [first.name]
    if (out/"resumes.jsonl").exists():
        files.append("resumes.jsonl")
    r.atomic_json(state, dict(**record, phase="complete", labels_ever_opened=True,
                              finished=now(), outputs={p: r.sha256(out/p) for p in files}))


def grid(length, cut):
    return np.arange(cut, length//60*60 - 240 + 1, 60)


def select(signal, starts, pool):
    finite = np.isfinite(signal)
    missing = np.r_[0, np.cumsum(~finite)]
    bad = missing[starts+240] != missing[starts]
    if pool == "mean":
        # Identical windows must tie regardless of the preceding signal.
        scores = np.array([signal[i:i+240].mean(dtype=np.float64) if not invalid else -np.inf
                           for i, invalid in zip(starts, bad)])
    else:
        scores = np.array([signal[i:i+240].max() for i in starts])
    budget = (len(starts)+99)//100
    selected = []
    for i in np.lexsort((starts, -scores)):
        if not bad[i] and all(abs(int(starts[i])-s) >= 120 for s in selected):
            selected.append(int(starts[i]))
            if len(selected) == budget:
                break
    return selected, int(bad.sum())


def burden(signal, cut, y):
    prefix = signal[:cut]
    prefix = prefix[np.isfinite(prefix)]
    test = signal[cut:]
    normal = y == 0
    tau = float(np.quantile(prefix, .99)) if len(prefix) else None
    points = segments = None
    if tau is not None:
        mask = normal & np.isfinite(test) & (test > tau)
        points = int(mask.sum())
        segments = int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))
    return dict(prefix_finite=len(prefix), p99_threshold=tau, normal_points=int(normal.sum()),
                finite_normal_points=int((normal & np.isfinite(test)).sum()),
                p99_false_points=points, p99_false_segments=segments,
                mean_segment_length=points/segments if segments else None,
                burden_reason="" if len(prefix) else "no_finite_prefix")


def systems(scores, cut):
    base, w6 = scores["L12_B0"], scores["L6_OM-PERM"]
    z = {k: r.robust_prefix(x, cut) for k, x in scores.items()}
    signals = {"B0": base, "B0_max": base, "W6": w6 if z["L6_OM-PERM"] is None else z["L6_OM-PERM"]}
    reasons = dict.fromkeys(SYSTEMS, "")

    def why(k):
        return k + (":constant_prefix" if np.isfinite(scores[k][:cut]).any() else ":empty_prefix")

    if z["L6_OM-PERM"] is None:
        reasons["W6"] = "raw:" + why("L6_OM-PERM")
    for name, arm in zip(SYSTEMS[3:], ("L6_OM-PERM", "L6_OM-PERM", "L12_OM-PERM", "L6_B0")):
        a, b = z["L12_B0"], z[arm]
        if a is None or b is None:
            signals[name] = base
            reasons[name] = "B0:" + ",".join(why(k) for k in ("L12_B0", arm) if z[k] is None)
        else:
            signals[name] = r.fuse_scores(a, b, name.split("_")[-1])
            reasons[name] = ";".join(f"missing_{k}:{n}" for k, n in
                                     (("B0", (~np.isfinite(a)).sum()), (arm, (~np.isfinite(b)).sum())) if n)
    return signals, reasons


def evaluate(info, scores, x, y, official):
    sid, cut, length = info["id"], info["train_end"], info["T"]
    common = dict(id=sid, group=info["group"])
    signals, fallback = systems(scores, cut)
    starts = grid(length, cut)
    budget = (len(starts)+99)//100
    events = official.events_from_label(y)
    # The complete candidate windows overlap, so their union has no interior gaps.
    right = int(starts[-1])+240-cut if len(starts) else 0
    coverable = [int(a < right) for a, b in events]
    item = SimpleNamespace(id=sid, dataset=sid.split("::")[0], family=info["stratum"], train_end=0)
    results = defaultdict(dict)
    if events:
        for rec in official.evaluate_one(item, y, x, {s: a[cut:] for s, a in signals.items()}):
            if rec["scope"] == "whole_series":
                results[rec["method"]][rec["metric"]] = rec["value"]

    rows, hits, burdens = [], {}, {}
    for name in SYSTEMS:
        signal = signals[name]
        chosen, bad = select(signal, starts, "max" if name == "B0_max" else "mean")
        hit = r.window_event_hits(chosen, cut, events)
        filled = len(chosen) == budget
        hits[name] = hit if filled else None
        burdens[name] = burden(signal, cut, y)
        reason = "no_events" if not events else "" if filled else "insufficient_valid_windows"
        row = dict(**common, system=name, T=length, train_end=cut, events=len(events),
                   coverable=sum(coverable),
                   candidates=len(starts), invalid_windows=bad, K=budget, selected_windows=len(chosen),
                   starts=json.dumps(chosen), fully_normal_windows=sum(
                       not y[s-cut:s-cut+240].any() for s in chosen),
                   fallback=bool(fallback[name]), fallback_reason=fallback[name],
                   event_hits=int(hit.sum()) if filled else None,
                   event_recall=float(hit.mean()) if not reason else None, event_recall_reason=reason,
                   **burdens[name])
        values = results[name]
        row["official_error"] = values.get("official_error", "")
        row["official_nonfinite"] = ",".join(k for k, v in values.items()
                                             if k != "official_error" and not np.isfinite(v))
        for metric in RANK:
            if not events:
                reason = "no_events"
            elif row["official_error"]:
                reason = "official_error:" + str(row["official_error"])
            elif not np.isfinite(signal[cut:]).all():
                reason = "nonfinite_signal"
            elif metric not in values:
                reason = "missing_official_result"
            elif not np.isfinite(values[metric]):
                reason = "nonfinite_official_result"
            else:
                reason = ""
            row[metric] = None if reason else float(values[metric])
            row[metric+"_reason"] = reason
        rows.append(row)
    assert burdens["B0"] == burdens["B0_max"]
    details = []
    for j, (a, b) in enumerate(events):
        flags = {s: int(h[j]) if h is not None else None for s, h in hits.items()}
        base, second, main = (flags[s] for s in ("B0", "W6", MAIN))
        category = ("unavailable" if None in (base, main) else
                    ("still_missed", "recovered", "lost", "retained")[2*base+main])
        details.append(dict(**common, event_index=j, start=a, end=b,
                            coverable=coverable[j],
                            category=category, fallback=bool(fallback[MAIN]),
                            fusion_only=None if None in (base, second, main) else int(main and not (base or second)),
                            **flags))
    return rows, details


def bootstrap(groups):
    if not groups:
        return dict(mean=None, lower=None, upper=None)
    values = np.array([np.mean(groups[g]) for g in sorted(groups)])
    rng = np.random.default_rng(SEED)
    draws = values[rng.integers(len(values), size=(10000, len(values)))].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(mean=float(values.mean()), lower=float(lo), upper=float(hi))


def statistics(rows):
    index = {(x["id"], x["system"]): x for x in rows}
    ids = [x["id"] for x in rows if x["system"] == "B0"]
    eventful = {sid for sid in ids if index[sid, "B0"]["events"]}
    estimates, mismatches, primary = [], [], {}
    for left in SYSTEMS:
        for right in ("", "B0", MAIN):
            if right and (left == "B0" or left == right):
                continue
            arms = [left, right] if right else [left]
            for metric in METRICS:
                groups, excluded = defaultdict(list), {}
                for sid in ids:
                    pair = [index[sid, arm] for arm in arms]
                    problems = [x["system"]+":"+x[metric+"_reason"] for x in pair if x[metric] is None]
                    if problems:
                        excluded[sid] = ";".join(problems)
                    else:
                        groups[pair[0]["group"]].append(pair[0][metric] - (pair[1][metric] if right else 0))
                missing = sorted(eventful.intersection(excluded))
                if missing:
                    mismatches.append(dict(left=left, right=right, metric=metric, missing=missing))
                result = dict(left=left, right=right, metric=metric, groups=len(groups),
                              direction=f"{left} - {right}" if right else left,
                              valid=len(ids)-len(excluded), excluded=excluded, adjusted=False,
                              **bootstrap(groups))
                estimates.append(result)
                if left == MAIN and right == "B0":
                    primary[metric] = result
    p = primary["event_recall"]
    decision = ("UNAVAILABLE" if p["valid"] != len(eventful) or not p["valid"] else
                "V_GAIN" if p["lower"] > 0 else "V_LOSS" if p["upper"] < 0 else "V_NO_GAIN")
    positive = {m: primary[m]["valid"] == len(eventful) and primary[m]["lower"] is not None
                and primary[m]["lower"] > 0 for m in RANK}
    return dict(estimates=estimates, primary=primary, decision=decision,
                ranking_lower_positive=positive,
                ranking_gain_recall_uncertain=decision == "V_NO_GAIN" and any(positive.values()),
                multiple_comparisons_adjusted=False, bootstrap_seed=SEED, bootstrap_draws=10000,
                eventful_series=len(eventful), eventful_lists_match=not mismatches,
                eventful_mismatches=mismatches)


def event_tables(events):
    retention, sources = [], []
    for arm, other in (("B0", "W6"), ("W6", "B0")):
        unique = [e for e in events if e[arm] == 1 and e[other] == 0]
        retention.append(dict(only=arm, total=len(unique),
                              retained=sum(e[MAIN] == 1 for e in unique),
                              missed=sum(e[MAIN] == 0 for e in unique),
                              unavailable=sum(e[MAIN] is None for e in unique)))
    concentration = {}
    for category in ("recovered", "lost"):
        counts = Counter(e["group"] for e in events if e["category"] == category)
        n = sum(counts.values())
        concentration[category] = dict(groups=len(counts), events=n,
                                       top_share=max(counts.values())/n if n else None)
        for group, count in counts.most_common():
            sources.append(dict(category=category, group=group, events=count, share=count/n))
    return retention, sources, concentration


def totals(rows):
    valid = [x for x in rows if not x["burden_reason"]]
    points = sum(x["p99_false_points"] for x in valid)
    segments = sum(x["p99_false_segments"] for x in valid)
    return dict(system=rows[0]["system"], series=len(rows), threshold_valid=len(valid),
                threshold_excluded={x["id"]: x["burden_reason"] for x in rows if x["burden_reason"]},
                normal_points_with_threshold=sum(x["finite_normal_points"] for x in valid),
                false_points=points if valid else None, false_segments=segments if valid else None,
                mean_segment_length=points/segments if segments else None,
                unfilled=[x["id"] for x in rows if x["selected_windows"] != x["K"]],
                **{k: sum(x[k] for x in rows) for k in
                   ("events", "coverable", "candidates", "invalid_windows", "K", "selected_windows",
                    "fully_normal_windows", "normal_points", "prefix_finite", "fallback")})


def report(out, verified, total, rows, events):
    summary = statistics(rows)
    retention, sources, concentration = event_tables(events)
    covered = sum(e["coverable"] for e in events)
    systems_table = [totals([x for x in rows if x["system"] == s]) for s in SYSTEMS]
    costs = []
    for item in verified:
        t = item["timing"]
        costs.append(dict(id=item["id"], T=item["T"], npz_sha256=item["sha"],
                          views=t["n_views"], views_per_1000=1000*t["n_views"]/item["T"],
                          **{k: v for k, v in t.items() if k.endswith("_seconds") or k.startswith("peak_")}))
    summary.update(
        scores_sha256=total, identity_sha256=IDENTITY_SHA, release_sha256=RELEASE_SHA,
        metadata_sha256=META_SHA, version=r.sha256(__file__), series=len(verified),
        burden_note="B0、B0_max 及融合分支均為全段擬合、自參照；前綴 p99 僅為離線負擔診斷。",
        systems=systems_table, categories=Counter(e["category"] for e in events),
        fusion_only=sum(e["fusion_only"] == 1 for e in events),
        recovered_by_W6=sum(e["category"] == "recovered" and e["W6"] == 1 for e in events),
        concentration=concentration, retention=retention,
        part_L=dict(covered=covered, events=len(events), expected=[14892, 14945],
                    match=(covered, len(events)) == (14892, 14945)),
        cost=dict(views_per_1000=1000*sum(t["views"] for t in costs)/sum(t["T"] for t in costs),
                  **{k: (max if k.startswith("peak_") else sum)(t[k] for t in costs)
                     for k in costs[0] if k.endswith("_seconds") or k.startswith("peak_")}))
    summary["review_required"] = (not summary["eventful_lists_match"] or not summary["part_L"]["match"]
                                  or any(x["official_error"] or x["official_nonfinite"] for x in rows)
                                  or any(x["unfilled"] for x in systems_table))
    r.atomic_json(out/"summary.json", summary)
    files = ["summary.json"]

    def write(name, table, fields=None):
        with (out/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields or list(table[0]))
            writer.writeheader()
            for row in table:
                writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
        files.append(name)

    write("series.csv", rows)
    write("events.csv", events, ["id", "group", "event_index", "start", "end", "coverable",
                                 "category", "fallback", "fusion_only", *SYSTEMS])
    write("retention.csv", retention)
    write("sources.csv", sources, ["category", "group", "events", "share"])
    write("systems.csv", systems_table)
    write("estimates.csv", summary["estimates"])
    write("cost.csv", costs)
    print("review_required:", summary["review_required"], flush=True)
    return files


def run_evaluation(out, verified, total, progress):
    import s4_metrics

    rows, events = [], []
    for i, info in enumerate(verified, 1):
        sid, cut = info["id"], info["train_end"]
        require(r.sha256(info["path"]) == info["sha"], f"score SHA changed: {sid}")
        scores = r.load_score_file(info["path"], sid)
        with np.load(info["raw"], allow_pickle=False) as archive:
            x = archive["x"].reshape(-1).astype(float)
            require(str(archive["id"].item()) == sid and digest(x.tobytes()) == info["x_sha"],
                    f"raw series changed: {sid}")
            y = archive["label"].reshape(-1)[cut:]
        require(len(y) == info["T"]-cut and np.isin(y, [0, 1]).all(), f"invalid labels: {sid}")
        series, details = evaluate(info, scores, x[cut:], y.astype(np.uint8), s4_metrics)
        rows.extend(series)
        events.extend(details)
        progress(i)
    return report(out, verified, total, rows, events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=r.HERE/"out/full")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-reason", default="")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = run/"eval_review4"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.dry_run:
        completed = check_complete(out)
        _, total = validate(run, True)
        require(not completed or total == completed, "completed score SHA mismatch")
        return
    with (run/"run.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = check_complete(out)
        if not completed and (out/"first_open.json").exists():
            require(args.resume_reason.strip(), "interrupted: --resume-reason required")
        verified, total = validate(run, False)
        if not completed:
            from TSB_AD.evaluation.metrics import get_metrics  # fail before opening if unavailable
            out.mkdir(exist_ok=True)
        once(out, total, args.resume_reason,
             lambda progress: run_evaluation(out, verified, total, progress))


if __name__ == "__main__":
    main()
