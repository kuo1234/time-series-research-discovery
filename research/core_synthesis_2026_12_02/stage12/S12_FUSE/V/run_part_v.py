"""Restartable, label-blind scoring followed by one deferred Part V evaluation."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE12 = HERE.parents[1]
XDIR = STAGE12 / "S12_X"
METADATA = HERE / "cost_metadata.csv"
PREREG = STAGE12 / "PREREG_S12_FUSE_V.md"
PERIOD_SERIES = STAGE12 / "S12_PERIOD" / "series.csv"
EVAL_METADATA = HERE / "evaluation_metadata.csv"
WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
WINDOW, STRIDE = 240, 60
GPU_FRACTION = 0.25
GIB = 2**30
REQUIRED_ARMS = ("L12_B0", "L6_B0", "L12_OM-PERM", "L6_OM-PERM")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def metadata_rows(path=METADATA):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "T", "train_end"]:
            raise ValueError("Part V metadata must contain only id,T,train_end")
        rows = [
            {"id": row["id"], "T": int(row["T"]), "train_end": int(row["train_end"])}
            for row in reader
        ]
    if len(rows) != 450 or len({row["id"] for row in rows}) != 450:
        raise ValueError(f"expected exactly 450 unique E0 metadata rows, got {len(rows)}")
    if any(not 0 < row["train_end"] < row["T"] for row in rows):
        raise ValueError("invalid train_end in Part V metadata")
    return sorted(rows, key=lambda row: (row["T"], row["id"]))


def memory_requirements(n_views, series_bytes=0):
    token_bytes = n_views * 2 * 225 * 896 * 4
    scratch_bytes = int(n_views * 225 * 896 * 4 * 2.2)
    # Both token layers, PCW scratch, the current x array, and a 6 GiB reserve.
    host_bytes = token_bytes + scratch_bytes + series_bytes + 6 * GIB
    return host_bytes, scratch_bytes, token_bytes


def robust_prefix(scores, cut):
    values = np.asarray(scores, dtype=np.float64)
    prefix = values[:cut]
    finite = prefix[np.isfinite(prefix)]
    if not len(finite) or np.ptp(finite) == 0:
        return None
    median = np.median(finite)
    q1, q3 = np.quantile(finite, [0.25, 0.75])
    scale = q3 - q1
    if not scale > 0:
        scale = finite.std()
    if not scale > 0:
        scale = 1.0
    return (values - median) / scale


def fuse_scores(base, second, mode):
    base = np.asarray(base, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    b_ok, s_ok = np.isfinite(base), np.isfinite(second)
    out = np.full(base.shape, np.nan, dtype=np.float64)
    both = b_ok & s_ok
    if mode == "mean":
        out[both] = (base[both] + second[both]) / 2
    elif mode == "max":
        out[both] = np.maximum(base[both], second[both])
    else:
        raise ValueError(f"unknown fusion mode {mode}")
    out[b_ok & ~s_ok] = base[b_ok & ~s_ok]
    out[s_ok & ~b_ok] = second[s_ok & ~b_ok]
    return out


def select_windows(signal, cut, length, pool="mean"):
    """Use train_end-relative starts and the preregistered right boundary/NMS."""
    right = length // STRIDE * STRIDE
    starts = np.arange(cut, right - WINDOW + 1, STRIDE, dtype=np.int64)
    if not len(starts):
        return np.empty(0, dtype=np.int64)
    values = np.asarray(signal, dtype=np.float64)
    if pool == "mean":
        sums = np.r_[0.0, np.cumsum(values, dtype=np.float64)]
        scores = (sums[starts + WINDOW] - sums[starts]) / WINDOW
    elif pool == "max":
        scores = np.lib.stride_tricks.sliding_window_view(values, WINDOW)[starts].max(1)
    else:
        raise ValueError(f"unknown pool {pool}")
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    budget = math.ceil(len(starts) * 0.01)
    selected = []
    for i in np.lexsort((starts, -scores)):
        if not np.isfinite(scores[i]):
            break
        if all(abs(int(starts[i]) - old) >= 120 for old in selected):
            selected.append(int(starts[i]))
            if len(selected) == budget:
                return np.asarray(selected, dtype=np.int64)
    raise ValueError(f"cannot fill {budget} windows from finite candidates")


def window_event_hits(selected_starts, cut, events):
    starts = np.asarray(selected_starts, dtype=np.int64) - int(cut)
    edges = np.asarray(events, dtype=np.int64).reshape(-1, 2)
    if not len(edges):
        return np.zeros(0, dtype=bool)
    return (
        (starts[:, None] < edges[None, :, 1])
        & (starts[:, None] + WINDOW > edges[None, :, 0])
    ).any(axis=0)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    os.replace(tmp, path)


def load_runtime():
    sys.path[:0] = [str(XDIR / "A"), str(XDIR / "B")]
    import torch
    import encode_s7_tokens as enc
    import s4_vit4ts as s4
    import s7_p1 as b0
    import xlib as L
    import b_run
    import cost_trial as cost

    if s4.WEIGHTS_SHA256 != WEIGHTS_SHA:
        raise RuntimeError(f"unexpected model weights: {s4.WEIGHTS_SHA256}")
    return torch, enc, s4, b0, L, b_run, cost


def identity(run_script, enc, s4, b0, L, b_run, cost):
    metrics_source = Path(s4.__file__).with_name("s4_metrics.py")
    sources = {
        "run_part_v.py": sha256(run_script),
        "cost_trial.py": sha256(cost.__file__),
        "metadata.csv": sha256(METADATA),
        "evaluation_metadata.csv": sha256(EVAL_METADATA),
        "preregistration.md": sha256(PREREG),
        "encoder.py": sha256(enc.__file__),
        "s4_vit4ts.py": sha256(s4.__file__),
        "s7_p1.py": sha256(b0.__file__),
        "xlib.py": sha256(L.__file__),
        "b_run.py": sha256(b_run.__file__),
        "s4_metrics.py": sha256(metrics_source),
    }
    return {
        "cohort_count": 450,
        "cohort_ids_sha256": hashlib.sha256(
            "\n".join(row["id"] for row in metadata_rows()).encode()
        ).hexdigest(),
        "weights_sha256": s4.WEIGHTS_SHA256,
        "gpu_memory_fraction": GPU_FRACTION,
        "dtype": "float32",
        "labels_loaded_during_scoring": False,
        "source_sha256": sources,
    }


def load_x_only(L, sid):
    path = L.DATA / "S4_BENCH" / "data" / "series" / f"{L.key(sid)}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["id"].item()) != sid:
            raise ValueError(f"source ID mismatch: {sid}")
        x = archive["x"].reshape(-1).astype(float)
    return x, hashlib.sha256(x.tobytes()).hexdigest()


def score_one(row, x, x_sha, model, preprocess, torch, b0, L, b_run, cost):
    sid, length, cut = row["id"], row["T"], row["train_end"]
    if len(x) != length:
        raise ValueError(f"{sid}: metadata T={length}, actual T={len(x)}")
    starts = np.arange(0, length - WINDOW + 1, STRIDE, dtype=np.int64)
    refs = b0.reference_ids(len(starts))
    if not len(refs):
        raise RuntimeError(f"{sid}: no reference windows")
    host_need, scratch_need, token_bytes = memory_requirements(
        len(starts), x.nbytes
    )
    if shutil.disk_usage("/dev/shm").free < scratch_need:
        raise RuntimeError(f"{sid}: /dev/shm is below estimated PCW scratch need")

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    l12, l6 = cost.encode_l12_l6(model, preprocess, x, starts, L, torch)
    del x
    outputs, timing = {}, {"encode_seconds": time.monotonic() - started}
    harness = Path(__import__("s4_vit4ts").__file__).parent
    for layer, raw in (("L12", l12), ("L6", l6)):
        tick = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="s12v-pcw-", dir="/dev/shm") as tmp:
            features = b0.fit_pcw_official(
                raw, harness_dir=harness, scratch_dir=Path(tmp)
            )
            torch.cuda.synchronize()
            timing[f"pcw_{layer.lower()}_seconds"] = time.monotonic() - tick

            tick = time.monotonic()
            grids, _ = L.knn_unrestricted(features, starts, refs, WINDOW, b0)
            outputs[f"{layer}_B0"] = cost.points_from_grids(
                grids, starts, length, harness, b0, torch
            )
            timing[f"score_{layer.lower()}_b0_seconds"] = time.monotonic() - tick

            tick = time.monotonic()
            perm_grids = cost.om_perm_grids(features, starts, refs, L, torch, b_run)
            outputs[f"{layer}_OM-PERM"] = cost.points_from_grids(
                perm_grids, starts, length, harness, b0, torch
            )
            timing[f"score_{layer.lower()}_omperm_seconds"] = time.monotonic() - tick
            del features, grids, perm_grids
        del raw

    baseline_path = L.STORE / L.key(sid) / "B0.npy"
    baseline = np.load(baseline_path, mmap_mode="r", allow_pickle=False)
    fresh = outputs["L12_B0"]
    same_finite = np.array_equal(np.isfinite(baseline), np.isfinite(fresh))
    same_nan = np.array_equal(np.isnan(baseline), np.isnan(fresh))
    finite = np.isfinite(baseline) & np.isfinite(fresh)
    maxdiff = float(np.max(np.abs(baseline[finite] - fresh[finite]))) if finite.any() else math.inf
    if not same_finite or not same_nan or maxdiff != 0.0:
        raise RuntimeError(f"{sid}: L12 B0 parity failed; max_abs_diff={maxdiff}")

    if any(np.asarray(scores).shape != (length,) for scores in outputs.values()):
        raise RuntimeError(f"{sid}: a score array has the wrong shape")
    timing.update(
        series_id=sid,
        T=length,
        train_end=cut,
        n_views=len(starts),
        n_references=len(refs),
        encoded_token_bytes=token_bytes,
        host_memory_required_bytes=host_need,
        shm_required_bytes=scratch_need,
        x_sha256=x_sha,
        baseline_sha256=sha256(baseline_path),
        l12_b0_max_abs_diff_vs_s7=maxdiff,
        score_sha256={
            arm: hashlib.sha256(np.asarray(outputs[arm], dtype=np.float32).tobytes()).hexdigest()
            for arm in REQUIRED_ARMS
        },
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_process_rss_bytes=__import__("resource").getrusage(
            __import__("resource").RUSAGE_SELF
        ).ru_maxrss * 1024,
        elapsed_seconds=time.monotonic() - started,
    )
    return outputs, timing


def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("cannot read MemAvailable")


def wait_for_resources(sid, host_need, scratch_need, torch):
    while True:
        host_free = available_bytes()
        shm_free = shutil.disk_usage("/dev/shm").free
        gpu_free = torch.cuda.mem_get_info()[0]
        if host_free >= host_need and shm_free >= scratch_need and gpu_free >= 6 * GIB:
            return
        print(
            f"WAIT {sid} MemAvailable={host_free} need={host_need} "
            f"shm_free={shm_free} need={scratch_need} GPU_free={gpu_free}; retry 300s",
            flush=True,
        )
        time.sleep(300)


def verified_score(path, sidecar, row, x_sha, baseline_sha, run_identity):
    path, sidecar = Path(path), Path(sidecar)
    if not path.is_file() or not sidecar.is_file():
        return False
    meta = json.loads(sidecar.read_text())
    if (
        meta.get("run_identity") != run_identity
        or meta.get("id") != row["id"]
        or meta.get("T") != row["T"]
        or meta.get("train_end") != row["train_end"]
        or meta.get("x_sha256") != x_sha
        or meta.get("baseline_sha256") != baseline_sha
        or meta.get("scores_npz_sha256") != sha256(path)
    ):
        raise RuntimeError(f"refusing stale or mismatched score output: {path}")
    with np.load(path, allow_pickle=False) as data:
        if str(data["id"].item()) != row["id"] or any(
            data[arm].shape != (row["T"],) for arm in REQUIRED_ARMS
        ):
            raise RuntimeError(f"corrupt score output: {path}")
        for arm in REQUIRED_ARMS:
            got = hashlib.sha256(data[arm].tobytes()).hexdigest()
            if got != meta["score_sha256"][arm]:
                raise RuntimeError(f"score hash mismatch for {row['id']} {arm}")
    return True


def save_score(path, sidecar, row, outputs, timing, run_identity):
    path, sidecar = Path(path), Path(sidecar)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp,
        id=np.asarray(row["id"]),
        **{name: np.asarray(outputs[name], dtype=np.float32) for name in REQUIRED_ARMS},
    )
    os.replace(tmp, path)
    meta = {
        "id": row["id"],
        "T": row["T"],
        "train_end": row["train_end"],
        "run_identity": run_identity,
        "x_sha256": timing["x_sha256"],
        "baseline_sha256": timing["baseline_sha256"],
        "score_sha256": timing["score_sha256"],
        "scores_npz_sha256": sha256(path),
        "timing": timing,
    }
    atomic_json(sidecar, meta)


def score_manifest(run_dir, run_identity, rows):
    path = Path(run_dir) / "run_manifest.json"
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest.get("run_identity") != run_identity:
            raise RuntimeError("run identity changed; refusing to mix/resume outputs")
        if manifest.get("cohort") != rows:
            raise RuntimeError("cohort changed; refusing to mix/resume outputs")
    else:
        manifest = {
            "run_identity": run_identity,
            "cohort": rows,
            "scoring_status": "running",
            "completed_scores": 0,
            "labels_loaded": False,
            "label_evaluation_status": "not_started",
        }
        atomic_json(path, manifest)
    return path, manifest


def load_score_file(path, sid):
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["id"].item()) != sid:
            raise RuntimeError(f"score file ID mismatch: {sid}")
        return {name: archive[name].astype(np.float64) for name in REQUIRED_ARMS}


def evaluate_all(run_dir, rows, run_identity, manifest_path, manifest):
    if manifest.get("label_evaluation_status") == "complete":
        print("LABEL_EVALUATION_ALREADY_COMPLETE; skipping labels", flush=True)
        return
    # This is the only path that opens labels, and it is gated on all 450 verified scores.
    cohort_ids = {item["id"] for item in rows}
    period_meta = {}
    with EVAL_METADATA.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id", "group_id", "T", "train_end", "stratum"]:
            raise RuntimeError("evaluation metadata must contain only frozen cohort metadata")
        for row in reader:
            if row["id"] in cohort_ids:
                period_meta[row["id"]] = {
                    "group": row["group_id"],
                    "stratum": row["stratum"],
                }
    if set(period_meta) != {row["id"] for row in rows}:
        raise RuntimeError("period metadata does not cover the frozen 450-series cohort")

    torch, enc, s4, b0, L_sys, b_run, cost = load_runtime()
    harness = Path(s4.__file__).parent
    sys.path.insert(0, str(harness))
    import s4_metrics

    raw_dir = L_sys.DATA / "S4_BENCH" / "data" / "series"
    score_dir = Path(run_dir) / "scores"
    output_rows, event_rows = [], []
    systems = (
        "B0",
        "W6",
        "B0_max",
        "B0+W6_mean",
        "B0+W6_max",
        "B0+L12OM_mean",
        "B0+L6B0_mean",
    )
    manifest["label_evaluation_status"] = "running"
    manifest["labels_loaded"] = True
    manifest["label_evaluation_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_json(manifest_path, manifest)

    for i, row in enumerate(rows, 1):
        sid, cut, length = row["id"], row["train_end"], row["T"]
        with np.load(raw_dir / f"{L_sys.key(sid)}.npz", allow_pickle=False) as archive:
            if str(archive["id"].item()) != sid:
                raise RuntimeError(f"label source ID mismatch: {sid}")
            x = archive["x"].reshape(-1)[cut:].astype(np.float64)
            y = archive["label"].reshape(-1)[cut:].astype(np.uint8)
        if len(x) != length - cut or len(y) != length - cut:
            raise RuntimeError(f"{sid}: labeled test length mismatch")
        scores = load_score_file(score_dir / f"{L_sys.key(sid)}.npz", sid)
        base = scores["L12_B0"]
        z_base = robust_prefix(base, cut)
        z_w6 = robust_prefix(scores["L6_OM-PERM"], cut)
        z_l12 = robust_prefix(scores["L12_OM-PERM"], cut)
        z_l6b0 = robust_prefix(scores["L6_B0"], cut)
        systems_score = {
            "B0": base,
            "W6": scores["L6_OM-PERM"] if z_w6 is None else z_w6,
            "B0_max": base,
            "B0+W6_mean": base if z_base is None or z_w6 is None else fuse_scores(z_base, z_w6, "mean"),
            "B0+W6_max": base if z_base is None or z_w6 is None else fuse_scores(z_base, z_w6, "max"),
            "B0+L12OM_mean": base if z_base is None or z_l12 is None else fuse_scores(z_base, z_l12, "mean"),
            "B0+L6B0_mean": base if z_base is None or z_l6b0 is None else fuse_scores(z_base, z_l6b0, "mean"),
        }
        # A constant/empty calibration prefix makes a branch unavailable; fused systems fall back to B0.
        test_signals = {
            name: (signal if name in ("B0", "B0_max") else signal[cut:])
            for name, signal in systems_score.items()
        }
        test_signals["B0"] = base[cut:]
        test_signals["B0_max"] = base[cut:]
        events = s4_metrics.events_from_label(y)
        if events:
            metric_row = SimpleNamespace(
                id=sid, dataset=sid.split("::", 1)[0],
                family=period_meta[sid]["stratum"], train_end=0,
            )
            official = s4_metrics.evaluate_one(metric_row, y, x, test_signals)
            official_metrics = {}
            for item in official:
                if item.get("scope") == "whole_series" and item.get("metric") in ("AUC-PR", "VUS-PR"):
                    official_metrics.setdefault(item["method"], {})[item["metric"]] = item["value"]
        else:
            official_metrics = {}

        choices = {}
        for name in systems:
            signal = systems_score[name]
            pool = "max" if name == "B0_max" else "mean"
            selected = select_windows(signal, cut, length, pool)
            choices[name] = selected
            matrix = (
                (selected[:, None] - cut < np.asarray(events)[None, :, 1])
                & (selected[:, None] - cut + WINDOW > np.asarray(events)[None, :, 0])
                if events else np.zeros((len(selected), 0), dtype=bool)
            )
            hit = matrix.any(axis=0) if events else np.zeros(0, dtype=bool)
            finite_test = signal[cut:][np.isfinite(signal[cut:])]
            tau = float(np.quantile(finite_test, 0.99)) if len(finite_test) else math.nan
            normal = y == 0
            false = (signal[cut:] > tau) & normal if math.isfinite(tau) else np.zeros(len(y), bool)
            fp_segments = int(false[0]) + int(np.sum(false[1:] & ~false[:-1])) if len(false) else 0
            metric = official_metrics.get(name, {})
            output_rows.append({
                "id": sid,
                "group": period_meta[sid]["group"],
                "system": name,
                "T": length,
                "events": len(events),
                "event_hits": int(hit.sum()),
                "event_recall": float(hit.mean()) if events else "",
                "AUC-PR": metric.get("AUC-PR", ""),
                "VUS-PR": metric.get("VUS-PR", ""),
                "selected_windows": len(selected),
                "fully_normal_windows": int((~matrix.any(axis=1)).sum()),
                "normal_points": int(normal.sum()),
                "p99_false_points": int(false.sum()),
                "p99_false_segments": fp_segments,
                "p99_threshold": tau,
            })
        if events:
            main_hit = window_event_hits(choices["B0+W6_mean"], cut, events)
            base_hit = window_event_hits(choices["B0"], cut, events)
            w6_hit = window_event_hits(choices["W6"], cut, events)
            for j, event in enumerate(events):
                event_rows.append({
                    "id": sid,
                    "group": period_meta[sid]["group"],
                    "event_index": j,
                    "start": int(event[0]),
                    "end": int(event[1]),
                    "B0_hit": int(base_hit[j]),
                    "W6_hit": int(w6_hit[j]),
                    "main_fusion_hit": int(main_hit[j]),
                    "main_category": (
                        "retained" if base_hit[j] and main_hit[j]
                        else "recovered" if main_hit[j]
                        else "lost" if base_hit[j]
                        else "still_missed"
                    ),
                    "W6_single_hit_main_fusion_missed": int(w6_hit[j] and not main_hit[j]),
                    "main_fusion_only_hit": int(main_hit[j] and not base_hit[j] and not w6_hit[j]),
                })
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(f"LABEL_EVAL_PROGRESS {i}/{len(rows)}", flush=True)

    def grouped_values(system, metric):
        values_by_group = {}
        for result in output_rows:
            if result["system"] != system:
                continue
            value = result[metric]
            if value == "" or not math.isfinite(float(value)):
                continue
            values_by_group.setdefault(result["group"], []).append(float(value))
        return {
            group: float(np.mean(values))
            for group, values in values_by_group.items()
        }

    def bootstrap(values):
        keys = sorted(values)
        if not keys:
            return {"mean": None, "ci95": [None, None], "groups": 0}
        group_values = np.asarray([values[key] for key in keys], dtype=float)
        rng = np.random.default_rng(202712161000)
        draws = group_values[
            rng.integers(len(group_values), size=(10000, len(group_values)))
        ].mean(axis=1)
        return {
            "mean": float(group_values.mean()),
            "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
            "groups": len(keys),
        }

    group_ci = {
        system: {
            metric: bootstrap(grouped_values(system, metric))
            for metric in ("event_recall", "AUC-PR", "VUS-PR")
        }
        for system in systems
    }

    comparisons = {}
    by_system = {
        system: {row["id"]: row for row in output_rows if row["system"] == system}
        for system in systems
    }

    def paired_delta(left, right, metric):
        per_group = {}
        for sid, a in by_system[left].items():
            b = by_system[right][sid]
            if a[metric] == "" or b[metric] == "":
                continue
            if not math.isfinite(float(a[metric])) or not math.isfinite(float(b[metric])):
                continue
            per_group.setdefault(a["group"], []).append(
                float(a[metric]) - float(b[metric])
            )
        return bootstrap({g: float(np.mean(v)) for g, v in per_group.items()})

    for system in systems[1:]:
        comparisons[f"{system}-B0"] = {
            metric: paired_delta(system, "B0", metric)
            for metric in ("event_recall", "AUC-PR", "VUS-PR")
        }
    for system in systems[1:]:
        if system != "B0+W6_mean":
            comparisons[f"B0+W6_mean-{system}"] = {
                metric: paired_delta("B0+W6_mean", system, metric)
                for metric in ("event_recall", "AUC-PR", "VUS-PR")
            }

    system_totals = {}
    for system in systems:
        subset = [row for row in output_rows if row["system"] == system]
        system_totals[system] = {
            "series": len(subset),
            "eventful_series": sum(int(row["events"] > 0) for row in subset),
            "events": sum(int(row["events"]) for row in subset),
            "event_hits": sum(int(row["event_hits"]) for row in subset),
            "selected_windows": sum(int(row["selected_windows"]) for row in subset),
            "fully_normal_windows": sum(int(row["fully_normal_windows"]) for row in subset),
            "normal_points": sum(int(row["normal_points"]) for row in subset),
            "p99_false_points": sum(int(row["p99_false_points"]) for row in subset),
            "p99_false_segments": sum(int(row["p99_false_segments"]) for row in subset),
        }
    rescued_by_group, lost_by_group = {}, {}
    for event in event_rows:
        if event["main_category"] == "recovered":
            rescued_by_group[event["group"]] = rescued_by_group.get(event["group"], 0) + 1
        if event["main_category"] == "lost":
            lost_by_group[event["group"]] = lost_by_group.get(event["group"], 0) + 1
    rescue_total = sum(rescued_by_group.values())
    loss_total = sum(lost_by_group.values())
    concentration = {
        "recovered_by_group": rescued_by_group,
        "lost_by_group": lost_by_group,
        "top_recovered_group_share": (
            max(rescued_by_group.values(), default=0) / rescue_total if rescue_total else 0.0
        ),
        "top_lost_group_share": (
            max(lost_by_group.values(), default=0) / loss_total if loss_total else 0.0
        ),
    }
    summary = {
        "cohort_count": len(rows),
        "eventful_series": sum(row["events"] > 0 for row in output_rows if row["system"] == "B0"),
        "systems": list(systems),
        "system_totals": system_totals,
        "group_recall": group_ci,
        "paired_group_recall_vs_B0": comparisons,
        "source_concentration": concentration,
        "event_categories_main_fusion": {
            category: sum(row["main_category"] == category for row in event_rows)
            for category in ("retained", "recovered", "lost", "still_missed")
        },
        "W6_single_hit_main_fusion_missed": sum(row["W6_single_hit_main_fusion_missed"] for row in event_rows),
        "main_fusion_only_hit": sum(row["main_fusion_only_hit"] for row in event_rows),
        "bootstrap_seed": 202712161000,
        "bootstrap_draws": 10000,
        "labels_loaded_after_all_scores": True,
    }
    csv_fields = list(output_rows[0])
    csv_tmp = Path(run_dir) / "series_metrics.csv.tmp"
    with csv_tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    os.replace(csv_tmp, Path(run_dir) / "series_metrics.csv")
    event_fields = list(event_rows[0]) if event_rows else ["id", "group", "event_index", "start", "end"]
    event_tmp = Path(run_dir) / "event_outcomes.csv.tmp"
    with event_tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=event_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(event_rows)
    os.replace(event_tmp, Path(run_dir) / "event_outcomes.csv")
    atomic_json(Path(run_dir) / "summary.json", summary)
    manifest["label_evaluation_status"] = "complete"
    manifest["evaluation_outputs_sha256"] = {
        name: sha256(Path(run_dir) / name)
        for name in ("series_metrics.csv", "event_outcomes.csv", "summary.json")
    }
    manifest["label_evaluation_completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_json(manifest_path, manifest)
    print("LABEL_EVALUATION_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=HERE / "out" / "full")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / "run.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another Part V runner holds {lock_path}") from exc

        rows = metadata_rows()
        torch, enc, s4, b0, L, b_run, cost = load_runtime()
        run_identity = identity(Path(__file__).resolve(), enc, s4, b0, L, b_run, cost)
        manifest_path, manifest = score_manifest(run_dir, run_identity, rows)
        score_dir = run_dir / "scores"
        score_dir.mkdir(exist_ok=True)
        available, _ = torch.cuda.mem_get_info()
        if available < 6 * GIB:
            raise RuntimeError(f"GPU free memory below 6 GiB at startup: {available}")
        if available_bytes() < 6 * GIB:
            raise RuntimeError("MemAvailable below 6 GiB at startup")
        enc.MEMORY_FRACTION = GPU_FRACTION
        torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        encoder_args = SimpleNamespace(
            harness_dir=Path(s4.__file__).parent,
            expected_commit="0be0fc5",
            upstream_src=L.DATA / "S4_BENCH" / "code" / "upstream" / "src",
            weights=Path.home()
            / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
        )
        _, _, _, model, preprocess, *_ = enc.load_encoder(encoder_args)
        model.eval()
        manifest["scoring_started_at"] = manifest.get(
            "scoring_started_at", time.strftime("%Y-%m-%dT%H:%M:%S%z")
        )
        manifest["scoring_status"] = "running"
        atomic_json(manifest_path, manifest)

        for index, row in enumerate(rows, 1):
            sid = row["id"]
            key = L.key(sid)
            output = score_dir / f"{key}.npz"
            sidecar = score_dir / f"{key}.json"
            x, x_sha = load_x_only(L, sid)
            baseline_path = L.STORE / key / "B0.npy"
            if not baseline_path.is_file():
                raise FileNotFoundError(f"missing release FIX240 for {sid}")
            baseline_sha = sha256(baseline_path)
            if verified_score(output, sidecar, row, x_sha, baseline_sha, run_identity):
                print(f"SKIP {index}/{len(rows)} {sid} verified", flush=True)
                del x
                continue

            starts_count = max(0, (row["T"] - WINDOW) // STRIDE + 1)
            host_need, scratch_need, _ = memory_requirements(starts_count, x.nbytes)
            wait_for_resources(sid, host_need, scratch_need, torch)
            outputs, timing = score_one(
                row, x, x_sha, model, preprocess, torch, b0, L, b_run, cost
            )
            if timing["baseline_sha256"] != baseline_sha:
                raise RuntimeError(f"{sid}: FIX240 baseline changed during scoring")
            save_score(output, sidecar, row, outputs, timing, run_identity)
            if not verified_score(output, sidecar, row, x_sha, baseline_sha, run_identity):
                raise RuntimeError(f"{sid}: newly written scores failed verification")
            del outputs, timing
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            manifest["completed_scores"] = index
            manifest["last_completed_id"] = sid
            manifest["last_completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            atomic_json(manifest_path, manifest)
            print(
                f"DONE {index}/{len(rows)} {sid} "
                f"elapsed={json.loads(sidecar.read_text())['timing']['elapsed_seconds']:.1f}s "
                f"MemAvailable={available_bytes()}",
                flush=True,
            )

        for row in rows:
            key = L.key(row["id"])
            x, x_sha = load_x_only(L, row["id"])
            baseline_sha = sha256(L.STORE / key / "B0.npy")
            if not verified_score(
                score_dir / f"{key}.npz",
                score_dir / f"{key}.json",
                row, x_sha, baseline_sha, run_identity,
            ):
                raise RuntimeError(f"cohort is not fully verified: {row['id']}")
            del x
        manifest["completed_scores"] = len(rows)
        manifest["scoring_status"] = "complete"
        manifest["labels_loaded"] = False
        atomic_json(manifest_path, manifest)
        print(
            "ALL_450_SCORES_VERIFIED; beginning the single deferred label evaluation",
            flush=True,
        )
        evaluate_all(run_dir, rows, run_identity, manifest_path, manifest)


if __name__ == "__main__":
    main()
