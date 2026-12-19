"""Build/check a v3-style LUNA8 package without raw labels or event boundaries."""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np

SEED, DRAWS = 202712161000, 10_000
ARMS = (("B0", 240, 60, False), ("S240_S120", 240, 120, True), ("W480_S120", 480, 120, True))
EXPECTED_GEOMETRY = {
    "S240_S120": {"views": 245_007, "scored": 245_007, "references": 173_657},
    "W480_S120": {"views": 244_107, "scored": 244_080, "references": 172_843},
}


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_i64(values) -> str:
    return sha_bytes(np.asarray(values, dtype="<i8").tobytes())


def sha_f32(values) -> str:
    return sha_bytes(np.asarray(values, dtype="<f4").tobytes())


def verify_input_identity(sid, expected_sha, actual_sha):
    if not expected_sha or actual_sha != expected_sha:
        raise ValueError(f"{sid}: current unlabeled input SHA differs from scored run")


def verify_run_identity(current, expected, recovery=None):
    if current == expected:
        return
    if (
        not recovery
        or recovery.get("kind") != "tables_only"
        or recovery.get("scope") != "tables.py"
        or recovery.get("scoring_rerun") is not False
        or recovery.get("label_evaluation_rerun") is not False
    ):
        raise ValueError("current runtime source identity differs from the scored run")

    current_sources = current.get("source_sha256", {})
    expected_sources = expected.get("source_sha256", {})
    if (
        current_sources.get("tables.py") != recovery.get("recovered_sha256")
        or expected_sources.get("tables.py") != recovery.get("original_sha256")
        or {**current, "source_sha256": {
            key: value for key, value in current_sources.items() if key != "tables.py"
        }} != {**expected, "source_sha256": {
            key: value for key, value in expected_sources.items() if key != "tables.py"
        }}
    ):
        raise ValueError("post-run recovery may change only the tables.py fingerprint")


def legal_reference_counts(starts, width, reference_ids):
    starts = np.asarray(starts, dtype=np.int64)
    reference_starts = starts[np.asarray(reference_ids, dtype=np.int64)]
    return (
        np.searchsorted(reference_starts, starts - width, side="right")
        + len(reference_starts)
        - np.searchsorted(reference_starts, starts + width, side="left")
    ).astype(np.int64)


def summarize_legal_reference_counts(rows):
    zero_series, below3_series = [], []
    zero_views = below3_views = 0
    for sid, values in rows:
        counts = np.asarray(values)
        n_zero = int((counts == 0).sum())
        n_below3 = int((counts < 3).sum())
        if n_zero:
            zero_series.append({
                "id": sid, "zero_legal_views": n_zero, "n_views": len(counts),
            })
            zero_views += n_zero
        if n_below3:
            below3_series.append(sid)
            below3_views += n_below3
    zero_series.sort(key=lambda row: row["id"])
    return {
        "zero_legal_series": zero_series,
        "zero_legal_query_views": zero_views,
        "series_with_any_query_below_3_legal_references": sorted(below3_series),
        "series_below_3_count": len(below3_series),
        "query_views_below_3_legal_references": below3_views,
    }


def verify_legal_reference_audit(audit, rows):
    actual = summarize_legal_reference_counts(rows)
    fields = {
        "W480_S120_zero_legal_series": "zero_legal_series",
        "zero_legal_query_views": "zero_legal_query_views",
        "series_with_any_query_below_3_legal_references":
            "series_with_any_query_below_3_legal_references",
        "series_below_3_count": "series_below_3_count",
        "query_views_below_3_legal_references":
            "query_views_below_3_legal_references",
    }
    if any(audit.get(key) != actual[value] for key, value in fields.items()):
        raise ValueError("legal-reference audit differs from packaged geometry")
    if audit.get("zero_legal_series_count") != len(actual["zero_legal_series"]):
        raise ValueError("zero-legal series count differs from packaged geometry")
    return actual


def source_record_is_safe(role, record):
    return (
        isinstance(role, str)
        and role not in ("", ".", "..")
        and Path(role).name == role
        and record.get("file") == f"source/{role}"
    )


def make_view_evidence(starts, width, reference_ids):
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(reference_ids(len(starts)), dtype=np.int64)
    if starts.ndim != 1 or refs.ndim != 1 or not len(refs):
        raise ValueError("view geometry must have nonempty one-dimensional starts/references")
    legal = legal_reference_counts(starts, width, refs)
    return refs, legal, legal > 0


def make_starts(length, width, stride, include_right):
    if length < width:
        raise ValueError(f"T={length} is shorter than W={width}")
    starts = np.arange(0, length - width + 1, stride, dtype=np.int64)
    if include_right and starts[-1] != length - width:
        starts = np.r_[starts, length - width]
    return starts


def paired_sensitivity(metrics, excluded_ids, seed=SEED, draws=DRAWS):
    by = {(row["system"], row["id"]): row for row in metrics}
    group_values = {}
    ids = sorted({row["id"] for row in metrics} - set(excluded_ids))
    for sid in ids:
        base = by["B0", sid]
        if int(base["events"]) == 0:
            continue
        group = base["group"]
        b0_recall = int(base["event_hits"]) / int(base["events"])
        for arm in ("S240_S120", "W480_S120"):
            row = by[arm, sid]
            value = int(row["event_hits"]) / int(row["events"]) - b0_recall
            group_values.setdefault(arm, {}).setdefault(group, []).append(value)
    paired = {
        arm: {group: float(np.mean(values)) for group, values in groups.items()}
        for arm, groups in group_values.items()
    }
    if not paired or len({len(groups) for groups in paired.values()}) != 1:
        raise ValueError("sensitivity arms do not share the same eventful group set")
    keys = sorted(paired["W480_S120"])
    if len(keys) > np.iinfo(np.uint16).max:
        raise ValueError("group count exceeds bootstrap index encoding capacity")
    indices = np.random.default_rng(seed).integers(len(keys), size=(draws, len(keys)))
    estimates = {}
    for arm, values_by_group in paired.items():
        values = np.asarray([values_by_group[key] for key in keys], dtype=np.float64)
        samples = values[indices].mean(axis=1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        estimates[arm] = {
            "mean_pp": float(values.mean() * 100),
            "lower_95_pp": float(lo * 100),
            "upper_95_pp": float(hi * 100),
            "eventful_groups": len(keys),
            "eventful_series": sum(
                1 for sid in ids if int(by["B0", sid]["events"]) > 0
            ),
        }
    return estimates, keys, indices


def _copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _source_paths(runner, runtime):
    _, enc, s4, b0, L, b_run, _ = runtime
    return {
        "runner.py": Path(runner.__file__),
        "tables.py": Path(runner.HERE / "tables.py"),
        "PLAN.md": Path(runner.HERE / "PLAN.md"),
        "package_owner_v3.py": Path(__file__),
        "test_package_owner_v3.py": Path(runner.HERE / "test_package_owner_v3.py"),
        "run_part_v.py": Path(runner.base.__file__),
        "eval_part_v.py": Path(runner.V_DIR / "eval_part_v.py"),
        "cost_trial.py": Path(runner.V_DIR / "cost_trial.py"),
        "encoder.py": Path(enc.__file__),
        "s4_vit4ts.py": Path(s4.__file__),
        "s4_metrics.py": Path(Path(s4.__file__).with_name("s4_metrics.py")),
        "s7_p1.py": Path(b0.__file__),
        "b_run.py": Path(b_run.__file__),
        "xlib.py": Path(L.__file__),
        "metadata.csv": Path(runner.base.METADATA),
        "evaluation_metadata.csv": Path(runner.base.EVAL_METADATA),
    }


def _read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def _environment(runtime, runner):
    import scipy
    import torch
    from threadpoolctl import threadpool_info

    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    blas_config = config.getvalue().replace(str(Path.home()), "$HOME")
    pools = threadpool_info()
    for pool in pools:
        if pool.get("filepath"):
            pool["filepath"] = Path(pool["filepath"]).name
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        gpu = f"unavailable: {exc}"
    repo = Path(os.environ["TSRD_REPO"])
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    thread_vars = (
        "OPENBLAS_NUM_THREADS", "OPENBLAS_CORETYPE", "OMP_NUM_THREADS",
        "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
    )
    return {
        "python": sys.version,
        "python_executable_basename": Path(sys.executable).name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "blas_config": blas_config,
        "threadpools": pools,
        "thread_environment": {key: os.environ.get(key) for key in thread_vars},
        "gpu": gpu,
        "tsrd_repo_commit_at_packaging": commit,
        "capture_scope": "packaging-host snapshot only; scoring-host identity was not captured at launch",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run_identity_source_sha256": runner.run_identity(
            runner.base.metadata_rows(), runtime[2].WEIGHTS_SHA256,
            runtime[1], runtime[2], runtime[3], runtime[4], runtime[5],
        )["source_sha256"],
    }


def _score_artifact(out, key, system, points, coverage, geometry, metadata):
    folder = out / "points" / key
    folder.mkdir(parents=True, exist_ok=True)
    npz_path = folder / f"{system}.npz"
    tmp = npz_path.with_name(npz_path.name + f".{os.getpid()}.tmp")
    meta_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    with tmp.open("wb") as stream:
        np.savez(
            stream,
            points=np.asarray(points, dtype="<f4"),
            coverage=np.asarray(coverage, dtype=np.bool_),
            starts=np.asarray(geometry["starts"], dtype="<i8"),
            reference_ids=np.asarray(geometry["reference_ids"], dtype="<i8"),
            legal_reference_counts=np.asarray(geometry["legal_reference_counts"], dtype="<i8"),
            query_scored=np.asarray(geometry["query_scored"], dtype=np.bool_),
            query_legal=np.asarray(geometry["query_legal"], dtype=np.bool_),
            meta_json=np.asarray(meta_json),
        )
    os.replace(tmp, npz_path)
    metadata["npz_sha256"] = sha_file(npz_path)
    metadata["npz_file"] = npz_path.relative_to(out).as_posix()
    sidecar = folder / f"{system}.json"
    sidecar.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    return npz_path, sidecar


def _write_sums(root):
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    (root / "SHA256SUMS").write_text(
        "".join(f"{sha_file(path)}  {path.relative_to(root).as_posix()}\n" for path in files)
    )
    return files


def build(work: Path, output: Path, archive: Path):
    work, output, archive = work.expanduser().resolve(), output.expanduser().resolve(), archive.expanduser().resolve()
    if output.exists() or archive.exists():
        raise FileExistsError(f"refusing to overwrite {output} or {archive}")
    full = work / "full"
    full_status = json.loads((full / "status.json").read_text())
    smoke = json.loads((work / "smoke/smoke_status.json").read_text())
    if (
        full_status.get("phase") != "complete"
        or full_status.get("labels_loaded") is not True
        or full_status.get("scoring_status") != "complete"
        or smoke.get("phase") != "complete"
        or smoke.get("all_checks_passed") is not True
        or smoke.get("run_identity") != full_status.get("run_identity")
    ):
        raise ValueError("full result and its exact smoke proof must both be complete")

    os.environ.setdefault("TSRD_REPO", str(Path.home() / "tsrd-core"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import runner

    runtime = runner.base.load_runtime()
    current_identity = runner.run_identity(
        runner.base.metadata_rows(), full_status["run_identity"]["weights_sha256"],
        runtime[1], runtime[2], runtime[3], runtime[4], runtime[5],
    )
    table_recovery = full_status.get("post_run_recovery")
    verify_run_identity(current_identity, full_status["run_identity"], table_recovery)
    _, _, _, b0, L, _, _ = runtime
    source_paths = _source_paths(runner, runtime)
    for role, path in source_paths.items():
        expected = full_status["run_identity"]["source_sha256"].get(role)
        if role == "tables.py" and table_recovery:
            expected = table_recovery["recovered_sha256"]
        actual = sha_file(path)
        if role in full_status["run_identity"]["source_sha256"] and expected != actual:
            raise ValueError(f"run source changed: {role} {actual} != {expected}")

    for name, expected in full_status.get("outputs", {}).items():
        if sha_file(full / name) != expected:
            raise ValueError(f"full output changed or is missing: {name}")
    import tables
    if not tables.check(full):
        raise ValueError("tables.py --check failed on the completed full output")

    rows = runner.base.metadata_rows()
    if len(rows) != 450:
        raise ValueError(f"expected 450 E0 rows, found {len(rows)}")
    metrics = _read_csv(full / "series_metrics.csv")
    full_manifest_rows = _read_csv(full / "scores_manifest.csv")
    full_manifest = {item["id"]: item for item in full_manifest_rows}
    metadata_rows = _read_csv(runner.base.METADATA)
    eval_rows = _read_csv(runner.base.EVAL_METADATA)
    if (
        len(metrics) != 450 * 3 or len(metadata_rows) != 450 or len(eval_rows) != 450
        or len(full_manifest_rows) != 450 or len(full_manifest) != 450
    ):
        raise ValueError("E0 roster or result CSV row count mismatch")

    output.mkdir(parents=True)
    (output / "points").mkdir()
    (output / "source").mkdir()
    (output / "results").mkdir()
    aggregates = {
        arm: {"views": 0, "scored": 0, "references": 0}
        for arm in ("S240_S120", "W480_S120")
    }
    w480_legal_rows = []
    for row in rows:
        sid, length, train_end = row["id"], int(row["T"]), int(row["train_end"])
        key = L.key(sid)
        source_npz = full / "scores" / f"{key}.npz"
        sidecar_path = full / "scores" / f"{key}.json"
        sidecar = json.loads(sidecar_path.read_text())
        manifest_row = full_manifest.get(sid)
        if manifest_row is None:
            raise ValueError(f"{sid}: missing completed-run score manifest row")
        if sidecar["id"] != sid or sidecar["run_identity"] != full_status["run_identity"]:
            raise ValueError(f"{sid}: score sidecar identity mismatch")
        x, actual_x_sha = runner.base.load_x_only(L, sid)
        verify_input_identity(sid, sidecar["x_sha256"], actual_x_sha)
        verify_input_identity(sid, manifest_row["x_sha256"], actual_x_sha)
        x_sha = actual_x_sha
        del x
        if (
            sha_file(sidecar_path) != manifest_row["sidecar_sha256"]
            or sha_file(source_npz) != manifest_row["new_score_npz_sha256"]
        ):
            raise ValueError(f"{sid}: score/sidecar SHA differs from completed-run manifest")
        baseline, baseline_sha = runner.load_partv_b0(sid, L)
        if (
            baseline_sha != sidecar["baseline_sha256"]
            or baseline_sha != manifest_row["baseline_npz_sha256"]
        ):
            raise ValueError(f"{sid}: B0 baseline fingerprint mismatch")
        if not runner.valid_score(
            source_npz, sidecar_path, row, full_status["run_identity"],
            x_sha, baseline_sha,
        ):
            raise ValueError(f"{sid}: full per-series score failed validation")
        with np.load(source_npz, allow_pickle=False) as archive_in:
            arm_points = {name: np.asarray(archive_in[name]) for name, *_ in runner.ARMS}
            if str(archive_in["id"].item()) != sid:
                raise ValueError(f"{sid}: output NPZ ID mismatch")
        system_points = {"B0": baseline, **arm_points}
        for system, width, stride, append_right in ARMS:
            starts = (
                runner.view_starts(length, width, stride)
                if append_right
                else np.arange(0, length - width + 1, stride, dtype=np.int64)
            )
            refs, legal, query_legal = make_view_evidence(
                starts, width, b0.reference_ids
            )
            query_mask = query_legal
            geometry = {
                "starts": starts,
                "reference_ids": refs,
                "legal_reference_counts": legal,
                "query_scored": query_mask,
                "query_legal": query_legal,
            }
            if system != "B0":
                recorded = sidecar["arms"][system]
                if (
                    len(starts) != recorded["n_views"]
                    or len(refs) != recorded["n_references"]
                    or sha_i64(starts) != recorded["starts_sha256"]
                    or sha_i64(legal) != recorded["legal_reference_counts_sha256"]
                    or int(query_mask.sum()) != recorded["scored_query_views"]
                    or int((~query_mask).sum()) != recorded["zero_legal_query_views"]
                ):
                    raise ValueError(f"{sid}/{system}: reconstructed view evidence mismatch")
                aggregates[system]["views"] += len(starts)
                aggregates[system]["scored"] += int(query_mask.sum())
                aggregates[system]["references"] += len(refs)
                if system == "W480_S120":
                    w480_legal_rows.append((sid, legal.copy()))
            points = np.asarray(system_points[system])
            if points.shape != (length,) or points.dtype != np.float32 or not np.isfinite(points).all():
                raise ValueError(f"{sid}/{system}: invalid point score array")
            coverage = np.isfinite(points)
            identity_source = sidecar["run_identity"]["source_sha256"]
            if system == "B0":
                score_source_sha = baseline_sha
                timing = {"source": "immutable Part V L12_B0; verified against S7 B0 release"}
            else:
                score_source_sha = sidecar["npz_sha256"]
                timing = sidecar["arms"][system]
            view_info = {
                "starts_sha256": sha_i64(starts),
                "reference_ids_sha256": sha_i64(refs),
                "legal_reference_counts_sha256": sha_i64(legal),
                "query_scored_mask_sha256": sha_bytes(query_mask.astype(np.uint8).tobytes()),
                "query_legal_mask_sha256": sha_bytes(query_legal.astype(np.uint8).tobytes()),
                "coverage_mask_sha256": sha_bytes(coverage.astype(np.uint8).tobytes()),
                "n_views": len(starts), "n_references": len(refs),
                "scored_query_views": int(query_mask.sum()),
                "zero_legal_query_views": int((~query_legal).sum()),
                "legal_reference_min_all_queries": int(legal.min()),
                "legal_reference_max": int(legal.max()),
            }
            record = {
                "id": sid, "key": key, "system": system,
                "T": length, "train_end": train_end,
                "input_x_sha256": x_sha,
                "weights_sha256": sidecar["run_identity"]["weights_sha256"],
                "run_identity": sidecar["run_identity"],
                "runner_sha256": identity_source["runner.py"],
                "plan_sha256": identity_source["PLAN.md"],
                "tables_sha256": identity_source["tables.py"],
                "source_score_sha256": score_source_sha,
                "source_new_scores_npz_sha256": sidecar["npz_sha256"] if system != "B0" else None,
                "source_score_sidecar_sha256": sha_file(sidecar_path),
                "point_sha256": sha_f32(points),
                "point_dtype": "<f4", "point_shape": [length],
                "finite_points": int(coverage.sum()),
                "window": width, "stride": stride,
                "right_endpoint_view_added": append_right,
                "view_geometry": view_info,
                "score_timing_and_resources": timing,
            }
            _score_artifact(
                output, key, system, points, coverage,
                geometry, record,
            )
    if aggregates != EXPECTED_GEOMETRY:
        raise ValueError(f"full E0 view totals differ from review9: {aggregates}")
    legal_audit = summarize_legal_reference_counts(w480_legal_rows)
    zero_ids = legal_audit["zero_legal_series"]
    under3_ids = legal_audit["series_with_any_query_below_3_legal_references"]
    under3_views = legal_audit["query_views_below_3_legal_references"]
    if (len(zero_ids), sum(item["zero_legal_views"] for item in zero_ids),
            len(under3_ids), under3_views) != (9, 27, 27, 106):
        raise ValueError("full E0 legal-reference audit differs from review9's 9/27 and 27/106")

    zero_id_set = {item["id"] for item in zero_ids}
    sensitivity, sensitivity_groups, sensitivity_indices = paired_sensitivity(
        metrics, zero_id_set
    )
    index_path = output / f"sensitivity_bootstrap_indices_n{len(sensitivity_groups)}.u16le"
    index_path.write_bytes(sensitivity_indices.astype("<u2", copy=False).tobytes(order="C"))
    sensitivity_doc = {
        "status": "secondary_posthoc_sensitivity",
        "excluded_rule": "exclude the 9 E0 IDs with at least one W480/S120 query view having zero legal references",
        "excluded_ids": sorted(zero_id_set),
        "excluded_series": len(zero_id_set),
        "retained_series": 450 - len(zero_id_set),
        "estimates": sensitivity,
        "bootstrap": {
            "seed": SEED, "draws": DRAWS, "method": "NumPy default_rng; percentile 2.5/97.5",
            "groups": len(sensitivity_groups),
            "group_ids": sensitivity_groups,
            "groups_sha256": sha_bytes("\n".join(sensitivity_groups).encode()),
            "indices_file": index_path.name,
            "indices_sha256": sha_file(index_path),
            "dtype": "uint16-le-row-major",
        },
        "does_not_replace_preregistered_primary_readout": True,
    }
    (output / "sensitivity_excluding_zero_legal.json").write_text(
        json.dumps(sensitivity_doc, sort_keys=True, indent=2) + "\n"
    )
    legal_audit["W480_S120_zero_legal_series"] = legal_audit.pop("zero_legal_series")
    legal_audit["zero_legal_series_count"] = len(zero_ids)
    legal_audit["totals"] = aggregates
    (output / "zero_legal_reference_audit.json").write_text(
        json.dumps(legal_audit, sort_keys=True, indent=2) + "\n"
    )
    sensitivity_fields = ("id", "group", "stratum", "input_sha256", "system", "events", "event_hits")
    with (output / "sensitivity_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sensitivity_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in sensitivity_fields} for row in metrics)
    _copy(full / "scores_manifest.csv", output / "scores_manifest.csv")
    for name, source in (
        ("summary.json", full / "summary.json"),
        ("series_metrics.csv", full / "series_metrics.csv"),
        ("scores_manifest.csv", full / "scores_manifest.csv"),
        ("tables.md", full / "tables.md"),
        ("full_run.log", full / "run.log"),
        ("full_status.json", full / "status.json"),
        ("smoke_status.json", work / "smoke/smoke_status.json"),
        ("smoke_status_record.json", work / "smoke/status.json"),
        ("launch.json", full / "launch.json"),
        ("GPU_PREFLIGHT.txt", work / "GPU_PREFLIGHT.txt"),
        ("launcher.log", work / "launcher.log"),
    ):
        if source.is_file():
            _copy(source, output / "results" / name)
    for name in json.loads((full / "summary.json").read_text()).get("bootstrap_index_files", {}).values():
        _copy(full / name["file"], output / "results" / name["file"])
    _copy(runner.base.METADATA, output / "metadata.csv")
    _copy(runner.base.EVAL_METADATA, output / "evaluation_metadata.csv")
    for role, source in source_paths.items():
        _copy(source, output / "source" / role)
    source_map = {
        role: {
            "file": f"source/{role}",
            "sha256": sha_file(path),
        }
        for role, path in source_paths.items()
    }
    (output / "code.json").write_text(
        json.dumps({
            "run_identity": full_status["run_identity"],
            "artifact_identity": current_identity,
            "sources": source_map,
            "package_builder_sha256": sha_file(Path(__file__)),
        }, sort_keys=True, indent=2) + "\n"
    )
    execution = _environment(runtime, runner)
    execution["scoring_launch_record"] = json.loads((full / "launch.json").read_text())
    (output / "execution.json").write_text(
        json.dumps(execution, sort_keys=True, indent=2) + "\n"
    )
    (output / "package.json").write_text(
        json.dumps({
            "schema": "LUNA8-owner-recompute-v3",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cohort_count": 450,
            "systems": ["B0", "S240_S120", "W480_S120"],
            "scores": "points/<key>/<system>.npz and matching JSON",
            "view_data": "starts, reference_ids, legal_reference_counts, query_scored (legal-reference mask), query_legal, and point coverage are stored in each NPZ",
            "labels_included": False,
            "raw_labels_included": False,
            "event_boundary_intervals_included": False,
            "label_derived_aggregate_metrics_included": True,
            "sensitivity_metrics_are_aggregate_event_hit_counts": True,
            "reference_review": "review9 §5 items 5-6",
            "geometry_totals": aggregates,
            "post_run_recovery": table_recovery,
        }, sort_keys=True, indent=2) + "\n"
    )
    _write_sums(output)
    check(output)
    _write_archive(output, archive)
    return {
        "directory": str(output),
        "archive": str(archive),
        "archive_sha256": sha_file(archive),
        "sha256sums_sha256": sha_file(output / "SHA256SUMS"),
        "file_count_including_sha256sums": sum(1 for p in output.rglob("*") if p.is_file()),
        "directory_file_bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
        "archive_bytes": archive.stat().st_size,
        "geometry": aggregates,
        "sensitivity": sensitivity,
    }


def _write_archive(root: Path, archive: Path):
    root, archive = root.resolve(), archive.resolve()
    try:
        archive.relative_to(root)
    except ValueError:
        pass
    else:
        raise ValueError("archive must be outside the package directory")
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_name(archive.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("xb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode="w|") as tar:
                    for path in sorted(root.rglob("*")):
                        if not path.is_file():
                            continue
                        info = tar.gettarinfo(str(path), arcname=f"{root.name}/{path.relative_to(root).as_posix()}")
                        info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        info.mtime = 0
                        with path.open("rb") as stream:
                            tar.addfile(info, stream)
        # Hard-linking is atomic and fails rather than replacing an existing archive.
        os.link(tmp, archive)
        _check_archive(root, archive)
    finally:
        tmp.unlink(missing_ok=True)


def _check_archive(root: Path, archive: Path):
    expected = {
        f"{root.name}/{path.relative_to(root).as_posix()}": sha_file(path)
        for path in root.rglob("*") if path.is_file()
    }
    with tarfile.open(archive, "r:gz") as tar:
        members = [member for member in tar.getmembers() if member.isfile()]
        if {member.name for member in members} != set(expected):
            raise ValueError("archive file roster differs from package directory")
        for member in members:
            stream = tar.extractfile(member)
            if stream is None or sha_bytes(stream.read()) != expected[member.name]:
                raise ValueError(f"archive content mismatch: {member.name}")


def _validate_package_roster(paths, bootstrap_files=()):
    top_level = {
        "code.json", "execution.json", "evaluation_metadata.csv", "metadata.csv",
        "package.json", "scores_manifest.csv", "sensitivity_metrics.csv",
        "sensitivity_excluding_zero_legal.json", "zero_legal_reference_audit.json",
    }
    source_files = {
        "PLAN.md", "b_run.py", "cost_trial.py", "encoder.py",
        "eval_part_v.py", "evaluation_metadata.csv", "metadata.csv",
        "package_owner_v3.py", "run_part_v.py", "runner.py", "s4_metrics.py",
        "s4_vit4ts.py", "s7_p1.py", "tables.py", "test_package_owner_v3.py",
        "xlib.py",
    }
    result_files = {
        "GPU_PREFLIGHT.txt", "full_run.log", "full_status.json", "launch.json",
        "launcher.log", "scores_manifest.csv", "series_metrics.csv",
        "smoke_status.json", "smoke_status_record.json", "summary.json", "tables.md",
    }
    for name in paths:
        parts = Path(name).parts
        if name in top_level or name in bootstrap_files:
            continue
        if len(parts) == 2 and parts[0] == "source" and parts[1] in source_files:
            continue
        if len(parts) == 2 and parts[0] == "results":
            if parts[1] in result_files or name in bootstrap_files:
                continue
        if len(parts) == 3 and parts[0] == "points":
            if (
                len(parts[1]) == 24
                and all(char in "0123456789abcdef" for char in parts[1])
                and parts[2] in {"B0.npz", "B0.json", "S240_S120.npz",
                                 "S240_S120.json", "W480_S120.npz",
                                 "W480_S120.json"}
            ):
                continue
        raise ValueError(f"unexpected package file (possible label leak): {name}")


def check(root: Path):
    root = Path(root)
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        raise ValueError("SHA256SUMS missing")
    lines = sums.read_text().splitlines()
    entries = {}
    names = []
    for line in lines:
        digest, name = line.split("  ", 1)
        if name in entries or len(digest) != 64:
            raise ValueError("invalid SHA256SUMS")
        entries[name] = digest
        names.append(name)
    if names != sorted(names):
        raise ValueError("SHA256SUMS paths are not sorted")
    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS"
    }
    package = json.loads((root / "package.json").read_text())
    sensitivity = json.loads((root / "sensitivity_excluding_zero_legal.json").read_text())
    summary = json.loads((root / "results/summary.json").read_text())
    sensitivity_index = sensitivity["bootstrap"]["indices_file"]
    if Path(sensitivity_index).name != sensitivity_index:
        raise ValueError("sensitivity bootstrap index path must be a basename")
    bootstrap_files = {sensitivity_index}
    for record in summary.get("bootstrap_index_files", {}).values():
        name = record["file"]
        if Path(name).name != name:
            raise ValueError("result bootstrap index path must be a basename")
        bootstrap_files.add(f"results/{name}")
    _validate_package_roster(actual_files, bootstrap_files)
    if set(entries) != actual_files:
        raise ValueError("SHA256SUMS file roster mismatch")
    for name, digest in entries.items():
        if sha_file(root / name) != digest:
            raise ValueError(f"SHA mismatch: {name}")
    if (
        package.get("schema") != "LUNA8-owner-recompute-v3"
        or package.get("cohort_count") != 450
        or package.get("systems") != ["B0", "S240_S120", "W480_S120"]
        or package.get("labels_included") is not False
        or package.get("raw_labels_included") is not False
        or package.get("event_boundary_intervals_included") is not False
        or package.get("label_derived_aggregate_metrics_included") is not True
        or (root / "results/event_hits.csv").exists()
    ):
        raise ValueError("unexpected package schema or label policy")
    code = json.loads((root / "code.json").read_text())
    full_status = json.loads((root / "results/full_status.json").read_text())
    recovery = full_status.get("post_run_recovery")
    if package.get("post_run_recovery") != recovery:
        raise ValueError("package recovery record differs from completed-run status")
    copied_result_map = {
        "scores_manifest.csv": root / "scores_manifest.csv",
        "series_metrics.csv": root / "results/series_metrics.csv",
        "summary.json": root / "results/summary.json",
        "tables.md": root / "results/tables.md",
    }
    for name, path in copied_result_map.items():
        if full_status.get("outputs", {}).get(name) != sha_file(path):
            raise ValueError(f"completed-run output fingerprint mismatch: {name}")
    summary = json.loads((root / "results/summary.json").read_text())
    for record in summary.get("bootstrap_index_files", {}).values():
        packaged = root / "results" / record["file"]
        if sha_file(packaged) != full_status.get("outputs", {}).get(record["file"]):
            raise ValueError(f"bootstrap output fingerprint mismatch: {record['file']}")
    run_identity = code["run_identity"]
    if run_identity != full_status["run_identity"]:
        raise ValueError("packaged code identity differs from the completed run")
    artifact_identity = code.get("artifact_identity")
    verify_run_identity(artifact_identity, run_identity, recovery)
    sources = code["sources"]
    for role, record in sources.items():
        if (
            not source_record_is_safe(role, record)
            or sha_file(root / record["file"]) != record.get("sha256")
        ):
            raise ValueError(f"packaged source record mismatch: {role}")
    for role, expected in run_identity["source_sha256"].items():
        if role == "tables.py" and recovery:
            expected = recovery["recovered_sha256"]
        record = sources.get(role)
        if (
            record is None
            or not source_record_is_safe(role, record)
            or record["sha256"] != expected
            or sha_file(root / record["file"]) != expected
        ):
            raise ValueError(f"packaged run source mismatch: {role}")
    builder = sources["package_owner_v3.py"]
    if (
        builder.get("file") != "source/package_owner_v3.py"
        or builder["sha256"] != code["package_builder_sha256"]
        or sha_file(root / builder["file"]) != code["package_builder_sha256"]
    ):
        raise ValueError("packaged builder source hash mismatch")
    manifest_by_id = {
        row["id"]: row for row in _read_csv(root / "scores_manifest.csv")
    }
    points_root = root / "points"
    npzs = sorted(points_root.glob("*/*.npz"))
    if len(npzs) != 450 * 3:
        raise ValueError(f"expected 1350 score NPZ files, found {len(npzs)}")
    roster = {system: set() for system in ("B0", "S240_S120", "W480_S120")}
    aggregate = {
        system: {"views": 0, "scored": 0, "references": 0}
        for system in ("S240_S120", "W480_S120")
    }
    w480_legal_rows = []
    geometry_definition = {
        system: (width, stride, endpoint)
        for system, width, stride, endpoint in ARMS
    }
    for npz in npzs:
        sidecar = npz.with_suffix(".json")
        meta = json.loads(sidecar.read_text())
        system = meta["system"]
        if (
            system not in roster or npz.stem != system or npz.parent.name != meta["key"]
            or meta["key"] != hashlib.sha256(meta["id"].encode()).hexdigest()[:24]
            or meta["id"] in roster[system]
        ):
            raise ValueError(f"invalid score identity/path: {npz}")
        roster[system].add(meta["id"])
        manifest = manifest_by_id.get(meta["id"])
        if (
            manifest is None
            or meta["run_identity"] != run_identity
            or meta["weights_sha256"] != run_identity["weights_sha256"]
            or meta["runner_sha256"] != run_identity["source_sha256"]["runner.py"]
            or meta["plan_sha256"] != run_identity["source_sha256"]["PLAN.md"]
            or meta["tables_sha256"] != run_identity["source_sha256"]["tables.py"]
            or meta["input_x_sha256"] != manifest["x_sha256"]
            or meta["source_score_sidecar_sha256"] != manifest["sidecar_sha256"]
            or meta["T"] != int(manifest["T"])
            or meta["train_end"] != int(manifest["train_end"])
            or (
                system == "B0"
                and (
                    meta["source_new_scores_npz_sha256"] is not None
                    or meta["source_score_sha256"] != manifest["baseline_npz_sha256"]
                )
            )
            or (
                system != "B0"
                and (
                    meta["source_new_scores_npz_sha256"] != manifest["new_score_npz_sha256"]
                    or meta["source_score_sha256"] != manifest["new_score_npz_sha256"]
                )
            )
        ):
            raise ValueError(f"score manifest identity mismatch: {npz}")
        if (
            (meta["window"], meta["stride"], meta["right_endpoint_view_added"])
            != geometry_definition[system]
        ):
            raise ValueError(f"unexpected view settings: {npz}")
        if meta["npz_sha256"] != sha_file(npz):
            raise ValueError(f"sidecar NPZ SHA mismatch: {npz}")
        embedded_meta = {
            key: value for key, value in meta.items()
            if key not in ("npz_sha256", "npz_file")
        }
        with np.load(npz, allow_pickle=False) as archive:
            if set(archive.files) != {
                "points", "coverage", "starts", "reference_ids",
                "legal_reference_counts", "query_scored", "query_legal", "meta_json",
            }:
                raise ValueError(f"unexpected score NPZ fields: {npz}")
            if json.loads(str(archive["meta_json"].item())) != embedded_meta:
                raise ValueError(f"embedded metadata mismatch: {npz}")
            points = archive["points"]
            coverage = archive["coverage"]
            starts = archive["starts"]
            refs = archive["reference_ids"]
            legal = archive["legal_reference_counts"]
            query_scored = archive["query_scored"]
            query_legal = archive["query_legal"]
            expected_starts = make_starts(
                meta["T"], meta["window"], meta["stride"],
                meta["right_endpoint_view_added"],
            )
            expected_refs = (
                np.arange(len(expected_starts), dtype=np.int64)
                if len(expected_starts) <= 1500
                else np.unique(np.linspace(0, len(expected_starts) - 1, 1500, dtype=np.int64))
            )
            expected_legal = legal_reference_counts(
                expected_starts, meta["window"], expected_refs
            )
            if (
                meta["point_dtype"] != "<f4"
                or points.dtype != np.dtype("<f4") or points.shape != (meta["T"],)
                or coverage.dtype != np.bool_ or coverage.shape != points.shape
                or not coverage.all() or not np.isfinite(points).all()
                or starts.dtype != np.dtype("<i8")
                or refs.dtype != np.dtype("<i8")
                or legal.dtype != np.dtype("<i8")
                or query_scored.dtype != np.bool_
                or query_legal.dtype != np.bool_
                or len(starts) != meta["view_geometry"]["n_views"]
                or len(refs) != meta["view_geometry"]["n_references"]
                or len(legal) != len(starts) or len(query_scored) != len(starts)
                or len(query_legal) != len(starts)
                or not np.array_equal(starts, expected_starts)
                or not np.array_equal(refs, expected_refs)
                or not np.array_equal(legal, expected_legal)
                or sha_f32(points) != meta["point_sha256"]
                or sha_bytes(coverage.astype(np.uint8).tobytes()) != meta["view_geometry"]["coverage_mask_sha256"]
                or sha_i64(starts) != meta["view_geometry"]["starts_sha256"]
                or sha_i64(refs) != meta["view_geometry"]["reference_ids_sha256"]
                or sha_i64(legal) != meta["view_geometry"]["legal_reference_counts_sha256"]
                or sha_bytes(query_scored.astype(np.uint8).tobytes()) != meta["view_geometry"]["query_scored_mask_sha256"]
                or sha_bytes(query_legal.astype(np.uint8).tobytes()) != meta["view_geometry"]["query_legal_mask_sha256"]
                or not np.array_equal(query_legal, legal > 0)
                or not np.array_equal(query_scored, query_legal)
                or int(query_scored.sum()) != meta["view_geometry"]["scored_query_views"]
                or int((~query_legal).sum()) != meta["view_geometry"]["zero_legal_query_views"]
                or int(legal.min()) != meta["view_geometry"]["legal_reference_min_all_queries"]
                or int(legal.max()) != meta["view_geometry"]["legal_reference_max"]
            ):
                raise ValueError(f"array/metadata mismatch: {npz}")
            if system != "B0":
                aggregate[system]["views"] += len(starts)
                aggregate[system]["scored"] += int(query_scored.sum())
                aggregate[system]["references"] += len(refs)
                if system == "W480_S120":
                    w480_legal_rows.append((meta["id"], legal.copy()))
    expected_ids = {row["id"] for row in _read_csv(root / "evaluation_metadata.csv")}
    manifest_ids = {row["id"] for row in _read_csv(root / "scores_manifest.csv")}
    if (
        len(expected_ids) != 450
        or manifest_ids != expected_ids
        or any(ids != expected_ids for ids in roster.values())
    ):
        raise ValueError("score package does not contain the same 450 IDs in all systems")
    if aggregate != EXPECTED_GEOMETRY or package.get("geometry_totals") != aggregate:
        raise ValueError("score package geometry totals do not match the frozen cohort")
    execution = json.loads((root / "execution.json").read_text())
    if (
        execution.get("run_identity_source_sha256") != artifact_identity["source_sha256"]
        or execution.get("capture_scope")
        != "packaging-host snapshot only; scoring-host identity was not captured at launch"
        or execution.get("scoring_launch_record") != json.loads(
            (root / "results/launch.json").read_text()
        )
    ):
        raise ValueError("execution provenance source identity mismatch")
    excluded = set(sensitivity["excluded_ids"])
    audit = json.loads((root / "zero_legal_reference_audit.json").read_text())
    verify_legal_reference_audit(audit, w480_legal_rows)
    audit_ids = {
        item["id"] for item in audit["W480_S120_zero_legal_series"]
    }
    if (
        excluded != audit_ids
        or sensitivity["excluded_series"] != len(excluded)
        or sensitivity["retained_series"] != 450 - len(excluded)
        or sensitivity["status"] != "secondary_posthoc_sensitivity"
        or sensitivity["does_not_replace_preregistered_primary_readout"] is not True
        or len(excluded) != 9
        or audit["zero_legal_series_count"] != 9
        or audit["zero_legal_query_views"] != 27
        or audit["series_below_3_count"] != 27
        or audit["query_views_below_3_legal_references"] != 106
        or audit["totals"] != aggregate
    ):
        raise ValueError("zero-legal sensitivity does not match its geometry audit")
    metrics = _read_csv(root / "sensitivity_metrics.csv")
    estimates, group_ids, indices = paired_sensitivity(
        metrics, excluded, seed=SEED, draws=DRAWS
    )
    bootstrap = sensitivity["bootstrap"]
    expected_index_bytes = indices.astype("<u2", copy=False).tobytes(order="C")
    index_name = bootstrap["indices_file"]
    if (
        index_name != f"sensitivity_bootstrap_indices_n{len(group_ids)}.u16le"
        or bootstrap["seed"] != SEED
        or bootstrap["draws"] != DRAWS
        or bootstrap["group_ids"] != group_ids
        or bootstrap["groups"] != len(group_ids)
        or bootstrap["groups_sha256"] != sha_bytes("\n".join(group_ids).encode())
        or bootstrap["indices_sha256"] != sha_bytes(expected_index_bytes)
        or (root / index_name).read_bytes() != expected_index_bytes
        or sensitivity["estimates"] != estimates
    ):
        raise ValueError("secondary sensitivity estimate/bootstrap is not reproducible")
    print(f"PACKAGE_CHECK_PASS files={len(actual_files)+1} scores={len(npzs)} sha256sums={sha_file(sums)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path.home() / "explore_2612/S12_LUNA8")
    parser.add_argument("--output", type=Path, default=Path.home() / "explore_2612/S12_LUNA8/owner_v3")
    parser.add_argument("--archive", type=Path, default=Path.home() / "explore_2612/S12_LUNA8/owner_v3.tar.gz")
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check:
        check(args.check)
    else:
        print(json.dumps(build(args.work, args.output, args.archive), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
