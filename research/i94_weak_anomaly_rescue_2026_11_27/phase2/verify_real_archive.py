"""Replay the frozen Issue 94 real-data scores on CPU.

From the Issue 94 research directory on kuo, run with the Phase 1 venv:
    python -B phase2/verify_real_archive.py --repo ../.. --output phase2/real_archive_audit.json
"""
import argparse
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd

REVISION = "547f3e9eaf05350cd5defa0f00d2c942db540a3d"
REAL = Path("research/i94_weak_anomaly_rescue_2026_11_27/phase1/real_applicability")
SCORE_ARCHIVE = "i94_scores_meta.tar.gz"
ARCHIVE_SHA256 = "20a7d8e7d63edb39d4bcce8f48505edf7f6731d92d97ad652b2c29c7477d9372"
TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def maximum_deltas(replay, published, keys, metrics):
    require(len(replay) == len(published), "Published and replay row counts differ")
    paired = replay.merge(published, on=keys, suffixes=("_replay", "_published"), validate="one_to_one")
    require(len(paired) == len(replay), "Published and replay keys differ")
    deltas = {}
    for metric in metrics:
        actual = paired[f"{metric}_replay"].to_numpy(dtype=float)
        expected = paired[f"{metric}_published"].to_numpy(dtype=float)
        missing = np.isnan(expected)
        require(np.array_equal(np.isnan(actual), missing), f"{metric} missingness differs")
        delta = float(np.max(np.abs(actual[~missing] - expected[~missing])))
        require(delta <= TOLERANCE, f"{metric} replay differed by {delta:.12g}")
        deltas[metric] = delta
    return deltas


def audit(repo, raw_root):
    def read_pinned(name):
        return subprocess.check_output(["git", "-C", str(repo), "show", f"{REVISION}:{REAL / name}"])

    def read_csv(name):
        return pd.read_csv(io.BytesIO(read_pinned(name)))

    evaluator = repo / REAL / "i94_semisyn_eval.py"
    require(evaluator.read_bytes() == read_pinned(evaluator.name), "Phase 1 evaluator differs from the pinned revision")
    sys.path.insert(0, str(evaluator.parent))
    import i94_semisyn_eval as ev

    archive = read_pinned(SCORE_ARCHIVE)
    digest = hashlib.sha256(archive).hexdigest()
    require(digest == ARCHIVE_SHA256, "Archive SHA-256 differs")
    runs = defaultdict(dict)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if member.isfile():
                run, name = member.name.split("/", 1)
                require(name not in runs[run], f"Duplicate archive member {member.name}")
                runs[run][name] = tar.extractfile(member).read()
    expected_counts = {"out_inj": 42, "out_nat": 334, "out_fix": 42}
    require(set(runs) == set(expected_counts), "Archived runs differ")
    for run, files in runs.items():
        manifest = json.loads(files["run_summary.json"])["scores_manifest"]
        score_names = {name.split("/", 1)[1] for name in files if name.startswith("scores/")}
        meta_names = {Path(name).stem for name in files if name.startswith("meta/")}
        require(set(manifest) == score_names, f"{run} score manifest coverage differs")
        require({Path(name).stem for name in score_names} == meta_names, f"{run} scores and metadata differ")
        require(len(manifest) == expected_counts[run], f"{run} score count differs")
        for name, expected in manifest.items():
            require(hashlib.sha256(files[f"scores/{name}"]).hexdigest() == expected, f"Digest differs for {run}/{name}")

    selection = json.loads(runs["out_inj"]["selection.json"])
    registry = {name: (bench, source) for bench, name, source in selection["sel"] + selection["nat"]}
    raw_dirs = {
        "expand": raw_root / "e_expand/data/raw",
        "confirm": raw_root / "e_confirm/data/raw",
        "vlm": raw_root / "VLM4TS/data/raw",
    }
    ratios = read_csv("p1_survey.csv").set_index("series")["ratio_q"]
    natural_rows = []
    semi_rows = []
    fix_rows = []
    score_length_pairs = set()
    raw_length_count = 0
    natural_windows = high_ratio_windows = semi_base_windows = semi_windows = 0
    natural_window_counts = []

    for run in ("out_inj", "out_nat", "out_fix"):
        files = runs[run]
        for path, contents in files.items():
            if not path.startswith("meta/"):
                continue
            meta = json.loads(contents)
            name, coverage = meta["series"], meta["Tc"]
            n_win = meta["n_win"]
            require(coverage == 240 + 60 * (n_win - 1), f"{name} has inconsistent coverage")
            with np.load(io.BytesIO(files[f"scores/{name}.npz"])) as scores:
                for key in scores.files:
                    score = scores[key]
                    require(score.ndim == 1 and np.isfinite(score).all(), f"{name}/{key} has invalid scores")
                    require(len(score) >= coverage, f"{name}/{key} falls short of the covered prefix")
                    score_length_pairs.add((len(score) - coverage, meta["T"] - coverage))
                if run == "out_fix":
                    fix_rows.extend(ev.eval_fix(meta, scores))
                    continue

                bench, source = registry[name]
                raw = pd.read_csv(raw_dirs[source] / f"{name}.csv", usecols=["value"])
                require(bench == meta["bench"] and len(raw) == meta["T"], f"{name} source differs")
                raw_length_count += 1
                if run == "out_inj":
                    semi_base_windows += n_win
                    semi_windows += n_win * (1 + sum(inj is not None for inj in meta["inj"].values()))
                    semi_rows.extend(ev.eval_series(meta, scores))
                    ev.EVROWS.clear()
                if not meta["events"]:
                    continue

                natural_windows += n_win
                natural_window_counts.append(n_win)
                ratio = ratios.loc[name]
                high_ratio_windows += n_win if ratio >= 4 else 0
                all_events, weak, strong, _, normal = ev.masks(meta)
                row = dict(series=name, ratio_q=ratio)
                for mode in ("OWN", "D1"):
                    score = scores[f"BASE|{mode}#OEWK"][:coverage]
                    row[f"AP_all_{mode}"] = ev.ap(score, all_events, normal)
                    row[f"AP_weak_{mode}"] = ev.ap(score, weak, normal)
                    row[f"AP_strongreal_{mode}"] = ev.ap(score, strong, normal)
                natural_rows.append(row)

    natural = pd.DataFrame(natural_rows)
    published_natural = read_csv("natural_obs_per_series.csv").query("arm == 'OEWK'")
    semi = pd.DataFrame(semi_rows)
    fix = pd.DataFrame(fix_rows)
    keys = ["series", "mode", "arm", "cond", "zone"]
    natural_deltas = maximum_deltas(natural, published_natural, ["series"], [
        "ratio_q", "AP_all_OWN", "AP_all_D1", "AP_weak_OWN", "AP_weak_D1",
        "AP_strongreal_OWN", "AP_strongreal_D1",
    ])
    semi_deltas = maximum_deltas(semi, read_csv("eval_inj.csv"), keys, [
        "AP_all", "AP_weak", "AP_inj", "FAR_at_base_thr",
    ])
    fix_deltas = maximum_deltas(fix, read_csv("eval_fix.csv"), keys, [
        "AP_all", "AP_weak", "AP_inj", "FAR_at_base_thr", "AP_all_base", "AP_weak_base",
    ])
    high_ratio = natural[natural.ratio_q >= 4]
    require(len(natural) == 366 and len(high_ratio) == 32 and raw_length_count == 376, "Series counts differ")
    return {
        "git_revision": REVISION,
        "archive_sha256": digest,
        "verified_npz_by_run": expected_counts,
        "verified_raw_length_count": raw_length_count,
        "replay_tolerance": TOLERANCE,
        "semisynthetic_rows": len(semi),
        "semisynthetic_max_abs_deltas": semi_deltas,
        "fix0_rows": len(fix),
        "fix0_max_abs_deltas": fix_deltas,
        "natural_oewk_max_abs_deltas": natural_deltas,
        "natural_oewk": {
            "n": len(natural),
            "d1_minus_own_ap_all": float((natural.AP_all_D1 - natural.AP_all_OWN).mean()),
            "ratio_q_ge_4_n": len(high_ratio),
            "ratio_q_ge_4_d1_minus_own_ap_all": float((high_ratio.AP_all_D1 - high_ratio.AP_all_OWN).mean()),
            "ratio_q_eq_4_n": int((natural.ratio_q == 4).sum()),
        },
        "max_extra_score_points_after_covered_prefix": max(extra for extra, _ in score_length_pairs),
        "max_raw_tail_points_after_covered_prefix": max(tail for _, tail in score_length_pairs),
        "natural_windows_per_series_range": [min(natural_window_counts), max(natural_window_counts)],
        "candidate_windows_before_image_deduplication": {
            "semisynthetic_including_base": semi_windows,
            "natural_including_semisynthetic_base": natural_windows,
            "natural_excluding_semisynthetic_base": natural_windows - semi_base_windows,
            "natural_ratio_q_ge_4": high_ratio_windows,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "vlm4ts_phase_r")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.repo.resolve(), args.raw_root), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
