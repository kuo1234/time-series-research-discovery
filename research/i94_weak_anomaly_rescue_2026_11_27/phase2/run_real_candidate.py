"""Compare one frozen Phase 2 candidate to Phase 1 real-data comparators.

Yahoo/NAB inputs are exposed. This runner supports exploratory comparisons.
Run --dry-run to check input reconstruction and archived comparators on CPU.
"""
from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from scipy.signal import detrend

from verify_real_archive import ARCHIVE_SHA256, REAL, REVISION, SCORE_ARCHIVE, require

ROOT = Path(__file__).resolve().parents[1]
for directory in ("phase1/real_applicability", "phase1/eval_fixture",
                  "phase2_wip/reference_coordinates", "phase2_wip/tail_preserving"):
    sys.path.insert(0, str(ROOT / directory))
import i94_semisyn_eval as ev
import i94_pipeline as pl
import i94_rctr as rctr
import tp_norms

UPSTREAM = "0be0fc57112debc488b646202884547465d4a0fa"
MODES = ("D1_SAFE", "MAD", "TRIM", "WINMED", "RS_CLIP", "RS_SOFT", "ASINH_a0.5")
ARMS = {"M0": "M0", "OEWK": "OEWK", "M0g": "M0", "OEWKg": "OEWK"}
RAW_DIRECTORIES = {"expand": "e_expand/data/raw", "confirm": "e_confirm/data/raw", "vlm": "VLM4TS/data/raw"}
BOOTSTRAPS = 4000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_archive(repo, natural, use_injection):
    def read_pinned(name):
        return subprocess.check_output(["git", "-C", str(repo), "show", f"{REVISION}:{REAL / name}"])

    require(Path(ev.__file__).read_bytes() == read_pinned("i94_semisyn_eval.py"), "Phase 1 evaluator differs")
    ratios = pd.read_csv(io.BytesIO(read_pinned("p1_survey.csv"))).set_index("series").ratio_q
    archive = read_pinned(SCORE_ARCHIVE)
    require(sha(archive) == ARCHIVE_SHA256, "Archive checksum differs")
    files = defaultdict(dict)
    wanted = {"out_inj"} if natural == "none" else {"out_inj", "out_nat"}
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        for member in source:
            run, _, name = member.name.partition("/")
            if member.isfile() and run in wanted:
                files[run][name] = source.extractfile(member).read()

    selection = json.loads(files["out_inj"]["selection.json"])
    selected = {s: (b, key) for b, s, key in selection["sel"] + selection["nat"]}
    for run in sorted(wanted):
        manifest = json.loads(files[run]["run_summary.json"])["scores_manifest"]
        for name, expected in sorted(manifest.items()):
            series = Path(name).stem
            meta = json.loads(files[run][f"meta/{series}.json"])
            bench, raw_key = selected[series]
            require(meta["series"] == series and meta["bench"] == bench, f"Invalid selection for {series}")
            ratio = float(ratios.loc[series])
            inj = use_injection and run == "out_inj"
            nat = bool(meta["events"]) and (natural == "all" or (natural == "high-ratio" and ratio >= 4))
            if inj or nat:
                archived = files[run][f"scores/{name}"]
                require(sha(archived) == expected, f"Archived scores differ for {series}")
                yield series, meta, raw_key, ratio, inj, nat, archived


def reconstruct(x, meta, use_injection):
    name = meta["series"]
    starts = rctr.starts(len(x))
    require(len(x) == meta["T"] and len(starts) == meta["n_win"], f"Length or window count differs for {name}")
    require(starts[-1] + 240 == meta["Tc"], f"Covered prefix differs for {name}")
    require(np.isfinite(x).all(), f"Non-finite raw values in {name}")
    base = detrend(x)
    q_low, q_high = np.quantile(base, [0.005, 0.995])
    scale = q_high - q_low
    np.testing.assert_allclose([np.ptp(base), scale], [meta["R_full0"], meta["R_q0"]], rtol=1e-10, atol=0)
    conditions = {"BASE": x}
    if use_injection:
        for condition, spec in sorted(meta["inj"].items()):
            if spec is None:
                continue
            a, b, length = spec["a"], spec["b"], spec["L"]
            require(0 <= a < b <= meta["Tc"] and b - a == length, f"Invalid bounds in {name}/{condition}")
            # Same rectangular spike or period-L raised cosine as Phase 1.
            shape = np.ones(4) if length == 4 else 0.5 * (1 - np.cos(2 * np.pi * (np.arange(length) + 0.5) / length))
            values = x.copy()
            values[a:b] += meta["sign"] * spec["r"] * meta["R_q0"] * shape
            altered = detrend(values)
            q = np.quantile(altered, [0.005, 0.995])
            actual = np.array([np.ptp(altered) / meta["R_full0"], (q[1] - q[0]) / meta["R_q0"],
                               np.abs((values - altered) - (x - base))[:meta["Tc"]].max() / meta["R_q0"]])
            expected = [spec[k] for k in ("kappa_own", "kappa_q", "line_shift")]
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11, err_msg=f"{name}/{condition}")
            conditions[f"INJ_{condition}"] = values
    return conditions


def render(job):
    mode, condition, x = job
    normalizer = tp_norms.make(mode) if mode.startswith("ASINH_") else rctr.make_norm(mode)
    params = normalizer.fit(x)
    z = normalizer.apply(x, params)
    starts = rctr.starts(len(x))
    require(z.shape == x.shape and np.isfinite(z).all(), f"Invalid normalized values in {condition}")
    trust = params.get("trust")
    require(trust is None or len(trust) == len(starts), f"Invalid trust in {condition}")
    images = np.stack([pl.draw(z[start:start + 240], start) for start in starts])
    return condition, images, trust


def score_conditions(scorer, pool, conditions, mode, arm, coverage):
    scores = {}
    jobs = [(mode, name, x) for name, x in conditions.items()]
    for name, images, trust in pool.imap(render, jobs, chunksize=1):
        values = scorer.score_images(images, which=(arm,), trust=trust)[arm]
        require(values.shape == (coverage,) and np.isfinite(values).all(), f"Invalid candidate scores in {name}")
        scores[name] = values
    return scores


def endpoints(score, meta, masks, calibration_score=None):
    all_events, weak, strong, injected, normal = masks
    recall_all, _ = ev.ev_detect(score, meta, normal, "all")
    recall_weak, _ = ev.ev_detect(score, meta, normal, "weak")
    return {
        "ap_all": ev.ap(score, all_events, normal),
        "ap_weak": ev.ap(score, weak, normal),
        "ap_strong_real": ev.ap(score, strong, normal),
        "recall_at_within_series_far": recall_all,
        "weak_recall_at_within_series_far": recall_weak,
        "ap_injected_strong": ev.ap(score, injected, normal),
        "ap_real_and_injected": ev.ap(score, all_events | injected, normal),
        "far_at_base_threshold": (
            float((score[normal] >= np.quantile(calibration_score[normal], 1 - ev.FAR)).mean())
            if calibration_score is not None else np.nan
        ),
    }


def compare(series, meta, ratio, candidate, arch, comparator_arm, natural):
    coverage = meta["Tc"]
    rows = []
    for comparator in ("OWN", "D1"):
        archive_base = arch[f"BASE|{comparator}#{comparator_arm}"]
        for condition, values in candidate.items():
            if condition == "BASE" and not natural:
                continue
            spec = None if condition == "BASE" else meta["inj"][condition.removeprefix("INJ_")]
            masks = ev.masks(meta, spec["a"], spec["b"]) if spec else ev.masks(meta)
            archive_scores = arch[f"{condition}|{comparator}#{comparator_arm}"]
            require(archive_scores.shape == (coverage,), f"Unexpected archive shape for {series}/{condition}")
            row = dict(series=series, benchmark=meta["bench"], ratio_q=ratio, comparator=comparator,
                       condition=condition, dataset="semisynthetic" if spec else "natural",
                       length=spec["L"] if spec else 0, position=spec["pos"] if spec else "none",
                       multiplier=spec["r"] if spec else 0, n_real_events=len(meta["events"]),
                       n_weak_real_events=sum(e["h_px"] <= ev.WEAK_PX for e in meta["events"]))
            method_metrics = endpoints(values, meta, masks, candidate["BASE"] if spec else None)
            archive_metrics = endpoints(archive_scores, meta, masks, archive_base if spec else None)
            for metric, value in method_metrics.items():
                row[f"candidate_{metric}"] = value
                row[f"archive_{metric}"] = archive_metrics[metric]
                row[f"delta_{metric}"] = value - archive_metrics[metric]
            if spec:
                for endpoint, mask in (("ap_all", masks[0]), ("ap_weak", masks[1])):
                    candidate_base_ap = ev.ap(candidate["BASE"], mask, masks[-1])
                    archive_base_ap = ev.ap(archive_base, mask, masks[-1])
                    row[f"candidate_base_{endpoint}"] = candidate_base_ap
                    row[f"archive_base_{endpoint}"] = archive_base_ap
                    row[f"delta_recovery_{endpoint}"] = row[f"delta_{endpoint}"] - (candidate_base_ap - archive_base_ap)
            rows.append(row)
    return rows


def summarize(rows):
    metrics = [column for column in rows if column.startswith("delta_")]
    groups = []
    semi = rows[rows.dataset == "semisynthetic"]
    for (comparator, length, position, multiplier), cell in semi.groupby(["comparator", "length", "position", "multiplier"]):
        groups.append((dict(dataset="semisynthetic", comparator=comparator, length=int(length),
                            position=position, multiplier=int(multiplier)), cell))
    for comparator, cell in rows[rows.dataset == "natural"].groupby("comparator"):
        groups.append((dict(dataset="natural", comparator=comparator, stratum="evaluated"), cell))
        high = cell[cell.ratio_q >= 4]
        if not high.empty:
            groups.append((dict(dataset="natural", comparator=comparator, stratum="ratio_q_ge_4"), high))
    summaries = []
    for key, cell in groups:
        record = dict(key, series_count=cell.series.nunique(), endpoints={})
        require(not cell.series.duplicated().any(), f"Expected one value per series in {key}")
        for metric in metrics:
            values = cell[metric].dropna().to_numpy()
            if values.size:
                generator = np.random.default_rng(94)
                means = values[generator.integers(0, values.size, (BOOTSTRAPS, values.size))].mean(axis=1)
                lower, upper = np.quantile(means, [0.025, 0.975])
                record["endpoints"][metric] = dict(n=int(values.size), mean=float(values.mean()),
                                                   ci95=[float(lower), float(upper)])
        summaries.append(record)
    return summaries


def upstream_check(src):
    root = src.parent
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(revision == UPSTREAM, f"Unexpected upstream revision {revision}")
    for name in ("models/model_utils.py", "models/clip_vision.py"):
        original = subprocess.check_output(["git", "-C", str(root), "show", f"{UPSTREAM}:src/{name}"])
        require((src / name).read_bytes() == original, f"Scoring module differs from pin: {name}")


def scoring_gate(scorer, x, coverage, archive, arm):
    deltas = {}
    detrended = detrend(x)
    full = float(np.ptp(detrended))
    own = (detrended - detrended.min()) / full if full > 0 else np.zeros_like(x)
    q_low, q_high = np.quantile(detrended, [0.005, 0.995])
    d1 = own if q_high - q_low <= 1e-9 * full else 0.1 + 0.8 * (detrended - q_low) / (q_high - q_low)
    for mode, normalized in (("OWN", own), ("D1", d1)):
        images = np.stack([pl.draw(normalized[s:s + 240], s) for s in rctr.starts(len(x))])
        scores = scorer.score_images(images, which=(arm,))[arm]
        require(scores.shape == (coverage,), "Archive gate coverage differs")
        delta = float(np.max(np.abs(scores - archive[f"BASE|{mode}#{arm}"])))
        require(delta <= 1e-6, f"{mode}/{arm} archive score gate differed by {delta:.12g}")
        deltas[mode] = delta
    return deltas


def evaluate(args, entries, scorer=None, pool=None):
    all_rows = []
    source_hashes = {}
    window_count = 0
    gate = {}
    score_manifest = {}
    for series, meta, raw_key, ratio, use_injection, natural, archived in entries:
        raw_file = args.raw_root / RAW_DIRECTORIES[raw_key] / f"{series}.csv"
        contents = raw_file.read_bytes()
        x = pd.read_csv(io.BytesIO(contents), usecols=["value"]).value.to_numpy(float)
        source_hashes[series] = sha(contents)
        conditions = reconstruct(x, meta, use_injection)
        window_count += len(conditions) * meta["n_win"]
        base_arm = ARMS[args.arm]
        with np.load(io.BytesIO(archived)) as archive:
            if args.dry_run:
                candidate = {name: archive[f"{name}|OWN#{base_arm}"] for name in conditions}
            else:
                if not gate:
                    gate = scoring_gate(scorer, x, meta["Tc"], archive, base_arm)
                    print("Archived comparator score parity", gate, flush=True)
                path = args.output / "scores" / f"{series}.npz"
                if path.exists():
                    with np.load(path, allow_pickle=False) as saved:
                        require(saved["_raw_sha256"].item() == source_hashes[series],
                                f"Raw input changed since checkpoint: {series}")
                        candidate = {name: saved[name] for name in conditions}
                        require(set(saved.files) == set(conditions) | {"_raw_sha256"},
                                f"Checkpoint condition set differs: {series}")
                        require(all(v.shape == (meta["Tc"],) and np.isfinite(v).all()
                                    for v in candidate.values()), f"Invalid checkpoint: {series}")
                else:
                    candidate = score_conditions(scorer, pool, conditions, args.mode, args.arm, meta["Tc"])
                    tmp = path.with_suffix(".pending.npz")
                    np.savez_compressed(tmp, _raw_sha256=source_hashes[series], **candidate)
                    tmp.replace(path)
                score_manifest[path.name] = sha(path.read_bytes())
            all_rows.extend(compare(series, meta, ratio, candidate, archive, base_arm, natural))
        if not args.dry_run and len(source_hashes) % 25 == 0:
            print(f"{len(source_hashes)} series; {scorer.stats['encoded']} unique cached image encodes", flush=True)
    require(bool(all_rows), "No rows selected for evaluation")
    return pd.DataFrame(all_rows), source_hashes, window_count, gate, score_manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output directory; ignored by --dry-run")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--arm", default="OEWK", choices=ARMS)
    parser.add_argument("--repo", default=Path.cwd(), type=Path)
    parser.add_argument("--raw-root", default=Path.home() / "vlm4ts_phase_r", type=Path)
    parser.add_argument("--src", default=Path.home() / "vlm4ts_phase_r/VLM4TS/src", type=Path)
    parser.add_argument("--weights", default=Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt", type=Path)
    parser.add_argument("--natural", choices=("all", "high-ratio", "none"), default="all")
    parser.add_argument("--skip-semisynthetic", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.arm.endswith("g") and args.mode not in ("RS_CLIP", "RS_SOFT"):
        parser.error("trust-gated memory arms require RS_CLIP or RS_SOFT")
    if args.natural == "none" and args.skip_semisynthetic:
        parser.error("at least one real-data cohort is required")
    entries = load_archive(args.repo, args.natural, not args.skip_semisynthetic)

    if args.dry_run:
        rows, hashes, window_count, _, _ = evaluate(args, entries)
        own = rows[rows.comparator == "OWN"].filter(regex="^delta_").fillna(0)
        require(np.all(own.to_numpy() == 0), "Archived OWN self-comparison differs")
        print(json.dumps(dict(check="archived_own_replay_and_input_reconstruction", series=len(hashes),
                              windows=window_count, paired_rows=len(rows)), indent=2))
        return

    from gpu_scoring import DeviceScorer

    upstream_check(args.src)
    args.output.mkdir(parents=True, exist_ok=True)
    require(not any((args.output / name).exists() for name in ("paired_rows.csv", "summary.json")),
            "Outputs already exist; use a new directory")
    (args.output / "scores").mkdir(exist_ok=True)
    code = (Path(__file__), Path(ev.__file__), Path(pl.__file__), Path(rctr.__file__),
            Path(tp_norms.__file__), Path(__file__).with_name("verify_real_archive.py"),
            Path(__file__).with_name("gpu_scoring.py"))
    source_sha256 = {p.name: sha(p.read_bytes()) for p in code}
    config = dict(mode=args.mode, arm=args.arm, natural=args.natural,
                  skip_semisynthetic=args.skip_semisynthetic, archive_sha256=ARCHIVE_SHA256,
                  weights_sha256=pl.WEIGHTS_SHA, source_sha256=source_sha256)
    config_path = args.output / "config.json"
    if config_path.exists():
        require(json.loads(config_path.read_text()) == config, "Checkpoint configuration differs")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        scorer = DeviceScorer(args.src, args.weights, device="cuda", bs=64, nthreads=4, max_mem_items=1600)
        rows, hashes, window_count, gate, score_manifest = evaluate(args, entries, scorer, pool)
    result = dict(scope="exploratory_exposed_yahoo_nab", candidate_mode=args.mode, candidate_arm=args.arm,
                  archive_arm=ARMS[args.arm], archive_revision=REVISION, archive_sha256=ARCHIVE_SHA256,
                  upstream_revision=UPSTREAM, weights_sha256=pl.WEIGHTS_SHA, stats=scorer.stats,
                  versions=scorer.versions, raw_series_sha256=hashes, source_sha256=source_sha256, score_sha256=score_manifest,
                  selected_natural=args.natural, include_semisynthetic=not args.skip_semisynthetic,
                  archive_baseline_max_abs_score_deltas=gate, candidate_windows_before_deduplication=window_count,
                  wall_seconds=round(time.monotonic() - started, 2), paired_rows=len(rows), bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=94, summaries=summarize(rows))
    rows.to_csv(args.output / "paired_rows.csv", index=False)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
