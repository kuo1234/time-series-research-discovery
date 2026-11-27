"""Run paired ViT4TS rendering comparisons on the I94 exploratory fixture."""
from argparse import ArgumentParser
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for subdir in (
    "phase1/eval_fixture", "phase2_wip/reference_coordinates", "phase2_wip/tail_preserving",
):
    sys.path.insert(0, str(ROOT / subdir))

import i94_fixture as fx
import i94_pipeline as pl
import i94_rctr as rctr
import tp_norms
from gpu_scoring import DeviceScorer, check_parity

STRONG = ("BUMP64_a3", "SHIFT128_a3")
POSITIONS = ("SAME", "NEAR")
MODES = ("OWN", "D1_SAFE", "TRIM", "RS_SOFT", "ASINH_a0.5", "FIX0")
BASE_ARMS = ("M0", "OEWK")


def render(job):
    mode, cond, x, ref = job
    if mode == "FIX0":
        norm = rctr.make_norm("FULLFIX", ref=ref)
    elif mode.startswith("ASINH_"):
        norm = tp_norms.make(mode)
    else:
        norm = rctr.make_norm(mode)
    params = norm.fit(x)
    z = norm.apply(x, params)
    images = np.stack([pl.draw(w, s) for w, s in zip(pl.windows_of(z), fx.STARTS)])
    trust = params["trust"] if mode == "RS_SOFT" else None
    return mode, cond, images, trust


def evaluate_base(sc, pool, base, modes, weak, out, *, strong=STRONG, positions=POSITIONS):
    cases = fx.conditions(base, weak, strong, positions)
    jobs = []
    for mode in modes:
        for cond, case in cases.items():
            reference = fx.oracle_ref(cond)
            if mode == "FIX0" and reference is None:
                continue
            jobs.append((mode, cond, case["x"], cases[reference]["x"] if reference else None))
    results = {}
    started = time.monotonic()
    rendered = iter(pool.imap(render, jobs, chunksize=1))
    for start in range(0, len(jobs), 5):
        batch = [next(rendered) for _ in jobs[start:start + 5]]
        tokens = sc.encode(np.concatenate([images for _, _, images, _ in batch]))
        offset = 0
        score_start = time.monotonic()
        for mode, cond, images, trust in batch:
            arms = BASE_ARMS + ("M0g", "OEWKg") if mode == "RS_SOFT" else BASE_ARMS
            points = sc.score_P(tokens[offset:offset + len(images)], trust, which=arms)
            offset += len(images)
            for arm, score in points.items():
                if score.shape != (fx.T,) or not np.isfinite(score).all():
                    raise ValueError(f"invalid scores at {base.name}: {mode} {arm} {cond}")
                results[f"{mode}:{arm}|{cond}"] = score
        sc.stats["t_score"] += time.monotonic() - score_start
        sc.stats["n_series"] += len(batch)

    meta = {cond: {"labels": case["labels"], "meta": case["meta"]} for cond, case in cases.items()}
    (out / "meta" / f"{base.name}.json").write_text(json.dumps(meta))
    path = out / "scores" / f"{base.name}.npz"
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(tmp, **results)
    tmp.replace(path)
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n_series": len(jobs),
            "n_scores": len(results), "seconds": round(time.monotonic() - started, 2)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("SMOKE", "DEV"), default="DEV")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--weak", nargs="+", choices=fx.WEAK_CORE, default=fx.WEAK_CORE)
    parser.add_argument("--strong", nargs="+", choices=STRONG, default=STRONG)
    parser.add_argument("--positions", nargs="+", choices=fx.POS_CORE, default=POSITIONS)
    parser.add_argument("--n-per-gen", type=int)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--device-score", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scores").mkdir(exist_ok=True)
    (args.output / "meta").mkdir(exist_ok=True)
    journal = args.output / "run_summary.json"
    run = {"split": args.split, "modes": args.modes, "weak": args.weak,
           "strong": args.strong, "positions": args.positions, "bases": {}}
    run["device_score"] = args.device_score
    run["upstream"] = subprocess.check_output(
        ["git", "-C", str(args.src.parent), "rev-parse", "HEAD"], text=True,
    ).strip()
    run["weights_sha256"] = pl.WEIGHTS_SHA
    tracked_code = (
        Path(__file__).resolve(), Path(__file__).with_name("gpu_scoring.py").resolve(),
        Path(pl.__file__), Path(fx.__file__), Path(rctr.__file__), Path(tp_norms.__file__),
    )
    run["code_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in tracked_code}
    if journal.exists():
        previous = json.loads(journal.read_text())
        if any(run[k] != previous[k] for k in ("split", "modes", "weak", "strong", "positions", "device_score", "upstream", "weights_sha256", "code_sha256")):
            raise ValueError("run options differ from existing score store")
        run = previous
    bases = fx.bases(args.split, n_per_gen=args.n_per_gen)
    started = time.monotonic()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        scorer_type = DeviceScorer if args.device_score else rctr.RCTRScorer
        sc = scorer_type(args.src, args.weights, device="cuda", bs=64, nthreads=4,
                         max_mem_items=1600)
        if args.device_score:
            base = bases[0]
            condition = fx.build(base, "WS", weak=args.weak[0], strong=args.strong[0], pos=args.positions[0])
            _, _, images, trust = render(("RS_SOFT", condition["name"], condition["x"], None))
            run["cuda_cpu_parity"] = check_parity(sc, sc.encode(images), trust)
            print("CUDA/CPU score parity", run["cuda_cpu_parity"], flush=True)
        run["versions"] = sc.versions
        completed_stats = dict(run.get("stats", {}))
        completed_seconds = run.get("seconds", 0)
        for base in bases:
            path = args.output / "scores" / f"{base.name}.npz"
            if base.name in run["bases"] and path.exists() and (
                hashlib.sha256(path.read_bytes()).hexdigest() == run["bases"][base.name]["sha256"]
            ) and (args.output / "meta" / f"{base.name}.json").exists():
                continue
            run["bases"][base.name] = evaluate_base(sc, pool, base, args.modes, args.weak,
                                                    args.output, strong=args.strong,
                                                    positions=args.positions)
            run["stats"] = {k: completed_stats.get(k, 0) + v for k, v in sc.stats.items()}
            run["seconds"] = round(completed_seconds + time.monotonic() - started, 2)
            tmp = journal.with_suffix(".pending.json")
            tmp.write_text(json.dumps(run, indent=2) + "\n")
            tmp.replace(journal)
            print(base.name, run["bases"][base.name], "encoded", run["stats"]["encoded"], flush=True)


if __name__ == "__main__":
    main()
