"""Freeze the approved DEV subset, then encode once and check sealed-score parity."""
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

CODE = Path.home() / "i96_r1/code_v5"
sys.path.insert(0, str(CODE))
import i96_core as core
import i94_eval as ev
import i94_fixture as fx
from stageA_run import STRONG

BASE_ARMS = ("BASE_P", "TINT_P", "TILE_P", "JOINT_P")
WEAK = {"SPIKE4_a0.4", "SHIFT32_a0.4"}
STRONG_SUBSET = {"SPIKE4_a5", "SHIFT128_a3"}
LIMITS = {"max_abs": 1e-5, "mean_abs": 1e-6, "rho_min": 0.9999, "ap_abs": 0.01, "vus_abs": 0.01}
PER_CONDITION = 105


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def json_sha(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, item):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def tasks(stage):
    for base in fx.bases("DEV", n_per_gen=2):
        sealed = load_json(stage / "meta" / f"{base.name}.json")
        assert len(sealed) == 53
        for cond, case in fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE).items():
            parts = cond.split("|")
            if parts[0] in ("W", "WS") and parts[1] not in WEAK:
                continue
            if parts[0] in ("S", "WS") and parts[-2] not in STRONG_SUBSET:
                continue
            meta = json.loads(json.dumps({k: case[k] for k in ("labels", "meta")}))
            assert meta == sealed[cond], (base.name, cond)
            yield base, cond, case["x"], meta


def plan(stage, weights, protocol):
    cases = [
        dict(index=i, base=base.name, seed=base.seed, phase=base.ph, cond=cond, raw_sha256=array_sha(raw),
             meta_label_sha256=json_sha(meta))
        for i, (base, cond, raw, meta) in enumerate(tasks(stage))
    ]
    assert len(cases) == 144 and {c["phase"] for c in cases} == {0, 1, 2, 3}
    assert all(sum(c["base"] == base for c in cases) == 24 for base in {c["base"] for c in cases})
    assert (cases[0]["base"], cases[0]["cond"]) == ("AR2_202612010001", "N0")
    sources = [Path(__file__), protocol, *sorted(CODE.glob("*.py")), *sorted((CODE / "vendor_i94").glob("*.py"))]
    return dict(
        expected_images=len(cases) * PER_CONDITION, images_per_condition=PER_CONDITION,
        parity_limits=LIMITS, cases=cases, code_sha256={p.name: file_sha(p) for p in sources},
        stageA_summary_sha256=file_sha(stage / "run_summary.json"), checkpoint_sha256=file_sha(weights),
        starts=core.STARTS60, coarse_centres=core.coarse_centres().tolist(), tile_centres=core.tile_centres().tolist(),
        shapes={"global": [21, 15, 15, 896], "tile": [21, 15, 60, 896]}, dtype="float32", layer=12,
        batch_size=64, device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
        matmul_precision=torch.get_float32_matmul_precision(), platform=platform.platform(),
        python=sys.version.split()[0], cuda=torch.version.cuda,
        versions={x: importlib.metadata.version(x) for x in
                  ("torch", "open_clip_torch", "numpy", "scipy", "matplotlib", "pillow", "scikit-learn")},
    )


def replay(p, t):
    starts = core.STARTS60
    cc, tc = core.coarse_centres(), core.tile_centres()
    g = core.interp_cols(p, cc, tc)
    normalize = torch.nn.functional.normalize
    joint = torch.cat([normalize(g, dim=-1), normalize(t, dim=-1)], dim=-1)
    return dict(BASE_P=core.score_grid(p, cc, starts), TINT_P=core.score_grid(g, tc, starts),
                TILE_P=core.score_grid(t, tc, starts), JOINT_P=core.score_grid(joint, tc, starts))


def parity(old, new, labels):
    assert np.isfinite(new).all() and np.isfinite(old).all() and old.shape == new.shape == (1440,)
    diff = np.abs(new - old)
    rho = 1.0 if np.array_equal(new, old) else float(spearmanr(old, new).statistic)
    rho = rho if np.isfinite(rho) else None
    stats = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()), rho=rho)
    passed = (stats["max_abs"] <= LIMITS["max_abs"] and stats["mean_abs"] <= LIMITS["mean_abs"]
              and rho is not None and rho >= LIMITS["rho_min"])
    if labels["events"]:
        x, y = (ev.evaluate(s, labels, far=()) for s in (old, new))
        for key, metric in (("ap_abs", "ap_all"), ("vus_abs", "vus_pr_all")):
            stats[key] = abs(y[metric] - x[metric])
            passed &= stats[key] <= LIMITS[key]
    return dict(**stats, passed=bool(passed))


def encode(out, stage, weights, frozen):
    cache = out / "tokens"
    replay_dir = out / "replay"
    cache.mkdir(exist_ok=True)
    replay_dir.mkdir(exist_ok=True)
    ledger = out / "attempts.jsonl"
    journal = out / "entries"
    journal.mkdir(exist_ok=True)
    attempts = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    started = {item["index"] for item in attempts if item["type"] == "submitted"}
    completed = {item["index"] for item in attempts if item["type"] == "encoded"}
    remaining = len(frozen["cases"]) - len(started)
    assert len(started) * PER_CONDITION + remaining * PER_CONDITION <= frozen["expected_images"]
    enc = core.Encoder(weights, device="cuda", bs=frozen["batch_size"]) if remaining else None
    a_run = load_json(stage / "run_summary.json")["bases"]
    by_base = {}
    for i, (base, cond, raw, meta) in enumerate(tasks(stage)):
        token_file = cache / f"{i:03d}.npz"
        entry_file = journal / f"{i:03d}.json"
        rep_file = replay_dir / f"{i:03d}.npz"
        expected = frozen["cases"][i]
        assert (base.name, cond, array_sha(raw), json_sha(meta)) == (
            expected["base"], expected["cond"], expected["raw_sha256"], expected["meta_label_sha256"])
        if entry_file.exists():
            entry = load_json(entry_file)
            assert i in completed and token_file.exists() and rep_file.exists()
            assert entry["replay_sha256"] == file_sha(rep_file)
        else:
            if i in started:
                raise RuntimeError(f"condition {i} was previously submitted; inspect ledger before any retry")
            if base.name not in by_base:
                original = stage / "scores" / f"{base.name}.npz"
                assert file_sha(original) == a_run[base.name]["sha256"], base.name
                with np.load(original) as z:
                    by_base[base.name] = {k: z[k] for k in z.files if k.split("|", 1)[0] in BASE_ARMS}
            t0 = time.monotonic()
            images = np.stack(core.pl.render_series(raw, core.pl.Own()))
            tiles = np.stack([tile for img in images for tile in core.tiles_of(img)])
            assert len(images) == 21 and len(tiles) == 84
            with ledger.open("a") as events:
                events.write(json.dumps(dict(index=i, type="submitted", images=PER_CONDITION, epoch=time.time())) + "\n")
            before = enc.n_images
            p = enc.tokens(images)[12]
            t = core.assemble_tiles(enc.tokens(tiles)[12], len(images))
            torch.cuda.synchronize()
            n_images = enc.n_images - before
            assert n_images == PER_CONDITION
            with ledger.open("a") as events:
                events.write(json.dumps(dict(index=i, type="encoded", images=n_images, epoch=time.time())) + "\n")
            encode_seconds = time.monotonic() - t0
            ar = {"global": p.cpu().numpy(), "tile": t.cpu().numpy()}
            assert all(list(a.shape) == frozen["shapes"][k] and str(a.dtype) == frozen["dtype"] for k, a in ar.items())
            np.savez(token_file, **ar)
            t1 = time.monotonic()
            scores = replay(p, t)
            np.savez(rep_file, **scores)
            checks = {arm: parity(by_base[base.name][f"{arm}|{cond}"], v, meta["labels"])
                      for arm, v in scores.items()}
            entry = dict(**expected, images=n_images, render_encode_seconds=encode_seconds,
                         replay_seconds=time.monotonic() - t1, cache_path=str(token_file.relative_to(out)),
                         cache_sha256=file_sha(token_file), cache_bytes=token_file.stat().st_size,
                         replay_sha256=file_sha(rep_file), global_render_sha256=array_sha(images),
                         tile_render_sha256=array_sha(tiles), token_sha256={k: array_sha(a) for k, a in ar.items()},
                         parity=checks)
            save_json(entry_file, entry)
            print(i, base.name, cond, {k: (v["max_abs"], v["rho"]) for k, v in checks.items()}, flush=True)
        if not all(r["passed"] for r in entry["parity"].values()):
            raise RuntimeError(f"parity gate failed: {entry_file}")
    save_json(out / "cache_manifest.json", dict(
        plan_sha256=file_sha(out / "plan.json"), ledger_sha256=file_sha(ledger),
        encoded_images=sum(load_json(p)["images"] for p in journal.glob("*.json")),
        entries=[load_json(journal / f"{i:03d}.json") for i in range(len(frozen["cases"]))],
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "encode"))
    for arg in ("stage", "weights", "protocol", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    current = plan(args.stage, args.weights, args.protocol)
    assert current["checkpoint_sha256"] == core.pl.WEIGHTS_SHA
    path = args.out / "plan.json"
    if args.action == "freeze":
        args.out.mkdir(parents=True, exist_ok=True)
        if path.exists():
            assert current == load_json(path)
        else:
            save_json(path, current)
        print(file_sha(path), flush=True)
    else:
        assert current == load_json(path)
        encode(args.out, args.stage, args.weights, current)


if __name__ == "__main__":
    main()
