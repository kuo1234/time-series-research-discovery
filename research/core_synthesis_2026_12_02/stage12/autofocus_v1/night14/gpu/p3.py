"""NIGHT14 P3. Synthetic-only lock and CUDA run; no series-file input."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

if not __debug__:
    raise RuntimeError("assertions required")
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="0", NX_DEV="cuda",
                  HF_HUB_OFFLINE="1", CUDA_CACHE_DISABLE="1")
HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1]/"night14_plan"
sys.path.insert(0, str(PLAN))
import numpy as np
import gpu14 as gpu
import deps14

NEG = ("regular", "late_regular", "regular83", "seam", "background")
POS = ("single", "double", "mixed_short", "changed_regular", "step", "mixed_long")
ZERO = ("self", "same_patch", "redraw", "flat_control")
SEEDS = {"engineering": range(14001, 14021), "holdout": range(14101, 14121)}
TOL = 1e-6
PRIMARY = "recall.pass_veto"
BASE = "early.pass4"


def gate(case, n, matched, accepted):
    assert 0 <= accepted <= matched <= n
    if not n or 10*matched < 9*n:
        return False
    if case in NEG:
        return 10*accepted <= matched
    if case in POS:
        return 10*accepted >= 9*n
    assert case in ZERO
    return accepted == 0


def seeded(seed, sign):
    """Common background and nuisance draws across families and both polarities."""
    rng = np.random.default_rng(seed)
    t = np.arange(2880)
    p = 25*60 + int(rng.integers(0, 58))
    period = int(rng.choice([120, 180, 240]))
    amp = sign*rng.uniform(.24, .36)
    phase = rng.uniform(0, 2*np.pi)
    b = .5+.062*np.sin(2*np.pi*t/60+phase)+.018*np.cos(2*np.pi*t/15)
    b += rng.normal(0, rng.uniform(.0005, .006), len(t))
    repeat = (t-p) % period == 0
    step = b + amp*(.15/.36)*(abs(t-p) <= 40)
    mixed = step + amp*(.24/.36)*(t == p)
    # Hide intervals in 4–12 non-target windows; never occlude the central W240.
    mask = np.zeros_like(t, bool)
    for j in rng.choice(np.r_[0:21, 30:48], size=rng.integers(4, 13), replace=False):
        a = int(60*j+rng.integers(0, 40))
        mask[a:a+rng.integers(5, 21)] = True
    for k, z in [
        ("flat_control", b), ("single", b+amp*(t == p)),
        ("double", b+amp*((t == p) | (t == p+2))),
        ("regular", b+amp*repeat), ("late_regular", b+amp*(repeat & (t >= 960))),
        ("changed_regular", b+amp*np.where(t == p, 1., .5*repeat)),
        ("regular83", b+amp*((t-p) % 83 == 0)),
        ("seam", b+amp*(.20/.36)*((t >= p) & (t < p+30))),
        ("background", b+amp*(.12/.36)*(abs(t-p) < 30)),
        ("mixed_short", mixed), ("step", step), ("mixed_long", mixed)
    ]:
        yield k, np.where(mask, .5, z), p, 240 if k in ("step", "mixed_long") else 60


def jobs():
    for sign in (-1, 1):
        for case in gpu.fixtures(sign, 30):
            yield "smoke", 14, sign, *case
    for sign in (-1, 1):
        for off in range(2, 60, 4):
            for case in gpu.fixtures(sign, off):
                yield "columns", 14, sign, *case
        for k, z, p, w in gpu.fixtures(sign, 30):
            yield "time_reverse", 14, sign, k, z[::-1], len(z)-1-p, w
            if k in ("single", "step"):
                for name in ("self", "same_patch", "redraw"):
                    yield "null", 14, sign, name, z, p, w
                tail = np.r_[z[:2600], z[p-42:p+1]]
                yield "tail", 14, sign, "endpoint", tail, len(tail)-1, w
                yield "short_grid", 14, sign, "missing", z[:w+300], 30, w
            if k == "flat_control":
                yield "splice", 14, sign, "seam_sham", z, p, w
            if k in ("single", "late_regular", "seam", "step"):
                for shift in (-2, -1, 1, 2):
                    a = 60+shift
                    yield "crop", 14, sign, k, z[a:a+2700], p-a, w
    for panel, seeds in SEEDS.items():
        for seed in seeds:
            for sign in (-1, 1):
                for case in seeded(seed, sign):
                    yield panel, seed, sign, *case


def select(starts, p, w):
    valid = [i for i, a in enumerate(starts) if a <= p < a+w]
    i = valid[0] if w == 60 else min(valid, key=lambda j: (abs(2*(p-starts[j])-w+1), starts[j]))
    a = int(starts[i])
    col = gpu.cf.column(p-a, w)
    assert col == min(14, (p-a)*15//(w-1))
    return i, col


def dump(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, sort_keys=True, allow_nan=False, indent=2)+"\n")
    print(path.name, gpu.digest(path), flush=True)


def smi(query):
    return subprocess.check_output(["nvidia-smi", "-i", "0", "--query-"+query,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def idle():
    desktop = {"dwm.exe", "explorer.exe", "logonui.exe", "shellexperiencehost.exe", "textinputhost.exe"}
    own = False
    for line in smi("compute-apps=pid,process_name").splitlines():
        pid, exe = line.split(", ", 1)
        if int(pid) == os.getpid():
            own = True
        elif Path(exe).name.lower() not in desktop:
            raise RuntimeError("GPU occupied")
    if not own and int(smi("gpu=utilization.gpu")):
        raise RuntimeError("GPU active")


def inventory(engine, weights, cases):
    import torch
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3070"
    files = {"eng.py": engine, "frame.npy": engine.with_name("frame.npy"), "weights": weights}
    assert {k: gpu.digest(p) for k, p in files.items()} == gpu.PINS
    assert Path(gpu.__file__).resolve() == PLAN/"gpu14.py"
    assert Path(deps14.__file__).resolve() == PLAN/"deps14.py"
    code = {p.name: gpu.digest(p) for p in [Path(__file__), HERE/"test_p3.py",
            *(PLAN/name for name in ("gpu14.py", "deps14.py", "PLAN.md", "RUN.md", "RETURN.md"))]}
    manifest = {}
    for panel, seed, sign, k, z, p, w in cases:
        assert np.logical_and(z >= 0, z <= 1).all()
        h, count = manifest.get(panel, (hashlib.sha256(), 0))
        h.update(dump([seed, sign, k, int(p), w, len(z)]).encode())
        h.update(z.astype("<f4").tobytes())
        manifest[panel] = h, count+1
    env = dict(os=platform.system(), arch=platform.machine(), python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), driver=smi("gpu=driver_version"), cuda=torch.version.cuda,
               packages={x: version(x) for x in ("torch", "open_clip_torch", "numpy", "scipy",
                                                "pandas", "safetensors", "torchvision", "timm")},
               tf32=False, threads=1, memory_fraction=.5, batch=8, precision="fp32", inference_mode=True)
    return dict(plan_commit="79f260a39c3853fdce6de86dfc2f1b21511f5ab3", code=code,
                dependencies=deps14.PINS, pins=gpu.PINS, environment=env, model_seed=14, selection_seed=14,
                seeds={k: list(v) for k, v in SEEDS.items()},
                inputs={k: dict(n=n, sha256=h.hexdigest()) for k, (h, n) in manifest.items()},
                primary=PRIMARY, reference=BASE, real="NOT_RUN_SYNTHETIC_ONLY", real_files=0,
                gate=dict(effect_replay_max=TOL, decisions_identical=True, valid_min=.90,
                          zero_false_accept=["columns.flat_control", "null.*"], zero_arms="all",
                          negative=list(NEG), positive=list(POS), negative_max=.10, positive_min=.90,
                          negative_den="matched", positive_den="all", panel="holdout",
                          unit="mean over seeds, equal polarity weights; noisy flat_control diagnostic only",
                          scope="all conditions required; no real inference even if passed"))


def sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def evidence(pixels, starts, i, col, w, kind, encode, reverse, capture):
    """As gpu14.probe, retaining both exchanges; reverse arm, pair and donor order."""
    import torch
    groups = gpu.references(pixels, starts, i, col, w, [])
    if groups is None:
        return {}
    choices, dc, df = groups
    target = torch.from_numpy(pixels[[i, i]]).cuda()
    hashes = {j: sha(pixels[j]) for j in dc}
    arms = {}
    for name in reversed(choices) if reverse else choices:
        js = choices[name]
        assert len(set(js)) == 6 and np.all(np.diff(np.sort(starts[js+[i]])) >= w)
        order = js[::-1] if reverse else js
        obs = []
        for a in range(0, 6, 2):
            donor = torch.from_numpy(pixels[order[a:a+2]]).cuda()
            if kind == "self":
                donor = target.clone()
            elif kind == "same_patch":
                s = slice(16*col, 16*(col+1))
                donor[:, :, s] = target[:, :, s]
            elif kind == "redraw":
                donor = capture["redraw"]
            if kind in ("self", "same_patch", "redraw"):
                for j, image in zip(order[a:a+2], donor.cpu().numpy()):
                    hashes[j] = sha(image)
                    dc[j] = 0.

            def checked(images):
                tokens = encode(images)
                if "tokens" in capture and name == "early" and (a == (4 if reverse else 0)):
                    idx = [1, 0, 3, 2, 5, 4, 7, 6] if reverse else list(range(8))
                    capture["tokens"].append(torch.stack([h[idx, :, col] for h in tokens]).cpu().numpy())
                return tokens

            obs.append(gpu.cf.paired(target, donor, col, checked))
        data = {k: np.concatenate([o[k] for o in obs])[::-1 if reverse else 1] for k in obs[0]}
        ok = data["passed"]
        votes = ok[:, 0] if w == 60 else ok[:, 1:].all(axis=1)
        central = np.array([dc[j] for j in js])
        repeated = int((central <= max(1e-12, .1*float(np.median(central)))).sum())
        passed = bool(votes.sum() >= 4)
        arms[name] = dict(donors=js, views=[hashes[j] for j in js], flank=[df[j] for j in js],
                          central=central.tolist(), votes=votes.tolist(), near_copies=repeated,
                          pass4=passed, pass_veto=passed and repeated < 2,
                          **{k: v.tolist() for k, v in data.items()})
    return arms


def trial(job, eng, encode, reverse, capture, bill):
    import torch
    panel, seed, sign, kind, z, p, w = job
    starts = eng.starts_of(len(z), w, 60, tail=True)
    assert starts[-1]+w == len(z)
    i, col = select(starts, p, w)
    windows = torch.from_numpy(z[starts[:, None]+np.arange(w)].astype("f"))
    pixels = eng.raster(windows.cuda()).cpu().numpy()
    bill["renders"] += len(starts)
    if panel == "smoke":
        # Only raster comparison on host; no host model inference.
        frame = eng._FR
        try:
            eng._FR = frame.cpu()
            cpu = eng.raster(windows).numpy()
        finally:
            eng._FR = frame
        bill["cpu_renders"] += len(starts)
        diff = np.abs(cpu-pixels)
        bill["different_pixels"] += int(np.count_nonzero(diff))
        bill["max_pixel_error"] = max(bill["max_pixel_error"], float(diff.max()))
        bill["sum_pixel_error"] += float(diff.sum(dtype=float))
    if kind == "redraw":
        capture["redraw"] = eng.raster(windows[[i, i]].cuda())
        assert np.array_equal(capture["redraw"].cpu().numpy(), pixels[[i, i]])
        bill["renders"] += 2
    if kind == "seam_sham":
        # No pulse. Insert a phase-shifted background strip at the target, prior to selection.
        alt = eng.raster(windows[[i]].roll(sign*11, 1).cuda())[0].cpu().numpy()
        s = slice(16*col, 16*(col+1))
        pixels[i, :, s] = alt[:, s]
        bill["renders"] += 1
    arms = evidence(pixels, starts, i, col, w, kind, encode, reverse, capture)
    assert bool(arms) == (panel != "short_grid")
    if panel == "smoke" and not reverse:
        ref = gpu.probe(pixels, starts, i, col, w, [], encode, "cuda")
        assert ref["forward_images"] == 240 and all(
            v == arms[name][key] for name, a in ref["arms"].items() for key, v in a.items())
        bill["prototype_images"] += ref["forward_images"]
    if kind in ("regular", "late_regular", "regular83", "changed_regular"):
        # Diagnostic visibility after inference: injected samples in the same rendered column.
        generator = seeded(seed, sign) if panel in SEEDS else gpu.fixtures(sign, p % 60 if panel == "columns" else 30)
        base = next(generator)[1]
        if panel == "crop":
            base = base[1530-p:1530-p+len(z)]
        elif panel == "time_reverse":
            base = base[::-1]
        offsets = [j for j in range(w) if gpu.cf.column(j, w) == col]
        visible = (np.abs(z-base) > 1e-8)[starts[:, None]+offsets].any(axis=1)
        assert visible[i]
        for arm in arms.values():
            arm["visible"] = int(visible[arm["donors"]].sum())
    return dict(panel=panel, seed=seed, sign=sign, case=kind, width=w, column=col,
                target=sha(pixels[i]), raster=sha(pixels), arms=arms,
                status="OK" if arms else "NO_SIX")


def compare(a, b):
    max_delta = 0.
    for name, v in a["arms"].items():
        for key in ("real", "sham", "net"):
            x, y = (np.asarray(r["arms"][name].pop(key)) for r in (a, b))
            max_delta = max(max_delta, float(np.max(np.abs(x-y))))
    assert a == b and max_delta <= TOL
    return max_delta


def decide(rows):
    checks = {}
    for case in NEG+POS:
        selected = [r for r in rows if r["panel"] == "holdout" and r["case"] == case]
        assert len(selected) == 40
        valid = [r for r in selected if r["arms"]]
        checks[case] = gate(case, len(selected), len(valid),
                            sum(r["arms"]["recall"]["pass_veto"] for r in valid))
    nulls = [r for r in rows if r["panel"] == "null" or
             (r["panel"] == "columns" and r["case"] == "flat_control")]
    assert len(nulls) == 42
    checks["nulls"] = all(r["arms"] and all(not v["pass4"] for v in r["arms"].values()) for r in nulls)
    return checks


def run(out, engine, weights, cases, receipt):
    import torch
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    assert torch.cuda.mem_get_info()[0] > 5*1024**3
    eng, model = gpu.setup(engine, weights, "cuda")
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    saved, tokens = [], {}
    receipt["orders"] = {}
    receipt["load_seconds"] = time.monotonic()-start
    for reverse in (False, True):
        order = "reverse" if reverse else "forward"
        path = out/(order+".jsonl")
        bill = dict(images=0, renders=0, prototype_images=0, cpu_renders=0, different_pixels=0,
                    max_pixel_error=0., sum_pixel_error=0., max_effect_error=0., max_token_error=0.,
                    n=len(cases), matched=0, utc=utc())
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()

        def encode(images):
            assert images.dtype == torch.float32 and images.is_cuda
            bill["images"] += len(images)
            return model(images)

        with path.open("x", encoding="ascii", newline="\n") as stream, torch.inference_mode():
            for idx in (reversed(range(len(cases))) if reverse else range(len(cases))):
                if idx % 12 == 0:
                    idle()
                capture = {"tokens": []} if cases[idx][0] == "smoke" else {}
                before = bill["images"]
                row = trial(cases[idx], eng, encode, reverse, capture, bill)
                bill["matched"] += bool(row["arms"])
                assert bill["images"]-before == 240*(bool(row["arms"])+(row["panel"] == "smoke" and not reverse))
                if "tokens" in capture:
                    assert len(capture["tokens"]) == 2
                    if reverse:
                        err = float(np.max(np.abs(tokens.pop(idx)-capture["tokens"])))
                        assert err <= TOL
                        bill["max_token_error"] = max(bill["max_token_error"], err)
                    else:
                        tokens[idx] = np.array(capture["tokens"])
                line = dump(dict(idx=idx, **row))
                stream.write(line+"\n")
                if reverse:
                    delta = compare(json.loads(saved[idx]), json.loads(line))
                    bill["max_effect_error"] = max(bill["max_effect_error"], delta)
                else:
                    saved.append(line)
        torch.cuda.synchronize()
        bill.update(sha256=gpu.digest(path), seconds=time.monotonic()-t, end_utc=utc(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        receipt["orders"][order] = bill
        print(order, bill["images"], bill["seconds"], flush=True)
    assert not tokens
    receipt["checks"] = decide([json.loads(line) for line in saved])
    receipt["replay_equal"] = True
    receipt["status"] = "PASS" if all(receipt["checks"].values()) else "FAIL"
    receipt["seconds"] = time.monotonic()-start


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["lock", "run"])
    parser.add_argument("engine", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    lock = args.out/"prelock.json"
    idle()
    cases = list(jobs())
    inv = inventory(args.engine.resolve(), args.weights.resolve(), cases)
    if args.action == "lock":
        args.out.mkdir()
        save(lock, dict(inv, locked_utc=utc()))
    else:
        assert gpu.digest(lock) == args.lock_sha
        prior = json.loads(lock.read_bytes())
        assert prior.pop("locked_utc") < utc() and prior == inv
        receipt = dict(start_utc=utc(), prelock_sha256=args.lock_sha, real_files=0, status="ERROR")
        with (args.out/"started").open("x") as f:
            f.write(receipt["start_utc"])
        try:
            run(args.out, args.engine.resolve(), args.weights.resolve(), cases, receipt)
        finally:
            save(args.out/"receipt.json", dict(receipt, end_utc=utc()))
        print(receipt["status"])
