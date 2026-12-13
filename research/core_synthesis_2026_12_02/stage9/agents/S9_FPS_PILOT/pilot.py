"""Issue 113 pilot. Run from own directory on kuo with python -Bu."""
import json
import os
import random
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import possub

home = Path.home()
root = home / "core2612"
tree = root / "S7_P1_READINESS_20261210.t5r60v/research/core_synthesis_2026_12_02"
harness = tree / "stage4/harness"
sys.path[:0] = [str(tree / "stage7/agents/S7_P1"), str(harness)]
import encode_s7_tokens as enc
import s7_p1 as s7
import s7_streaming_scores as stream
import s4_metrics

data = root / "S4_BENCH/data/series"
store = root / "S7/out/S7_A3_G1_PILOT025_20261210/scores"
ledger = root / "S4_LEDGER"
seed = 20261213113
arms = ["B0", "ZCA-only", "FP", "FPRAND", "FPPC"]
clock = time.perf_counter


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def sample():
    inputs = root / "S7/inputs"
    rows, excluded = s7.build_cohort_metadata(*(inputs / name for name in (
        "dev_series_v1.csv", "groups_v1.csv", "p5_training_lineage_exclusion_v1.csv")))
    assert len(rows) == 589 and len(excluded) == 11
    rng = random.Random(seed)
    used, layers = set(), []
    for layer in ("UCR", "TSB-SINGLE", "TSB-MULTI"):
        groups = {}
        for r in rows:
            if r["stratum"] == layer and r["group_id"] not in used:
                groups.setdefault(r["group_id"], []).append(r)
        chosen = rng.sample(sorted(groups), 8)
        used.update(chosen)
        layers.append([rng.choice(sorted(groups[g], key=lambda r: r["id"])) for g in chosen])
    assert len(used) == 24
    return [r for trio in zip(*layers) for r in trio]


def guard():
    step = read(root / "S7_P2_RUN_20261212/STATUS.json")["step"]
    owners = [read(p / "owner.json") for p in ledger.glob("gpu_slot*.lock")]
    fraction = sum(float(o["memory_fraction"]) for o in owners)
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 2**20
    print(time.ctime(), step, fraction, mem)
    if step != "WAIT_PHASE1" or fraction > .95 or mem < 6:
        raise SystemExit("PAUSED")


@contextmanager
def slot():
    for n in (8, 9, 6, 7):
        lock = ledger / f"gpu_slot{n}.lock"
        try:
            lock.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise SystemExit("PAUSED: no slot")
    owner = lock / "owner.json"
    try:
        save(owner, dict(agent="S9_FPS_PILOT", slot=n, pid=os.getpid(),
                         host=socket.gethostname(), run_id=f"fps-{os.getpid()}",
                         memory_fraction=enc.MEMORY_FRACTION, started_utc=enc.utc_now()))
        guard()
        yield
    finally:
        if owner.exists() and read(owner)["pid"] == os.getpid():
            owner.unlink()
            lock.rmdir()


def forward(images, target):
    tokens = np.lib.format.open_memmap(target, "w+", np.float32, (len(images), 225, 896))
    seconds = 0
    for i in range(0, len(images), 32):
        torch.cuda.synchronize()
        t = clock()
        with torch.no_grad():
            batch = torch.from_numpy(np.ascontiguousarray(images[i:i+32])).to("cuda")
            patch = model.encode_image(batch, vit.PATCH)[2]
            values = patch.squeeze(2).detach().float().cpu().numpy()
        torch.cuda.synchronize()
        seconds += clock() - t
        tokens[i:i+32] = values
        del patch, batch
    tokens.flush()
    return tokens, seconds


def encode(r, d, meta):
    if (d / "encode.json").exists():
        return
    guard()
    print("ENCODE", r["id"], r["T"])
    t = clock()
    record = s4_metrics.load_record(data, r["id"])
    assert str(record["id"].item()) == meta["id"] == r["id"]
    assert str(record["sha256"].item()) == meta["raw_series_sha256"]
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        _, images = vit.render_views(record["x"], preprocess, draw, .1, Path(tmp))
        assert vit.array_sha256(images) == meta["image_sha256"]
        tokens, gpu = forward(images, d / "P.npy")
        assert stream.token_sha256(tokens) == meta["token_sha256"]
    save(d / "encode.json", dict(wall=clock()-t, gpu=gpu, views=len(tokens)))
    print("encoded", read(d / "encode.json"))


def score(r, d, meta, arm):
    out = d / (arm + ".json")
    if out.exists():
        return
    guard()
    print("SCORE", r["id"], arm)
    start = clock()
    tok = np.load(d / "P.npy", mmap_mode="c")
    starts = np.arange(len(tok), dtype=np.int64) * 60
    blocks = meta["s4_scoring_blocks"]
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        tmp = Path(tmp)
        if arm.startswith("FP"):
            basis = np.load("random.npy" if arm == "FPRAND" else "basis.npy")
            tok = possub.project_out(tok, basis, tmp / "projected.npy")
        torch.cuda.synchronize()
        t = clock()
        if arm in ("B0", "FPPC"):
            features = s7.fit_pcw_official(tok, harness_dir=harness, scratch_dir=tmp)
        else:
            features, _ = vit.fit_zca(tok, tmp / "zca.npy", shrinkage=.1)
        points = s7.score_visual_component(
            tok, starts, s7.reference_ids(len(tok)), series_length=r["T"],
            reference_component=None, use_t7=False, harness_dir=harness,
            query_batch=blocks["query_batch"], ref_batch=blocks["reference_batch"],
            device="cuda", prepared_scale_features={1: features})
        torch.cuda.synchronize()
        gpu = clock() - t
    info = dict(wall=clock()-start, gpu=gpu)
    assert points.shape == (r["T"],) and np.isfinite(points).all()
    np.save(d / (arm + ".npy"), points)
    if arm == "B0":
        ref = np.load(store / d.name / "B0.npy")
        assert points.shape == ref.shape
        delta = float(np.max(np.abs(points-ref)))
        print("B0 max abs", delta)
        if not delta <= 1e-6:
            raise ValueError("B0 parity failed")
        info["max_abs"] = delta
    save(out, info)


def run():
    global torch, model, vit, preprocess, draw
    work = Path(__file__).resolve().parent
    os.chdir(work)
    rows = sample()
    save("sample.json", rows)
    print("lengths", [r["T"] for r in rows])
    args = SimpleNamespace(harness_dir=harness, expected_commit="0be0fc5",
        upstream_src=home / "vlm4ts_phase_r/VLM4TS/src",
        weights=home / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
    with slot():
        torch, vit, _, model, preprocess, draw, *_ = enc.load_encoder(args)
        os.chdir(work)  # upstream import can change cwd
        torch.cuda.set_per_process_memory_fraction(.15)
        if not Path("probe.json").exists():
            guard()
            images, labels = possub.render_content_free()
            cf, secs = forward(images, "probes.npy")
            basis, stats = possub.positional_basis(cf)
            np.save("basis.npy", basis)
            np.save("random.npy", possub.random_basis(*basis.shape))
            save("probe.json", dict(stats, gpu=secs, labels=labels))
        for subset, methods in [(rows[:3], ["B0"]), (rows, arms)]:
            for r in subset:
                d = Path(stream.score_store_key(r["id"]))
                d.mkdir(exist_ok=True)
                meta = read(store / d / "meta.json")
                encode(r, d, meta)
                for arm in methods:
                    score(r, d, meta, arm)
    print("GPU DONE", time.ctime())


if __name__ == "__main__":
    run()
