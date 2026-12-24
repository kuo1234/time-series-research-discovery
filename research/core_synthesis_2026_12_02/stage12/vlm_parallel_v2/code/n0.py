"""vlm_parallel_v2 N0 (v1 path unchanged) (RUN.md section 1 "共用基準"), agent VP.

    set -a; . $VWORK/env.sh; set +a
    $PY -B n0.py {dev,confirm}     # GPU: only if $VWORK/GPU_OK exists
    $PY -B n0.py U                 # CPU: no encoding, previous round's stored A

Synthetic: one encode per series with the pinned N0 full path (copied from $CLIP_CODE/predict.py):
encode.normalize -> pinned predict.full() -> pinned predict.tokens() (batch 16, FP32, TF32 off,
old batching incl. the last partial batch) -> signals.distances(raw, False) ->
signals.vectors(p, m, large, None, T, eu)["A"] (== scores.project(raw, W, T, eu, False)["A"]).
U: A = pinned scores.read($U_PREV~V1~sprivate/encode, meta)["A"] (receipt-checked), x checked against
$U_PREV~V1~sprivate/inputs.csv, H/alarms checked bit-identical against $U_PREV~V1~sprivate/pred N0.
Then H (nf.smooth F/Bi), thresholds, strict >, half-open runs, earliest max of A (nf.alarms_from).
Reads only anonymous keys and x (or stored A). Writes private/n0/<stage>/<key>.npz + SEAL.json.
"""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["MPLBACKEND"] = "Agg"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vp_common as C

WORK = C.WORK
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
REUSED = ("mp/tri_validation/driver/predict.py", "mp/tri_validation/driver/scores.py",
          "mp/signals.py", "encode.py", "multiscale.py", "trial.py")       # relative to v3_orig
CODE = ("vp_common.py", "n0.py")


class Old:
    """Read-only handles to the pinned 4841f6ea modules (from $TRI) and edfcc627 nf.py."""


def load_old():
    """Copied from $CLIP_CODE/predict.py load_old (byte check TRI vs TRI_PIN)."""
    tri, pin = C.env("TRI"), C.env("TRI_PIN")
    for rel in REUSED:
        if C.sha_file(tri.parents[2] / rel) != C.sha_file(pin.parents[2] / rel):
            raise ValueError("TRI differs from TRI_PIN: " + rel)
    o = Old()
    if "tri_predict" in sys.modules:
        o.predict = sys.modules["tri_predict"]
    else:
        spec = importlib.util.spec_from_file_location("tri_predict", tri / "predict.py")
        o.predict = importlib.util.module_from_spec(spec)
        sys.modules["tri_predict"] = o.predict
        spec.loader.exec_module(o.predict)
    import scores, signals, encode, multiscale, trial
    o.scores, o.sg, o.encode, o.ms, o.trial = scores, signals, encode, multiscale, trial
    o.nf = C.load_nf()
    assert o.encode.WEIGHTS == WEIGHTS and o.sg.ms is o.ms
    return o


def code_hashes():
    roots = {"TRI": C.env("TRI").parents[11], "NF": C.env("NF_DRIVER").parents[11], "CODE": HERE}
    out = {}
    for m in tuple(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        for name, root in roots.items():
            if p.is_relative_to(root.resolve()) and p.is_file():
                out[f"{name}/{p.relative_to(root.resolve()).as_posix()}"] = C.sha_file(p)
    for f in CODE:
        out["CODE/" + f] = C.sha_file(HERE / f)
    return dict(sorted(out.items()))


def windows(T):
    if T < 240:
        raise ValueError(f"unsupported input: T={T} < 240")
    return 1 + (T - 240) // 60


def encode_series(old, x, weights, renderer, device="cuda", batch=16):
    """encode.normalize -> pinned full() -> pinned tokens() on cuda. device='cpu' is a test-only
    copy of the same loop (CPU tokens are not the pinned N0 and are never written to a stage)."""
    import torch
    W = windows(len(x))
    z = old.encode.normalize(x)
    if device == "cuda":
        raw = old.predict.tokens(old.predict.full(z), W, batch, weights, renderer)
    else:
        raw = np.empty((W, 225, 896), dtype="f")
        imgs = old.predict.full(z)
        for i in range(0, W, batch):
            a = old.predict.render(imgs, min(batch, W - i))
            raw[i:i + batch] = old.encode.tokens(torch.from_numpy(a), weights).numpy()
    assert raw.shape == (W, 225, 896) and raw.dtype == np.float32
    if not np.isfinite(raw).all():
        raise ValueError("non-finite tokens")
    return raw


def n0_a(old, eu, raw, T):
    """N0 unsmoothed A: signals.distances(raw, False) -> vectors(p, m, large, None, T, eu)["A"]."""
    import torch
    with torch.inference_mode():
        p, m, large, _ = old.sg.distances(torch.from_numpy(raw), False)
        a = old.sg.vectors(p, m, large, None, T, eu)["A"]
    return np.ascontiguousarray(a, dtype="<f8")


def history_check(cur, hist_path):
    """U: compare our N0 H/alarms with the previous round's stored N0 prediction (no labels)."""
    h = C.load_npz(hist_path)
    res = {}
    for d in C.DIRECTIONS:
        res["H_" + d] = bool(np.array_equal(cur["H__" + d], h[f"H__N0__0__{d}"]))
        for alpha in C.ALPHAS:
            s = C.ASTR[alpha]
            old = h[f"S__N0__0__{d}__{s}"].reshape(-1, 3)
            new = np.concatenate([cur[f"seg__{d}__{s}"], cur[f"peak__{d}__{s}"][:, None]], 1)
            res[f"S_{d}_{s}"] = bool(np.array_equal(old.astype(np.int64), new))
    return res


def listing(stage):
    jobs, meta = [], {}
    if stage == "U":
        u = C.env("U_PREV") / "private"
        meta["inputs_csv_sha256"] = C.sha_file(u / "inputs.csv")
        with open(u / "inputs.csv") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == ["key", "T", "windows", "input_sha256"]
        assert [r["key"] for r in rows] == [f"u{i:04d}" for i in range(1, 351)]
        for r in rows:
            jobs.append(dict(key=r["key"], path=str(u / "inputs" / (r["key"] + ".npy")), T=int(r["T"]),
                             W=int(r["windows"]), sha=r["input_sha256"]))
    else:
        base = WORK / "inputs" / "synth" / stage
        keys = (base / "keys_T.txt").read_text().split()
        assert len(keys) == len(set(keys)) and all(k.startswith(f"T-{stage}-") for k in keys)
        meta["keys_T_sha256"] = C.sha_file(base / "keys_T.txt")
        for k in keys:
            path = base / "T" / (k + ".npy")
            jobs.append(dict(key=k, path=str(path), T=None, W=None, sha=None))
    return jobs, meta


def load_x(job):
    x = np.load(job["path"], allow_pickle=False)
    if x.ndim != 1 or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("bad input " + job["key"])
    if job["T"] is not None and len(x) != job["T"]:
        raise ValueError("length " + job["key"])
    if job["sha"] and C.sha(x.tobytes()) != job["sha"]:
        raise ValueError("input digest " + job["key"])
    return x


def process(old, eu, job, ctx):
    """One key -> contract dict + info."""
    info = {}
    x = load_x(job)
    T = len(x)
    info["T"] = T
    info["input_sha256"] = C.sha(x.tobytes())
    if job["key"].startswith("u"):
        meta = dict(cohort="U350", key=job["key"], T=T, windows=job["W"], input_sha256=job["sha"])
        a = np.ascontiguousarray(old.scores.read(ctx["u_encode"], meta)["A"], dtype="<f8")
        info["windows"] = job["W"]
    else:
        tick = monotonic()
        raw = encode_series(old, x, ctx["weights"], ctx["renderer"], ctx["device"])
        info["encode_s"] = round(monotonic() - tick, 3)
        info["windows"] = len(raw)
        info["token_sha256"] = C.sha(raw.tobytes())
        a = n0_a(old, eu, raw, T)
        del raw
    if a.shape != (T,):
        raise ValueError("A length " + job["key"])
    out = C.curves(old.nf, a)
    if job["key"].startswith("u"):
        hc = history_check(out, ctx["u_pred"] / (job["key"] + ".npz"))
        info["history"] = hc
        if not all(hc.values()):
            raise ValueError("N0 history mismatch " + job["key"] + " " + json.dumps(hc))
    info["counts"] = {f"{d}|{C.ASTR[al]}": int(len(out[f"seg__{d}__{C.ASTR[al]}"]))
                      for d in C.DIRECTIONS for al in C.ALPHAS}
    return out, info


def run(a):
    stage = a.stage
    outd = WORK / "private" / "n0" / stage
    logs = WORK / "logs"
    device = "cpu" if stage == "U" else "cuda"
    if device == "cuda" and not (WORK / "GPU_OK").exists():
        raise RuntimeError("GPU_OK missing: GPU not released to the VLM line")
    if (outd / "SEAL.json").exists():
        raise FileExistsError("stage already sealed")
    for d in (outd, logs):
        d.mkdir(parents=True, exist_ok=True)
    logf = logs / f"n0_{stage}.jsonl"

    def log(**kw):
        kw = dict(utc=C.utc(), **kw)
        with logf.open("a") as f:
            f.write(json.dumps(kw, sort_keys=True) + "\n")
        print(json.dumps({k: v for k, v in kw.items() if k not in ("history", "counts")}, sort_keys=True), flush=True)

    old = load_old()
    import torch
    jobs, lmeta = listing(stage)
    eu = old.trial.load_eu(C.env("NF_EU"))
    ctx = dict(device=device)
    config = dict(stage=stage, plan="ebc827ce", code=code_hashes(), weights_sha256=WEIGHTS,
                  evaluator_sha256=C.sha_file(C.env("NF_EU")), listing=lmeta, n_jobs=len(jobs),
                  torch=torch.__version__, numpy=np.__version__, python=sys.version.split()[0])
    if stage == "U":
        u = C.env("U_PREV") / "private"
        ctx.update(u_encode=u / "encode", u_pred=u / "pred")
        config.update(source="U_PREV~V1~sprivate/encode via pinned scores.read (no encoding)",
                      history="U_PREV~V1~sprivate/pred H__N0__0__<d>, S__N0__0__<d>__<alpha>")
    else:
        model = C.env("VIT_MODEL")
        assert C.sha_file(model) == WEIGHTS
        old.predict.cuda_setup()
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        ctx["weights"] = old.encode.load(model, "cuda")
        assert all(v.dtype == torch.float32 for v in ctx["weights"].values() if v.is_floating_point())
        smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
                                       "-i", "0"], text=True).strip()
        config.update(window=240, stride=60, batch_size=16, dtype="float32", tf32=False, autocast=False,
                      memory_fraction=0.25, device=smi)
    cfg_path = logs / f"n0_{stage}_config.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text()) != config:
            raise ValueError("configuration changed; cannot resume")
    else:
        C.atomic_bytes(cfg_path, C.dump(config))
    done = {}
    if logf.exists():
        for line in logf.read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "series" and row.get("status") == "ok":
                done[row["key"]] = row
    results = {}
    t0 = monotonic()
    log(event="start", stage=stage, n=len(jobs), resumed=sum(1 for j in jobs if j["key"] in done))
    from concurrent.futures import ThreadPoolExecutor
    with torch.inference_mode(), ThreadPoolExecutor(1) as renderer:
        ctx["renderer"] = renderer
        for j in jobs:
            path = outd / (j["key"] + ".npz")
            r = done.get(j["key"])
            if r and path.exists() and C.sha_file(path) == r["sha256"]:
                results[j["key"]] = r
                continue
            if stage != "U" and not (WORK / "GPU_OK").exists():
                log(event="stopped", reason="GPU_OK removed", done=len(results))
                raise SystemExit(3)
            tick = monotonic()
            out, info = process(old, eu, j, ctx)
            C.atomic_npz(path, out)
            row = dict(event="series", key=j["key"], status="ok", sha256=C.sha_file(path),
                       seconds=round(monotonic() - tick, 3), rss_peak_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       **info)
            if device == "cuda":
                row["gpu_peak"] = torch.cuda.max_memory_allocated(0)
            log(**row)
            results[j["key"]] = row
    if code_hashes() != config["code"]:
        raise ValueError("code changed during N0")
    log(event="all_done", seconds=round(monotonic() - t0, 1))
    seal(stage, config, jobs, results, outd, log)


def seal(stage, config, jobs, results, outd, log):
    priv = WORK / "private"
    files = {}
    for j in jobs:
        r = results[j["key"]]
        f = f"n0/{stage}/{j['key']}.npz"
        if C.sha_file(priv / f) != r["sha256"]:
            raise ValueError("file changed after write: " + f)
        files[f] = r["sha256"]
    extra = None
    if stage == "U":
        lines = ["key,T,windows,input_ok,receipt_ok," + ",".join(sorted(results[jobs[0]["key"]]["history"]))]
        for j in jobs:
            h = results[j["key"]]["history"]
            lines.append(f"{j['key']},{results[j['key']]['T']},{j['W']},1,1," + ",".join(str(int(h[k])) for k in sorted(h)))
        p = outd / "n0_history.csv"
        C.atomic_bytes(p, ("\n".join(lines) + "\n").encode())
        files[f"n0/{stage}/n0_history.csv"] = C.sha_file(p)
        extra = dict(keys=len(jobs), all_identical=all(all(results[j["key"]]["history"].values()) for j in jobs))
    counts = dict(keys=len(jobs), windows=sum(results[j["key"]]["windows"] for j in jobs),
                  alarms={k: sum(results[j["key"]]["counts"][k] for j in jobs) for k in results[jobs[0]["key"]]["counts"]},
                  empty={k: sum(results[j["key"]]["counts"][k] == 0 for j in jobs) for k in results[jobs[0]["key"]]["counts"]},
                  inputs={j["key"]: results[j["key"]]["input_sha256"] for j in jobs})
    s = dict(utc=C.utc(), stage=stage, plan="ebc827ce", config=config, counts=counts, history=extra,
             files=dict(sorted(files.items())))
    for f in files:
        os.chmod(priv / f, 0o400)
    path = outd / "SEAL.json"
    C.atomic_bytes(path, C.dump(s))
    os.chmod(path, 0o400)
    log(event="sealed", seal_sha256=C.sha_file(path), keys=len(jobs))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dev", "confirm", "U"))
    run(ap.parse_args())
