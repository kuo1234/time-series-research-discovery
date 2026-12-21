"""clip_context_v1 predictor (IMPLEMENT.md sections 2-4, SYNTH.md section 1 M mode).

    set -a; . $WORK/env.sh; set +a
    $PY -B predict.py {dev,confirm,U} [--slots 2] [--budget-gb 80] [--chunk 32] [--keep-tokens 0]

Reads only anonymous keys and x (D, U) or the M arrays; never labels or private files.
Per D/U series: encode.normalize -> pinned full() renderer -> CLIP tokens (pinned tokens(), batch 16,
FP32, TF32 off) -> p,m,large = signals.distances(raw, False) -> grids {N0: p, ctx_*: mixed P} ->
signals.vectors(...)["A"] -> nf.smooth F/Bi -> nf.alarms_from. One encode per series, tokens shared
by the four methods and released afterwards. Outputs: private/pred/<stage>/<key>.npz,
private/diag/<stage>/<key>.npz, private/pred/<stage>/M/<mkey>.csv (+ M.csv), SEAL.json last.
Field definitions: FORMATS.md. Old code is imported read-only from $TRI (byte-checked vs $TRI_PIN).
"""

import argparse
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["MPLBACKEND"] = "Agg"
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import readout as ro

METHODS = ("N0",) + ro.METHODS
DIRECTIONS = ("F", "Bi")
ALPHAS = (0.1, 0.01, 0.001)
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
REUSED = ("mp/tri_validation/driver/predict.py", "mp/tri_validation/driver/scores.py",
          "mp/signals.py", "encode.py", "multiscale.py", "trial.py")       # relative to v3_orig
QLEVELS = np.array([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
TOKEN = 225 * 896 * 4
POOL = 196 * 896 * 4
BASE = 3.0e9
M_COLS = ("mkey query_idx bank method n_refs z p_n0_col7 mixed_col7 "
          "r1 k1 cost1 r2 k2 cost2 r3 k3 cost3 kprime1 kprime2 kprime3 centre1 centre2 centre3 "
          "read1 read2 read3 " + " ".join(f"flank{t}_{u}" for t in (1, 2, 3) for u in ("m2", "m1", "p1", "p2")) +
          " query_img_sha256 query_tok_sha256 bank_img_sha256 bank_tok_sha256 "
          "bank_centre_multiset_sha256 query_out_of_range bank_out_of_range").split()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def env(name):
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"{name} not set; source env.sh first")
    return Path(v)


class Old:
    """Read-only handles to the pinned 4841f6ea modules (from $TRI) and edfcc627 nf.py."""


def load_old():
    tri, pin = env("TRI"), env("TRI_PIN")
    for rel in REUSED:
        if sha_file(tri.parents[2] / rel) != sha_file(pin.parents[2] / rel):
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
    sys.path.append(str(env("NF_DRIVER")))
    import nf
    assert Path(nf.__file__).resolve().parent == env("NF_DRIVER").resolve()
    o.nf = nf
    assert o.encode.WEIGHTS == WEIGHTS and o.sg.ms is o.ms
    return o


def code_hashes():
    roots = {"TRI": env("TRI").parents[11], "NF": env("NF_DRIVER").parents[11], "CODE": HERE}
    out = {}
    for m in tuple(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        for name, root in roots.items():
            if p.is_relative_to(root.resolve()) and p.is_file():
                out[f"{name}/{p.relative_to(root.resolve()).as_posix()}"] = sha_file(p)
    for f in ("readout.py", "predict.py"):
        out["CODE/" + f] = sha_file(HERE / f)
    return dict(sorted(out.items()))


def atomic_npz(path, arrays, compress=False):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        (np.savez_compressed if compress else np.savez)(f, **arrays)
    os.replace(tmp, path)


def atomic_bytes(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ------------------------------------------------------------------ per-series computation
def windows(T):
    if T < 240:
        raise ValueError(f"unsupported input: T={T} < 240")
    return 1 + (T - 240) // 60


def encode_series(old, x, weights, renderer, batch=16):
    """encode.normalize -> pinned full() -> pinned tokens(); returns raw [W,225,896] float32."""
    W = windows(len(x))
    z = old.encode.normalize(x)
    raw = old.predict.tokens(old.predict.full(z), W, batch, weights, renderer)
    assert raw.shape == (W, 225, 896) and raw.dtype == np.float32
    return raw


def alarm_arrays(nf, a, meth):
    if a.dtype.str != "<f8" or not a.flags.c_contiguous or not np.isfinite(a).all():
        raise ValueError("invalid point score " + meth)
    out = {"a__" + meth: a}
    for d in DIRECTIONS:
        H = np.ascontiguousarray(nf.smooth(a, d), dtype="<f8")
        if H.shape != a.shape or not np.isfinite(H).all():
            raise ValueError(f"invalid H {meth} {d}")
        out[f"H__{meth}__{d}"] = H
        alarms = nf.alarms_from(H, a, ALPHAS)
        for alpha in ALPHAS:
            thr, segs = alarms[alpha]
            s = str(alpha)
            out[f"thr__{meth}__{d}__{s}"] = np.float64(thr)
            out[f"seg__{meth}__{d}__{s}"] = np.asarray([(b, e) for b, e, _ in segs], np.int64).reshape(-1, 2)
            out[f"peak__{meth}__{d}__{s}"] = np.asarray([pk for _, _, pk in segs], np.int64)
    return out


def score_series(old, eu, raw, T, r):
    """CPU part shared by all four methods. Returns (pred dict, diag dict)."""
    import torch
    with torch.inference_mode():
        p, m, large, _ = old.sg.distances(torch.from_numpy(raw), False)
        grids = {"N0": p}
        for meth in ro.METHODS:
            grids[meth] = ro.mix(p, r["P_new"][meth], r["valid"])
        pred = {"T": np.int64(T)}
        diag = {}
        for meth, grid in grids.items():
            a = np.ascontiguousarray(old.sg.vectors(grid, m, large, None, T, eu)["A"], dtype="<f8")
            pred.update(alarm_arrays(old.nf, a, meth))
            diag["q_a__" + meth] = np.quantile(a, QLEVELS)
            diag["q_P__" + meth] = np.quantile(grid.double().numpy(), QLEVELS)
            if meth != "N0":
                diag["P_mix__" + meth] = grid.numpy().astype(np.float32)
                diag["P_new__" + meth] = r["P_new"][meth].reshape(-1, 225)
        diag["p"] = p.numpy().astype(np.float32)
    W = r["W"]
    refs = r["refs"]
    diag.update(T=np.int64(T), W=np.int64(W), starts=ro.STRIDE * np.arange(W, dtype=np.int64),
                n_refs=r["n"], n_used=(refs >= 0).sum(1).astype(np.int64), fallback=~r["valid"],
                ref_starts=np.where(refs >= 0, ro.STRIDE * refs, -1),
                quantile_levels=QLEVELS, zero_vectors=np.int64(r["zero_vectors"]),
                token_sha256=np.array(sha(raw.tobytes())))
    for x in "GC":
        diag[f"sel__{x}__start"] = r["start"][x]
        diag[f"sel__{x}__k"] = r["k"][x]
        diag[f"sel__{x}__cost"] = r["cost"][x]
    diag["sel__S__kprime"] = r["kprime"]
    return pred, diag


def n_bins(n):
    return {"0": int((n == 0).sum()), "1": int((n == 1).sum()), "2": int((n == 2).sum()),
            "3": int((n == 3).sum()), "4-16": int(((n >= 4) & (n <= 16)).sum()), ">16": int((n > 16).sum())}


def load_m(path):
    with np.load(path, allow_pickle=False) as f:
        if sorted(f.files) != ["bank0", "bank1", "query"]:
            raise ValueError("unexpected M members " + str(path))
        q, b0, b1 = f["query"], f["bank0"], f["bank1"]
    if q.shape != (4, 240) or b0.shape != (16, 240) or b1.shape != (16, 240):
        raise ValueError("unexpected M shapes " + str(path))
    arrays = np.concatenate([q, b0, b1]).astype(np.float64)
    if not np.isfinite(arrays).all():
        raise ValueError("non-finite M input " + str(path))
    return arrays


def encode_m(old, arrays, weights, renderer):
    """Each 240-point array rendered directly by the pinned full() (fixed [0,1] y-axis, no
    normalize), encoded once in order query0..3, bank0[0..15], bank1[0..15], batch 16. The last
    batch is padded to 16 with copies of the last image (outputs discarded): on this GPU a token is
    bitwise independent of its batch partners only for full-size batches (DECISIONS.md)."""
    imgs = [next(old.predict.full(a)) for a in arrays]
    n = len(imgs)
    pad = imgs + [imgs[-1]] * (-n % 16)
    raw = old.predict.tokens(iter(pad), len(pad), 16, weights, renderer)
    return np.ascontiguousarray(raw[:n]), imgs


def search_m(raw, chunk):
    """Query q against bank b: the 16 bank images are the references (slot = bank position)."""
    import torch
    Xn = ro.unit(torch.from_numpy(raw).cuda())
    qidx = [qi for qi in range(4) for _ in range(2)]
    ridx = [list(range(4 + 16 * b, 20 + 16 * b)) for _ in range(4) for b in range(2)]
    return ro.search(Xn, qidx, ridx, chunk)


def m_rows(old, mkey, raw, imgs, arrays, res):
    """Rows of the M table for one mkey. raw [36,225,896]: 4 queries, bank0 (16), bank1 (16)."""
    import torch
    rows = []
    ji = 7 - 2
    qdig = [(sha(imgs[i].tobytes()), sha(raw[i].tobytes())) for i in range(4)]
    bdig = []
    for b in range(2):
        sl = slice(4 + 16 * b, 20 + 16 * b)
        cent = sorted(sha(np.ascontiguousarray(im[:, :, 112:128]).tobytes()) for im in imgs[sl])
        bdig.append((sha(b"".join(im.tobytes() for im in imgs[sl])), sha(raw[sl].tobytes()),
                     sha("".join(cent).encode()), int(((arrays[sl] < 0) | (arrays[sl] > 1)).sum())))
    e = 0
    for qi in range(4):
        oor = int(((arrays[qi] < 0) | (arrays[qi] > 1)).sum())
        for b in range(2):
            sl = slice(4 + 16 * b, 20 + 16 * b)
            raw17 = torch.from_numpy(np.ascontiguousarray(np.concatenate([raw[qi:qi + 1], raw[sl]])))
            with torch.inference_mode():
                p = old.sg.distances(raw17, False)[0][:1]             # [1,225] N0 P, memory = query + bank
            p7 = p.view(15, 15)[:, 7].double().numpy()
            common = dict(mkey=mkey, query_idx=qi, bank=f"bank{b}", n_refs=16,
                          query_img_sha256=qdig[qi][0], query_tok_sha256=qdig[qi][1],
                          bank_img_sha256=bdig[b][0], bank_tok_sha256=bdig[b][1],
                          bank_centre_multiset_sha256=bdig[b][2], query_out_of_range=oor,
                          bank_out_of_range=bdig[b][3], p_n0_col7=repr(float(p7.mean())))
            rows.append(dict(common, method="N0", z=repr(float(p7.mean()))))
            for meth in ro.METHODS:
                x = ro.SHORT[meth]
                o = res[x]
                pn = np.full((1, 15, 15), np.nan, np.float32)
                pn[0, :, 2:13] = o["P"][e].numpy().T
                mixed = ro.mix(p, pn, np.array([True]))
                row = dict(common, method=meth,
                           z=repr(float(o["P"][e, ji].double().mean())),
                           mixed_col7=repr(float(mixed.view(15, 15)[:, 7].double().mean())))
                for t in range(3):
                    row[f"r{t+1}"] = int(o["slot"][e, ji, t])
                    row[f"k{t+1}"] = int(o["k"][e, ji, t])
                    row[f"cost{t+1}"] = repr(float(o["cost"][e, ji, t]))
                    src = res["C"] if x == "S" else o
                    row[f"centre{t+1}"] = repr(float(src["centre"][e, ji, t]))
                    row[f"read{t+1}"] = repr(float((o["read"] if x == "S" else o["centre"])[e, ji, t]))
                    for u, nm in enumerate(("m2", "m1", "p1", "p2")):
                        row[f"flank{t+1}_{nm}"] = repr(float(src["flank"][e, ji, t, u]))
                    if x == "S":
                        row[f"kprime{t+1}"] = int(o["kprime"][e, ji, t])
                rows.append(row)
            e += 1
    return rows


def rows_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=M_COLS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode()


# ------------------------------------------------------------------ worker process
def worker(cfg, jobs, conn):
    import torch
    with torch.inference_mode():
        _worker(cfg, jobs, conn, torch)


def _worker(cfg, jobs, conn, torch):
    current = jobs[0]["key"]
    try:
        old = load_old()
        old.predict.cuda_setup()
        assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
        eu = old.trial.load_eu(Path(cfg["eu"]))
        weights = old.encode.load(Path(cfg["model"]), "cuda")
        assert all(v.dtype == torch.float32 for v in weights.values() if v.is_floating_point())
        pending = deque()

        def finish():
            job, fut, info = pending.popleft()
            res = fut.result()
            info.update(res)
            info["seconds"] = monotonic() - info.pop("_t0")
            info["rss_peak_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            conn.send((job["key"], "ok", info))

        with ThreadPoolExecutor(1) as renderer, ThreadPoolExecutor(1) as cpu:
            for job in jobs:
                current = job["key"]
                info = dict(_t0=monotonic(), kind=job["kind"], W=job["W"], T=job.get("T"))
                torch.cuda.reset_peak_memory_stats(0)
                if job["kind"] == "M":
                    arrays = load_m(job["path"])
                    tick = monotonic()
                    raw, imgs = encode_m(old, arrays, weights, renderer)
                    info["encode_s"] = monotonic() - tick
                    tick = monotonic()
                    res = search_m(raw, cfg["chunk"])
                    torch.cuda.synchronize()
                    info["readout_s"] = monotonic() - tick
                    info.update(gpu_peak=torch.cuda.max_memory_allocated(0),
                                gpu_reserved=torch.cuda.max_memory_reserved(0))
                    fut = cpu.submit(cpu_M, old, cfg, job, raw, imgs, arrays, res)
                else:
                    x = load_x(cfg, job)
                    tick = monotonic()
                    raw = encode_series(old, x, weights, renderer)
                    info["encode_s"] = monotonic() - tick
                    if job["key"] in cfg["keep"]:
                        d = WORK / "private" / "tokens" / cfg["stage"]
                        d.mkdir(parents=True, exist_ok=True)
                        np.save(d / (job["key"] + ".npy"), raw)
                    tick = monotonic()
                    r = ro.series(raw, "cuda", cfg["chunk"])
                    torch.cuda.synchronize()
                    info["readout_s"] = monotonic() - tick
                    info.update(gpu_peak=torch.cuda.max_memory_allocated(0),
                                gpu_reserved=torch.cuda.max_memory_reserved(0))
                    fut = cpu.submit(cpu_D, old, eu, cfg, job, raw, r)
                del raw
                pending.append((job, fut, info))
                if len(pending) >= 2:
                    finish()
            while pending:
                finish()
    except BaseException as exc:
        conn.send((current, "failed:" + type(exc).__name__ + ":" + str(exc)[:300], {}))
        raise
    finally:
        conn.close()


def load_x(cfg, job):
    x = np.load(job["path"], allow_pickle=False)
    if x.ndim != 1 or x.dtype != np.float64 or len(x) != job["T"]:
        raise ValueError("bad input " + job["key"])
    if job.get("sha") and sha(x.tobytes()) != job["sha"]:
        raise ValueError("input digest " + job["key"])
    return x


def cpu_D(old, eu, cfg, job, raw, r):
    tick = monotonic()
    T = job["T"]
    pred, diag = score_series(old, eu, raw, T, r)
    out = {}
    pp = Path(cfg["pred"]) / (job["key"] + ".npz")
    dp = Path(cfg["diag"]) / (job["key"] + ".npz")
    atomic_npz(pp, pred)
    atomic_npz(dp, diag, compress=True)
    out["files"] = {f"pred/{cfg['stage']}/{pp.name}": sha_file(pp), f"diag/{cfg['stage']}/{dp.name}": sha_file(dp)}
    out["fallback_windows"] = int((~r["valid"]).sum())
    out["n_bins"] = n_bins(r["n"])
    out["zero_vectors"] = int(r["zero_vectors"])
    if cfg["stage"] == "U":
        meta = dict(cohort="U350", key=job["key"], T=T, windows=job["W"], input_sha256=job["sha"])
        a_old = old.scores.read(Path(cfg["u_prev"]) / "private" / "encode", meta)["A"]
        a_new = pred["a__N0"]
        out["replay"] = dict(identical=bool(np.array_equal(a_new, a_old)),
                             max_abs=float(np.max(np.abs(a_new - a_old))))
    out["cpu_s"] = monotonic() - tick
    return out


def cpu_M(old, cfg, job, raw, imgs, arrays, res):
    tick = monotonic()
    rows = m_rows(old, job["key"], raw, imgs, arrays, res)
    path = Path(cfg["pred"]) / "M" / (job["key"] + ".csv")
    atomic_bytes(path, rows_csv(rows))
    return dict(files={f"pred/{cfg['stage']}/M/{path.name}": sha_file(path)}, cpu_s=monotonic() - tick)


# ------------------------------------------------------------------ driver
def listing(stage):
    jobs, meta = [], {}
    if stage == "U":
        u = env("U_PREV") / "private"
        meta["inputs_csv_sha256"] = sha_file(u / "inputs.csv")
        meta["input_sha256_file_sha256"] = sha_file(u / "input.sha256")
        with open(u / "inputs.csv") as f:
            rows = list(csv.DictReader(f))
        assert [r["key"] for r in rows] == [f"u{i:04d}" for i in range(1, 351)]
        assert list(rows[0]) == ["key", "T", "windows", "input_sha256"]
        for r in rows:
            T = int(r["T"])
            jobs.append(dict(kind="D", key=r["key"], path=str(u / "inputs" / (r["key"] + ".npy")), T=T,
                             W=int(r["windows"]), sha=r["input_sha256"]))
            if T >= 240:
                assert jobs[-1]["W"] == windows(T)
    else:
        base = WORK / "inputs" / "synth" / stage
        keys_d = (base / "keys_D.txt").read_text().split()
        keys_m = (base / "keys_M.txt").read_text().split()
        assert keys_d == sorted(keys_d) and keys_m == sorted(keys_m)
        meta["keys_D_sha256"] = sha_file(base / "keys_D.txt")
        meta["keys_M_sha256"] = sha_file(base / "keys_M.txt")
        for k in keys_d:
            path = base / "D" / (k + ".npy")
            T = int(np.load(path, mmap_mode="r", allow_pickle=False).shape[0])
            jobs.append(dict(kind="D", key=k, path=str(path), T=T, W=1 + (T - 240) // 60 if T >= 240 else 0))
        for k in keys_m:
            jobs.append(dict(kind="M", key=k, path=str(base / "M" / (k + ".npz")), W=36))
    return jobs, meta


def est(w, n):
    return BASE + n * w * (3 * TOKEN + POOL)


def mem_available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no MemAvailable")


def run(a):
    stage = a.stage
    if a.slots < 1 or a.slots * 0.25 > (0.5 if stage == "dev" else 0.95):
        raise ValueError("slots x 0.25 GPU memory fraction too high")
    if a.keep_tokens and stage != "dev":
        raise ValueError("tokens are kept only for dev debugging")
    pred = WORK / "private" / "pred" / stage
    diag = WORK / "private" / "diag" / stage
    logs = WORK / "logs"
    for d in (pred, pred / "M", diag, logs):
        d.mkdir(parents=True, exist_ok=True)
    if (pred / "SEAL.json").exists():
        raise FileExistsError("stage already sealed")
    logf = logs / f"predict_{stage}.jsonl"

    def log(**kw):
        kw = dict(utc=utc(), **kw)
        with logf.open("a") as f:
            f.write(json.dumps(kw, sort_keys=True) + "\n")
        print(json.dumps(kw, sort_keys=True), flush=True)

    old = load_old()
    import torch
    jobs, lmeta = listing(stage)
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader",
                                   "-i", "0"], text=True).strip()
    keep = [j["key"] for j in jobs if j["kind"] == "D"][:a.keep_tokens]
    config = dict(stage=stage, plan="05350217", code=code_hashes(), weights_sha256=WEIGHTS,
                  model_sha256=sha_file(env("VIT_MODEL")), evaluator_sha256=sha_file(env("NF_EU")),
                  window=240, stride=60, batch_size=16, dtype="float32", tf32=False, autocast=False,
                  memory_fraction_per_process=0.25, chunk=a.chunk, lambda_new=ro.LAMBDA, keep_tokens=keep,
                  listing=lmeta, n_jobs=len(jobs), device=smi, torch=torch.__version__, numpy=np.__version__,
                  python=sys.version.split()[0])
    assert config["model_sha256"] == WEIGHTS
    cfg_path = logs / f"predict_{stage}_config.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text()) != config:
            raise ValueError("configuration changed; cannot resume")
    else:
        atomic_bytes(cfg_path, (json.dumps(config, indent=1, sort_keys=True) + "\n").encode())
    cfg = dict(stage=stage, pred=str(pred), diag=str(diag), chunk=a.chunk, keep=keep,
               eu=str(env("NF_EU")), model=str(env("VIT_MODEL")),
               u_prev=str(env("U_PREV")) if stage == "U" else None)

    done = {}
    if logf.exists():
        for line in logf.read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "series" and row.get("status") in ("ok", "missing"):
                done[row["key"]] = row
    todo, results = [], {}
    for j in jobs:
        row = done.get(j["key"])
        if row and all((WORK / "private" / f).exists() and sha_file(WORK / "private" / f) == h
                       for f, h in row.get("files", {}).items()):
            results[j["key"]] = row
        elif j["kind"] == "D" and j["T"] < 240:
            log(event="series", key=j["key"], kind="D", T=j["T"], W=0, status="missing",
                reason="unsupported input T<240")
            results[j["key"]] = dict(status="missing")
        else:
            todo.append(j)
    log(event="start", stage=stage, todo=len(todo), resumed=len(results), slots=a.slots)
    by_key = {j["key"]: j for j in jobs}
    todo.sort(key=lambda j: -j["W"])
    queue = [[j] for j in todo if j["W"] >= a.small]
    cur, acc = [], 0
    for j in todo:
        if j["W"] >= a.small:
            continue
        cur.append(j)
        acc += j["W"]
        if acc >= a.group:
            queue.append(cur)
            cur, acc = [], 0
    if cur:
        queue.append(cur)
    ctx = mp.get_context("spawn")
    budget = a.budget_gb * 2**30
    active = {}
    t0 = monotonic()
    try:
        while queue or active:
            launched = False
            if queue and len(active) < a.slots:
                used = sum(v[2] for v in active.values())
                for gi, g in enumerate(queue):
                    e = est(max(j["W"] for j in g), 1 if len(g) == 1 else 3)
                    if used + e <= budget and mem_available() - e >= 6 * 2**30:
                        queue.pop(gi)
                        rx, tx = ctx.Pipe(duplex=False)
                        p = ctx.Process(target=worker, args=(cfg, g, tx))
                        p.start()
                        tx.close()
                        active[rx] = (p, {j["key"] for j in g}, e)
                        log(event="launch", pid=p.pid, keys=len(g), windows=sum(j["W"] for j in g),
                            est_gb=round(e / 2**30, 1), active=len(active))
                        launched = True
                        break
            if launched:
                continue
            if not active:
                raise RuntimeError("cannot admit next group within budget")
            for rx in wait(list(active), timeout=20):
                p, keys, e = active[rx]
                try:
                    key, status, info = rx.recv()
                except EOFError:
                    p.join()
                    del active[rx]
                    rx.close()
                    if p.exitcode or keys:
                        raise RuntimeError(f"worker {p.pid} exit {p.exitcode} remaining {sorted(keys)}")
                    continue
                keys.discard(key)
                log(event="series", key=key, status=status, pid=p.pid, elapsed=round(monotonic() - t0, 1), **info)
                if status != "ok":
                    raise RuntimeError(f"{key} {status}")
                results[key] = dict(status="ok", **info)
        if code_hashes() != config["code"]:
            raise ValueError("code changed during prediction")
    except BaseException as exc:
        for p, _, _ in active.values():
            if p.is_alive():
                p.terminate()
        for p, _, _ in active.values():
            p.join()
        log(event="failed", error=type(exc).__name__ + ":" + str(exc)[:300])
        raise
    log(event="all_done", seconds=round(monotonic() - t0, 1))
    seal(stage, config, jobs, results, pred, log)


def seal(stage, config, jobs, results, pred, log):
    priv = WORK / "private"
    files = {}
    missing = [k for k, r in results.items() if r.get("status") == "missing"]
    for j in jobs:
        r = results[j["key"]]
        if r.get("status") == "missing":
            continue
        for f, h in r["files"].items():
            if sha_file(priv / f) != h:
                raise ValueError("file changed after write: " + f)
            files[f] = h
    mkeys = [j["key"] for j in jobs if j["kind"] == "M"]
    if mkeys:
        parts = [(pred / "M" / (k + ".csv")).read_text().splitlines() for k in mkeys]
        body = [parts[0][0]] + [ln for p in parts for ln in p[1:]]
        atomic_bytes(pred / "M.csv", ("\n".join(body) + "\n").encode())
        files[f"pred/{stage}/M.csv"] = sha_file(pred / "M.csv")
    replay = None
    if stage == "U":
        lines = ["key,T,windows,identical,max_abs"]
        rep = []
        for j in jobs:
            r = results[j["key"]]
            if r.get("status") == "missing":
                lines.append(f"{j['key']},{j['T']},0,,")
                continue
            rep.append(r["replay"])
            lines.append(f"{j['key']},{j['T']},{j['W']},{int(r['replay']['identical'])},{r['replay']['max_abs']!r}")
        atomic_bytes(pred / "n0_replay.csv", ("\n".join(lines) + "\n").encode())
        files[f"pred/{stage}/n0_replay.csv"] = sha_file(pred / "n0_replay.csv")
        replay = dict(keys=len(rep), identical=sum(r["identical"] for r in rep),
                      max_abs=max((r["max_abs"] for r in rep), default=None))
    dk = [results[j["key"]] for j in jobs if j["kind"] == "D" and results[j["key"]].get("status") != "missing"]
    bins = {b: sum(r["n_bins"][b] for r in dk) for b in ("0", "1", "2", "3", "4-16", ">16")}
    counts = dict(D=len(dk), M=len(mkeys), missing=missing, windows=sum(r["W"] for r in dk),
                  fallback_windows=sum(r["fallback_windows"] for r in dk), n_bins=bins,
                  zero_vectors=sum(r["zero_vectors"] for r in dk), files=len(files))
    s = dict(utc=utc(), stage=stage, plan="05350217", config=config, counts=counts, n0_replay=replay,
             files=dict(sorted(files.items())))
    for f in files:
        os.chmod(priv / f, 0o400)
    path = pred / "SEAL.json"
    atomic_bytes(path, (json.dumps(s, indent=1, sort_keys=True) + "\n").encode())
    os.chmod(path, 0o400)
    log(event="sealed", seal_sha256=sha_file(path), **counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dev", "confirm", "U"))
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--budget-gb", type=float, default=80)
    ap.add_argument("--chunk", type=int, default=32, help="queries per readout block (fixed shape)")
    ap.add_argument("--small", type=int, default=1000, help="series with fewer windows are grouped")
    ap.add_argument("--group", type=int, default=3000, help="windows per grouped process")
    ap.add_argument("--keep-tokens", type=int, default=0, help="dev only: keep tokens of the first N D keys")
    run(ap.parse_args())
