"""Seal one predicted batch (RUN.md G2) and verify all batches before any reveal (G3).

python nf_seal.py seal BATCH                 # writes pred/<batch>/seal.json(+.sha256)
python nf_seal.py verify BATCH PUBLISHED_SHA # new CPU process: digests + full replay
python nf_seal.py allpass PUBLISHED.json     # all_pass.json only if every batch PASSed
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np
import pandas as pd

import legacy
import nf
import nf_v2
import registry

HERE = Path(__file__).resolve().parent
NAMES29 = tuple(("A A00 A01 A10 A11 B B00 B01 B10 B11 C D D000 D001 D010 D011 "
                 "D100 D101 D110 D111 v3_P align_MS within000 within111 "
                 "local_P overview_P rot1 rot2 rot3").split())


def code_hashes():
    files = sorted(HERE.glob("*.py")) + [HERE / "archives.json", HERE.parent / "protocol.json"]
    return {p.name if p.parent == HERE else "../" + p.name: nf.digest(p) for p in files}


def batch_root(batch):
    return legacy.work() / "pred" / batch


def seal(batch):
    root = batch_root(batch)
    if (root / "seal.json").exists():
        raise FileExistsError("already sealed")
    man = pd.read_csv(root / "manifest.csv", dtype={"key": str, "pair": str, "group": str}, keep_default_na=False)
    fidx = pd.read_csv(root / "predictions" / "fusion_index.csv.gz", dtype={"key": str, "model_seed": str},
                       keep_default_na=False)
    reg = registry.load()
    want = {(r["model"], str(r["seed"])) for r in reg}
    receipts = []
    for m in man.to_dict("records"):
        k = m["key"]
        loc = json.loads((root / "local" / f"{k}.json").read_bytes())
        lay = json.loads((root / "layers" / f"{k}.json").read_bytes())
        f = fidx[fidx.key == k]
        fus = {f"{r.model}/{r.model_seed}": r.npz_sha256 for r in f.itertuples()}
        missing = sorted(f"{a}/{b}" for a, b in want if f"{a}/{b}" not in fus)
        receipts.append(dict(key=k, T=int(m["T"]), input_sha256=m["input_sha256"],
                             local_json_sha256=nf.digest(root / "local" / f"{k}.json"), local=loc,
                             layers_json_sha256=nf.digest(root / "layers" / f"{k}.json"),
                             layers_npz_sha256=lay.get("npz_sha256"), layers_status=lay["status"],
                             fusion=fus, missing_models=missing))
    preds = {p.name: nf.digest(p) for p in sorted((root / "predictions").iterdir())}
    info = json.loads((root / "predictions" / "predict.json").read_text())
    reg_file = legacy.work() / "registration" / "registration.json"
    out = dict(batch=batch, plan_sha=nf.PLAN_SHA, impl_sha=os.environ.get("NF_IMPL", "uncommitted"),
               protocol_sha256=nf.digest(nf.PROTOCOL), code=code_hashes(),
               registration_sha256=nf.digest(reg_file) if reg_file.exists() else None,
               registry_sha256=registry.sha(), calibration_sha256=registry.calibration_sha(),
               registered_models=sorted(f"{a}/{b}" for a, b in want),
               free_arms=list(nf.FREE) + list(nf_v2.ARMS) + [nf_v2.QUIET_ARM],
               v2=dict(status="FROZEN_PUBLISHED", impl_sha=nf_v2.V2_SHA, files=nf_v2.files(),
                       calibration_sha256=nf_v2.V2_CAL_SHA, release=nf_v2.V2_RELEASE,
                       cpu_zip_sha256=nf_v2.V2_CPU_ZIP_SHA, pr_comment=nf_v2.V2_PR_COMMENT),
               manifest=man.to_dict("records"),
               manifest_sha256=nf.sha(man.to_csv(index=False, lineterminator="\n").encode()),
               receipts=receipts, predictions=preds, predict_info=info,
               layers_log_sha256=nf.digest(root / "layers.log"),
               series=len(man), missing_any=sum(bool(r["missing_models"]) for r in receipts),
               sealed_utc=nf.utc())
    data = json.dumps(out, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    nf.atomic(root / "seal.json", data)
    h = nf.sha(data)
    nf.atomic(root / "seal.json.sha256", f"{h}  seal.json\n".encode())
    print(f"SEALED {batch} {len(man)} {h}", flush=True)
    return h


# ------------------------------------------------------------------ verify
_REG = None


def _vinit():
    global _REG
    import infer
    infer.setup()
    _REG = {}
    for r in registry.load():
        static = json.loads(r["static"]) if r["static"] else None
        _REG[r["model"], str(r["seed"])] = infer.load(r["model"], registry.weights_path(r), static)


def verify_one(args):
    """Digests of every sealed file, all 29 arrays, then full replay of d/p and alarms."""
    import data as D
    import infer
    import nf_predict
    root, rec = Path(args[0]), args[1]
    quiet = []
    k = rec["key"]
    errs = []

    def chk(path, want, what):
        if not path.exists() or nf.digest(path) != want:
            errs.append(what)

    chk(root / "local" / f"{k}.json", rec["local_json_sha256"], "local_json")
    chk(root / "local" / f"{k}.npz", rec["local"]["npz_sha256"], "local_npz")
    chk(root / "layers" / f"{k}.json", rec["layers_json_sha256"], "layers_json")
    if rec["layers_npz_sha256"]:
        chk(root / "layers" / f"{k}.npz", rec["layers_npz_sha256"], "layers_npz")
    if errs:
        return k, errs, []
    with np.load(root / "local" / f"{k}.npz", allow_pickle=False) as f:
        pts = {n: f[n] for n in f.files}
    if set(pts) != set(NAMES29) or any(nf.array_sha(pts[n]) != rec["local"]["scores"][n] for n in NAMES29):
        errs.append("local_arrays")
    blocks = None
    if rec["layers_npz_sha256"]:
        with np.load(root / "layers" / f"{k}.npz", allow_pickle=False) as f:
            blocks = {b: f[b] for b in f.files}
    rows = []
    core = {c: pts[c] for c in nf.CHANNELS}
    for direction in nf.DIRECTIONS:
        for arm, (H, loc) in nf.free_scores(core, direction).items():
            res = nf.alarms_from(H, loc)
            for alpha, (thr, segs) in res.items():
                for i, (a, b, p) in enumerate(segs):
                    rows.append((k, arm, "NA", direction, alpha, i, a, b, p, thr))
            if arm in ("N0", "N1"):
                quiet.append((k, arm, "NA", direction, nf_predict.strength(H, res[0.1][1]), len(res[0.1][1])))
    vr, vq, _ = nf_predict.v2_rows("", k, rec["T"], {n: pts[n] for n in NAMES29})
    rows += [r[1:2] + r[2:4] + r[5:] for r in vr]
    quiet += [r[1:] for r in vq]
    for name, h in rec["fusion"].items():
        model, seed = name.split("/")
        path = root / "fusion" / model / seed / f"{k}.npz"
        if h == "MISSING_LAYERS":
            continue
        if nf.digest(path) != h:
            errs.append("fusion_file:" + name)
            continue
        with np.load(path, allow_pickle=False) as f:
            d0, p0 = f["d"], f["p"]
        if model.startswith("N7"):
            x = D.model_input(model, blocks=blocks)
        else:
            x = D.model_input("N4" if model == "N4_static" else model, core=core)
        d, p, _ = infer.run(_REG[model, seed], x)
        if not (np.array_equal(d, d0) and np.array_equal(p, p0) and d.dtype == d0.dtype):
            errs.append("replay:" + name)
        for direction in nf.DIRECTIONS:
            res = nf.learned_alarms(d0, p0, direction)
            for alpha, (thr, segs) in res.items():
                for i, (a, b, pk) in enumerate(segs):
                    rows.append((k, model, seed, direction, alpha, i, a, b, pk, thr))
            H = nf.smooth(np.asarray(d0, dtype=np.float64), direction)
            quiet.append((k, model, seed, direction, nf_predict.strength(H, res[0.1][1]), len(res[0.1][1])))
    return k, errs, rows, quiet


def verify(batch, published, workers):
    t0 = time.time()
    root = batch_root(batch)
    raw = (root / "seal.json").read_bytes()
    out = dict(batch=batch, published_seal_sha256=published, seal_sha256=nf.sha(raw), start_utc=nf.utc())
    errors = []
    if out["seal_sha256"] != published:
        errors.append("seal_digest")
    s = json.loads(raw)
    if s["registry_sha256"] != registry.sha():
        errors.append("registry_changed")
    if s["calibration_sha256"] != registry.calibration_sha():
        errors.append("calibration_changed")
    for name, h in s["predictions"].items():
        if nf.digest(root / "predictions" / name) != h:
            errors.append("predictions:" + name)
    if s["missing_any"]:
        errors.append(f"missing_models:{s['missing_any']}")
    want = set(s["registered_models"])
    for r in s["receipts"]:
        if set(r["fusion"]) != want:
            errors.append("arm_set:" + r["key"])
            break
    rows, quiet = [], []
    if not errors:
        with Pool(workers, initializer=_vinit) as pool:
            for k, errs, rr, qq in pool.imap(verify_one, [(str(root), r) for r in s["receipts"]], chunksize=2):
                errors += [f"{k}:{e}" for e in errs]
                rows += rr
                quiet += qq
        if not errors:
            al = pd.read_csv(root / "predictions" / "alarms.csv.gz",
                             dtype={"key": str, "model_seed": str, "threshold": str}, keep_default_na=False)
            mine = pd.DataFrame(rows, columns=["key", "method", "model_seed", "direction", "alpha", "mask_id",
                                               "start", "end", "peak", "threshold"])
            cols = ["key", "method", "model_seed", "direction", "alpha", "mask_id", "start", "end", "peak"]
            a1 = al[cols].astype(str).sort_values(cols).reset_index(drop=True)
            a2 = mine[cols].astype(str).sort_values(cols).reset_index(drop=True)
            if not a1.equals(a2):
                errors.append("alarm_replay")
            fmt = lambda x: "" if x != x else "%.17g" % x  # same text as nf.write_csv  # noqa: E731
            t1 = al.assign(**{c: al[c].astype(str) for c in cols}).sort_values(cols).threshold.astype(str).tolist()
            t2 = mine.assign(**{c: mine[c].astype(str) for c in cols}).sort_values(cols).threshold.map(fmt).tolist()
            if t1 != t2:
                errors.append("threshold_replay")
            qd = pd.read_csv(root / "predictions" / "quiet.csv.gz", dtype=str, keep_default_na=False)
            qc = ["key", "method", "model_seed", "direction"]
            q1 = qd[qc + ["strength", "segments"]].sort_values(qc).reset_index(drop=True)
            q2 = pd.DataFrame(quiet, columns=qc + ["strength", "segments"]).astype({"model_seed": str})
            q2 = q2.assign(strength=q2.strength.map(lambda x: "%.17g" % x if np.isfinite(x) else ("-inf" if x < 0 else "inf")),
                           segments=q2.segments.astype(str)).sort_values(qc).reset_index(drop=True)
            if not q1.equals(q2):
                errors.append("quiet_replay")
    out.update(status="PASS" if not errors else "FAIL", errors=errors[:50], n_errors=len(errors),
               series=len(s["receipts"]), verified_utc=nf.utc(), seconds=time.time() - t0, rc=0 if not errors else 1)
    vdir = legacy.work() / "verified"
    vdir.mkdir(exist_ok=True)
    nf.atomic(vdir / f"{batch}.json", json.dumps(out, indent=1, sort_keys=True).encode())
    print(batch, out["status"], out["n_errors"], flush=True)
    return out


def allpass(published_path, vdir=None):
    """all_pass.json only when every registered batch verified PASS against the
    published digest. Returns the record or None."""
    vdir = Path(vdir) if vdir else legacy.work() / "verified"
    pub = json.loads(Path(published_path).read_text())
    recs, ok = {}, True
    for batch, h in pub["seals"].items():
        p = vdir / f"{batch}.json"
        if not p.exists():
            ok = False
            continue
        r = json.loads(p.read_text())
        recs[batch] = r
        ok &= r["status"] == "PASS" and r["published_seal_sha256"] == h == r["seal_sha256"]
    if not ok:
        print("ALL_PASS refused", flush=True)
        return None
    rec = dict(batches=sorted(recs), seals={b: recs[b]["seal_sha256"] for b in recs},
               verified_utc={b: recs[b]["verified_utc"] for b in recs},
               max_verified_utc=max(r["verified_utc"] for r in recs.values()),
               published=pub, all_pass_utc=nf.utc())
    assert rec["max_verified_utc"] <= rec["all_pass_utc"]
    nf.atomic(vdir / "all_pass.json", json.dumps(rec, indent=1, sort_keys=True).encode())
    print("ALL_PASS", rec["all_pass_utc"], flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("seal", "verify", "allpass"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.what == "seal":
        seal(a.args[0])
    elif a.what == "verify":
        r = verify(a.args[0], a.args[1], a.workers)
        sys.exit(r["rc"])
    else:
        sys.exit(0 if allpass(a.args[0]) else 1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    main()
