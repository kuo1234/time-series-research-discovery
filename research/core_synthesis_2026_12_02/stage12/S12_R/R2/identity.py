"""Review 8 §6.1: bind original inputs, cut-specific usability and final scores."""
import json
from pathlib import Path
import numpy as np
import s7_p1 as b0
from preprocessing_id import sha, upstream
from redraw import short, cpu, L, V, shard


def require(ok, message):
    if not ok:
        raise ValueError(message)


def setup():
    for path, digest in [
        (V/"evaluation_metadata.csv", "63d6aaca1fb4752844c8297a2befbfec74ca5e3cc383259f0da58b38e2a2fa77"),
        (short.HERE/"period_E1.csv", "a8b32c87b7334dd49e0fc0c536ff7887b559131572a75ed3b7a53a25a0a6dd02"),
        (Path("e1_z.json"), "de73f530779e8ab8a1064e63a3866f325de423f8f13c55921df99856565c69eb"),
        (Path("lab2_z.json"), "c9bc0966b72f60945188db36ec24333728b03675bbd33e023282310bf39ca966"),
    ]:
        require(L.sha_file(path) == digest, str(path))
    lab2 = json.loads(Path("lab2_z.json").read_text())
    require(set(lab2)==set(shard(1)), "lab2 roster")
    return json.loads(Path("e1_z.json").read_text()) | lab2, upstream(Path.cwd().parent/"S12_PERIOD/src")


def expected_z(sid, r, x, e1, preprocess):
    if not r["E"] and sid not in e1:
        return sha(np.asarray(preprocess(x), dtype=np.float64))
    item = e1[sid]
    require((item["x"],item["T"],item["cut"]) == (sha(x),len(x),r["cut"]), sid)
    return item["z"]


def checked(folder, sid, key, T, cut, z_sha, arm, w, stride):
    pts, m = cpu.gpu_branch(folder, sid, key, arm, T)
    require(m is not None and pts.shape == (T,), f"{sid}/{arm}: missing or malformed")
    on, extra = L.grid(T,w,stride)
    starts = np.union1d(on,extra)
    fields = dict(input_sha256=z_sha, encoder=short.ENCODER, weights_sha256=short.WEIGHTS,
                  starts_sha256=sha(starts), n_views=len(starts), n_starts=len(starts),
                  n_on=len(on), n_extra=len(extra), system=arm)
    for k, value in fields.items():
        require(m.get(k) == value, f"{sid}/{arm}: {k}")
    for k in ("cut","train_end"):
        require(k not in m or m[k] == cut, f"{sid}/{arm}: {k}")
    refs = on[b0.reference_ids(len(on))]
    test = starts[starts+w>cut]
    illegal = np.searchsorted(refs,test+w)-np.searchsorted(refs,test-w,side="right")
    lt3 = int(np.sum(len(refs)-illegal < 3))
    usable = int(lt3 == 0 and np.isfinite(pts[cut:]).any())
    require(m.get("legal_test_lt3") == lt3 and m.get("usable_ref") == usable, f"{sid}/{arm}: usable_ref")
    with np.load(folder/key/f"{arm}.npz") as data:
        require(data["points"].dtype == np.float32, "points dtype")
        # SHORT's head/tail grid has no gaps; coverage is independent of point finiteness.
        coverage = data["coverage"]
        require(coverage.shape == (T,) and coverage.all() and m["coverage_test"] == 1., "coverage")
    return pts, m


def fused(base, pts, cut, arm, m):
    pair, ok = cpu.fuse_pair(base, pts, cut, arm, {"": .5})
    reason = ""
    if not m["usable_ref"]:
        reason = "unusable_reference"
    elif not ok:
        reason = "base_prefix" if cpu.calibrate(base,cut) is None else "local_prefix"
    for name, signal in pair.items():
        yield name, base if reason else signal, reason


def fingerprint(signal, base, local_sha, reason):
    mask = np.isfinite(signal)
    return dict(local_points_sha=local_sha, base_points_sha=sha(base), signal_sha=sha(signal),
                dtype=signal.dtype.str, shape=json.dumps(signal.shape), finite_sha=sha(mask),
                missing=int((~mask).sum()), finite_mask="all" if mask.all() else np.packbits(mask).tobytes().hex(),
                fallback=int(bool(reason)), fallback_reason=reason)
