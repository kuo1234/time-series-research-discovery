"""tea_i1_encode.py -- I1 renderer-held counterfactual (PROTOCOL_I1.md): encode partner series rendered with the event
series' own OWN fit.  Global tokens only.  Hard cap 2,289 images; completed conditions are never re-encoded.

usage: python tea_i1_encode.py <p1_run_dir> <weights> <out_dir>
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import tea_core  # noqa: F401  (sys.path for i96_core / vendor_i94)
import i96_core as core
import i94_fixture as fx
import i94_pipeline as pl

CAP = 2289
STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
SMOKE = ("AR2_202612010001", "S|SHIFT128_a3|SAME")


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def partner(cond):
    p = cond.split("|")
    return "N0" if p[0] == "S" else f"W|{p[1]}"


def render(z):
    return np.stack([pl.draw(z[s:s + core.WIN], s) for s in core.STARTS60])


def main():
    run, weights, out = (Path(x) for x in sys.argv[1:4])
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    plan = json.loads((run / "plan.json").read_text())
    cache = {}
    for c, e in zip(plan["cases"], json.loads((run / "cache_manifest.json").read_text())["entries"]):
        cache[(c["base"], c["cond"])] = e
    ledger = out / "ledger.jsonl"
    done = {json.loads(l)["key"] for l in ledger.read_text().splitlines()} if ledger.exists() else set()
    used = sum(json.loads(l)["images"] for l in ledger.read_text().splitlines()) if ledger.exists() else 0
    jobs, render_fail = [], []
    for base in fx.bases("DEV", n_per_gen=2):
        conds = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
        for cond, entry in [(k, v) for (b, k), v in cache.items() if b == base.name]:
            if cond.split("|")[0] not in ("S", "WS"):
                continue
            xc, xp = conds[cond]["x"], conds[partner(cond)]["x"]
            own = pl.Own()
            img_c = render(own(xc))
            if array_sha(img_c) != entry["global_render_sha256"]:
                render_fail.append((base.name, cond))
            img_t = render(own.apply(np.asarray(xp, float), own.fit(np.asarray(xc, float))))
            jobs.append((base.name, cond, img_c, img_t, entry))
    assert len(jobs) == 108, len(jobs)
    (out / "render_parity.json").write_text(json.dumps(dict(n=len(jobs), failures=render_fail)))
    if render_fail:
        raise SystemExit(f"render parity failed: {render_fail[:3]}")
    enc = core.Encoder(weights, device="cuda", bs=64)
    with ledger.open("a") as L:
        if "smoke" not in done:
            b, cond, img_c, _, entry = next(j for j in jobs if (j[0], j[1]) == SMOKE)
            assert used + 21 <= CAP
            p = enc.tokens(img_c)[12].cpu().numpy()
            with np.load(run / entry["cache_path"]) as z:
                ref = z["global"]
            n = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
            par = dict(max_abs=float(np.abs(p - ref).max()), min_cos=float((n(p) * n(ref)).sum(-1).min()))
            used += 21
            L.write(json.dumps(dict(key="smoke", images=21, **par)) + "\n")
            L.flush()
            print("smoke", par, flush=True)
            if not (par["max_abs"] <= 1e-4 and par["min_cos"] >= 0.9999):
                raise SystemExit("encode parity failed")
        for b, cond, _, img_t, _ in jobs:
            key = f"{b}|{cond}"
            if key in done:
                continue
            assert used + 21 <= CAP, "image cap"
            t0 = time.time()
            p = enc.tokens(img_t)[12].cpu().numpy().astype(np.float32)
            f = out / "tokens" / f"{b}__{cond.replace('|', '~')}.npz"
            np.savez(f, global_=p)
            used += 21
            L.write(json.dumps(dict(key=key, images=21, render_sha256=array_sha(img_t), token_sha256=array_sha(p),
                                    file_sha256=file_sha(f), seconds=time.time() - t0)) + "\n")
            L.flush()
            print(key, used, flush=True)
    print("total images", used, "encoder count", enc.n_images)


if __name__ == "__main__":
    main()
