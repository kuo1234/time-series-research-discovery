"""Original-machine checks. Never evaluate predictions on R."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import cohorts
import scores


def compare(a, b):
    old, new = [json.loads((p / "seal.json").read_bytes()) for p in (a, b)]
    assert old["receipts"] == new["receipts"]
    assert old["predictions"] == new["predictions"]
    for r in new["receipts"]:
        name = r["key"]
        assert scores.digest(b / "local" / (name + ".npz")) == r["npz_sha256"]
        assert (a / "local" / (name + ".json")).read_bytes() == (b / "local" / (name + ".json")).read_bytes()
    for name, h in new["predictions"].items():
        assert scores.digest(b / "predictions" / name) == h
    print("PASS exact NPZ, receipts and predictions", len(new["receipts"]), new["predictions"])


def smoke(root, model, eu):
    here = Path(__file__).resolve().parent
    a, b = root / "one", root / "three"
    for workers, work in [(1, a), (3, b)]:
        assert not work.exists()
        cmd = [sys.executable, here / "predict.py", "SMOKE", work, "--workers", str(workers),
               "--model", model, "--eu", eu]
        if workers == 3:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
                pids = {}
                for line in p.stdout:
                    rec = json.loads(line)
                    if rec["event"] == "worker":
                        pids[rec["worker"]] = rec["pid"]
                    if rec["event"] == "series":
                        os.kill(pids[rec["worker"]], signal.SIGKILL)
                        break
                assert p.wait(timeout=60) != 0
            assert pd.read_csv(work / "manifest.csv").status.str.startswith("failed:").any()
            saved = next((work / "local").glob("*.json"))
            raw = saved.read_bytes()
            bad = json.loads(raw)
            bad["npz_sha256"] = "0" * 64
            saved.write_bytes(scores.dump(bad))
            try:
                result = subprocess.run(cmd, capture_output=True, text=True)
                assert result.returncode != 0 and "Receipt mismatch" in result.stderr
            finally:
                saved.write_bytes(raw)
        subprocess.run(cmd, check=True)
        if workers == 3:
            assert "resumed" in set(pd.read_csv(work / "manifest.csv").status)
        subprocess.run([sys.executable, here / "seal.py", work, "--workers", str(workers)], check=True)
    compare(a, b)


def test_real():
    keys, values = set(), set()
    for batch in ("OLD", "SMOKE", *cohorts.FORMAL, *cohorts.REAL):
        d = cohorts.manifest(batch)
        assert keys.isdisjoint(d.key) and values.isdisjoint(d.input_sha256)
        keys.update(d.key)
        values.update(d.input_sha256)
        if batch not in cohorts.REAL:
            continue
        assert cohorts.SEEDS[batch] is None and d.seed.isna().all()
        saved = scores.read_manifest(io.StringIO(d.to_csv(index=False)))
        assert scores.dump(saved.to_dict("records")) == scores.dump(d.to_dict("records"))
        t = cohorts.truth(batch)
        assert list(t) == list(d.key) == list(d.pair)
        assert len(t) == {"R_P11": 492, "R_EXT6": 42}[batch]
        for i, (m, x) in enumerate(cohorts.inputs(batch)):
            r = t[m["key"]]
            assert r["i"] == i and r["side"] == "real" and r["pair"] == m["key"]
            assert r["family"] == r["dataset"] == m["source"] == m["group"] == r["group"]
            assert x.dtype.str == "<f8" and r["y"].dtype == bool and r["y"].shape == x.shape
            assert set(m) == set(d) - {"status"} and m["seed"] is None
            prefix = f"ad-v1/{batch}/{m['source']}/{r['name']}"
            assert m["key"] == hashlib.sha256(prefix.encode()).hexdigest()[:24]
        print("PASS", batch, len(t), d.source.nunique(), d.windows.sum(), sum(v["events"] for v in t.values()))
    print("PASS cross-batch", len(keys), len(values))


def longest(model, eu):
    """Time one P11 value-only pass. No files, thresholds or labels."""
    from concurrent.futures import ThreadPoolExecutor
    import predict
    import torch

    m, x = max(cohorts.inputs("R_P11"), key=lambda item: len(item[1]))
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu",
                                   "--format=csv,noheader", "-i", "0"], text=True).strip(), flush=True)
    predict.cuda_setup()
    weights = predict.encode.load(model, "cuda")
    evaluator = predict.trial.load_eu(eu)
    with torch.inference_mode(), ThreadPoolExecutor(1) as renderer, ThreadPoolExecutor(2) as cpu:
        start = time.monotonic()
        z = predict.encode.normalize(x)
        futures = []
        for v3, images in ((False, predict.full(z)), (True, predict.encode.v3(z))):
            raw = predict.tokens(images, m["windows"], 16, weights, renderer)
            futures.append(cpu.submit(predict.project, raw, len(z), evaluator, v3))
        encoded = time.monotonic() - start
        scores.validate({**futures[0].result(), **futures[1].result()}, len(z))
        print("PASS P11 longest", m["T"], m["windows"], "encode", encoded,
              "total", time.monotonic()-start, "peak_bytes", torch.cuda.max_memory_allocated(0))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--compare", nargs=2, type=Path)
    p.add_argument("--smoke", type=Path)
    p.add_argument("--longest", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--eu", type=Path)
    args = p.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.smoke:
        smoke(args.smoke, args.model, args.eu)
    elif args.longest:
        longest(args.model, args.eu)
    else:
        test_real()
