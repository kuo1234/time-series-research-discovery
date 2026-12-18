"""CPU-only acquisition of the three A1 batches. Run on lab, no annotation endpoint."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import time
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.io import loadmat

import acquire as a
from order_a1 import ROOT, ordered

# Exact public mirror used by the project's RECORDS redirect. No redirects followed.
a.BASE = "https://physionet-open.s3.amazonaws.com/challenge-2018/1.0.0/"
HOME = ROOT.parent
STOP = ROOT/"STOP"
WORKERS = 4
DEADLINE = 300


def download_file(name, path, expected):
    # A subprocess deadline bounds DNS, TLS, all reads (including slow trickles) and hashing.
    for attempt in range(1, 13):
        try:
            subprocess.run([sys.executable, "-B", "-c",
                            "import acquire as a,sys; from pathlib import Path; "
                            "a.BASE=sys.argv[1]; a.download(sys.argv[2],Path(sys.argv[3]),sys.argv[4])",
                            a.BASE, name, str(path), expected], cwd=HOME, timeout=DEADLINE,
                           check=True, stderr=subprocess.PIPE, text=True)
            return
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            path.unlink(missing_ok=True)
            reason = "deadline" if isinstance(exc, subprocess.TimeoutExpired) else exc.stderr.strip().splitlines()[-1]
            print("retry", time.time(), name, attempt, reason, flush=True)
            if attempt == 12 or "ValueError" in reason:
                raise RuntimeError(f"{name}: {reason}") from exc
            time.sleep(min(30, 3*attempt))


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def hashes(x):
    x = np.ascontiguousarray(x, dtype="<f8")
    sd = x.std()
    z = (x-x.mean())/sd if sd > 1e-15 else np.zeros_like(x)
    return [hashlib.sha256(v.tobytes()).hexdigest() for v in (x, z)]


def blocks(x):
    # Affine- and decimation-sensitive screening. Ignore flat/low-information fragments.
    for step in (1, 2, 4):
        y = x[::step]
        for i in range(0, len(y)-1023, 512):
            piece = y[i:i+1024]
            if np.ptp(piece) and np.count_nonzero(np.diff(piece)) > 128:
                z = (piece-piece.mean())/piece.std()
                yield hashlib.blake2b(np.round(z, 4).astype("<f4").tobytes(), digest_size=16).digest()


def references():
    dev = read(HOME/"dev_series_v1.csv")
    groups = read(HOME/"groups_v1.csv")
    prior = read(HOME/"index.csv")
    a.require(len(dev) == len(groups) == 1120 and len(prior) == 559, "DEV counts")
    known = {s["raw_sha256"] for s in groups} | {s["input_sha"] for s in prior}
    known.update(v[k] for v in dev for k in ("sha256", "z_sha256"))
    fragments = set()
    series = HOME.parent/"S7_SRC_RERUN/core/S4_BENCH/data/series"
    for row in dev:
        key = hashlib.sha256(row["id"].encode()).hexdigest()[:24]
        path = series/(key+".npz")
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as f:
            x = f["x"].ravel()
        a.require(hashes(x)[0] == row["sha256"], "DEV serialization")
        fragments.update(blocks(x))
    return known, fragments


def fetch(r):
    a.require(not STOP.exists(), "halt")
    folder = ROOT/r["batch"]
    key, sid = r["id"], r["record"]
    out = folder/"inputs"/(key+".npz")
    audit = folder/"audit"/(key+".json")
    if audit.exists():
        meta = json.loads(audit.read_text())
        a.require(meta["record"] == r and (meta["status"] != "ok" or
                  a.sha(out) == meta["input_sha"]), "resume")
        print("resumed", r["rank"], key, flush=True)
        return meta
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        h, m = (Path(tmp)/(sid+"."+ext) for ext in ("hea", "mat"))
        for ext, p in (("hea", h), ("mat", m)):
            download_file(f"training/{sid}/{sid}.{ext}", p, r[ext])
        stage = Path(tmp)/"signal.npz"
        meta = a.extract(h, m, sid, stage)
        meta.update(record=r, acquired=time.time())
        if meta["status"] == "ok":
            channel = loadmat(m, variable_names=["val"])["val"][meta["channel"]].astype(float)
            with np.load(stage) as f:
                x = f["x"]
            meta["hashes"] = sorted(set(hashes(channel)+hashes((channel-meta["baseline"])/meta["gain"])
                                        +hashes(channel[:len(x)])+hashes(x)))
            stage.replace(out)
        temp = Path(tmp)/"audit"
        temp.write_text(json.dumps(meta, sort_keys=True)+"\n")
        temp.replace(audit)
        print("acquired", r["rank"], key, meta["status"], flush=True)
        return meta


def main():
    a.require(a.sha(ROOT/"order.csv") == "696056ceb1b60f68ea2d8daa655976fa8cbdbd8669715319b6a10b71f7c67356",
              "order SHA")
    rows = ordered()
    a.require(rows == read(ROOT/"order.csv"), "order mismatch")
    for r in rows[:300]:
        a.require(all(r["record"] not in (HOME/name).read_text()
                      for name in ("groups_v1.csv", "dev_series_v1.csv", "index.csv")), "DEV record")
    print("parallel", WORKERS, "socket_s", 60, "deadline_s", DEADLINE, flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        known, fragments = references()
        for name in ("B1", "B2", "B3"):
            folder = ROOT/name
            for part in ("inputs", "audit"):
                (folder/part).mkdir(parents=True, exist_ok=True)
            batch = [r for r in rows if r["batch"] == name]
            a.require(len(batch) == 100, name)
            accepted = {}
            pending = [pool.submit(fetch, r) for r in batch]
            try:
                for future in as_completed(pending):
                    meta = future.result()
                    if meta["status"] != "ok":
                        continue
                    key = meta["record"]["id"]
                    a.require(not known.intersection(meta["hashes"]), "duplicate x: "+key)
                    known.update(meta["hashes"])
                    with np.load(folder/"inputs"/(key+".npz")) as z:
                        parts = set(blocks(z["x"]))
                    a.require(not (fragments & parts), "shared affine segment: "+key)
                    fragments.update(parts)
                    accepted[key] = meta["input_sha"]
                    tmp = folder/"available.tmp"
                    tmp.write_text(json.dumps(accepted, sort_keys=True)+"\n")
                    tmp.replace(folder/"available.json")
                    print("released", name, meta["record"]["rank"], len(accepted), flush=True)
            except Exception as exc:
                if not STOP.exists():
                    STOP.write_text(repr(exc)+"\n")
                for f in pending:
                    f.cancel()
                raise
            a.require(accepted, "empty batch")
            ready = folder/"ready.json"
            data = json.dumps(accepted, sort_keys=True, indent=2)+"\n"
            if ready.exists():
                a.require(ready.read_text() == data, "changed batch")
            else:
                tmp = ready.with_suffix(".tmp")
                tmp.write_text(data)
                tmp.replace(ready)
            print(name, "READY", len(accepted), a.sha(ready), flush=True)
    (ROOT/"download.status").write_text("DONE\n")


if __name__ == "__main__":
    try:
        (ROOT/"download.status").write_text("RUNNING\n")
        main()
    except Exception as exc:
        if not STOP.exists():
            STOP.write_text(repr(exc)+"\n")
        (ROOT/"download.status").write_text("STOP\n")
        raise
