"""Lab coordinator: ordered claims, priority gates, verified delivery and batch manifests."""
import csv
import fcntl
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import traceback
import numpy as np
from a1_worker import GATE, HERE, IDS, SHARE, digest, request, run, save
from transfer import merge
from windows import select

ROOT = HERE.parent/"A1"
STOP = ROOT/"STOP"
REMOTE = "explore_2612/S12_R1PRE/a1work"
SSH = ["-oBatchMode=yes", "-oConnectTimeout=15", "-oServerAliveInterval=20",
       "-oServerAliveCountMax=3"]
LOCK = threading.Lock()
HOSTS = ("kuo", "lab", "lab2")


def info(host, state):
    save(ROOT/(host+".status"), (state+"\n").encode())


def gate():
    status = HERE.parents[1]/"S12_R2/collect.status"
    if not status.is_file() or status.read_text().strip() in ("", "RUNNING"):
        return "WAIT_G60"
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True)
    if gpu.returncode:
        return "WAIT_GPU_INVENTORY"
    for pid in gpu.stdout.splitlines():
        if not pid.strip().isdigit():
            return "WAIT_GPU_INVENTORY"
        proc = Path("/proc")/pid.strip()
        try:
            args = (proc/"cmdline").read_bytes().decode(errors="replace")
            if "PERIOD10" in args.upper():
                return "WAIT_PERIOD10"
            if proc.stat().st_uid == os.getuid() and "PERIOD10" in os.readlink(proc/"cwd").upper():
                return "WAIT_PERIOD10"
        except FileNotFoundError:
            continue
        except PermissionError:
            return "WAIT_GPU_INVENTORY"
    return None


def claim(host):
    with LOCK:
        pending = False
        for n in range(3):
            folder = ROOT/f"B{n+1}"
            final = (folder/"ready.json").exists()
            source = folder/("ready.json" if final else "available.json")
            if not source.exists():
                return f"WAIT_B{n+1}_INPUT"
            inputs = json.loads(source.read_text())
            ids = IDS[100*n:100*(n+1)]
            if not inputs or not set(inputs) <= set(ids):
                raise ValueError("bad batch")
            for sid in ids:
                if sid not in inputs:
                    continue
                shard = folder/"shards"/sid
                if (shard/"done").exists():
                    continue
                owner = shard/"owner"
                if owner.exists() and owner.read_text() != host:
                    pending = True
                    continue
                shard.mkdir(parents=True, exist_ok=True)
                owner.write_text(host)
                return folder, sid, inputs[sid], shard
            if not final:
                return f"WAIT_B{n+1}_INPUT"
        return "WAIT_PENDING" if pending else "DONE"


def ssh(command):
    return subprocess.check_output(["ssh", *SSH, "lab2", command], timeout=90)


def lab2(sid, sha, path, shard):
    job = f"{REMOTE}/jobs/{sid}"
    ssh(f"mkdir -p {job}/input")
    subprocess.run(["scp", *SSH, str(path), f"lab2:{job}/input/{sid}.npz"], check=True, timeout=180)
    token = time.time_ns()
    ssh(f"nohup setsid python3 -Bu {REMOTE}/a1_worker.py lab2 {sid} {sha} {token} "
        f">{job}/worker.log 2>&1 </dev/null &")
    start = time.time()
    while True:
        raw = ssh(f"if test -s {job}/reply-{token}; then cat {job}/reply-{token}; fi")
        if raw:
            break
        if time.time()-start > 10800:
            raise ValueError("lab2 job timeout")
        time.sleep(15)
    if json.loads(raw)["code"] == 0:
        for name in ("manifest.json", sid+".npz"):
            subprocess.run(["scp", *SSH, f"lab2:{job}/output/{name}", str(shard/name)],
                           timeout=180, check=True)
    return raw


def fetch_result(host, sid, sha, path, shard):
    if host == "kuo":
        raw = request(sid, path.read_bytes())
        if json.loads(raw)["code"] == 0:
            save(shard/"manifest.json", request(sid+"/manifest"))
            save(shard/(sid+".npz"), request(sid+"/scores"))
        return raw
    if host == "lab2":
        return lab2(sid, sha, path, shard)
    job = HERE/"jobs"/sid
    (job/"input").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, job/"input"/path.name)
    run(host, sid, sha)
    raw = (job/"status").read_bytes()
    if json.loads(raw)["code"] == 0:
        for name in ("manifest.json", sid+".npz"):
            shutil.copyfile(job/"output"/name, shard/name)
    return raw


def verify(shard, sid, sha):
    m = json.loads((shard/"manifest.json").read_text())
    baseline = ROOT/"B1/batch/manifest.json"
    if baseline.exists():
        ref = json.loads(baseline.read_text())
        if any(m[k] != ref[k] for k in ("code", "weights")):
            raise ValueError("version mismatch "+sid)
    row = m["rows"][sid]
    if (row["input_sha"] != sha or row["unit"] != sid or "S7" in row["seconds"]
            or row["output_sha"] != digest((shard/(sid+".npz")).read_bytes())
            or m["code"]["score_new.py"] != digest((HERE/"score_new.py").read_bytes())):
        raise ValueError("bad shard "+sid)
    with np.load(shard/(sid+".npz"), allow_pickle=False) as z:
        picks, valid = select(z["B"], z["O"], int(z["train_end"]))
        if not np.array_equal(valid, z["valid"]) or any(
                not np.array_equal(z[k], v) for k, v in picks.items()):
            raise ValueError("selection mismatch "+sid)
        hashes = {k:digest(z[k].tobytes()) for k in sorted(z.files)}
    save(shard/"hashes", json.dumps(hashes, sort_keys=True).encode())


def retry_gate(status, host, sha):
    if status["host"] == host and status["sha"] == sha:
        if status["code"] == 0 and "gate" not in status:
            return False
        reason = status.get("gate", "")
        if status["code"] == 1 and (GATE.fullmatch(reason) or host == "kuo" and reason == SHARE):
            return True
    raise ValueError(f"global STOP: scoring or identity failure {host} {status}")


def pause(host, reason):
    info(host, f"WAIT_RESOURCE {reason} retry=600s")
    print(time.time(), host, "WAIT_RESOURCE", reason, "retry=600s", flush=True)
    for _ in range(60):
        if STOP.exists() or (ROOT/"B3/complete").exists():
            break
        time.sleep(10)


def worker(host):
    try:
        while not STOP.exists():
            if all((ROOT/b/"complete").exists() for b in ("B1", "B2", "B3")):
                break
            wait = gate() if host != "kuo" else None
            if host == "lab2" and not wait:
                try:
                    free = ssh("LC_ALL=C free -g")
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                    pause(host, "memory probe unavailable")
                    continue
                available = int(next(line.split()[6] for line in free.splitlines()
                                     if line.startswith(b"Mem:")))
                if available < 20:
                    pause(host, f"MemAvailable={available}GiB <20GiB")
                    continue
            task = wait or claim(host)
            if isinstance(task, str):
                if task == "DONE":
                    break
                info(host, task)
                time.sleep(30)
                continue
            folder, sid, sha, shard = task
            path = folder/"inputs"/(sid+".npz")
            if digest(path.read_bytes()) != sha:
                raise ValueError("input changed "+sid)
            info(host, f"{folder.name} {sid} RUNNING")
            for attempt in range(20):
                try:
                    raw = fetch_result(host, sid, sha, path, shard)
                    break
                except (ConnectionError, TimeoutError, http.client.HTTPException,
                        subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    print(host, sid, "transport", repr(error), flush=True)
                    if attempt == 19:
                        raise
                    time.sleep(30)
            status = json.loads(raw)
            if retry_gate(status, host, sha):
                with LOCK:
                    owner = shard/"owner"
                    if set(shard.iterdir()) != {owner} or owner.read_text() != host:
                        raise ValueError("unsafe requeue "+sid)
                    owner.unlink()
                pause(host, f"REQUEUE {sid} {status['gate']}")
                continue
            verify(shard, sid, sha)
            save(shard/"done", raw)
            print(time.time(), host, folder.name, sid, "DONE", flush=True)
        info(host, "STOP" if STOP.exists() else "DONE")
    except Exception:
        halt(host)


def halt(host):
    trace = traceback.format_exc()
    if not STOP.exists():
        STOP.write_text(host+"\n"+trace)
    info(host, "STOP")
    print(trace, flush=True)


def collect(folder):
    if (folder/"complete").exists():
        return True
    if not (folder/"ready.json").exists():
        return False
    plan = json.loads((folder/"ready.json").read_text())
    shards = [folder/"shards"/sid for sid in sorted(plan)]
    done = sum((s/"done").exists() for s in shards)
    info(folder.name, f"{done}/{len(plan)}")
    if done < len(plan):
        return False
    temp = folder/"merge.tmp"
    merge(plan, shards, temp)
    hashes = {s.name:dict(json.loads((s/"hashes").read_text()),
                          timing=json.loads((s/"done").read_text())) for s in shards}
    save(temp/"hashes.json", (json.dumps(hashes, sort_keys=True, indent=2)+"\n").encode())
    audit = {p.stem:json.loads(p.read_text()) for p in (folder/"audit").glob("*.json")}
    if len(audit) != 100:
        raise ValueError("audit count")
    audit = {key: {k: v for k, v in record.items() if k in
                   ("record", "status", "T", "end", "train_end", "channel", "gain",
                    "baseline", "units", "input_sha", "x_sha", "hashes", "acquired")}
             for key, record in audit.items()}
    save(temp/"audit.json", (json.dumps(audit, sort_keys=True, indent=2)+"\n").encode())
    locked = {p.name:digest(p.read_bytes()) for p in temp.glob("*.json")}
    temp.rename(folder/"batch")
    save(folder/"complete", (json.dumps(locked, sort_keys=True, indent=2)+"\n").encode())
    info(folder.name, f"DONE {done}/{len(plan)}")
    return True


if __name__ == "__main__":
    os.umask(0o077)
    lock = (ROOT/"queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info("queue", "RUNNING")
    try:
        for h in HOSTS:
            threading.Thread(target=worker, args=(h,)).start()
        while not STOP.exists():
            if all(collect(ROOT/b) for b in ("B1", "B2", "B3")):
                info("queue", "DONE")
                request("close")
                break
            time.sleep(20)
        if STOP.exists():
            info("queue", "STOP")
    except Exception:
        halt("queue")
