"""One-shot loopback service and client. FD 3 signals the first successful pair."""
import json
import os
from pathlib import Path
import signal
import ssl
import threading
import time
import traceback
from urllib.request import Request, build_opener, HTTPSHandler, ProxyHandler

BASE = Path(__file__).resolve().parent
os.environ["S8_G1P_RUN_BASE"] = str(BASE)
import qwen4_a4_service_once as svc
from w2r_resources import gpu_resource_snapshot

svc.HOST = "127.0.0.1"
svc.OWNER_LABEL = svc.CONTAINER_NAME = "s8-g1r-render-20261213"
svc.SERVICE_TTL_SECONDS = 3600
original_sample = svc.resource_sample
ready = threading.Event()
finished = threading.Event()
failure = []


def sample(container_id=None):
    result = original_sample(container_id)
    own = svc.container_host_pids(container_id)
    limits = {}
    for pid, _ in svc.gpu_process_rows():
        if pid in own:
            continue
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            if any(a.endswith("run_align_fold.py") for a in args) and "--memory-fraction" in args:
                limits[pid] = float(args[args.index("--memory-fraction")+1])
        except (OSError, ValueError, IndexError):
            pass
    ledger = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
    snap = gpu_resource_snapshot(ledger, extra_fractions=limits)
    fractions = {int(pid): v["fraction"] for pid, v in snap["fractions_by_pid"].items()
                 if int(pid) not in own}
    for pid, mib in svc.gpu_process_rows():
        if pid not in own:
            fractions[pid] = max(fractions.get(pid, .25), mib / (result["mem_total_gib"]*1024))
    ratio = svc.GPU_MEMORY_UTILIZATION + sum(fractions.values())
    result.update(other_reserved=fractions, total_fraction=ratio,
                  gpu_ratio_gate_pass=result["gpu_ratio_gate_pass"] and ratio <= .95)
    return result


def notify(message):
    print(svc.now(), message, flush=True)
    try:
        os.write(3, (message+"\n").encode())
        os.close(3)
    except OSError:
        pass


def unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate key")
    return dict(pairs)


def parse(text, ids):
    value = json.loads(text, object_pairs_hook=unique)
    if (not isinstance(value, dict) or set(value) != set(ids)
            or not all(type(v) is int and 0 <= v <= 10 for v in value.values())):
        raise ValueError("invalid candidate scores")
    return value


def client(plan):
    ready.wait()
    if finished.is_set():
        return
    try:
        ctx = ssl.create_default_context(cafile=str(svc.CERT_PATH))
        https = build_opener(ProxyHandler({}), HTTPSHandler(context=ctx))
        headers = {"Authorization": "Bearer "+svc.KEY_PATH.read_text().strip(), "Content-Type": "application/json"}
        url = f"https://127.0.0.1:{svc.PORT}/v1/chat/completions"
        with open("calls.jsonl", "x") as stream:
            for i, item in enumerate(plan, 1):
                if svc._STOP.is_set() or svc.STOP_PATH.exists() or svc._STATE["state"] != "READY":
                    raise RuntimeError("service stopped")
                raw = Path(f"inputs/{item['pid']}_{item['arm']}.json").read_bytes()
                ids = json.loads(raw)["response_format"]["json_schema"]["schema"]["required"]
                start = time.monotonic()
                record = dict(item, scores=None, index=i)
                try:
                    with https.open(Request(url, data=raw, headers=headers), timeout=180) as response:
                        record["http"] = response.status
                        result = json.load(response)
                    record["usage"] = result.get("usage")
                    record["response"] = result["choices"][0]["message"]["content"]
                    record["scores"] = parse(record["response"], ids)
                except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
                    record["fallback"] = str(exc)[:200]
                record["seconds"] = round(time.monotonic()-start, 3)
                stream.write(json.dumps(record)+"\n")
                stream.flush()
                os.fsync(stream.fileno())
                print(svc.now(), i, item, record.get("fallback", "OK"), record["seconds"], flush=True)
                if i == 2:
                    notify(f"PID={os.getpid()} loopback={svc.HOST}:{svc.PORT} completed={i} "
                           f"last_http={record.get('http')} last_valid={record['scores'] is not None} at={svc.now()}")
    except BaseException as exc:
        failure.append(exc)
        traceback.print_exc()
    finally:
        svc._STOP.set()


def run():
    os.umask(0o077)
    os.chdir(BASE)
    Path("STARTED").touch(exist_ok=False)
    plan = json.loads(Path("inputs/plan.json").read_text())
    counts = json.loads(Path("counts.json").read_text())
    assert len(plan) == 144 and len(counts) == 128 and max(counts.values()) <= 32768
    assert {r["pid"]+"_"+r["arm"] for r in plan} == set(counts)
    deadline = time.monotonic()+1800
    while True:
        guard = sample()
        print(svc.now(), "guard", guard, flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError("30-minute resource deadline")
        if guard["memory_gate_pass"] and guard["gpu_ratio_gate_pass"] and svc.port_is_free():
            break
        time.sleep(min(30, deadline-time.monotonic()))
    svc.resource_sample = sample
    save = svc.save_status

    def on_state(**updates):
        save(**updates)
        if updates.get("state") == "READY" and "latest_resource_sample" in updates:
            ready.set()

    svc.save_status = on_state
    signal.signal(signal.SIGTERM, lambda *_: svc._STOP.set())
    worker = threading.Thread(target=client, args=(plan,))
    worker.start()
    try:
        svc.prepare_credentials()
        code = svc.start_and_supervise()
    finally:
        finished.set()
        ready.set()
        svc._STOP.set()
        worker.join()
        svc.KEY_PATH.unlink(missing_ok=True)
        svc.TLS_KEY_PATH.unlink(missing_ok=True)
    if code or failure:
        raise RuntimeError(f"service rc={code}, client={failure}")
    from analysis import analyze
    analyze()
    print(svc.now(), "COMPLETE", flush=True)


if __name__ == "__main__":
    run()
