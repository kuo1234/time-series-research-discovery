"""Run the prompt comparison on kuo with a detached lab2 client."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
os.environ["S8_G1P_RUN_BASE"] = str(BASE)
import qwen4_a4_service_once as service
from w2r_resources import gpu_resource_snapshot

service.OWNER_LABEL = service.CONTAINER_NAME = "s8-g1pp-" + BASE.name.replace("_", "-")
original_sample = service.resource_sample


def guarded_sample(container_id=None):
    sample = original_sample(container_id)
    own = service.container_host_pids(container_id)
    snapshot = gpu_resource_snapshot(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl")
    fractions = {int(pid): item["fraction"] for pid, item in snapshot["fractions_by_pid"].items()
                 if int(pid) not in own}
    total_mib = service.read_meminfo()["MemTotal"] / 2**20
    for pid, mib in service.gpu_process_rows():
        if pid not in own:
            fractions[pid] = max(fractions.get(pid, 0.25), mib / total_mib)
    ratio = service.GPU_MEMORY_UTILIZATION + sum(fractions.values())
    sample.update(shared_gpu_fractions=fractions, shared_gpu_ratio=ratio,
                  gpu_ratio_gate_pass=sample["gpu_ratio_gate_pass"] and ratio <= 0.95)
    return sample


service.resource_sample = guarded_sample


def lab(command, data=None, timeout=40):
    return subprocess.run([
        "ssh", "-T", "-oBatchMode=yes", "-oIdentitiesOnly=yes",
        "-oStrictHostKeyChecking=yes", "-oConnectTimeout=12", "-p", "6222",
        "-i", str(Path.home() / ".ssh/id_ed25519_kuo_to_lab2"),
        "p76141495@140.116.82.35",
        f"set -e; umask 077; cd ~/vlm4ts_stage8/{BASE.name}; {command}",
    ], input=data, stdout=subprocess.PIPE, check=True, timeout=timeout).stdout.decode().strip()


def status(stage, **details):
    print(service.now(), stage, details, flush=True)
    service.atomic_json(BASE / "progress.json", dict(stage=stage, updated=service.now(), **details))


def supervise():
    os.umask(0o077)
    (BASE / "STARTED").touch(exist_ok=False)
    proc = None
    try:
        lab("test -f g1pp.py; test ! -e RUNNING; test ! -e calls.jsonl")
        while True:
            guard = guarded_sample()
            if guard["memory_gate_pass"] and guard["gpu_ratio_gate_pass"] and service.port_is_free():
                break
            status("waiting_for_resources", guard=guard)
            time.sleep(30)
        service.prepare_credentials()
        status("loading", guard=guard)
        with (BASE / "service.log").open("xb") as output:
            proc = subprocess.Popen(["nohup", sys.executable, "-u", __file__, "serve"],
                                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        while proc.poll() is None:
            if service.STATUS_PATH.exists():
                state = json.loads(service.STATUS_PATH.read_text())
                if state["state"] == "READY" and state.get("latest_resource_sample"):
                    break
            time.sleep(3)
        else:
            raise RuntimeError("service failed to start")
        for name in ("api_key", "server.crt"):
            lab(f"set -C; cat > {name}", (BASE / name).read_bytes())
        pid = lab("nohup ~/geo_pilot/s8_vlm_processor_profile_20261211/venv/bin/python "
                  "-u g1pp.py run >client.log 2>&1 </dev/null & echo $!").splitlines()[-1]
        while proc.poll() is None:
            detail = lab(f"if test -e DONE; then echo DONE; elif test -e ERROR || ! kill -0 {int(pid)} 2>/dev/null; "
                         "then echo ERROR; elif test -e calls.jsonl; then wc -l < calls.jsonl; else echo 0; fi").splitlines()[-1]
            if detail == "DONE":
                break
            if detail == "ERROR":
                raise RuntimeError("lab2 failed; see client.log")
            status("running", lab2_pid=pid, calls=int(detail))
            time.sleep(10)
        else:
            raise RuntimeError("supervisor stopped during client work")
    finally:
        service.STOP_PATH.touch()
        try:
            if proc is not None:
                proc.wait(timeout=180)
        finally:
            service.KEY_PATH.unlink(missing_ok=True)
            service.TLS_KEY_PATH.unlink(missing_ok=True)
            lab("touch STOP; rm -f api_key")
            state = json.loads(service.STATUS_PATH.read_text()) if service.STATUS_PATH.exists() else {}
            status("stopped", shutdown=state.get("shutdown"), service_state=state.get("state"))
    if proc.returncode or not state["shutdown"]["service_gpu_processes_gone"] or service.socket_is_listening():
        raise RuntimeError("shutdown requires inspection")
    status("complete", shutdown=state["shutdown"])


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        sys.exit(service.start_and_supervise())
    elif sys.argv[1] == "probe":
        print(guarded_sample(), lab("hostname").splitlines()[-1])
    elif sys.argv[1] == "run":
        supervise()
