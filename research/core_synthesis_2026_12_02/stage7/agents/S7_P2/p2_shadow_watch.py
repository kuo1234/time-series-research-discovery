"""One-shot pidfd race arbiter. Never log evaluation contents or decisions."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import signal
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATUS = ROOT/"STATUS.json"
SERIAL = ROOT/"evaluation"
STAGE = HERE/"stage"
LEDGER = ROOT.parent/"S4_LEDGER"
RECEIPT = "s7_p2_nested_training_receipt.json"
FINAL = "s7_p2_final_training_receipt.json"
RESULT = "s7_p2_oof_evaluation.json"
SUP, WORK = 1437419, 1437420
START = {SUP: "413454413", WORK: "413454416"}


def require(ok):
    if not ok:
        raise RuntimeError("shadow invariant")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def failed(step, exc):
    if not (HERE/"SHADOW_FAILED").exists():
        save(HERE/"SHADOW_FAILED", dict(step=step, error=type(exc).__name__))


def identity(pid):
    proc = Path(f"/proc/{pid}")
    stat = (proc/"stat").read_text().split()
    args = (proc/"cmdline").read_bytes().split(b"\0")
    require(stat[21] == START[pid] and (proc/"cwd").resolve() == ROOT
            and int(stat[3]) == (SUP if pid == WORK else 1)
            and Path(os.fsdecode(args[2])).name == "run_p2_unattended.py"
            and args[3] == (b"--worker" if pid == WORK else b"--formal"))
    return stat[2]


def consistency():
    # Compare only the per-ID block. No values or ID list go into the report.
    def packed(path):
        return {(method, sid, key): struct.pack(">d", value)
                for method, rows in read(path)["per_id_metrics"].items()
                for sid, values in rows.items() for key, value in values.items()}
    a, b = packed(SERIAL/RESULT), packed(HERE/"evaluation"/RESULT)
    count = sum(a.get(k) != b.get(k) for k in a.keys() | b.keys())
    save(HERE/"consistency.json", dict(identical=count == 0, mismatch_count=count))


def serial_won(worker_fd):
    if not (SERIAL/RESULT).exists() and worker_fd is not None:
        select.select([worker_fd], [], [])
    consistency()


def owner(slot):
    obj = read(slot/"owner.json")
    require(obj["pid"] == WORK and obj["run_id"] == f"S7_P2_{WORK}"
            and obj["agent"] == "S7_P2" and obj["host"] == os.uname().nodename
            and slot.name == f"gpu_slot{obj['slot']}.lock")


def publish(state, slot):
    # Only the child stages outputs. The parent keeps rollback authority even
    # if this process or the trainer dies without running a finally block.
    STAGE.mkdir()
    with (HERE/"final.log").open("xb") as log:
        subprocess.run([sys.executable, "-Bu", str(HERE/"p2_shadow_resume.py"), "final"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
                       stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
    final = read(STAGE/"final"/FINAL)
    models = [r["checkpoint"] for r in final["training"]]
    require(len(models) == 3 and final["status"] == "PASS_TRAINED"
            and all(r["device"] == "cuda" for r in final["training"]))
    for path in models:
        require((STAGE/Path(path).relative_to(ROOT)).is_file())
    receipt = read(ROOT/RECEIPT)
    for key in ("evaluation_engine", "evaluation_reason"):
        receipt[key] = state[key] = final[key]
    save(STAGE/RECEIPT, receipt)
    state.update(pid=os.getppid(), status="P2_COMPLETE", step="COMPLETE",
                 updated_at=datetime.now(timezone.utc).isoformat(),
                 evaluation=str(SERIAL/RESULT), final_models=models, checkpoint=models[-1],
                 final_dir=str(ROOT/"final/checkpoints/final"),
                 decision=read(STAGE/"evaluation"/RESULT)["primary_P2_minus_P1"]["decision"])
    state.update(final_device="cuda", slot=read(STAGE/"STATUS.json")["slot"])
    save(STAGE/"STATUS.json", state)
    require(read(STATUS) == read(HERE/"before.json") and not SERIAL.exists()
            and not (ROOT/"final").exists())
    owner(slot)
    for name in ("evaluation", "final", RECEIPT, "STATUS.json"):
        (STAGE/name).replace(ROOT/name)


def committed():
    state = read(STATUS)
    return state.get("evaluation_engine") == "parallel_shadow" and state["status"] == "P2_COMPLETE"


def rollback():
    # The original worker is stopped, and neither output directory existed
    # at the start of this transaction.
    for name in ("evaluation", "final"):
        if (ROOT/name).exists():
            (ROOT/name).rename(HERE/("rolled_back_" + name))
    if digest(ROOT/RECEIPT) != digest(HERE/"original_receipt.json"):
        (HERE/"original_receipt.json").replace(ROOT/RECEIPT)


def takeover(fds, state):
    stopped = []
    transaction = False
    try:
        for pid in (SUP, WORK):
            require(identity(pid) not in ("T", "t", "Z"))
            signal.pidfd_send_signal(fds[pid], signal.SIGSTOP)
            stopped.append(pid)
        # Confirm kernel delivery, including all worker threads, before staging.
        deadline = time.monotonic() + 5
        while not all(identity(pid) == "T" and all(
                p.read_text().split(") ", 1)[1][0] == "T"
                for p in Path(f"/proc/{pid}/task").glob("*/stat")) for pid in stopped):
            require(time.monotonic() < deadline)
            time.sleep(.01)
        if SERIAL.exists() or read(STATUS) != state:
            return False
        slot = LEDGER/f"gpu_slot{state['slot']}.lock"
        owner(slot)
        require(not (ROOT/"final").exists() and not STAGE.exists())
        save(HERE/"before.json", state)
        shutil.copyfile(ROOT/RECEIPT, HERE/"original_receipt.json")
        transaction = True
        child = os.fork()
        if child == 0:
            try:
                publish(state, slot)
            except BaseException as exc:
                failed("stage", exc)
                os._exit(1)
            os._exit(0)
        os.waitpid(child, 0)
        require(committed())
        # Commit point: the complete validated tree is visible to P3/P4.
        # End supervisor first so it cannot write a spurious P2_FAILED.
        with (LEDGER/".gpu_memory_fraction_guard").open("a+") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            for pid in (SUP, WORK):
                signal.pidfd_send_signal(fds[pid], signal.SIGKILL)
                select.select([fds[pid]], [], [])
            owner(slot)
            (slot/"owner.json").unlink()
            slot.rmdir()
        return True
    finally:
        if not committed():
            try:
                if transaction:
                    rollback()
            finally:
                for pid in reversed(stopped):
                    signal.pidfd_send_signal(fds[pid], signal.SIGCONT)


def watch(shadow):
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.nice(0) == 0
            and read(HERE/"resume_smoke.json")["identical"])
    if not (HERE/"ready.json").exists():
        fd = os.pidfd_open(shadow)
        require(b"p2_shadow.py" in Path(f"/proc/{shadow}/cmdline").read_bytes())
        select.select([fd], [], [])
    ready = read(HERE/"ready.json")
    require(ready["pid"] == shadow and not (HERE/"SHADOW_FAILED").exists())
    for key in ("json", "per_id_csv"):
        path = Path(ready["files"][key])
        require(path.parent == HERE/"evaluation" and
                digest(path) == ready["files"][key+"_sha256"])
    if (SERIAL/RESULT).exists():
        return consistency()
    fds = {pid: os.pidfd_open(pid) for pid in (SUP, WORK)}
    state = read(STATUS)
    if SERIAL.exists() or state["step"] != "EVALUATE":
        return serial_won(fds[WORK])
    require(state["status"] == "P2_RUNNING" and state["pid"] == WORK and not state["synthetic"]
            and int((ROOT/"supervisor.pid").read_text()) == SUP
            and digest(ROOT/RECEIPT) == ready["receipt_sha256"])
    if not takeover(fds, state):
        serial_won(fds[WORK])


if __name__ == "__main__":
    try:
        with (HERE/"watch.lock").open("x") as lock:
            watch(int(sys.argv[1]))
    except BaseException as exc:
        failed("watch", exc)
        raise SystemExit(1)
