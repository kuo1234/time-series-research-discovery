"""Detach the retry3 handoff from the SSH session."""

import ctypes
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path


def main():
    home = Path.home()
    out = home / "core2612/S7/out/S7_A3_G1_PILOT025_20261210"
    base = out / "s7_source_repair_closeout_20261212_retry3_gatefix"
    status = base.with_suffix(".status.json")
    post_log = base.with_suffix(".postencode.log")
    pid = int(base.with_suffix(".pid").read_text())
    proc = Path(f"/proc/{pid}")
    legacy = Path(f"/proc/{int(sys.argv[1])}/environ")
    legacy_connection = sys.argv[2].encode()
    script = Path(__file__).with_name("s7_source_repair_closeout_20261212_retry3_postencode.py")
    python = home / "vlm4ts_phase_r/venv/bin/python"

    with base.with_suffix(".handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        libc = ctypes.CDLL(None, use_errno=True)
        fd = libc.inotify_init1(os.O_CLOEXEC)
        if fd < 0 or libc.inotify_add_watch(fd, os.fsencode(out), 0x80) < 0:
            raise OSError(ctypes.get_errno(), "cannot watch retry3 state")
        print(f"ready pid={os.getpid()}; waiting for legacy SSH monitor to retire", flush=True)
        while True:
            try:
                if legacy_connection not in legacy.read_bytes().split(b"\0"):
                    break
            except ProcessLookupError:
                break
            except FileNotFoundError:
                break
            time.sleep(0.25)

        while True:
            state = json.loads(status.read_text())
            encode = state["steps"]["reencode_four_ids_frozen_tree"]
            if encode["status"] == "SUCCEEDED":
                break
            if state["status"] == "FAILED":
                raise RuntimeError(state["failure_reason"])
            if select.select([fd], [], [], 30)[0]:
                os.read(fd, 65536)

        if post_log.exists():
            print("post-encode supervisor already launched", flush=True)
            return
        if proc.exists():
            if b"retry3_gatefix.py\0" not in proc.joinpath("cmdline").read_bytes():
                raise RuntimeError(f"PID {pid} is not the retry3 supervisor")
            os.kill(pid, signal.SIGSTOP)
            try:
                for _ in range(100):
                    if "\nState:\tT" in proc.joinpath("status").read_text():
                        break
                    time.sleep(0.01)
                else:
                    raise RuntimeError("could not suspend the retry3 supervisor")
                current = json.loads(status.read_text())
                early = {"preflight_and_preserve_old_stores", "reencode_four_ids_frozen_tree",
                         "compare_old_new_point_scores"}
                if any(row["status"] != "PENDING"
                       for name, row in current["steps"].items() if name not in early):
                    raise RuntimeError("retry3 supervisor has already started H or a later stage")
                if proc.joinpath(f"task/{pid}/children").read_text().strip():
                    raise RuntimeError("retry3 supervisor still has children")
                os.kill(pid, signal.SIGTERM)
            finally:
                os.kill(pid, signal.SIGCONT)

        with post_log.open("xb") as log:
            child = subprocess.Popen(
                [str(python), "-B", str(script), "--handoff-after-encode"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        base.with_suffix(".postencode.pid").write_text(f"{child.pid}\n")
        print(f"verified {len(encode['result']['ids'])} IDs; post-encode PID {child.pid}", flush=True)


if __name__ == "__main__":
    main()
