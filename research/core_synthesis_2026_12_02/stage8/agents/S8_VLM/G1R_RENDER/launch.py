"""One SSH stream: forward the initial pair notification, then collect on exit."""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = "vlm4ts_stage8/G1R_RENDER"


def collect():
    names = ["G1R_REPORT.md", "G1R_REPORT.json", "calls.jsonl", "counts.json"]
    subprocess.run(["scp", "-q", *[f"kuo:{REMOTE}/{name}" for name in names], str(ROOT)], check=True)
    data = json.loads((ROOT / names[1]).read_text())
    assert data["calls"] == 144 and data["shutdown"]["port_closed"]
    log = ROOT.parents[2] / "STAGE8_LOG.md"
    text = (ROOT / names[0]).read_text()
    if text.splitlines()[0] not in log.read_text():
        with log.open("a", encoding="utf-8") as stream:
            stream.write("\n" + text)


if __name__ == "__main__":
    os.umask(0o077)
    command = (
        f"cd ~/{REMOTE} || exit 1; umask 077; set -C; "
        "nohup ~/vlm4ts_phase_r/venv/bin/python -u run.py 3>&1 >run.log 2>&1 </dev/null"
    )
    with subprocess.Popen(["ssh", "-T", "-oServerAliveInterval=30", "kuo", command],
                          stdout=subprocess.PIPE) as ssh:
        line = ssh.stdout.readline()
        if not line.startswith(b"PID="):
            raise RuntimeError(f"no launch notification: {line!r}")
        print(line.decode(), flush=True)
        try:
            os.write(3, line)
        except BrokenPipeError:
            pass
        os.close(3)
        if ssh.wait():
            raise RuntimeError("see kuo run.log")
    collect()
