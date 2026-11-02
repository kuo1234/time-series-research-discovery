"""One bounded frozen-head transfer to an explicitly empty output directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    model = args.model.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Refusing to overwrite a nonempty output directory")
    if not model.is_file():
        raise SystemExit("ARTIFACT_UNAVAILABLE: explicit original --model is required")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "4"
    cmd = [sys.executable, str(Path(__file__).with_name("p06_transfer.py")),
           "--model", str(model), "--out", str(out)]
    if args.prepare_only:
        cmd.append("--prepare-only")
    cap = 60 if args.prepare_only else 600
    started = time.time()
    try:
        result = subprocess.run(cmd, env=env, timeout=cap, capture_output=True, text=True)
        status = "COMPLETED" if result.returncode == 0 else "TECH_BLOCKED"
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        status, output = "TECH_INCOMPLETE_COST_CAP", "Automatic wall-clock timeout; preserve partial artifacts.\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "execution.json").write_text(json.dumps({
        "status": status, "started_unix": started, "finished_unix": time.time(),
        "wall_seconds": time.time() - started, "cap_seconds": cap, "threads": 4,
        "prepare_only": args.prepare_only, "command": cmd,
        "launcher": "subprocess.run(timeout=cap)",
    }, indent=2) + "\n", encoding="utf-8")
    (out / "run.log").write_text(output, encoding="utf-8")
    print(status)
    return 0 if status == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
