"""Run the frozen synthetic experiment with a hard wall-clock limit."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = HERE / "simulation_results" / "pointwise_final"
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit("Refusing to overwrite an existing attempt")
env = os.environ.copy()
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "4"
started = time.time()
status = "TECH_FAILED"
try:
    result = subprocess.run(
        [sys.executable, str(HERE / "pointwise_fusion.py")],
        cwd=HERE, env=env, timeout=600, capture_output=True, text=True,
    )
    status = "COMPLETED" if result.returncode == 0 else "TECH_FAILED"
    output = result.stdout + result.stderr
except subprocess.TimeoutExpired:
    status = "TECH_INCOMPLETE_COST_CAP"
    output = "Automatic subprocess timeout after 600 seconds; preserve partial artifacts.\n"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "execution.json").write_text(json.dumps({
    "status": status, "started_unix": started, "finished_unix": time.time(),
    "wall_seconds": time.time() - started, "wall_cap_seconds": 600,
    "threads": 4, "launcher": "subprocess.run(timeout=600)",
}, indent=2) + "\n", encoding="utf-8")
(OUT / "run.log").write_text(output, encoding="utf-8")
print(status)
raise SystemExit(0 if status == "COMPLETED" else 1)
