"""ledger.json: encode count, training GPU busy seconds, scoring wall, total GPU device-hours (conservative: every GPU-touching wall counted).
usage: python compile_ledger.py <adapter_pilot_dir> [score_ledger.json]"""
import json, sys
from pathlib import Path

P = Path(sys.argv[1])
enc = json.loads((P / "data" / "encode_ledger.json").read_text())
runs = []
for f in sorted((P / "training" / "runs").glob("*_s?.json")):
    runs.append(json.loads(f.read_text())["ledger"])
smoke = json.loads((P / "training" / "smoke" / "MOR_s0.json").read_text())["ledger"]
train_s = sum(r["gpu_busy_seconds"] for r in runs)
led = dict(
    encode=dict(images=enc["images_encoded"], budget_images=4000, encode_gpu_seconds=enc["encode_gpu_seconds"], process_wall_seconds=enc["process_wall_seconds"]),
    smoke_run=dict(steps=smoke["steps_run"], gpu_busy_seconds=smoke["gpu_busy_seconds"]),
    training=[dict(arm=r["arm"], seed=r["seed"], params=r["params"], flops_per_series_fwd=r["flops_per_series_fwd"], steps_run=r["steps_run"], best_step=r["best_step"],
                   val_ap_step0=r["val_ap_step0"], best_val_ap=r["best_val_ap"], gpu_busy_seconds=r["gpu_busy_seconds"], checkpoint_sha256=r["checkpoint_sha256"]) for r in runs],
    training_gpu_seconds_total=train_s,
    rawd_first_attempt="3 runs crashed at the first forward pass (guide dim 32 vs Adapter din=64 hard-coded); no optimisation step ran; fixed in train.py/score_pilot.py (din = guide dim) and rerun; crash logs kept as RAWD_s*.crash_din64.log",
)
sc = None
if len(sys.argv) > 2:
    sc = json.loads(Path(sys.argv[2]).read_text())
    led["scoring"] = sc
gpu_s = enc["process_wall_seconds"] + smoke["gpu_busy_seconds"] + train_s + (sc["wall_seconds"] if sc else 0.0)
lat = P / "results" / "latency.json"
if lat.exists():
    led["latency"] = json.loads(lat.read_text())
led["gpu_device_hours_conservative"] = gpu_s / 3600
led["gpu_device_hours_budget"] = 4.0
(P / ("ledger.json" if sc else "ledger_training.json")).write_text(json.dumps(led, indent=1))
print(json.dumps({k: v for k, v in led.items() if k != "training"}, indent=1))
