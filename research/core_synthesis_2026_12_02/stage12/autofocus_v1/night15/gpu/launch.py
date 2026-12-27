"""Start a fresh synthetic job. Preserve the prototype, time and hash its outputs."""
from datetime import datetime, timezone
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

if not __debug__:
    raise RuntimeError("checks required")
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="0", CUDA_CACHE_DISABLE="1",
                  HF_HUB_OFFLINE="1", NX_DEV="cuda")
HERE = Path(__file__).resolve().parent
BASE = next(d for d in HERE.parents if (d/"night15_plan").is_dir())
sys.path.insert(0, str(BASE/"night15_plan"))
import gpu15
from seal15 import sha, check, save, read, code

SEEDS = dict(smoke=[15000], dev=list(range(15001, 15009)),
             holdout=list(range(15101, 15121)), g2=list(range(15201, 15221)))
PROTOCOL = "63085d57b9b36f9f5c8ba354764ca907ecd51e3441ffe7e4e9003157de17eb6c"


def utc():
    return datetime.now(timezone.utc).isoformat()


def config(engine, weights):
    import torch
    check(HERE/"protocol.md", PROTOCOL)
    for key, p in zip(("eng.py", "frame.npy", "weights"),
                      (engine, engine.with_name("frame.npy"), weights)):
        check(p, gpu15.PINS[key])
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 3070"
    pkgs = ("torch", "open_clip_torch", "torchvision", "numpy", "scipy",
            "pandas", "safetensors", "timm")
    env = dict(os=platform.system(), arch=platform.machine(), python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
               driver=subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=driver_version",
                                               "--format=csv,noheader"], text=True).strip(),
               packages={k: version(k) for k in pkgs}, threads=1, tf32=False,
               batch=8, inference=True, precision="fp32", storage="fp16")
    src = {p.name: sha(p) for d in ("night13_plan", "night14_plan") for p in (BASE/d).glob("*.py")
           if p.stem in "rank13 shared12 branches13 seal13 cf13 gpu14 deps14".split()}
    return dict(env=env, pins=gpu15.PINS, prototype=code(), dependencies=src,
                launcher=sha(Path(__file__)), seeds=SEEDS, protocol=PROTOCOL)


def run(panel, engine, weights, work, pin=None):
    cfg = config(engine, weights)
    out = work/panel
    assert not out.exists()
    if panel != "smoke":
        prev = {"dev": "smoke", "lock": "dev", "holdout": "dev", "g2": "holdout"}[panel]
        assert (work/(prev+".done")).is_file()
    if panel in ("lock", "holdout", "g2"):
        cfg["analysis"] = {s: sha(HERE/s) for s in ("audit.py", "controls.py", "test_gpu.py")}
        cfg["engineering"] = {s: sha(work/(s+".done")) for s in ("smoke", "dev")}
        if panel == "lock":
            lock = dict(cfg, locked_utc=utc())
            print("LOCK", lock["locked_utc"], save(work/"prelock.json", lock))
            return
        lock = read(work/"prelock.json", pin)
        assert lock.pop("locked_utc") < utc() and lock == cfg
    else:
        assert panel in ("smoke", "dev") and not pin
    started = dict(panel=panel, start=utc(), config=cfg, lock=pin)
    print("START", started["start"], save(work/(panel+".start"), started), flush=True)
    t = time.perf_counter()
    script = HERE/"controls.py" if panel == "g2" else BASE/"night15_plan"/"gpu15.py"
    subprocess.run([sys.executable, "-B", script, engine, weights, out, panel], check=True)
    end = dict(start=started["start"], end=utc(), seconds=time.perf_counter()-t,
               seal=sha(out/"sealed.json"), start_pin=sha(work/(panel+".start")))
    print("DONE", panel, end["end"], end["seconds"], save(work/(panel+".done"), end))


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:5]), *sys.argv[5:])
