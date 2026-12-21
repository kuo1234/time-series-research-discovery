"""Freeze selected checkpoints (MODELS.md section 5).

python nf_freeze.py n4static SEED...   # TRAIN-only: mean gates of the selected N4
python nf_freeze.py registry MODEL...  # copy selected weights, write model_registry.csv
python nf_freeze.py calcombine PART...  # cal/calibration.csv from the core and N7 calibration files
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file

import data
import infer
import models
import nf
import registry

PURPOSE = {"N6": "primary(26011)/secondary", "N2": "secondary", "N3": "secondary", "N4": "secondary",
           "N5": "secondary", "N4_static": "paired_control", "N7": "secondary", "N7_copy": "paired_control",
           "N7_mean": "paired_control"}


def run_dir(model, seed):
    return registry.root() / "runs" / model / str(seed)


def n4static(seeds):
    acc = data.Access("train")
    rows = acc.keys(nf.ROLES["TRAIN"])
    X = []
    for batch in nf.ROLES["TRAIN"]:
        keys = rows[rows.batch == batch].key.tolist()
        pts = acc.points(batch, keys)
        X += [data.model_input("N4", core=pts[k]) for k in keys]
    infer.setup()
    out = {}
    for seed in seeds:
        sel = json.loads((run_dir("N4", seed) / "selected.json").read_text())
        m = infer.load("N4", run_dir("N4", seed) / f"epoch_{sel['epoch']:02d}.safetensors")
        per = []
        with torch.inference_mode():
            for x in X:
                per.append(m.gates(torch.from_numpy(x)[None])[0].double().mean(0).numpy())
        w = np.mean(np.stack(per), 0)
        out[seed] = dict(static=w.astype(np.float32).tolist(), static_float64=w.tolist(), series=len(per),
                         data_access=acc.log, source_checkpoint_sha256=sel["checkpoint_sha256"])
        print("N4_static", seed, w.tolist(), flush=True)
    path = registry.root() / "n4_static.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update({str(k): v for k, v in out.items()})
    nf.atomic(path, json.dumps(old, indent=1, sort_keys=True).encode())


def arch(model):
    torch.manual_seed(0)
    m = models.build("N4" if model == "N4_static" else model)
    return dict(model=model, params=models.n_params(m),
                tensors={k: list(v.shape) for k, v in m.state_dict().items()},
                spec="MODELS.md section 3", class_name=type(m).__name__,
                mode=getattr(m, "mode", None), drop=getattr(m, "drop", None))


def build_registry(models_list):
    path = registry.reg_path()
    old = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records") if path.exists() else []
    have = {(r["model"], r["seed"]) for r in old}
    static = json.loads((registry.root() / "n4_static.json").read_text()) if (registry.root() / "n4_static.json").exists() else {}
    rows = list(old)
    (registry.root() / "architecture").mkdir(exist_ok=True)
    for model, seed in nf.runs_for(models_list):
        name = model
        src_model = "N4" if model == "N4_static" else model
        if (model, str(seed)) in have:
            continue
        rd = run_dir(src_model, seed)
        run = json.loads((rd / "run.json").read_text())
        sel = json.loads((rd / "selected.json").read_text())
        if run.get("status") != "ok":
            raise SystemExit(f"{model} {seed} not ok: {run.get('status')}")
        ck = rd / f"epoch_{sel['epoch']:02d}.safetensors"
        assert nf.digest(ck) == sel["checkpoint_sha256"]
        dst = registry.weights_path(dict(model=name, seed=seed))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ck, dst)
        a = arch(name)
        nf.atomic(registry.root() / "architecture" / f"{name}.json", json.dumps(a, indent=1, sort_keys=True).encode())
        rows.append(dict(model=name, seed=str(seed), purpose=PURPOSE.get(name, "single_seed_control"),
                         selected_epoch=str(sel["epoch"]), criterion=repr(sel["criterion"]),
                         ties=";".join(map(str, sel["ties"])), init_sha256=run["init_sha256"],
                         params=str(a["params"]), weights_sha256=nf.digest(dst),
                         source_checkpoint_sha256=sel["checkpoint_sha256"],
                         static=json.dumps(static[str(seed)]["static"]) if name == "N4_static" else "",
                         train_seconds=f"{run['seconds']:.1f}", status=run["status"]))
    d = pd.DataFrame(rows)
    nf.write_csv(d, path)
    print(len(d), "registered", flush=True)


def combine_calibration(parts):
    """cal/calibration.csv = union of the per-stage files. Rows present in several parts
    (training-free N0, N1, V2 are recomputed with every stage) must be identical."""
    out = registry.cal_path()
    if out.exists():
        raise FileExistsError(out)
    d = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts], ignore_index=True)
    key = ["rho", "method", "model_seed", "direction"]
    full = d.drop_duplicates()
    if full.duplicated(key).any():
        raise ValueError("calibration parts disagree on shared rows")
    reg = pd.read_csv(registry.reg_path(), dtype=str, keep_default_na=False)
    want = {(r.model, r.seed) for r in reg.itertuples()} | {(m, "NA") for m in ("N0", "N1", "V2")}
    have = set(zip(full.method, full.model_seed))
    if want != have:
        raise ValueError(f"calibration coverage: missing {sorted(want - have)} extra {sorted(have - want)}")
    full = full.sort_values(key, kind="stable").reset_index(drop=True)
    nf.write_csv(full, out)
    print(len(full), "calibration rows", nf.digest(out), dict(zip(*np.unique(full.status, return_counts=True))), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("n4static", "registry", "calcombine"))
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.what == "n4static":
        n4static([int(s) for s in (a.args or nf.SEEDS)])
    elif a.what == "registry":
        build_registry(a.args)
    else:
        combine_calibration(a.args)


if __name__ == "__main__":
    main()
