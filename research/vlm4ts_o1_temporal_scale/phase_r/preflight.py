"""Phase R (Amendment 1) preflight: paths, subprocess existence, data/metadata, imports, pins, checkpoint.

NO model is constructed and NO forward pass is run. The checkpoint file is only downloaded and hashed.
Run with the venv python:  python preflight.py <checkout> <run_dir>   -> <run_dir>/preflight.json, exit 0/1
"""
import ast, hashlib, importlib.metadata as md, json, os, pathlib, shutil, subprocess, sys

SHA = "0be0fc57112debc488b646202884547465d4a0fa"
PINS = {"pandas": "2.3.3", "matplotlib": "3.10.7", "scipy": "1.16.3", "scikit-learn": "1.7.2", "pillow": "12.0.0",
        "open_clip_torch": "3.2.0", "timm": "1.0.22", "numpy": "1.26.4", "torch": "2.13.0+cu130", "torchvision": "0.28.0+cu130"}
DATASETS = ["YAHOOA3", "artificialWithAnomaly", "realAdExchange"]
ENTRY = {"preprocess": "src/preprocessing/preprocess.py", "vision_inference": "src/models/vision_inference.py",
         "evaluation": "src/evaluation/evaluation.py"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main(checkout, run):
    co, run = pathlib.Path(checkout).resolve(), pathlib.Path(run).resolve()
    src = co / "src"; R = {"checks": {}}; ok = True
    def chk(name, cond, detail=None):
        nonlocal ok
        R["checks"][name] = {"pass": bool(cond), "detail": detail}; ok &= bool(cond)
    git = lambda *a: subprocess.check_output(["git", "-C", str(co), *a], text=True).strip()
    chk("upstream_head", git("rev-parse", "HEAD") == SHA, git("rev-parse", "HEAD"))
    changed = sorted(git("diff", "--name-only").split())
    man = json.loads((run / "patches" / "patches_manifest.json").read_text())
    chk("only_registered_patches", changed == sorted(p["file"] for p in man["patches"]), changed)
    chk("patch_hashes", all(sha(co / p["file"]) == p["patched_file_sha256"] for p in man["patches"]))
    # B3: each entrypoint launched from its own module dir; its os.chdir(os.getcwd() + '/../') must land in src
    for k, rel in ENTRY.items():
        mod_dir = (co / rel).parent
        chk(f"B3_{k}_chdir_lands_in_src", (co / rel).exists() and pathlib.Path(os.path.realpath(mod_dir / "..")) == src,
            str(mod_dir))
    chk("subprocess_script_from_src", (src / "models" / "vision_inference_subproc.py").exists())
    py = shutil.which("python")
    chk("python_on_PATH_is_venv", py is not None and os.path.realpath(py) == os.path.realpath(sys.executable), py)
    data = pathlib.Path(os.path.realpath(src / "../data/raw/"))
    chk("data_dir_from_src", data == co / "data" / "raw" and data.is_dir(), str(data))
    res = pathlib.Path(os.path.realpath(src / "../results/"))
    chk("results_root_fresh", not res.exists() or not any(res.iterdir()), str(res))
    try:
        import pandas as pd
        meta = pd.read_csv(data / "datasets_multivariate.csv", header=None, names=["dataset", "files"])
        an = pd.read_csv(data / "anomalies.csv"); an_sig = set(an["signal"])
        for d in DATASETS:
            row = meta[meta["dataset"].str.strip() == d]
            files = ast.literal_eval(row.iloc[0]["files"]) if len(row) else []
            missing = [f for f in files if not (data / f"{f}.csv").exists() or f not in an_sig]
            chk(f"metadata_{d}", len(files) > 0 and not missing, {"n_files": len(files), "missing": missing[:5]})
    except Exception as e:
        chk("metadata_parse", False, repr(e))
    # imports exactly as the entrypoints resolve them (cwd = src, sys.path[0] = src); no model construction
    code = ("import sys,os; sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.join(os.getcwd(),'evaluation'));"
            "import psutil, open_clip, preprocessing.draw_image, preprocessing.vision_ts_dataset, models.model_utils,"
            " models.clip_vision, evaluation_utils; print('IMPORTS_OK')")
    p = subprocess.run([sys.executable, "-c", code], cwd=src, capture_output=True, text=True)
    chk("imports_from_src", p.returncode == 0 and "IMPORTS_OK" in p.stdout, (p.stdout + p.stderr)[-800:])
    vers = {}
    for k in PINS:
        try:
            vers[k] = md.version(k)
        except md.PackageNotFoundError:
            vers[k] = None
    # Amendment 2: the system torch/torchvision wheels' dist metadata omits the local '+cu130' tag;
    # compare their runtime __version__ instead (same pinned values, unchanged).
    import torch as _t, torchvision as _tv
    vers["torch"], vers["torchvision"] = _t.__version__, _tv.__version__
    chk("pinned_versions", all(vers[k] == v for k, v in PINS.items()), vers)
    import torch
    chk("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    import open_clip
    from open_clip import pretrained as op
    cfg = op.get_pretrained_cfg("ViT-B-16-plus-240", "laion400m_e31")
    try:
        path = op.download_pretrained(cfg)
        chk("checkpoint", bool(path) and os.path.exists(path),
            {"path": str(path), "bytes": os.path.getsize(path), "sha256": sha(path),
             "cfg_url": cfg.get("url"), "cfg_hf_hub": cfg.get("hf_hub")})
    except Exception as e:
        chk("checkpoint", False, repr(e))
    for f in ["common.py", "contextual.py"]:
        q = run / "orion_eval" / "orion" / "evaluation" / f
        chk(f"orion_{f}", q.exists(), sha(q) if q.exists() else None)
    R["python"] = sys.version; R["verdict"] = "PREFLIGHT_PASS" if ok else "PREFLIGHT_FAIL"
    (run / "preflight.json").write_text(json.dumps(R, indent=2, default=str))
    print(R["verdict"]); [print(k, v["pass"]) for k, v in R["checks"].items() if not v["pass"]]
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main(*sys.argv[1:3])
