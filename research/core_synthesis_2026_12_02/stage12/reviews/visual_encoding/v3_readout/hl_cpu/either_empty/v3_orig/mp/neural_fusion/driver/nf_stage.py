"""Assemble approved files for one delivery package into $NF_WORK/delivery/stage/<NAME>.

python nf_stage.py cpu|train|n7|layers BATCH|results|points BATCH  [--impl SHA] [--notes FILE]
Only whitelisted outputs are copied; old trees, raw series, ViT weights and real
data are never staged. nf_export.py then scans, hashes and zips the directory.
"""
import argparse
import gzip
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

import numpy as np

import data
import legacy
import nf
import nf_v2
import registry

HERE = Path(__file__).resolve().parent
NF_DIR = HERE.parent
REQ = """python==3.12.3
torch==2.13.0+cu130
numpy==1.26.4
scipy==1.16.3
pandas==2.3.3
matplotlib==3.10.7
safetensors==0.8.0
"""


def stage_dir(name):
    d = legacy.work() / "delivery" / "stage" / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def code(dst, impl, commands):
    c = dst / "code"
    c.mkdir()
    rows = []
    for p in sorted(HERE.glob("*.py")) + [HERE / "archives.json"]:
        copy(p, c / "driver" / p.name)
        rows.append(dict(path=f"neural_fusion/driver/{p.name}", sha256=nf.digest(p), included=1, note=""))
    for name in ("README.md", "MODELS.md", "RUN.md", "EVALUATION.md", "RETURN.md", "protocol.json"):
        p = NF_DIR / name
        copy(p, c / "plan" / name)
        rows.append(dict(path=f"neural_fusion/{name}", sha256=nf.digest(p), included=1, note="plan 316170be"))
    rows += [dict(path="tri_validation tree (research/) @4841f6ea", sha256=nf.TRI_SHA, included=0,
                  note="referenced by commit; cohort.py/real.py hold case constants and are not redistributed"),
             dict(path="ad_validation tree (research/) @0d9dfefc", sha256=nf.AD_SHA, included=0,
                  note="referenced by commit (legacy S1-S3, Q truth/rosters)"),
             dict(path="ViT-B-16-plus-240 weights", sha256=nf.WEIGHTS_SHA, included=0, note="not redistributed"),
             dict(path="released evaluator evaluation_utils.py", sha256=nf.EVALUATOR_SHA, included=0,
                  note="upstream source, not redistributed")]
    nf.write_csv(pd.DataFrame(rows), c / "source_manifest.csv")
    (c / "requirements.txt").write_text(REQ)
    (c / "commands.txt").write_text(Path(commands).read_text())


def common(dst, stage, impl, commands, readme, checks, coverage, errors, resources, config_extra=None):
    (dst / "README.md").write_text(readme)
    copy(NF_DIR / "protocol.json", dst / "protocol.json")
    cfg = dict(plan_sha=nf.PLAN_SHA, impl_sha=impl, stage=stage, protocol_sha256=nf.digest(NF_DIR / "protocol.json"),
               weights_sha256=nf.WEIGHTS_SHA, evaluator_sha256=nf.EVALUATOR_SHA, tri_v1=nf.TRI_SHA, ad_v1=nf.AD_SHA,
               v2_spec=nf.V2_SPEC_SHA, v2_status="FROZEN_PUBLISHED", v2_impl=nf_v2.V2_SHA,
               v2_calibration_sha256=nf_v2.V2_CAL_SHA, v2_cpu_zip_sha256=nf_v2.V2_CPU_ZIP_SHA, env=nf.env_info(),
               device=dict(gpu="NVIDIA GB10", driver="580.178.04", cpu="aarch64 20 cores"),
               split_manifest_sha256=nf.digest(legacy.work() / "cpu" / "split_manifest.csv.gz"),
               packaged_utc=nf.utc(), **(config_extra or {}))
    (dst / "config.json").write_text(json.dumps(cfg, indent=1, sort_keys=True))
    (dst / "checks.json").write_text(json.dumps(checks, indent=1, sort_keys=True, default=str))
    nf.write_csv(coverage, dst / "coverage.csv")
    nf.write_csv(errors if len(errors) else pd.DataFrame(columns=["stage", "item", "error", "resolution"]),
                 dst / "errors.csv")
    nf.write_csv(resources, dst / "resources.csv")
    code(dst, impl, commands)


def time_log(path):
    """Parse /usr/bin/time -v output appended to a log."""
    out = {}
    try:
        txt = Path(path).read_text(errors="replace")
    except OSError:
        return out
    for key, pat in (("wall", r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)"),
                     ("max_rss_kb", r"Maximum resident set size \(kbytes\): (\d+)"),
                     ("user_s", r"User time \(seconds\): ([\d.]+)"), ("sys_s", r"System time \(seconds\): ([\d.]+)"),
                     ("exit", r"Exit status: (\d+)")):
        m = re.findall(pat, txt)
        if m:
            out[key] = m[-1]
    return out


def cpu(impl, notes):
    W = legacy.work()
    dst = stage_dir("nf_v1_cpu")
    for n in ("archive_manifest.csv", "split_manifest.csv.gz", "isolation.json"):
        copy(W / "cpu" / n, dst / n)
    reg = pd.concat([pd.read_csv(W / "cpu" / "legacy_regression_replay.csv"),
                     pd.read_csv(W / "cpu" / "legacy_regression_s6.csv")], ignore_index=True)
    nf.write_csv(reg, dst / "legacy_regression.csv")
    copy(W / "cpu" / "v2_identity.json", dst / "v2_identity.json")
    copy(W / "cpu" / "v2_replay.csv.gz", dst / "v2_replay.csv.gz")
    copy(W / "cpu" / "v2_equivalence.csv", dst / "v2_equivalence.csv")
    copy(W / "cpu" / "v2_replay.json", dst / "v2_replay.json")
    if (W / "cpu" / "v2_tests.log").exists():
        copy(W / "cpu" / "v2_tests.log", dst / "v2_tests.log")
    copy(W / "cpu" / "tests.log", dst / "tests.log")
    for p in sorted((W / "cpu" / "dev").glob("*.csv")):
        copy(p, dst / "dev" / p.name)
    c0 = json.loads((W / "cpu" / "c0.json").read_text())
    checks = dict(c0_gates=c0["gates"], c0_batches=c0["batches"],
                  legacy_regression=reg.groupby("status").size().to_dict(),
                  tests=Path(W / "cpu" / "tests.log").read_text().strip().splitlines()[-1],
                  v2=json.loads((W / "cpu" / "v2_identity.json").read_text())["status"],
                  v2_equivalence=pd.read_csv(W / "cpu" / "v2_equivalence.csv").groupby("status").size().to_dict(),
                  v2_replay=json.loads((W / "cpu" / "v2_replay.json").read_text()), r_nf="NOT_RUN")
    cov = pd.DataFrame([dict(batch=b, role=",".join(sorted(v["roles"])), expected=v["series"], present=v["series"],
                             verified=int(v["series_ok"] and v["receipts_ok"]), status="PASS" if v["series_ok"] else "FAIL")
                        for b, v in c0["batches"].items()])
    res = []
    for step in ("c0", "audit_replay", "audit_s6regress", "audit_dev", "audit_v2", "v2_tests", "tests"):
        t = time_log(W / "logs" / f"{step}.log")
        res.append(dict(step=step, **t))
    errs = pd.read_csv(notes / "errors_cpu.csv") if (notes / "errors_cpu.csv").exists() else pd.DataFrame()
    common(dst, "cpu", impl, notes / "commands_cpu.txt", (notes / "README_cpu.md").read_text(), checks, cov, errs,
           pd.DataFrame(res))
    print(dst)


def _reg(models_list):
    reg = pd.read_csv(registry.reg_path(), dtype=str, keep_default_na=False)
    return reg[reg.model.isin(models_list)].reset_index(drop=True)


def _notes(notes, name):
    readme = (notes / f"README_{name}.md").read_text()
    errs = pd.read_csv(notes / f"errors_{name}.csv") if (notes / f"errors_{name}.csv").exists() else pd.DataFrame()
    return readme, notes / f"commands_{name}.txt", errs


def train_pack(impl, notes, name, stage, models_list, tag, cal_file):
    """nf_v1_train / nf_v1_n7: registry, weights, architecture, histories, selection,
    VAL outputs of each selected checkpoint + bitwise replay, calibration, ablations, gates."""
    W, T = legacy.work(), registry.root()
    dst = stage_dir(name)
    reg = _reg(models_list)
    nf.write_csv(reg, dst / "model_registry.csv")
    hist, sel, access, res = [], [], [], []
    for r in reg.to_dict("records"):
        w = registry.weights_path(r)
        assert nf.digest(w) == r["weights_sha256"]
        copy(w, dst / "weights" / r["model"] / f"{r['seed']}.safetensors")
        if r["model"] == "N4_static":
            continue
        rd = T / "runs" / r["model"] / r["seed"]
        h = pd.read_csv(rd / "history.csv")
        v = pd.read_csv(rd / "val_history.csv")
        hist.append(h.merge(v, on="epoch", how="outer", validate="one_to_one", suffixes=("_train", "_val"))
                    .assign(model=r["model"], seed=r["seed"]))
        run = json.loads((rd / "run.json").read_text())
        sj = json.loads((rd / "selected.json").read_text())
        sel.append(dict(model=r["model"], seed=r["seed"], selected_epoch=sj["epoch"], criterion=sj["criterion"],
                        ties=";".join(map(str, sj["ties"])), epochs_evaluated=sj["epochs_evaluated"],
                        epochs_done=run.get("epochs_done"), checkpoint_sha256=sj["checkpoint_sha256"],
                        weights_sha256=r["weights_sha256"], status=run["status"], init_sha256=run.get("init_sha256"),
                        train_seconds=run["seconds"], validate_seconds=sj["seconds"], reason=""))
        access += [dict(model=r["model"], seed=r["seed"], process="train", **x) for x in run["data_access"]]
        access += [dict(model=r["model"], seed=r["seed"], process="validate", **x) for x in sj["data_access"]]
        vd = dst / "validation" / r["model"] / r["seed"]
        for p in sorted((rd / "val").glob("*.npz")):
            copy(p, vd / p.name)
        copy(rd / "val_alarms.csv.gz", vd / "val_alarms.csv.gz")
        t = time_log(rd / "train.log")
        tv = time_log(rd / "validate.log")
        res.append(dict(step=f"train {r['model']}/{r['seed']}", **t))
        res.append(dict(step=f"validate {r['model']}/{r['seed']}", **tv))
    for m in sorted(set(reg.model)):
        copy(T / "architecture" / f"{m}.json", dst / "architecture" / f"{m}.json")
    if "N4_static" in set(reg.model):
        copy(T / "n4_static.json", dst / "n4_static.json")
    rep = T / "report"
    replay = pd.read_csv(rep / f"validation_replay_{tag}.csv")
    copy(rep / f"validation_replay_{tag}.csv", dst / "validation" / "replay.csv")
    copy(rep / f"gates_{tag}.csv.gz", dst / "gates.csv.gz")
    copy(rep / f"ablations_{tag}.csv", dst / "ablations.csv")
    access += pd.read_csv(rep / f"access_{tag}.csv").to_dict("records")
    cal = pd.read_csv(cal_file, dtype=str, keep_default_na=False)
    copy(cal_file, dst / "calibration.csv")
    ca = json.loads(Path(str(cal_file).replace(".csv", "_access.json")).read_text())
    access += [dict(model="calibration", seed="", process="calibrate", **x) for x in ca["access"]]
    nf.write_csv(pd.concat(hist, ignore_index=True), dst / "history.csv.gz")
    nf.write_csv(pd.DataFrame(sel), dst / "selected.csv")
    acc = pd.DataFrame(access)
    nf.write_csv(acc, dst / "data_access.csv")
    roles_seen = sorted(set(acc.purpose.dropna()))
    checks = dict(models=sorted(set(reg.model)), runs=len(reg), all_status_ok=bool((reg.status == "ok").all()),
                  validation_replay=dict(series=int(replay.val_series.sum()), identical=int(replay.identical.sum()),
                                         mismatched=int(replay.mismatched.sum()),
                                         criterion_equal=bool(replay.criterion_equal.dropna().astype(bool).all())),
                  calibration=cal.groupby(["rho", "status"]).size().rename("cells").reset_index().to_dict("records"),
                  data_access_purposes=roles_seen,
                  batches_read={p: sorted(set(acc[acc.purpose == p].batch)) for p in roles_seen})
    want = nf.runs_for(models_list)
    have = {(r["model"], r["seed"]) for r in reg.to_dict("records")}
    cov = pd.DataFrame([dict(model=m, seed=s, present=int((m, str(s)) in have),
                             status="PASS" if (m, str(s)) in have else "MISSING") for m, s in want])
    _, commands, errs = _notes(notes, name)
    common(dst, stage, impl, commands, _notes(notes, name)[0], checks, cov, errs, pd.DataFrame(res),
           dict(registry_sha256=registry.sha(), calibration_file_sha256=nf.digest(cal_file)))
    return dst


def layer_receipts(root, keys):
    rows, parity = [], []
    for k in keys:
        rec = json.loads((root / f"{k}.json").read_text())
        rows.append(dict(key=k, status=rec["status"], npz_sha256=rec.get("npz_sha256"), seconds=rec.get("seconds"),
                         errors=json.dumps(rec.get("errors", {}), sort_keys=True),
                         nonfinite=json.dumps(rec.get("nonfinite", {}), sort_keys=True),
                         **{f"{b}:{c}": rec["blocks"].get(b, {}).get(c) for b in nf.BLOCKS for c in nf.CHANNELS}))
        if rec.get("parity"):
            parity.append(dict(key=k, arrays=len(rec["parity"]), identical=sum(rec["parity"].values()),
                               all_identical=int(all(rec["parity"].values()))))
    return pd.DataFrame(rows), pd.DataFrame(parity)


def layers_pack(batch, impl, notes):
    """nf_v1_<batch>_layers: four-layer five-channel float64 scores (S6: normal side only)."""
    W = legacy.work()
    dst = stage_dir(f"nf_v1_{batch}_layers")
    if batch in nf.LEGACY:
        split, _ = data.split_manifest()
        man = split[(split.batch == batch) & split.role.isin(["TRAIN", "VAL", "CAL"])][
            ["batch", "key", "role", "source", "T", "pair", "block", "seed", "input_sha256"]]
        root = W / "layers" / batch
    else:
        man = pd.read_csv(W / "pred" / batch / "manifest.csv", dtype={"key": str, "pair": str, "group": str},
                          keep_default_na=False)
        root = W / "pred" / batch / "layers"
    keys = man.key.tolist()
    rec, par = layer_receipts(root, keys)
    assert (rec.status == "ok").all(), "incomplete layers"
    for k, h in zip(rec.key, rec.npz_sha256):
        assert nf.digest(root / f"{k}.npz") == h
        copy(root / f"{k}.npz", dst / "layers" / f"{k}.npz")
    nf.write_csv(man, dst / "manifest.csv")
    nf.write_csv(rec, dst / "receipts.csv.gz")
    if len(par):
        nf.write_csv(par, dst / "block12_parity.csv")
    readme = (notes / "README_layers.md").read_text().replace("BATCH", batch).replace("IMPL_SHA", impl)
    (dst / "README.md").write_text(readme)
    print(dst, len(keys), "parity_fail", int((par.all_identical == 0).sum()) if len(par) else "NA")
    return dst


def points_pack(batch, impl, notes):
    """nf_v1_<batch>_points: 29 raw scores, every arm's unsmoothed d / p (+ gates / attention), receipts."""
    W = legacy.work()
    root = W / "pred" / batch
    dst = stage_dir(f"nf_v1_{batch}_points")
    seal = json.loads((root / "seal.json").read_text())
    rows = []
    for r in seal["receipts"]:
        k = r["key"]
        for rel, want in ((f"local/{k}.npz", r["local"]["npz_sha256"]), (f"local/{k}.json", r["local_json_sha256"])):
            assert nf.digest(root / rel) == want, rel
            copy(root / rel, dst / rel)
        for name, h in r["fusion"].items():
            if h == "MISSING_LAYERS":
                continue
            rel = f"fusion/{name}/{k}.npz"
            assert nf.digest(root / rel) == h, rel
            copy(root / rel, dst / rel)
    for p in sorted(dst.rglob("*.npz")):
        rel = p.relative_to(dst).as_posix()
        with np.load(p, allow_pickle=False) as f:
            for n in f.files:
                a = f[n]
                rows.append(dict(file=rel, file_sha256=nf.digest(p), array=n, dtype=a.dtype.str,
                                 shape="x".join(map(str, a.shape)), c_order_sha256=nf.array_sha(a)))
    nf.write_csv(pd.DataFrame(rows), dst / "receipts.csv.gz")
    copy(root / "predictions" / "fusion_index.csv.gz", dst / "fusion_index.csv.gz")
    readme = (notes / "README_points.md").read_text().replace("BATCH", batch).replace("IMPL_SHA", impl)
    (dst / "README.md").write_text(readme)
    print(dst, len(seal["receipts"]))
    return dst


def results_pack(impl, notes):
    W = legacy.work()
    dst = stage_dir("nf_v1_results")
    copy(W / "registration" / "registration.json", dst / "registration.json")
    copy(W / "cpu" / "isolation.json", dst / "isolation.json")
    copy(registry.reg_path(), dst / "model_registry.csv")
    copy(registry.cal_path(), dst / "calibration.csv")
    copy(W / "registration" / "published_seals.json", dst / "published_seals.json")
    for p in sorted((W / "verified").glob("*.json")):
        copy(p, dst / "verified" / p.name)
    copy(W / "scored" / "reveal.json", dst / "reveal.json")
    (dst / "R_NF").mkdir()
    (dst / "R_NF" / "status.json").write_text(json.dumps(dict(
        status="NOT_RUN", reason="no approved unseen real source list (real_manifest absent); prior real batches DEV only",
        approved_summary="none", columns=["lineage_group_alias", "status", "series", "event_series",
                                          "pure_normal_series", "eligible", "reason", "license_note"]), indent=1))
    (dst / "R_NF" / "approved_summary").mkdir()
    (dst / "R_NF" / "approved_summary" / "README.txt").write_text("R_NF NOT_RUN: no approved source, empty by design\n")
    cov, res = [], []
    for b in nf.TEST:
        root = W / "pred" / b
        o = dst / b
        for n in ("manifest.csv", "seal.json", "seal.json.sha256", "layers.log"):
            copy(root / n, o / (n if n != "layers.log" else "run.log"))
        copy(W / "verified" / f"{b}.json", o / "checks.json")
        for p in sorted((root / "predictions").iterdir()):
            copy(p, o / "predictions" / p.name)
        for p in sorted((W / "scored" / b).iterdir()):
            copy(p, o / "tables" / p.name)
        seal = json.loads((root / "seal.json").read_text())
        v = json.loads((W / "verified" / f"{b}.json").read_text())
        cov.append(dict(batch=b, expected=nf_cohorts_expected(b), present=seal["series"], verified=v["status"],
                        missing_models=seal["missing_any"], status="PASS" if v["status"] == "PASS" else "FAIL"))
        res.append(dict(step=f"layers {b}", **time_log(W / "logs" / f"formal_layers_{b}.log")))
        res.append(dict(step=f"predict {b}", **time_log(W / "logs" / f"predict_{b}.log")))
        res.append(dict(step=f"verify {b}", **time_log(W / "logs" / f"verify_{b}.log")))
        res.append(dict(step=f"score {b}", **time_log(W / "logs" / f"score_{b}.log")))
    for p in sorted((W / "scored" / "summary").iterdir()):
        copy(p, dst / "summary" / p.name)
    dec = pd.read_csv(W / "scored" / "summary" / "decisions.csv", dtype=str, keep_default_na=False)
    checks = dict(all_pass=json.loads((W / "verified" / "all_pass.json").read_text())["all_pass_utc"],
                  reveal=json.loads((W / "scored" / "reveal.json").read_text())["reveal_utc"],
                  decisions=dec.groupby("claim_status").size().to_dict(), r_nf="NOT_RUN")
    readme, commands, errs = _notes(notes, "nf_v1_results")
    common(dst, "results", impl, commands, readme, checks, pd.DataFrame(cov), errs, pd.DataFrame(res),
           dict(registry_sha256=registry.sha(), calibration_sha256=registry.calibration_sha(),
                registration_sha256=nf.digest(W / "registration" / "registration.json")))
    return dst


def nf_cohorts_expected(batch):
    import nf_cohorts
    return nf_cohorts.EXPECTED[batch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--impl", required=True)
    ap.add_argument("--notes", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "cpu":
        cpu(a.impl, a.notes)
    elif a.what == "train":
        core = list(nf.CORE_MODELS) + list(nf.DERIVED) + list(nf.SINGLE_SEED)
        print(train_pack(a.impl, a.notes, "nf_v1_train", "train", core, "core",
                         legacy.work() / "cal" / "calibration_core.csv"))
    elif a.what == "n7":
        dst = train_pack(a.impl, a.notes, "nf_v1_n7", "n7", list(nf.N7_MODELS) + list(nf.N7_SINGLE), "n7",
                         legacy.work() / "cal" / "calibration_n7.csv")
        man, par = [], []
        for b in nf.LEGACY:
            split, _ = data.split_manifest()
            keys = split[(split.batch == b) & split.role.isin(["TRAIN", "VAL", "CAL"])].key.tolist()
            rec, p = layer_receipts(legacy.work() / "layers" / b, keys)
            man.append(dict(batch=b, series=len(keys), ok=int((rec.status == "ok").sum()),
                            parity_all_identical=int(p.all_identical.sum()) if len(p) else 0,
                            parity_failed=int((p.all_identical == 0).sum()) if len(p) else 0,
                            package=f"nf_v1_{b}_layers.zip"))
            par.append(p.assign(batch=b))
        nf.write_csv(pd.DataFrame(man), dst / "layer_manifest.csv")
        nf.write_csv(pd.concat(par, ignore_index=True), dst / "block12_parity.csv")
        ab = pd.read_csv(dst / "ablations.csv")
        nf.write_csv(ab[ab.kind.str.startswith("N7") | (ab.kind == "N6_vs_N7")], dst / "layer_ablation.csv")
        print(dst)
    elif a.what == "layers":
        layers_pack(a.arg, a.impl, a.notes)
    elif a.what == "points":
        points_pack(a.arg, a.impl, a.notes)
    elif a.what == "results":
        print(results_pack(a.impl, a.notes))
    else:
        raise SystemExit(f"unknown stage {a.what}")


if __name__ == "__main__":
    main()
