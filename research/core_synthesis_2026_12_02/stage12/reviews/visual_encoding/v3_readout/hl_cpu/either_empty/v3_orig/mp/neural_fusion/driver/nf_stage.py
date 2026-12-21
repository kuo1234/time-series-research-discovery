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

import legacy
import nf
import nf_v2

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--impl", required=True)
    ap.add_argument("--notes", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "cpu":
        cpu(a.impl, a.notes)
    else:
        raise SystemExit(f"stage {a.what}: not implemented in this commit")


if __name__ == "__main__":
    main()
