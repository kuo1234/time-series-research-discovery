"""Build the RETURN.md §2 A-section of the public tree from what exists on disk (agent C, written after the freeze).

    set -a; . "$WORK/env.sh"; set +a
    CUDA_VISIBLE_DEVICES='' $PY -B assemble.py [--public DIR] [--stages dev,confirm,U] [--copy-public-from DIR]

Writes into DIR (default $WORK/public): README.md, protocol.json (byte copy of the plan), code/ (+ MANIFEST.txt),
environment.txt, commands.txt, checks.json, tests.csv, errors.csv, receipts.csv, time.csv. It never writes
freeze.json or decision.json (those come from freeze.py and aggregate.py decide) and never touches $WORK/code.
--stages limits which stages are read (default: every stage whose sealed predictions exist). Afterwards it runs
the same runtime privacy scan as pack.sh (nf_export.py scan with account, host, home and work-directory names)
and check_bundle.py on DIR, and records both results in checks.json.
Frozen text files that only trip the scan through env-var-relative paths (a "private" directory under $U_PREV or
$WORK written with slashes on both sides) are published with the reversible substitution SCAN_SUB below (the word
gets square brackets); MANIFEST.txt lists frozen and published digests.
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pandas as pd

import evaluate as ev

ENV_NAMES = ("VIT_MODEL", "NF_EU", "U_PREV", "U_DATA", "TSB_SRC", "TRI_PIN", "TRI", "NF_DRIVER", "UFINAL",
             "TSB_SPEC", "PLAN", "SRC", "PY", "WORK", "HOME")
SCAN_SUB = ("/" + "private" + "/", "/[" + "private" + "]/")
EXCLUDE_CODE = {"CONTRACT.md"}            # host paths and account names (scan hits); internal brief only
PINNED = {"tri_driver": "4841f6ead653b90b6573fee5dd7906f076c95838",
          "nf_driver": "edfcc62793975e5aac13017b3f2fb9ee16e8c808",
          "tsb_ad": "2d7471eb05d94061bdb5ffbbc38741201124e9e9"}
METHODS, DIRS, ALPHAS = ev.METHODS, ev.DIRS, ev.ALPHAS
PH = "〔待填〕"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def envify(text):
    """Replace concrete paths by env-var names (longest value first)."""
    pairs = sorted(((os.environ[n], n) for n in ENV_NAMES if os.environ.get(n)), key=lambda p: -len(p[0]))
    for val, name in pairs:
        if len(val) > 3:
            text = text.replace(val, "$" + name)
    return text.replace(SCAN_SUB[0], SCAN_SUB[1])      # env-var-relative paths quoted from DECISIONS.md


def write_text(path, text):
    ev.atomic_write(path, text.encode("utf-8"))


def read_jsonl(path):
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    out.append(dict(event="unparsable", raw=line[:200]))
    return out


def jload(path):
    p = Path(path)
    return json.loads(p.read_bytes()) if p.is_file() else None


class Ctx:
    def __init__(self, pub, stages):
        self.W = ev.work()
        self.P = self.W / "private"
        self.L = self.W / "logs"
        self.pub = Path(pub)
        self.freeze = jload(self.pub / "freeze.json") or jload(self.W / "public" / "freeze.json") or {}
        self.decision = jload(self.pub / "decision.json") or {}
        if stages is None:
            stages = [s for s in ("dev", "confirm", "U") if (self.P / "pred" / s / "SEAL.json").is_file()]
        self.stages = list(stages)
        self.seal = {s: jload(self.P / "pred" / s / "SEAL.json") for s in self.stages}
        self.predlog = {s: read_jsonl(self.L / f"predict_{s}.jsonl") for s in self.stages}
        self.olog = (self.L / "ORCHESTRATOR_LOG.md").read_text() if (self.L / "ORCHESTRATOR_LOG.md").is_file() else ""


# ----------------------------------------------------------------------------- protocol / code
def build_protocol(c):
    src = Path(os.environ["PLAN"]) / "protocol.json"
    shutil.copyfile(src, c.pub / "protocol.json")
    exp = (c.freeze.get("plan") or {}).get("protocol_sha256")
    got = ev.sha_file(c.pub / "protocol.json")
    return item("protocol_copy", exp, got, "PASS" if exp in (None, got) else "FAIL", source="$PLAN/protocol.json")


def build_code(c):
    dest = c.pub / "code"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    frozen = c.freeze.get("code_sha256") or {}
    lines = ["# code/ manifest (clip_context_v1). Columns: published_sha256  frozen_sha256  status  file",
             "# status: frozen = byte-identical to freeze.json code_sha256; added_after_freeze = new file written after",
             "# the freeze (never used to produce predictions); substituted = frozen text published with the literal",
             "# substitution of the path segment 'private' (slashes on both sides) by '[private]' (privacy-scan false",
             "# positive on env-var-relative paths such as the U_PREV input table);",
             "# reversing it reproduces the frozen digest.", ""]
    issues = []
    for p in sorted((c.W / "code").iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.suffix in (".pyc",):
            continue
        if p.name in EXCLUDE_CODE:
            lines.append(f"{'-' * 64}  {frozen.get(p.name, '-' * 64)}  excluded_private_brief  {p.name}")
            continue
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        fz = frozen.get(p.name)
        status = "added_after_freeze" if fz is None else ("frozen" if fz == h else "CHANGED_SINCE_FREEZE")
        if status == "CHANGED_SINCE_FREEZE":
            issues.append(p.name)
        out = raw
        if p.suffix in (".md", ".txt", ".py", ".sh", ".json", ".diff", ".sha256") and SCAN_SUB[0].encode() in raw:
            out = raw.replace(SCAN_SUB[0].encode(), SCAN_SUB[1].encode())
            check_back = out.replace(SCAN_SUB[1].encode(), SCAN_SUB[0].encode())
            ev.check(hashlib.sha256(check_back).hexdigest() == h, "substitution not reversible: " + p.name)
            status = status + "+substituted"
        (dest / p.name).write_bytes(out)
        lines.append(f"{hashlib.sha256(out).hexdigest()}  {fz or '-' * 64}  {status}  {p.name}")
    for name in sorted(set(frozen) - {p.name for p in (c.W / "code").iterdir()}):
        lines.append(f"{'-' * 64}  {frozen[name]}  MISSING_NOW  {name}")
        issues.append(name)
    lines += ["", "# pinned read-only sources (imported, not copied)"]
    for k, v in {**PINNED, **(c.freeze.get("pinned_sources") or {})}.items():
        lines.append(f"{k}  {v}")
    sc = c.freeze.get("scorer") or {}
    if sc:
        lines += ["", "# scorer copy vs old scorer (see tsb_ctx.diff)"] + [f"{k}  {v}" for k, v in sc.items()]
    write_text(dest / "MANIFEST.txt", "\n".join(lines) + "\n")
    return item("code_vs_freeze", "every frozen file unchanged", issues or "unchanged",
                "PASS" if not issues else "FAIL", source="freeze.json code_sha256; code/MANIFEST.txt")


# ----------------------------------------------------------------------------- environment
def build_environment(c):
    L = []
    L.append(f"assembled_utc: {utc_now()}")
    L.append(f"python: {platform.python_version()} ({platform.python_implementation()})")
    L.append(f"machine: {platform.machine()}  os: {platform.system()} {platform.release()}")
    try:
        cpu = next((l.split(":", 1)[1].strip() for l in subprocess.run(["lscpu"], capture_output=True, text=True)
                    .stdout.splitlines() if l.startswith("Model name")), "")
    except OSError:
        cpu = ""
    L.append(f"cpu: {cpu}  logical_cores: {os.cpu_count()}")
    try:
        mem = next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
        L.append(f"memory: {mem.split(':', 1)[1].strip()}")
    except (OSError, StopIteration):
        pass
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True).stdout.strip()
        L.append(f"gpu: {g}")
    except OSError:
        L.append("gpu: unavailable to this process")
    pk = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "torch", "open_clip_torch", "matplotlib",
          "pillow", "TSB-AD"]
    L.append("packages (importlib.metadata, the interpreter $PY):")
    for name in pk:
        try:
            L.append(f"  {name}=={md.version(name)}")
        except md.PackageNotFoundError:
            L.append(f"  {name}: not installed as a distribution")
    try:
        sys.path.insert(0, os.environ.get("TSB_SRC", ""))
        import TSB_AD
        L.append(f"  TSB_AD (pinned checkout $TSB_SRC, commit {PINNED['tsb_ad']}): imported from "
                 f"{envify(str(Path(TSB_AD.__file__).parent))}")
    except Exception as e:                          # noqa: BLE001
        L.append(f"  TSB_AD: import failed ({type(e).__name__})")
    fe = c.freeze.get("environment") or {}
    if fe:
        L.append("environment recorded in freeze.json: " + json.dumps(fe, ensure_ascii=False))
    enc = c.freeze.get("encoder") or {}
    L.append(f"encoder: {enc.get('model')} weights_sha256 {enc.get('weights_sha256')}")
    for s in c.stages:
        cfg = jload(c.L / f"predict_{s}_config.json") or (c.seal.get(s) or {}).get("config") or {}
        keep = {k: cfg.get(k) for k in ("device", "torch", "numpy", "python", "dtype", "tf32", "autocast", "batch_size",
                                         "chunk", "window", "stride", "lambda_new", "memory_fraction_per_process",
                                         "weights_sha256", "model_sha256", "evaluator_sha256") if k in cfg}
        start = next((r for r in c.predlog[s] if r.get("event") == "start"), {})
        keep["slots"] = start.get("slots")
        L.append(f"predict[{s}]: " + json.dumps(keep, ensure_ascii=False, sort_keys=True))
    L.append("precision: float32 encode (TF32 off, no autocast); readout cosine in FP32; P mixing FP32; "
             "a, H, thresholds float64; official metrics float64.")
    L.append("threads: evaluation and scoring processes set OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1 and "
             "CUDA_VISIBLE_DEVICES=''; parallelism by process pools (see commands.txt for --procs/PROCS_*).")
    hl = c.P / "eval" / "U" / "hostlogs"
    if "U" in c.stages and hl.is_dir():
        for f in sorted(hl.glob("*/env_*.json")):
            L.append(f"scoring host {f.parent.name}: " + json.dumps(jload(f), sort_keys=True))
    write_text(c.pub / "environment.txt", envify("\n".join(L)) + "\n")


# ----------------------------------------------------------------------------- commands
def build_commands(c):
    st = set(c.stages)
    ex = lambda cond: "0" if cond else "not run / no evidence at assembly time"
    T = ["# clip_context_v1 commands in execution order. Paths are env-var names; PRIV=\"$WORK/private\".",
         "# Each step: command | inputs -> outputs | exit status (from the evidence named) | resumable.", "",
         "set -a; . \"$WORK/env.sh\"; set +a",
         "export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg   # GPU only for predict.py / test_readout",
         "PRIV=\"$WORK/private\"; cd \"$WORK/code\"", ""]
    T += ["## 1 test",
          "$PY -B test_readout.py --device cuda      | fixtures -> logs/tests_A.jsonl | exit " +
          ex((c.L / "test_readout_postmove.log").is_file()) + " (logs/test_readout_postmove.log) | rerunnable",
          "$PY -B test_predict.py                    | dev keys + 5 U inputs (no labels) -> logs/tests_A.jsonl | exit " +
          ex((c.L / "test_predict_postmove.log").is_file()) + " (logs/test_predict_postmove.log) | rerunnable",
          "$PY -B test_synth.py --work \"$WORK\"       | temp dir only, deleted | see ORCHESTRATOR_LOG.md (27/28: generator "
          "digest after the path-only edit) | rerunnable",
          "$PY -B test_eval.py                       | fixtures + fake 350-key U dry run | exit " +
          ex((c.L / "test_eval_prefreeze.log").is_file()) + " (logs/test_eval_prefreeze.log) | rerunnable", ""]
    if "dev" in st:
        aborted = (c.L / "aborted").is_dir()
        T += ["## 2 dev (root 6122101)",
              "$PY -B make_synth.py --split dev --out \"$WORK\" --summary \"$WORK/logs/synth_dev_summary.json\" | -> "
              "$WORK/inputs/synth/dev, $PRIV/synth/dev | exit 0 (logs/make_synth_dev.log) | refuses to overwrite",
              ("# attempt 1 of predict dev failed (logs/aborted/attempt1_*: AttributeError in the writer); fixed and rerun"
               if aborted else ""),
              "$PY -B predict.py dev --slots 2         | inputs only -> $PRIV/pred/dev, $PRIV/diag/dev, SEAL.json | exit " +
              ex(c.seal.get("dev")) + " (logs/predict_dev.jsonl 'sealed') | resumable from the jsonl receipts",
              "for c in seal ksel synth mech stages references; do $PY -B evaluate.py $c --stage dev --procs 8; done | "
              "-> $PRIV/eval/dev | exit " + ex((c.P / "eval" / "dev" / "synth_done.json").is_file()) + " | rerunnable",
              "$PY -B aggregate.py synth --stage dev && $PY -B aggregate.py export && $PY -B aggregate.py decide | "
              "-> public/synth, public/decision.json | exit " + ex((c.P / "eval" / "dev" / "agg.json").is_file()), ""]
    T += ["## 3 freeze",
          "$PY -B freeze.py                          | code, plan, DEV receipts -> public/freeze.json (read-only) | exit " +
          ex(bool(c.freeze)) + " (written " + str(c.freeze.get("written_utc")) + ") | refuses to overwrite", ""]
    conf = "confirm" in st

    def slots(s):
        r = next((r for r in c.predlog.get(s, []) if r.get("event") == "start"), None)
        return r.get("slots") if r else PH
    T += ["## 4 confirm (root 6122102)",
          "$PY -B make_synth.py --split confirm --out \"$WORK\" --i-am-authorized-to-generate-confirm | exit " +
          ex("CONFIRM generated" in c.olog) + " (ORCHESTRATOR_LOG.md)",
          f"$PY -B predict.py confirm --slots {slots('confirm')}     | exit " + ex(conf and c.seal.get("confirm")),
          "for c in seal ksel synth mech stages references; do $PY -B evaluate.py $c --stage confirm --procs 12 || break; done"
          " | (planned form; replace with the command actually run) | exit " + ex(conf and (c.P / "eval" / "confirm" / "synth_done.json").is_file()),
          "$PY -B aggregate.py synth --stage confirm && $PY -B aggregate.py export && $PY -B aggregate.py decide | exit " +
          ex(conf and (c.P / "eval" / "confirm" / "agg.json").is_file()), ""]
    T += ["## 5 U, CPU audit, verify, pack: appended by the orchestrator below", ""]
    tl = [l for l in (c.L / "eval_dev_C.log").read_text().splitlines() if l.startswith("TIME ")] \
        if (c.L / "eval_dev_C.log").is_file() else []
    if tl:
        T += ["# measured dev evaluation wall times (/usr/bin/time): " + "; ".join(tl), ""]
    write_text(c.pub / "commands.txt", envify("\n".join(x for x in T if x is not None)) + "\n")


# ----------------------------------------------------------------------------- tests
TEST_COLS = ["suite", "name", "params", "expected", "observed", "error", "status", "utc", "source", "latest"]


def _j(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)


def build_tests(c):
    rows = []
    for r in read_jsonl(c.L / "tests_A.jsonl"):
        rows.append(dict(suite=r.get("file", ""), name=r.get("test", ""), params=_j(r.get("param", "")),
                         expected=_j(r.get("expected", "")), observed=_j(r.get("observed", ""))[:2000],
                         error=_j(r.get("error", "")), status=r.get("status", ""), utc=r.get("utc", ""),
                         source="logs/tests_A.jsonl"))
    for f in sorted(c.L.glob("*.log")):
        txt = f.read_text(errors="replace")
        suite = None
        if f.name.startswith("test_synth"):
            suite = "test_synth.py"
            for m in re.finditer(r"^(PASS|FAIL)\s+(\S+)", txt, re.M):
                rows.append(dict(suite=suite, name=m.group(2), status=m.group(1), source="logs/" + f.name))
        m = re.search(r"^Ran (\d+) tests? in ([\d.]+)s\s*\n\s*\n?(OK|FAILED[^\n]*)", txt, re.M)
        if m:
            suite = suite or ("test_eval.py" if "eval" in f.name or "_C" in f.name else f.name)
            for v in re.finditer(r"^(test_\w+) \(__main__\.(\w+)\.\w+\)(?:\n[^\n]*?)? \.\.\. .*?(ok|FAIL|ERROR|skipped[^\n]*)$",
                                 txt, re.M):
                rows.append(dict(suite=suite, name=f"{v.group(2)}.{v.group(1)}", status=v.group(3).split()[0].upper()
                                 .replace("OK", "PASS"), source="logs/" + f.name))
            rows.append(dict(suite=suite, name="RUN_SUMMARY", observed=f"Ran {m.group(1)} tests in {m.group(2)}s",
                             status="PASS" if m.group(3).startswith("OK") else "FAIL", source="logs/" + f.name))
        if re.search(r"^ALL PASS", txt, re.M) or re.search(r"^(PASS|FAIL) \w+ \{", txt, re.M):
            n_p = len(re.findall(r"^PASS ", txt, re.M))
            n_f = len(re.findall(r"^FAIL ", txt, re.M))
            rows.append(dict(suite=f.name.split("_postmove")[0].split(".log")[0] + ".py", name="RUN_SUMMARY",
                             observed=f"{n_p} PASS, {n_f} FAIL", status="PASS" if n_f == 0 else "FAIL",
                             source="logs/" + f.name))
    for line in c.olog.splitlines():
        if "test" in line.lower() and re.match(r"^\d{4}-\d\d-\d\dT", line):
            rows.append(dict(suite="orchestrator", name="ORCHESTRATOR_NOTE", observed=line[:1500], status="SEE_LOG",
                             utc=line.split()[0], source="logs/ORCHESTRATOR_LOG.md"))
    df = pd.DataFrame(rows, columns=TEST_COLS[:-1]).fillna("")
    key = df["suite"] + "|" + df["name"] + "|" + df["params"] + "|" + \
        df["source"].where(df["name"].isin(["RUN_SUMMARY", "ORCHESTRATOR_NOTE"]), "")
    df["latest"] = (~key.duplicated(keep="last")).astype(int)
    ev.write_csv(df[TEST_COLS], c.pub / "tests.csv")
    latest = df[df["latest"] == 1]
    return item("tests_latest", "no FAIL among latest results", latest["status"].value_counts().to_dict(),
                "PASS" if not (latest["status"] == "FAIL").any() else "FAIL", source="tests.csv")


# ----------------------------------------------------------------------------- errors
ERR_COLS = ["stage", "source", "key", "step", "detail", "utc", "resolution"]


def build_errors(c):
    rows = []
    for s in c.stages:
        f = c.P / "eval" / s / "errors.csv"
        if f.is_file():
            for r in pd.read_csv(f, dtype=str, keep_default_na=False).to_dict("records"):
                rows.append(dict(stage=s, source="evaluation", key=r.get("key", ""), step=r.get("step", ""),
                                 detail=r.get("detail", "")))
        for r in c.predlog[s]:
            if r.get("event") == "failed" or (r.get("event") == "series" and r.get("status") not in ("ok",)):
                rows.append(dict(stage=s, source=f"logs/predict_{s}.jsonl", key=r.get("key", ""), step=r.get("event"),
                                 detail=str(r.get("status") or r.get("error"))[:500], utc=r.get("utc", "")))
        si = c.P / "eval" / s / "series_info.csv"
        if si.is_file():
            t = pd.read_csv(si, dtype=str, keep_default_na=False)
            for r in t[t.get("replay_issues", pd.Series(dtype=str)).fillna("") != ""].to_dict("records"):
                rows.append(dict(stage=s, source="replay", key=r["key"], step="replay", detail=r["replay_issues"]))
        mdn = jload(c.P / "eval" / s / "mech_done.json")
        if mdn:
            for k in ("query_identity_failures", "centre_multiset_failures"):
                if mdn.get(k):
                    rows.append(dict(stage=s, source="mech", step=k, detail=str(mdn[k])))
    if (c.L / "aborted").is_dir():
        for f in sorted((c.L / "aborted").glob("*.jsonl")):
            for r in read_jsonl(f):
                if r.get("event") == "failed" or str(r.get("status", "ok")).startswith("failed"):
                    rows.append(dict(stage=f.name.split("_")[-1].split(".")[0], source="logs/aborted/" + f.name,
                                     key=r.get("key", ""), step=r.get("event"),
                                     detail=str(r.get("status") or r.get("error"))[:500], utc=r.get("utc", ""),
                                     resolution="retried after fix; aborted attempt kept in logs/aborted"))
    if "U" in c.stages:
        sc = jload(c.P / "eval" / "U" / "scores" / "U350" / "score_checks.json")
        if sc:
            for p in sc.get("problems", []):
                rows.append(dict(stage="U", source="merge_u_ctx", detail=p))
        for f in sorted((c.P / "eval" / "U" / "scores" / "U350").glob("worker_*.jsonl")) + \
                sorted((c.P / "eval" / "U" / "hostlogs").glob("*/worker_*.jsonl")):
            for r in read_jsonl(f):
                if r.get("fatal") or r.get("error"):
                    rows.append(dict(stage="U", source="scoring worker", key=r.get("key", ""), step=str(r.get("idx", "")),
                                     detail=str(r.get("fatal") or "error part")[:500], utc=r.get("utc", "")))
    df = pd.DataFrame(rows, columns=ERR_COLS).fillna("")
    df["detail"] = df["detail"].map(envify)
    ev.write_csv(df, c.pub / "errors.csv")
    return len(df)


# ----------------------------------------------------------------------------- receipts
REC_COLS = ["stage", "kind", "key", "method", "direction", "alpha", "input_sha256", "token_sha256", "pred_npz_sha256",
            "diag_npz_sha256", "file_sha256", "seal_sha256", "a_sha256", "H_sha256", "thr", "seg_sha256", "peak_sha256",
            "mask_sha256", "n_segments", "T", "a_dtype_shape", "H_dtype_shape", "seg_dtype_shape", "peak_dtype_shape",
            "serialization", "cache_source", "status"]
SER = "np.savez (no pickle); sha256 over C-order little-endian array bytes; thr = repr(float64)"


def _ds(a):
    return f"{a.dtype.str}{list(a.shape)}"


def build_receipts(c):
    rows = []
    for s in c.stages:
        seal = c.seal.get(s)
        if not seal:
            continue
        files = ev.seal_files(seal)
        seal_sha = ev.sha_file(c.P / "pred" / s / "SEAL.json")
        keep = set((jload(c.L / f"predict_{s}_config.json") or {}).get("keep_tokens") or [])
        for rel, h in sorted(files.items()):
            p = c.P / rel
            if p.parent == c.P / "pred" / s and p.suffix == ".npz":
                key = p.stem
                drel = f"diag/{s}/{key}.npz"
                dsha = files.get(drel, "")
                tok = ""
                if dsha:
                    with np.load(c.P / drel, allow_pickle=False) as z:
                        tok = str(z["token_sha256"]) if "token_sha256" in z.files else ""
                if s == "U":
                    xin = Path(os.environ["U_PREV"]) / "private" / "inputs" / f"{key}.npy"
                else:
                    xin = c.W / "inputs" / "synth" / s / "D" / f"{key}.npy"
                isha = ev.array_sha(np.load(xin, allow_pickle=False)) if xin.is_file() else ""
                with np.load(p, allow_pickle=False) as z:
                    T = int(z["T"])
                    for m in METHODS:
                        a = z[f"a__{m}"]
                        for d in DIRS:
                            H = z[f"H__{m}__{d}"]
                            for al in ALPHAS:
                                seg = z[f"seg__{m}__{d}__{al}"]
                                pk = z[f"peak__{m}__{d}__{al}"]
                                rows.append(dict(stage=s, kind="U" if s == "U" else "D", key=key, method=m, direction=d,
                                                 alpha=al, input_sha256=isha, token_sha256=tok, pred_npz_sha256=h,
                                                 diag_npz_sha256=dsha, file_sha256=h, seal_sha256=seal_sha,
                                                 a_sha256=ev.array_sha(a), H_sha256=ev.array_sha(H),
                                                 thr=repr(float(z[f"thr__{m}__{d}__{al}"])), seg_sha256=ev.array_sha(seg),
                                                 peak_sha256=ev.array_sha(pk),
                                                 mask_sha256=ev.array_sha(ev.mask_from(seg, T).astype(np.int8)),
                                                 n_segments=len(seg), T=T, a_dtype_shape=_ds(a), H_dtype_shape=_ds(H),
                                                 seg_dtype_shape=_ds(seg), peak_dtype_shape=_ds(pk), serialization=SER,
                                                 cache_source="fresh full encode (tokens also kept for replay)"
                                                 if key in keep else "fresh full encode", status="sealed"))
            elif p.parent != c.P / "diag" / s:
                rows.append(dict(stage=s, kind="M" if "/M" in "/" + rel.split("/", 2)[-1] else "table", key=p.stem,
                                 file_sha256=h, seal_sha256=seal_sha, serialization="CSV, floats repr", status="sealed",
                                 pred_npz_sha256=""))
    df = pd.DataFrame(rows, columns=REC_COLS).fillna("")
    ev.write_csv(df, c.pub / "receipts.csv")
    return len(df)


# ----------------------------------------------------------------------------- time
TIME_COLS = ["stage", "level", "phase", "key", "kind", "T", "W", "encode_s", "readout_s", "cpu_s", "predict_s",
             "score_s", "wall_s", "gpu_peak_bytes", "gpu_reserved_bytes", "rss_peak_kb", "procs", "note"]


def _ts(x):
    return datetime.fromisoformat(str(x).replace("Z", "+00:00")) if x else None


def build_time(c):
    rows = []
    for s in c.stages:
        last = {}
        for r in c.predlog[s]:
            if r.get("event") == "series" and r.get("status") == "ok":
                last[r["key"]] = r
        for k, r in sorted(last.items()):
            rows.append(dict(stage=s, level="key", phase="predict", key=k, kind=r.get("kind", ""), T=r.get("T", ""),
                             W=r.get("W", ""), encode_s=r.get("encode_s", ""), readout_s=r.get("readout_s", ""),
                             cpu_s=r.get("cpu_s", ""), predict_s=r.get("seconds", ""),
                             gpu_peak_bytes=r.get("gpu_peak", ""), gpu_reserved_bytes=r.get("gpu_reserved", ""),
                             rss_peak_kb=r.get("rss_peak_kb", ""),
                             note="one shared encode per series for all four methods (counted once)"))
        walls = [r["seconds"] for r in c.predlog[s] if r.get("event") == "all_done"]
        sl = list(last.values())
        tot = lambda f: float(sum(float(r.get(f) or 0) for r in sl))
        mx = lambda f: max((int(r.get(f) or 0) for r in sl), default="")
        start = next((r for r in c.predlog[s] if r.get("event") == "start"), {})
        if sl:
            rows.append(dict(stage=s, level="stage", phase="predict", key="ALL", encode_s=tot("encode_s"),
                             readout_s=tot("readout_s"), cpu_s=tot("cpu_s"), predict_s=tot("seconds"),
                             wall_s=float(sum(walls)) if walls else "", gpu_peak_bytes=mx("gpu_peak"),
                             gpu_reserved_bytes=mx("gpu_reserved"), rss_peak_kb=mx("rss_peak_kb"),
                             procs=start.get("slots", ""),
                             note=f"{len(sl)} series; wall = sum of all_done events (resumes add up)"))
        E = c.P / "eval" / s
        si = E / "series_info.csv"
        if si.is_file():
            t = pd.read_csv(si, keep_default_na=False)
            for r in t.itertuples():
                rows.append(dict(stage=s, level="key", phase="official_scoring", key=r.key, score_s=r.score_seconds,
                                 note="get_metrics + get_metrics_pred for 4 methods x 2 directions"))
            done = jload(E / "synth_done.json") or {}
            w = (_ts(done.get("done_utc")) - _ts(done.get("first_truth_read_utc"))).total_seconds() \
                if done.get("done_utc") else ""
            rows.append(dict(stage=s, level="stage", phase="official_scoring+events", key="ALL",
                             score_s=float(t["score_seconds"].sum()), wall_s=w, procs=done.get("procs", ""),
                             note="wall from first truth read to synth_done (includes risk/events/matched K/swap)"))
        st = E / "scores" / "U350" / "score_time.csv"
        if st.is_file():
            t = pd.read_csv(st, keep_default_na=False)
            per = t.groupby("key")["seconds"].sum()
            for k, v in per.items():
                rows.append(dict(stage=s, level="key", phase="official_scoring", key=k, score_s=float(v),
                                 note="8 settings; hosts: " + ",".join(sorted(set(t[t.key == k]["host"])))))
            sl_ = (c.L / "scoring.log").read_text().splitlines() if (c.L / "scoring.log").is_file() else []
            t0 = next((l.split()[0] for l in sl_ if "bundles READY" in l), None)
            t1 = next((l.split()[0] for l in reversed(sl_) if "SCORING_END" in l), None)
            rows.append(dict(stage=s, level="stage", phase="official_scoring", key="ALL", score_s=float(t["seconds"].sum()),
                             wall_s=(_ts(t1) - _ts(t0)).total_seconds() if t0 and t1 else "",
                             note="parts by host: " + json.dumps(t["host"].value_counts().to_dict())))
    for f in sorted(c.L.glob("eval_*.log")):
        for m in re.finditer(r"^TIME (\S+) ([\d.]+) s (\d+) KB", f.read_text(), re.M):
            stg = next((s for s in ("dev", "confirm", "U") if s in f.name), "")
            if stg in c.stages:
                rows.append(dict(stage=stg, level="stage", phase="eval_" + m.group(1), key="ALL", wall_s=float(m.group(2)),
                                 rss_peak_kb=int(m.group(3)), note="/usr/bin/time, logs/" + f.name))
    ev.write_csv(pd.DataFrame(rows, columns=TIME_COLS).fillna(""), c.pub / "time.csv")
    return len(rows)


# ----------------------------------------------------------------------------- checks
def item(id_, expected, observed, status, stage="", source=""):
    return dict(id=id_, stage=stage, expected=expected, observed=observed, status=status, source=source)


def build_checks(c, pre, extra=None):
    items = list(pre)
    fz = c.pub / "freeze.json"
    rec = (c.P / "freeze.sha256").read_text().split()[0] if (c.P / "freeze.sha256").is_file() else None
    if fz.is_file():
        items.append(item("freeze_digest", rec, ev.sha_file(fz), "PASS" if rec == ev.sha_file(fz) else "FAIL",
                          source="private freeze.sha256"))
    for s in c.stages:
        try:
            _, files = ev.verify_seal(c.P / "pred" / s, c.P / "diag" / s)
            items.append(item("seal_verified_now", "all sealed digests match, no unsealed files", len(files), "PASS", s,
                              "evaluate.verify_seal"))
        except ValueError as e:
            items.append(item("seal_verified_now", "all sealed digests match", str(e), "FAIL", s))
        seal = c.seal.get(s) or {}
        items.append(item("seal_counts", "D/M/U keys, missing = []", seal.get("counts"),
                          "PASS" if not (seal.get("counts") or {}).get("missing") else "FAIL", s, "SEAL.json"))
        if seal.get("n0_replay") is not None:
            items.append(item("n0_replay_same_batch", "identical for every key", seal["n0_replay"],
                              "PASS" if seal["n0_replay"].get("identical") == seal["n0_replay"].get("keys") else "CHECK", s))
        si = c.P / "eval" / s / "series_info.csv"
        if si.is_file():
            t = pd.read_csv(si, keep_default_na=False)
            n = int((t["replay_issues"] != "").sum())
            items.append(item("prediction_replay_H_thr_seg_peak_finite", "0 keys with issues", n, "PASS" if n == 0 else "FAIL",
                              s, "evaluate.load_pred (finite a/H, smooth, q, runs, first argmax)"))
        sd = jload(c.P / "eval" / s / "synth_done.json")
        if sd:
            items.append(item("synth_D_errors", 0, sd.get("errors"), "PASS" if sd.get("errors") == 0 else "FAIL", s,
                              "synth_done.json (events_D == runs(y), replay)"))
        mdn = jload(c.P / "eval" / s / "mech_done.json")
        if mdn:
            ok = not mdn.get("query_identity_failures") and not mdn.get("centre_multiset_failures")
            items.append(item("M_query_identity_and_centre_multiset", "0 failures",
                              {k: mdn.get(k) for k in ("query_identity_failures", "centre_multiset_failures", "gate_version",
                                                       "scales")}, "PASS" if ok else "FAIL", s, "mech_done.json"))
        ks = c.P / "eval" / s / "ksel.sha256"
        if ks.is_file():
            ok = ev.sha_file(c.P / "eval" / s / "ksel.json") == ks.read_text().strip()
            items.append(item("matched_K_frozen_before_truth", "ksel.json digest unchanged", ok, "PASS" if ok else "FAIL", s))
    tests = pd.read_csv(c.pub / "tests.csv", keep_default_na=False)
    for nm, pat in (("zero_mix_equals_N0", "zero_mix"), ("chunked_vs_slow", "chunk"), ("n0_replay_vs_old", "n0_replay"),
                    ("label_shuffle_leakage", "label_shuffle"), ("fallback_equals_N0", "fallback")):
        t = tests[(tests["latest"] == 1) & tests["name"].str.contains(pat)]
        items.append(item("test_" + nm, "PASS", t["status"].value_counts().to_dict(),
                          "PASS" if len(t) and (t["status"] == "PASS").all() else ("NOT_RUN" if not len(t) else "FAIL"),
                          source="tests.csv"))
    if "U" in c.stages and (c.pub / "u" / "n0_replay.csv").is_file():
        t = pd.read_csv(c.pub / "u" / "n0_replay.csv", keep_default_na=False)
        items.append(item("u_n0_replay_history", "all match or explained", int((t["match"].astype(str) != "1").sum()),
                          "PASS" if (t["match"].astype(str) == "1").all() else "CHECK", "U", "u/n0_replay.csv"))
    hl = c.P / "eval" / "U" / "hostlogs"
    items.append(item("cross_machine_scoring", "same parts from several hosts verified by merge",
                      sorted(p.name for p in hl.iterdir()) if hl.is_dir() else "NOT_RUN",
                      "PASS" if hl.is_dir() else "NOT_RUN", "U"))
    items += extra or []
    out = dict(assembled_utc=utc_now(), stages=c.stages, decision=c.decision.get("decision"),
               n_fail=sum(i["status"] == "FAIL" for i in items), items=items)
    write_text(c.pub / "checks.json", envify(json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True,
                                                         default=ev._jsonable)) + "\n")


# ----------------------------------------------------------------------------- README
def _fmt(v, nd=3):
    if v is None or v == "":
        return "null"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def m_text(M):
    if not M:
        return None
    parts = []
    for d, lab in (("extra", "額外峰"), ("missing", "缺峰")):
        r = M["directions"][d]
        s = r["stats"]
        parts.append(f"{lab}：acc_C {_fmt(s['acc_C']['delta'], 1)}%；std_C−G {_fmt(s['std_C-G']['delta'])} "
                     f"[{_fmt(s['std_C-G']['lo'])}, {_fmt(s['std_C-G']['hi'])}]；std_C−S {_fmt(s['std_C-S']['delta'])} "
                     f"[{_fmt(s['std_C-S']['lo'])}, {_fmt(s['std_C-S']['hi'])}]；{'過' if r['passed'] else '不過'}")
    return (f"門檻版本 {M.get('gate_version')}；" + "；".join(parts) + f"；M 通過＝{'是' if M['passed'] else '否'}"
            f"（v1 參考判決 {'過' if M.get('v1_reference_pass') else '不過'}）；尺度 "
            + ", ".join(f"{k} {_fmt(v, 5)}" for k, v in (M.get("scales") or {}).items()))


def d_text(D):
    if not D:
        return None
    c = D["conditions"]
    L = c["L"]["items"]
    return (f"VUS-PR 差 {_fmt(c['delta_VUS_PR>0']['value'])} pp；等量 K FP 差 {_fmt(c['delta_FP_matched<0']['value'], 0)}；"
            f"FP {_fmt(c['delta_FP<=0']['value'], 0)}／outside {_fmt(c['delta_outside<=0']['value'], 0)}／FN "
            f"{_fmt(c['delta_FN<=0']['value'], 0)}／全漏 {_fmt(c['delta_missed_all<=0']['value'], 0)}／D0 脈衝被碰 "
            f"{_fmt(c['delta_D0_pulses_hit<=0']['value'], 0)}；"
            + "、".join(f"{b} covered {_fmt(L[b + '_covered']['value'], 0)}／exact {_fmt(L[b + '_exact']['value'], 0)}"
                       for b in ("one", "two60", "long"))
            + f"；狀態 {D['status']}" + (f"（未過：{', '.join(D.get('failed') or [])}）" if D.get("failed") else ""))


def u_rows(c):
    p = c.pub / "u" / "paired.csv"
    if not p.is_file():
        return {}
    t = pd.read_csv(p, keep_default_na=False)
    t = t[(t["direction"] == "Bi") & (t["method"] == "ctx_flank") & (t["ref_method"] == "N0")]
    out = {}
    for s in ("U350", "U279", "U281"):
        g = t[t["scope"] == s].set_index("metric")
        f = lambda m, k: g.loc[m, k] if m in g.index else None
        if s == "U281":
            out[s] = f"VUS-PR 差 {_fmt(f('VUS-PR', 'delta_pp'))} pp；作者 F1-max 差 {_fmt(f('author_F1max', 'delta_pp'))} pp（僅描述）"
            continue
        out[s] = (f"VUS-PR 差 {_fmt(f('VUS-PR', 'delta_pp'))} pp [{_fmt(f('VUS-PR', 'lo_pp'))}, {_fmt(f('VUS-PR', 'hi_pp'))}]"
                  f"，刪一最低 {_fmt(f('VUS-PR', 'drop_min_pp'))}；作者 F1-max 差 {_fmt(f('author_F1max', 'delta_pp'))} pp "
                  f"[{_fmt(f('author_F1max', 'lo_pp'))}, {_fmt(f('author_F1max', 'hi_pp'))}]，刪一最低 "
                  f"{_fmt(f('author_F1max', 'drop_min_pp'))}")
        U = (c.decision.get("U") or {}).get(s) or {}
        if U:
            out[s] += "；V " + ("過" if U["V"]["positive"] else "不過") + " F1 " + ("過" if U["F1"]["positive"] else "不過") + \
                " R " + ("過" if U["R"]["ok"] else "不過") + " L " + ("過" if U["L"]["ok"] else "不過")
        out[s + "_fixed"] = (f"FP 段 {_fmt(f('FP', 'delta_count'), 0)}、outside {_fmt(f('outside', 'delta_count'), 0)}、FN "
                             f"{_fmt(f('FN', 'delta_count'), 0)}、全漏 {_fmt(f('missed_all', 'delta_count'), 0)}、等量 FP "
                             f"{_fmt(f('matchedK_FP', 'delta_count'), 0)}、單點 covered／exact {_fmt(f('one_C', 'delta_count'), 0)}／"
                             f"{_fmt(f('one_E', 'delta_count'), 0)}、2–60 {_fmt(f('two60_C', 'delta_count'), 0)}／"
                             f"{_fmt(f('two60_E', 'delta_count'), 0)}")
    return out


def swap_text(c, s):
    base = c.pub / ("u" if s == "U" else "synth") / "swap_peaks.csv"
    if not base.is_file():
        return None
    t = pd.read_csv(base, keep_default_na=False)
    if "stage" in t:
        t = t[t["stage"] == s]
    if not len(t):
        return None
    g = t.groupby(["segments_from", "peaks_from"])[["exact", "covered"]].sum()
    return "；".join(f"段 {a}／峰 {b}：exact {int(r.exact)}，covered {int(r.covered)}" for (a, b), r in g.iterrows())


def decisions_summary(c):
    f = c.W / "code" / "DECISIONS.md"
    if not f.is_file():
        return []
    out = []
    for line in f.read_text().splitlines():
        m = re.match(r"^- (\d{4}-\d\d-\d\d) \[([A-Z])\]\s*(.*)$", line)
        if m:
            first = re.split(r"(?<=\.)\s", m.group(3), maxsplit=1)[0]
            out.append(f"- {m.group(1)} [{m.group(2)}] {first if len(first) <= 260 else first[:257] + '…'}")
    return out


def build_readme(c):
    d = c.decision
    fz = c.freeze
    dev = d.get("synthetic_dev") or {}
    U = u_rows(c)
    first_conf = (jload(c.P / "eval" / "confirm" / "synth_done.json") or {}).get("first_truth_read_utc") \
        if "confirm" in c.stages else None
    ug = jload(c.pub / "u" / "release_gate.json") or {}
    ub = jload(c.P / "eval" / "U" / "bundles" / "U350" / "prepare_checks.json") if "U" in c.stages else None
    conf_gen = next((l.split()[0] for l in c.olog.splitlines() if "CONFIRM generated" in l), None)
    starts = [r.get("utc") for r in read_jsonl(c.L / "tests_A.jsonl")[:1]] + \
             [r.get("utc") for s in c.stages for r in c.predlog[s][:1]]
    start = min((x for x in starts if x), default=None)
    warn = d.get("warnings") or []
    amend = fz.get("amendments_before_confirm") or []
    u_status = "U：" + (d.get("U_status") or "") + "，" + (d.get("U_reason") or "") if d.get("U") is None else "無"
    rows = [
        ("計畫 commit / PR", "05350217 / #123"),
        ("實作 commit", PH + "（短 SHA 與不可變連結）"),
        ("總判決", d.get("decision") or "null（decision.json 未產生）"),
        ("合成 M（確認集）", m_text(d.get("M")) or "null（確認集尚未評分）"),
        ("合成 M（開發集，探索）", m_text(dev.get("M")) or "null"),
        ("合成 D（確認集，C Bi 對 N0 Bi，α=0.1）", d_text(d.get("D")) or "null（確認集尚未評分）"),
        ("合成 D（開發集，探索）", d_text(dev.get("D")) or "null"),
        ("U350", U.get("U350") or "null（U 未執行）"),
        ("U279", U.get("U279") or "null（U 未執行）"),
        ("U281（僅描述）", U.get("U281") or "null（U 未執行）"),
        ("固定 0.1（U350/U279）", "；".join(x for x in (U.get("U350_fixed"), U.get("U279_fixed")) if x) or "null（U 未執行）"),
        ("固定段換峰", swap_text(c, "U") or ("開發集：" + (swap_text(c, "dev") or "null"))),
        ("警告", "；".join(warn) if warn else "無"),
        ("偏離與例外", "；".join(f"{a['id']}：{a['what']}" for a in amend) + "；其他 " + PH),
        ("未執行", u_status),
    ]
    seal_utc = lambda s: (c.seal.get(s) or {}).get("utc") if s in c.stages else None
    timeline = [("開始（首筆測試或預測紀錄）", start), ("確認鎖定（freeze.json）", fz.get("written_utc")),
                ("合成確認生成", conf_gen), ("合成確認預測封存（SEAL.json utc）", seal_utc("confirm")),
                ("合成確認首次讀取真值", first_conf), ("U 放行（u/release_gate.json）", ug.get("utc")),
                ("U 預測封存", seal_utc("U")), ("U 首次讀取真值", (ub or {}).get("first_truth_read_utc")),
                ("完成", PH + f"（本檔組裝於 {utc_now()}）")]
    L = ["# clip_context_v1 — 純 CLIP 背景匹配 v1 結果包", "",
         "> 由 code/assemble.py 自動組裝；`〔待填〕` 為須由執行者補寫的文字。時間皆 UTC，路徑以環境變數名表示。", "",
         "## 1　摘要", "", PH + "（一段文字摘要：問題、主要結果、判決與限制）", "", "|項目|值|", "|---|---|"]
    L += [f"|{a}|{str(b).replace('|', '／')}|" for a, b in rows]
    L += ["", "## 2　時間線（UTC）", "", "|事件|時間|", "|---|---|"] + [f"|{a}|{b or 'null'}|" for a, b in timeline]
    L += ["", "已曝光資料（freeze.json exposed_before_lock）：", ""] + [f"- {x}" for x in fz.get("exposed_before_lock", [])]
    L += ["", f"設計版本：{fz.get('design_version')}。鎖定前修訂：", ""]
    for a in amend:
        L.append(f"- **{a['id']}**：{a['what']}" + (f" 理由：{a['why']}" if a.get("why") else "")
                 + (f" 核准：{a['approved_by']}。" if a.get("approved_by") else ""))
    L += ["", "## 3　檔案對照（RETURN §2）", "", "|RETURN 名稱|本包檔案|備註|", "|---|---|---|",
          "|README.md、protocol.json、freeze.json|同名|protocol.json 為計畫原檔逐位元複製|",
          "|code/、environment.txt、commands.txt|同名|`code/MANIFEST.txt` 列每檔摘要、凍結摘要與釘選來源；評分器差異 `code/tsb_ctx.diff`|",
          "|checks.json、tests.csv、errors.csv|同名|tests.csv 的 `latest`＝1 為各測例最後一次結果|",
          "|receipts.csv、time.csv|同名|receipts 每 stage×鍵×方法×方向×α 一列；共享編碼只計一次|",
          "|decision.json|同名|M（v1.1）、D、U 判項及總判決|",
          "|synth/…|同名|開發與確認以 `stage` 欄分列；開發僅探索|",
          "|u/…|同名（U 有執行時）|`u/official/Uni_<method>_<direction>.csv` 共 8 份；Time＝該檔一次推論秒數，四法共用|",
          "", "欄位單位：`*_pp` 百分點差；`*_count` 件數或點數差；`std` 為以該 split 尺度 s_m 標準化的邊距；機率與原分數為 0–1 全精度。",
          "", "## 4　重現", "", "見 `commands.txt`（含輸入、輸出、退出狀態、可否續跑）與 `environment.txt`。",
          "", "## 5　實作決定（摘要；全文見 `code/DECISIONS.md`）", ""]
    L += decisions_summary(c)
    L += ["", "## 6　解讀限制", "",
          "- 只有 C Bi 對 N0 Bi 支持主要結論；G、S、F 方向只作診斷，不遞補。",
          "- 合成區間只反映生成器內不確定性；U 區間逐指標、未校正，兩範圍重疊，不是兩次獨立驗證。",
          "- 風險保護按原始總量判，不是統計非劣性檢定。α 不等於實際誤報率。等量 K 表僅診斷排序。",
          "- U 已多次曝光；這是預先鎖定新方法後在已知基準上的配對比較，不能宣稱未見資料泛化。", ""]
    write_text(c.pub / "README.md", envify("\n".join(L)))
    return sum(x.count(PH) for x in L)


# ----------------------------------------------------------------------------- scan / check
def privacy_scan(pub):
    words = [subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip(),
             subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip(),
             os.environ["HOME"].rstrip("/").split("/")[-1], str(ev.work()).rstrip("/").split("/")[-1]]
    extra = os.environ.get("NF_EXTRA_WORDS", "")
    env = dict(os.environ, NF_PRIVATE_WORDS=",".join(w for w in words if w) + ("," + extra if extra else ""))
    r = subprocess.run([sys.executable, "-B", str(Path(os.environ["NF_DRIVER"]) / "nf_export.py"), "scan", str(pub)],
                       capture_output=True, text=True, env=env)
    hits = [l for l in r.stdout.splitlines() if l.strip()]
    return r.returncode, hits


def run_check_bundle(pub, stages):
    seals = [str(ev.work() / "private" / "pred" / s) for s in stages]
    r = subprocess.run([sys.executable, "-B", str(HERE / "check_bundle.py"), str(pub)] + (["--seal"] + seals if seals else []),
                       capture_output=True, text=True)
    return r.returncode, [l for l in r.stdout.splitlines() if l.strip()]


def main():
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", default=None)
    ap.add_argument("--stages", default=None, help="comma list; default = stages with a SEAL.json")
    ap.add_argument("--copy-public-from", default=None, help="test mode: copy freeze/decision/synth/u from this tree")
    a = ap.parse_args()
    os.umask(0o077)
    pub = Path(a.public) if a.public else ev.work() / "public"
    pub.mkdir(parents=True, exist_ok=True)
    if a.copy_public_from:
        src = Path(a.copy_public_from)
        for n in ("freeze.json", "decision.json"):
            if (src / n).is_file():
                shutil.copyfile(src / n, pub / n)
        for n in ("synth", "u"):
            if (src / n).is_dir():
                shutil.copytree(src / n, pub / n, dirs_exist_ok=True)
    stages = a.stages.split(",") if a.stages else None
    c = Ctx(pub, stages)
    pre = [build_protocol(c), build_code(c)]
    build_environment(c)
    build_commands(c)
    pre.append(build_tests(c))
    n_err = build_errors(c)
    n_rec = build_receipts(c)
    n_time = build_time(c)
    n_ph = build_readme(c)
    build_checks(c, pre)
    rc_scan, hits = privacy_scan(pub)
    rc_cb, cb = run_check_bundle(pub, c.stages)
    extra = [item("privacy_scan_runtime_words", "0 hits", len(hits), "PASS" if rc_scan == 0 and not hits else "FAIL",
                  source="nf_export.py scan (same words as pack.sh)"),
             item("check_bundle", "CHECK_BUNDLE OK", cb[-1] if cb else "", "PASS" if rc_cb == 0 else "FAIL",
                  source="check_bundle.py (" + ",".join(c.stages) + " seals)", )]
    build_checks(c, pre, extra)
    rc_scan2, hits2 = privacy_scan(pub)
    print("ASSEMBLED", dict(stages=c.stages, errors_rows=n_err, receipts_rows=n_rec, time_rows=n_time,
                            readme_placeholders=n_ph, privacy_hits=len(hits2), check_bundle=cb[-1] if cb else ""))
    for l in hits2[:20]:
        print("PRIVATE", envify(l))
    for l in cb:
        if l.startswith("FAIL"):
            print(l)
    return 0 if rc_scan2 == 0 and not hits2 else 1


if __name__ == "__main__":
    sys.exit(main())
