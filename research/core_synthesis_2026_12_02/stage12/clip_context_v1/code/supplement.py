"""Post-assembly supplement for the public tree (RETURN.md section 2), run on the original machine after assemble.py.

    set -a; . "$WORK/env.sh"; set +a; cd "$WORK/code"
    CUDA_VISIBLE_DEVICES='' $PY -B supplement.py all --stages dev,confirm      # audit + mreceipts + tests + time
    $PY -B supplement.py audit --stages dev,confirm [--allow-not-ok] [--replace]
    $PY -B supplement.py mreceipts [--m-rows 10240]
    $PY -B supplement.py tests
    $PY -B supplement.py time --stages dev,confirm
    common options: --work DIR (default $WORK)  --public DIR (default $WORK/public)

CPU only, no GPU, no U, no scoring. Reads (never writes) $WORK/private and $WORK/logs; writes only into the public
tree. Every step is rerunnable: it first removes what an earlier run of the same step added, then appends again,
so a second run with unchanged inputs gives byte-identical tables (checks.json differs only in timestamps).

audit      For each stage, read-only checks of $WORK/private/audit_synth/<stage>/ (written by audit_synth_windows.py
           --gpu): run.json present and status OK; windows/changes/keys.csv.gz digests = run.json files; run.json
           seal/manifest/injections/events/code digests = the files now (and predict.py = freeze.json); every
           run.json count recomputed from the tables; keys = manifest D0..D7 (variant, base, T, W, d0_key);
           token identity (keys token_sha256_sealed = sealed diag npz token_sha256, diag digest = SEAL.json,
           token_accepted = replay==sealed, d0_token_accepted and window/change token_accepted consistent);
           joins ((key,window) complete 0..W-1 and unique, (key,injection_id,window) unique, injections =
           injections_D.csv, (stage,key,window) = public synth/stages.csv.gz window rows). If everything holds
           (status OK, or --allow-not-ok to publish a TOKEN_HASH_MISMATCH run as evidence) the three tables are
           byte-copied and run.json copied to public/synth/audit/<stage>/ (run.json strings env-var substituted only
           if they contain a private path/word; then both digests are recorded). An existing different public copy
           is kept unless --replace. Integrity failures (digests, provenance, counts, joins) never publish.
mreceipts  Validate public/synth/m_receipts.csv.gz: --m-rows rows, unique (stage,mkey,query_idx,bank,method),
           M_csv_sha256 = sealed and actual private/pred/<stage>/M.csv, row set and digest fields
           (n_refs, query/bank img/tok, centre multiset, out-of-range flags) = M.csv. Never rewrites it.
tests      Append to tests.csv the rows of logs/tests_audit_windows.jsonl (all runs; earlier FAILs keep latest=0),
           logs/test_replay_public.log, logs/test_check_release.log, logs/test_synth*.log (re-parsed with full
           names; *cleanroot* goes to suite "test_synth.py[clean_root]" so the WORK-root failure of test_synth.py
           stays the latest result of its own suite). Rows previously written from these sources (by assemble.py
           or an earlier supplement run) are replaced, every other row is kept byte-identical; latest is recomputed
           with assemble.py's rule.
time       Append audit time and peaks from run.json (stage row) and per-key encode/compare seconds from the
           verified keys.csv.gz to time.csv (phase audit_synth_windows).
Each step records items in checks.json with source "supplement.py <step> | ..." (earlier items untouched; n_fail
recomputed) and scans everything it writes for private paths and account, host, home and work names before writing.
Exit 1 if an audit/mreceipts integrity check or the privacy scan fails; historical test failures do not change
the exit status (they are recorded).
"""
import argparse
import csv
import getpass
import gzip
import hashlib
import io
import json
import os
import re
import socket
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SRC = "supplement.py"
STAGES = ("dev", "confirm")
ENV_NAMES = ("VIT_MODEL", "NF_EU", "U_PREV", "U_DATA", "TSB_SRC", "TRI_PIN", "TRI", "NF_DRIVER", "UFINAL",
             "TSB_SPEC", "PLAN", "SRC", "PY", "WORK", "HOME")
TABLES = ("windows.csv.gz", "changes.csv.gz", "keys.csv.gz")
VARIANTS = tuple(f"D{i}" for i in range(1, 8))
M_KEY = ("mkey", "query_idx", "bank", "method")
M_DIG = ("n_refs", "query_img_sha256", "query_tok_sha256", "bank_img_sha256", "bank_tok_sha256",
         "bank_centre_multiset_sha256", "query_out_of_range", "bank_out_of_range")
M_INT = {"query_idx", "n_refs", "query_out_of_range", "bank_out_of_range"}
TEST_COLS = ["suite", "name", "params", "expected", "observed", "error", "status", "utc", "source", "latest"]
TIME_COLS = ["stage", "level", "phase", "key", "kind", "T", "W", "encode_s", "readout_s", "cpu_s", "predict_s",
             "score_s", "wall_s", "gpu_peak_bytes", "gpu_reserved_bytes", "rss_peak_kb", "procs", "note"]
PHASE = "audit_synth_windows"
FAILS = ("FAIL", "ERROR")
_S = "/"
SCAN_SUB = (_S + "private" + _S, _S + "[private]" + _S)
SCAN_PATTERNS = [re.compile(p) for p in (                 # same fixed patterns as nf_export.py scan
    _S + "home" + _S, _S + "Users" + _S, _S + "private" + _S, r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    r"[\w.+-]+@[\w-]+\.[\w.]+", "gh" + r"o_[A-Za-z0-9]+")]


# ----------------------------------------------------------------------------- small helpers
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def jload(p):
    p = Path(p)
    return json.loads(p.read_bytes()) if p.is_file() else None


def read_text(p):
    raw = Path(p).read_bytes()
    return (gzip.decompress(raw) if str(p).endswith(".gz") else raw).decode("utf-8")


def read_rows(p):
    """-> (header, list of lists) keeping every field as the exact string."""
    rows = list(csv.reader(io.StringIO(read_text(p), newline="")))
    return (rows[0], rows[1:]) if rows else ([], [])


def read_dicts(p):
    return list(csv.DictReader(io.StringIO(read_text(p), newline="")))


def csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return repr(v)
    return str(v)


def as_int(x):
    if x in ("True", "False"):
        return int(x == "True")
    return int(float(x)) if x != "" else None


def windows(T):
    """predict.windows (frozen): window 240, stride 60."""
    return 1 + (int(T) - 240) // 60


def item(id_, expected, observed, status, stage="", source=""):
    return dict(id=id_, stage=stage, expected=expected, observed=observed, status=status, source=source)


def ok(cond):
    return "PASS" if cond else "FAIL"


# ----------------------------------------------------------------------------- context, privacy
class Ctx:
    def __init__(self, a):
        w = a.work or os.environ.get("WORK")
        if not w:
            raise SystemExit("set WORK or --work")
        self.work = Path(w).resolve()
        self.priv = self.work / "private"
        self.logs = self.work / "logs"
        self.code = self.work / "code"
        self.pub = Path(a.public).resolve() if a.public else self.work / "public"
        if self.pub == self.priv or self.priv in self.pub.parents:
            raise SystemExit("public tree inside private")
        self.a = a
        pairs = [(os.environ[n], n) for n in ENV_NAMES if "/" in os.environ.get(n, "") and len(os.environ[n]) > 3]
        pairs.append((str(self.work), "WORK"))
        pairs += [(str(Path(v).resolve()), n) for v, n in list(pairs) if Path(v).is_absolute()]
        self.subst = sorted(set(pairs), key=lambda p: -len(p[0]))
        words = [getpass.getuser(), socket.gethostname().split(".")[0], Path(os.environ.get("HOME", "")).name,
                 self.work.name] + [x for x in os.environ.get("NF_EXTRA_WORDS", "").split(",")]
        self.words = sorted({x for x in words if x} | {v for v, _ in self.subst})

    def envify(self, text):
        for val, name in self.subst:
            text = text.replace(val, "$" + name)
        return text.replace(SCAN_SUB[0], SCAN_SUB[1])      # as assemble.envify

    def hits(self, text):
        """Run-time words and env path values, plus the fixed patterns of the pinned nf_export.py scan."""
        return [w for w in self.words if w in text] + [p.pattern for p in SCAN_PATTERNS if p.search(text)]


def envify_obj(c, x):
    if isinstance(x, str):
        return c.envify(x)
    if isinstance(x, list):
        return [envify_obj(c, v) for v in x]
    if isinstance(x, dict):
        return {k: envify_obj(c, v) for k, v in x.items()}
    return x


def safe_write(c, path, data, label):
    """Write public bytes only if no private word/path is in them (gz members checked decompressed)."""
    text = (gzip.decompress(data) if str(path).endswith(".gz") else data).decode("utf-8", "replace")
    h = c.hits(text)
    if h:
        raise PrivacyError(f"{label}: {len(h)} private word/path hit(s); not written")
    atomic_write(path, data)


class PrivacyError(RuntimeError):
    pass


def update_checks(c, step, items):
    p = c.pub / "checks.json"
    d = jload(p) or dict(items=[], note="checks.json created by supplement.py (assemble.py output absent)")
    tag = f"{SRC} {step} |"
    for i in items:
        i["source"] = f"{tag} {i['source']}".rstrip()
    d["items"] = [i for i in d.get("items", []) if not str(i.get("source", "")).startswith(tag)] + items
    d["n_fail"] = sum(i.get("status") == "FAIL" for i in d["items"])
    d.setdefault("supplement_utc", {})[step] = utc_now()
    text = c.envify(json.dumps(d, indent=1, ensure_ascii=False, sort_keys=True, default=str)) + "\n"
    safe_write(c, p, text.encode("utf-8"), "checks.json")


# ----------------------------------------------------------------------------- audit
def _cnt(W, C, K):
    return dict(windows=len(W), changes=len(C), keys=len(K),
                token_accepted=sum(r["token_accepted"] == "1" for r in K),
                token_mismatch=[r["key"] for r in K if r["token_accepted"] != "1"],
                x_diff_outside_support=sum(int(r["n_x_diff_outside_support"] or 0) for r in K),
                windows_with_change=sum(r["has_change"] == "1" for r in W),
                windows_img_diff=sum(r["img_equal"] == "0" for r in W),
                windows_nonlocal_pixels_changed=sum(r["nonlocal_img_equal"] == "0" for r in W),
                change_rows_unobservable=sum(r["observable"] == "0" for r in C),
                injections_tail_uncovered=sum("tail_uncovered" in r["flags"] for r in C),
                change_rows_pixel_invisible=sum("pixel_invisible" in r["flags"] for r in C))


def audit_verify(c, stage):
    """Read-only verification. Returns (items, state) with state['publishable'] / ['integrity_ok']."""
    src = c.priv / "audit_synth" / stage
    rel = f"private audit_synth/{stage}"
    items, st = [], dict(integrity_ok=False, status_ok=False, run=None)
    run = jload(src / "run.json")
    if run is None:
        items.append(item("audit_run_receipt", "run.json present (audit finished)", "absent", "NOT_RUN", stage, rel))
        return items, st
    st["run"] = run
    status_ok = run.get("status") == "OK" and run.get("stage") == stage
    items.append(item("audit_run_status", "status OK, stage " + stage,
                      dict(status=run.get("status"), stage=run.get("stage"), utc_start=run.get("utc_start"),
                           utc_end=run.get("utc_end"), run_json_sha256=sha_file(src / "run.json")),
                      ok(status_ok), stage, rel + "/run.json"))
    files = run.get("files") or {}
    probs = []
    for n in TABLES:
        if n not in files:
            probs.append(f"{n}: not in run.json files")
        elif not (src / n).is_file():
            probs.append(f"{n}: missing")
        elif sha_file(src / n) != files[n]:
            probs.append(f"{n}: digest differs from run.json")
    extra = sorted(set(files) - set(TABLES))
    files_ok = not probs and not extra
    items.append(item("audit_files_sha256", "windows/changes/keys.csv.gz = run.json files, nothing else listed",
                      dict(files=files, problems=probs, unexpected=extra), ok(files_ok), stage, rel))
    # provenance
    seal_p = c.priv / "pred" / stage / "SEAL.json"
    syn = c.priv / "synth" / stage
    code = run.get("code") or {}
    prov = {}
    for name, exp, p in (("seal", run.get("seal_sha256"), seal_p), ("manifest", run.get("manifest_sha256"), syn / "manifest.csv"),
                         ("injections", run.get("injections_sha256"), syn / "injections_D.csv"),
                         ("events", run.get("events_sha256"), syn / "events_D.csv"),
                         ("audit_code", code.get("audit"), c.code / "audit_synth_windows.py"),
                         ("predict_frozen", code.get("predict_frozen"), c.code / "predict.py")):
        now = sha_file(p) if p.is_file() else None
        prov[name] = dict(run=exp, now=now, ok=bool(exp) and exp == now)
    fz = ((jload(c.pub / "freeze.json") or {}).get("code_sha256") or {}).get("predict.py")
    if fz:
        prov["predict_vs_freeze"] = dict(freeze=fz, run=code.get("predict_frozen"), ok=fz == code.get("predict_frozen"))
    prov_ok = all(v["ok"] for v in prov.values())
    items.append(item("audit_provenance", "run.json digests = SEAL.json, manifest, injections_D, events_D, audit and "
                      "frozen predict code now (predict.py = freeze.json)", prov, ok(prov_ok), stage, rel + "/run.json"))
    if not files_ok:
        return items, st
    W, C, K = (read_dicts(src / n) for n in TABLES)
    # counts
    got = _cnt(W, C, K)
    rc = run.get("counts") or {}
    got["bases"] = sum(r["variant"] == "D0" for r in K)
    diff = {k: dict(run=rc.get(k), tables=v) for k, v in got.items() if rc.get(k) != v}
    counts_ok = not diff
    items.append(item("audit_counts", "every run.json count = recomputed from the tables",
                      dict(counts={k: v for k, v in got.items() if k != "token_mismatch"},
                           token_mismatch=got["token_mismatch"][:20], differences=diff), ok(counts_ok), stage,
                      rel + "/*.csv.gz"))
    # keys vs manifest
    man = {r["key"]: r for r in read_dicts(syn / "manifest.csv")
           if r.get("module") == "D" and r.get("variant") in ("D0",) + VARIANTS}
    d0_of = {r["base_id"]: k for k, r in man.items() if r["variant"] == "D0"}
    kk = Counter(r["key"] for r in K)
    kp = []
    if set(kk) != set(man):
        kp.append(f"key set: {len(set(man) - set(kk))} manifest keys absent, {len(set(kk) - set(man))} unknown")
    dup = sorted(k for k, n in kk.items() if n > 1)
    if dup:
        kp.append(f"duplicate keys: {dup[:5]}")
    Kmap = {r["key"]: r for r in K}
    bad_meta = []
    for k, r in Kmap.items():
        m = man.get(k)
        if m is None:
            continue
        T = int(m["T"])
        exp = dict(variant=m["variant"], base_id=m["base_id"], family_index=int(m["family_index"]),
                   base_index=int(m["base_index"]), T=T, W=windows(T), d0_key=d0_of.get(m["base_id"]))
        obs = dict(variant=r["variant"], base_id=r["base_id"], family_index=as_int(r["family_index"]),
                   base_index=as_int(r["base_index"]), T=as_int(r["T"]), W=as_int(r["W"]), d0_key=r["d0_key"])
        if "n_windows" in m and m["n_windows"] != "" and int(m["n_windows"]) != windows(T):
            bad_meta.append((k, "manifest n_windows"))
        if r["status"] in ("input_mismatch", "length_mismatch"):
            obs.pop("W"), exp.pop("W")
        bad_meta += [(k, f) for f in exp if exp[f] != obs[f]]
    if bad_meta:
        kp.append(f"{len(bad_meta)} key fields differ from manifest, e.g. {bad_meta[:5]}")
    keys_ok = not kp
    items.append(item("audit_keys_vs_manifest", "keys.csv.gz = manifest D0..D7 keys once each; variant, base, T, W, "
                      "d0_key as in manifest", dict(keys=len(K), manifest_keys=len(man), problems=kp), ok(keys_ok),
                      stage, "private synth manifest.csv"))
    # token identity
    seal = jload(seal_p) or {}
    sfiles = seal.get("files") or {}
    tp = defaultdict(list)
    for k, r in Kmap.items():
        drel = f"diag/{stage}/{k}.npz"
        p = c.priv / drel
        if not p.is_file():
            tp["diag_missing"].append(k)
            continue
        if sfiles.get(drel) != sha_file(p):
            tp["diag_not_as_sealed"].append(k)
        with np.load(p, allow_pickle=False) as z:
            tok = str(z["token_sha256"]) if "token_sha256" in z.files else None
        if tok != r["token_sha256_sealed"]:
            tp["token_sha256_sealed_not_diag"].append(k)
        if r["token_accepted"] != str(int(r["token_sha256_replay"] == r["token_sha256_sealed"])):
            tp["token_accepted_inconsistent"].append(k)
        d0 = Kmap.get(r["d0_key"])
        if d0 is None or r["d0_token_accepted"] != d0["token_accepted"]:
            tp["d0_token_accepted_inconsistent"].append(k)
    for name, rows in (("windows", W), ("changes", C)):
        bad = {r["key"] for r in rows if r["key"] in Kmap and r["token_accepted"] != str(int(
            Kmap[r["key"]]["token_accepted"] == "1" and Kmap[r["key"]]["d0_token_accepted"] == "1"))}
        if bad:
            tp[f"{name}_token_accepted_inconsistent"] += sorted(bad)
    n_acc = sum(r["token_accepted"] == "1" for r in K)
    ident_consistent = not tp
    items.append(item("audit_token_identity", "every replayed token array = sealed diag token_sha256 (diag npz as "
                      "sealed); accepted flags consistent", dict(keys=len(K), accepted=n_acc,
                      problems={k: dict(n=len(v), first=v[:5]) for k, v in tp.items()}),
                      ok(ident_consistent and n_acc == len(K)), stage, "keys.csv.gz vs private diag + SEAL.json"))
    # joins
    jp = []
    wk = Counter((r["key"], r["window"]) for r in W)
    if any(n > 1 for n in wk.values()):
        jp.append(f"duplicate (key,window): {sum(n > 1 for n in wk.values())}")
    per = defaultdict(set)
    for r in W:
        per[r["key"]].add(as_int(r["window"]))
        kr = Kmap.get(r["key"])
        if kr is None or kr["variant"] == "D0":
            jp.append(f"window row for non-audited key {r['key']}")
        elif (r["d0_key"], r["variant"]) != (kr["d0_key"], kr["variant"]) or as_int(r["window_start"]) != 60 * as_int(r["window"]):
            jp.append(f"window row inconsistent {r['key']}/{r['window']}")
    for k, r in Kmap.items():
        if r["variant"] != "D0" and r["status"] in ("ok", "token_hash_mismatch") and k in man:
            if per.get(k, set()) != set(range(windows(man[k]["T"]))):
                jp.append(f"windows of {k} not 0..W-1")
    ck = Counter((r["key"], r["injection_id"], r["window"]) for r in C)
    if any(n > 1 for n in ck.values()):
        jp.append(f"duplicate (key,injection_id,window): {sum(n > 1 for n in ck.values())}")
    inj = defaultdict(dict)
    for r in read_dicts(syn / "injections_D.csv"):
        inj[r["key"]][r["injection_id"]] = r
    seen = defaultdict(lambda: defaultdict(list))
    for r in C:
        seen[r["key"]][r["injection_id"]].append(r)
        i = inj.get(r["key"], {}).get(r["injection_id"])
        if i is None or (i["start"], i["end"], i["kind"], i["shape"]) != (r["start"], r["end"], r["kind"], r["shape"]):
            jp.append(f"change row not in injections_D: {r['key']}/{r['injection_id']}")
    for k, r in Kmap.items():
        if r["variant"] == "D0" or r["status"] not in ("ok", "token_hash_mismatch"):
            continue
        if set(seen.get(k, {})) != set(inj.get(k, {})):
            jp.append(f"injections of {k} differ from injections_D")
        if as_int(r["n_injections"]) != len(inj.get(k, {})):
            jp.append(f"n_injections of {k}")
        for iid, rows in seen.get(k, {}).items():
            cov = [x for x in rows if x["window"] != ""]
            if any(as_int(x["n_windows_covering"]) != len(cov) for x in rows) or (not cov and len(rows) != 1):
                jp.append(f"coverage rows of {k}/{iid}")
    joins_ok = not jp
    items.append(item("audit_joins", "(key,window) unique and complete 0..W-1 per audited key; (key,injection_id,window) "
                      "unique; injections = injections_D.csv", dict(windows=len(W), changes=len(C), problems=jp[:20],
                                                                   n_problems=len(jp)), ok(joins_ok), stage))
    stp = c.pub / "synth" / "stages.csv.gz"
    if stp.is_file():
        hdr, rows = read_rows(stp)
        ix = {h: i for i, h in enumerate(hdr)}
        S = {(r[ix["key"]], as_int(r[ix["window"]])) for r in rows
             if r[ix["kind"]] == "window" and r[ix["stage"]] == stage}
        A = {(r["key"], as_int(r["window"])) for r in W}
        items.append(item("audit_join_stages", "(stage,key,window) of window rows in synth/stages.csv.gz = audit windows",
                          dict(stages_rows=len(S), audit_rows=len(A), only_stages=len(S - A), only_audit=len(A - S)),
                          ok(S == A), stage, "public synth/stages.csv.gz"))
        joins_ok = joins_ok and S == A
    else:
        items.append(item("audit_join_stages", "synth/stages.csv.gz present", "absent", "NOT_RUN", stage))
    st.update(integrity_ok=prov_ok and counts_ok and keys_ok and ident_consistent and joins_ok, status_ok=status_ok,
              tables=dict(windows=W, changes=C, keys=K))
    return items, st


def audit_export(c, stage, st, a):
    src = c.priv / "audit_synth" / stage
    dst = c.pub / "synth" / "audit" / stage
    if not st["integrity_ok"]:
        return item("audit_export_public", "verified tables copied", "refused: integrity checks failed", "FAIL", stage), False
    if not st["status_ok"] and not a.allow_not_ok:
        return item("audit_export_public", "verified tables copied", "refused: run status not OK (use --allow-not-ok "
                    "to publish as evidence)", "FAIL", stage), False
    out = {n: (src / n).read_bytes() for n in TABLES}
    raw = (src / "run.json").read_bytes()
    run = json.loads(raw)
    pub_run = envify_obj(c, run)
    sub = pub_run != run
    out["run.json"] = (json.dumps(pub_run, indent=1, sort_keys=True) + "\n").encode() if sub else raw
    hits = {n: len(c.hits((gzip.decompress(b) if n.endswith(".gz") else b).decode("utf-8", "replace")))
            for n, b in out.items()}
    if any(hits.values()):
        return item("audit_export_public", "no private word/path in the copies", {"hits": hits}, "FAIL", stage), False
    existing = sorted(p.name for p in dst.iterdir()) if dst.is_dir() else []
    differ = [n for n in existing if n not in out or (dst / n).read_bytes() != out[n]]
    if differ and not a.replace:
        return item("audit_export_public", "public copy absent or identical", dict(differs=differ,
                    action="kept existing copy; rerun with --replace"), "FAIL", stage), False
    for n in existing:
        if n not in out:
            (dst / n).unlink()
    for n, b in out.items():
        if not (dst / n).is_file() or (dst / n).read_bytes() != b:
            safe_write(c, dst / n, b, f"synth/audit/{stage}/{n}")
    action = "replaced" if differ else ("unchanged" if existing else "written")
    return item("audit_export_public", "tables byte-identical to the sealed audit; run.json copied",
                dict(path=f"synth/audit/{stage}/", published_sha256={n: sha_bytes(b) for n, b in out.items()},
                     private_run_json_sha256=sha_bytes(raw), run_json_substituted=sub, run_status=run.get("status"),
                     action=action), "PASS" if st["status_ok"] else "FAIL", stage), True


def step_audit(c, a):
    items, rc = [], 0
    for stage in a.stages:
        its, st = audit_verify(c, stage)
        items += its
        if st["run"] is None:
            continue
        it, done = audit_export(c, stage, st, a)
        items.append(it)
        rc |= not (done and st["status_ok"] and st["integrity_ok"])
    update_checks(c, "audit", items)
    return rc, items


# ----------------------------------------------------------------------------- M receipts
def step_mreceipts(c, a):
    p = c.pub / "synth" / "m_receipts.csv.gz"
    src = "public synth/m_receipts.csv.gz"
    if not p.is_file():
        items = [item("m_receipts", "present", "absent", "FAIL", source=src)]
        update_checks(c, "mreceipts", items)
        return 1, items
    rows = read_dicts(p)
    hdr = list(rows[0]) if rows else []
    need = ["stage", "M_csv_sha256", *M_KEY, *M_DIG]
    miss = [x for x in need if x not in hdr]
    items = [item("m_receipts_columns", need, dict(header=hdr, missing=miss), ok(not miss), source=src)]
    if miss:
        update_checks(c, "mreceipts", items)
        return 1, items

    def key(r):
        return (r["stage"], r["mkey"], as_int(r["query_idx"]), r["bank"], r["method"])
    kc = Counter(key(r) for r in rows)
    ndup = sum(n - 1 for n in kc.values() if n > 1)
    items.append(item("m_receipts_rows", a.m_rows, len(rows), ok(len(rows) == a.m_rows), source=src))
    items.append(item("m_receipts_unique", "(stage,mkey,query_idx,bank,method) unique, no empty key field",
                      dict(duplicates=ndup, empty=sum(any(x in ("", None) for x in k) for k in kc)),
                      ok(ndup == 0 and not any(any(x in ("", None) for x in k) for k in kc)), source=src))
    by = defaultdict(list)
    for r in rows:
        by[r["stage"]].append(r)
    sealed = [s for s in STAGES if "pred/%s/M.csv" % s in ((jload(c.priv / "pred" / s / "SEAL.json") or {}).get("files") or {})]
    items.append(item("m_receipts_stages", sealed, sorted(by), ok(sorted(by) == sorted(sealed)), source=src))
    for s in sorted(by):
        if s not in STAGES:
            items.append(item("m_receipts_vs_sealed_M", "stage in dev/confirm", s, "FAIL", s, src))
            continue
        seal = jload(c.priv / "pred" / s / "SEAL.json") or {}
        mp = c.priv / "pred" / s / "M.csv"
        sealed_sha = (seal.get("files") or {}).get(f"pred/{s}/M.csv")
        actual = sha_file(mp) if mp.is_file() else None
        col = sorted({r["M_csv_sha256"] for r in by[s]})
        sha_ok = bool(actual) and sealed_sha == actual and col == [actual]
        prob = dict(sealed=sealed_sha, actual=actual, receipts=col[:3])
        if actual:
            M = read_dicts(mp)
            mk = {}
            for r in M:
                mk.setdefault((s, r["mkey"], as_int(r["query_idx"]), r["bank"], r["method"]), []).append(r)
            rk = {key(r): r for r in by[s]}
            prob.update(M_rows=len(M), receipt_rows=len(by[s]), M_duplicates=sum(len(v) > 1 for v in mk.values()),
                        missing_in_receipts=len(set(mk) - set(rk)), extra_in_receipts=len(set(rk) - set(mk)))
            mism = Counter()
            first = {}
            for k in set(mk) & set(rk):
                m, r = mk[k][0], rk[k]
                for f in M_DIG:
                    a_, b_ = (as_int(m[f]), as_int(r[f])) if f in M_INT else (m[f], r[f])
                    if a_ != b_:
                        mism[f] += 1
                        first.setdefault(f, k[1:])
            prob.update(field_mismatches=dict(mism), first_mismatch={f: list(map(str, v)) for f, v in first.items()})
            rows_ok = not (prob["M_duplicates"] or prob["missing_in_receipts"] or prob["extra_in_receipts"] or mism)
        else:
            rows_ok = False
        items.append(item("m_receipts_vs_sealed_M", "M_csv_sha256 = sealed = actual M.csv; same rows; digest fields equal",
                          prob, ok(sha_ok and rows_ok), s, src + f" vs private pred/{s}/M.csv"))
    rc = int(any(i["status"] == "FAIL" for i in items))
    update_checks(c, "mreceipts", items)
    return rc, items


# ----------------------------------------------------------------------------- tests
def _j(x):
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, sort_keys=True)


# First test of a suite version that has one: a run starts there even if no name repeats (test_audit_windows.py
# with the x_digest tests added in front). Older runs without it are split on the first repeated name.
RUN_START = {"x_digest_equals_make_synth_sha"}


def parse_jsonl(path, source):
    rows, runs, cur = [], [], set()
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            rows.append(dict(suite=path.name, name="UNPARSABLE_LINE", observed=line[:200], status="FAIL", source=source))
            continue
        name = r.get("test", "")
        if not runs or name in cur or (name in RUN_START and runs[-1]):
            runs.append([])
            cur = set()
        cur.add(name)
        runs[-1].append(r)
        rows.append(dict(suite=r.get("file", ""), name=name, params=_j(r.get("param", "")),
                         expected=_j(r.get("expected", "")), observed=_j(r.get("observed", ""))[:2000],
                         error=_j(r.get("error", "")), status=r.get("status", ""), utc=r.get("utc", ""), source=source))
    suite = next((r["suite"] for r in rows if r["suite"]), path.name)
    for i, run in enumerate(runs, 1):
        n = Counter(r.get("status") for r in run)
        rows.append(dict(suite=suite, name="RUN_SUMMARY", params="", utc=run[-1].get("utc", ""), source=source,
                         observed=f"run {i} of {len(runs)} (first {run[0].get('utc', '')}): " +
                         ", ".join(f"{v} {k}" for k, v in sorted(n.items())),
                         status="FAIL" if any(k != "PASS" for k in n) else "PASS"))
    return rows


UT_LINE = re.compile(r"^(test_\w+) \(([\w.]+)\)(?:\n[^\n]*?)? \.\.\. (ok|FAIL|ERROR|expected failure|unexpected success|skipped[^\n]*)$", re.M)
UT_SUM = re.compile(r"^Ran (\d+) tests? in ([\d.]+)s\s*\n\s*\n?(OK[^\n]*|FAILED[^\n]*)", re.M)


def parse_unittest(path, source, suite):
    txt = path.read_text(errors="replace")
    smap = {"ok": "PASS", "FAIL": "FAIL", "ERROR": "ERROR", "expected failure": "XFAIL", "unexpected success": "FAIL"}
    rows = [dict(suite=suite, name=f"{m.group(2).split('.')[-2]}.{m.group(1)}",
                 status=smap.get(m.group(3), "SKIPPED"), source=source) for m in UT_LINE.finditer(txt)]
    sums = list(UT_SUM.finditer(txt))
    for m in sums:
        rows.append(dict(suite=suite, name="RUN_SUMMARY", observed=f"Ran {m.group(1)} tests in {m.group(2)}s; {m.group(3)}",
                         status="PASS" if m.group(3).startswith("OK") else "FAIL", source=source))
    if not sums:
        rows.append(dict(suite=suite, name="RUN_SUMMARY", observed="no unittest summary line (run incomplete)",
                         status="FAIL", source=source))
    return rows


def parse_synth(path, source, suite):
    rows, summ = [], None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^(PASS|FAIL)\s+(.+?)(?:\s{2,}(\S.*))?$", line)
        if m:
            rows.append(dict(suite=suite, name=m.group(2), status=m.group(1), source=source,
                             **({"observed": m.group(3) or ""} if m.group(1) == "PASS" else {"error": m.group(3) or ""})))
        m = re.match(r"^tests: (\d+) passed, (\d+) failed(.*)$", line)
        if m:
            summ = dict(suite=suite, name="RUN_SUMMARY", observed=line.strip(), source=source,
                        status="PASS" if m.group(2) == "0" else "FAIL")
    rows.append(summ or dict(suite=suite, name="RUN_SUMMARY", observed="no summary line (run incomplete)",
                             status="FAIL", source=source))
    return rows


def test_sources(c):
    L = c.logs
    out = [(L / "tests_audit_windows.jsonl", "jsonl", None),
           (L / "test_replay_public.log", "unittest", "test_replay_public.py"),
           (L / "test_check_release.log", "unittest", "test_check_release.py"),
           (L / "test_supplement.log", "unittest", "test_supplement.py")]
    for p in sorted(L.glob("test_synth*.log")):
        out.append((p, "synth", "test_synth.py[clean_root]" if "cleanroot" in p.name else "test_synth.py"))
    return out


def latest_flags(rows):
    seen, flags = set(), []
    for r in reversed(rows):
        k = (r[0], r[1], r[2], r[8] if r[1] in ("RUN_SUMMARY", "ORCHESTRATOR_NOTE") else "")
        flags.append("0" if k in seen else "1")
        seen.add(k)
    return flags[::-1]


def step_tests(c, a):
    p = c.pub / "tests.csv"
    hdr, rows = read_rows(p) if p.is_file() else (TEST_COLS, [])
    if hdr != TEST_COLS:
        raise SystemExit(f"tests.csv header differs from assemble.py: {hdr}")
    new, items, parsed = [], [], set()
    for path, kind, suite in test_sources(c):
        source = "logs/" + path.name
        if not path.is_file():
            items.append(item(f"test_run:{suite or path.name}", "log present", "absent", "NOT_RUN", source=source))
            continue
        parsed.add(source)
        rs = parse_jsonl(path, source) if kind == "jsonl" else (
            parse_unittest(path, source, suite) if kind == "unittest" else parse_synth(path, source, suite))
        new += rs
    kept = [r for r in rows if r[8] not in parsed]
    out = kept + [[_cell(c, r.get(k, "")) for k in TEST_COLS[:-1]] + [""] for r in new]
    lf = latest_flags(out)
    for r, f in zip(out, lf):
        r[9] = f
    data = csv_bytes(TEST_COLS, out)
    safe_write(c, p, data, "tests.csv")
    # check items, one per parsed suite, plus the overall latest state
    by = defaultdict(list)
    for r in out:
        if r[8] in parsed:
            by[(r[0], r[8])].append(r)
    for (suite, source), rs in sorted(by.items()):
        summ = [r for r in rs if r[1] == "RUN_SUMMARY"]
        last = summ[-1] if summ else None
        latest_fail = sorted({r[1] for r in rs if r[9] == "1" and r[6] in FAILS and r[1] != "RUN_SUMMARY"})
        earlier = sum(r[9] == "0" and r[6] in FAILS for r in rs)
        # last run passed but a failure under other params (never re-run) is still latest -> CHECK, not hidden
        status = "FAIL" if not last or last[6] != "PASS" else ("CHECK" if latest_fail else "PASS")
        items.append(item(f"test_run:{suite}", "last run passes; no failure left as latest result", dict(
            summary=last[4] if last else None, runs=len(summ), latest_failing=latest_fail,
            earlier_failure_rows_kept=earlier), status, source=source))
    latest = Counter(r[6] for r in out if r[9] == "1")
    items.append(item("tests_latest_after_supplement", "no FAIL/ERROR among latest results (tests.csv after supplement)",
                      dict(sorted(latest.items())), "FAIL" if any(latest.get(s) for s in FAILS) else "PASS",
                      source="tests.csv"))
    update_checks(c, "tests", items)
    return 0, items


def _cell(c, v):
    return c.envify(fmt(v))


# ----------------------------------------------------------------------------- time
def step_time(c, a):
    p = c.pub / "time.csv"
    hdr, rows = read_rows(p) if p.is_file() else (TIME_COLS, [])
    if hdr != TIME_COLS:
        raise SystemExit(f"time.csv header differs from assemble.py: {hdr}")
    ix = {h: i for i, h in enumerate(hdr)}
    add, items = [], []
    for stage in a.stages:
        src = c.priv / "audit_synth" / stage
        run = jload(src / "run.json")
        if run is None:
            items.append(item("audit_time", "run.json present", "absent", "NOT_RUN", stage))
            continue
        res, env, cn = run.get("resources") or {}, run.get("environment") or {}, run.get("counts") or {}
        add.append(dict(stage=stage, level="stage", phase=PHASE, key="ALL", encode_s=res.get("encode_s"),
                        cpu_s=res.get("compare_s"), wall_s=res.get("wall_s"), gpu_peak_bytes=res.get("gpu_peak_bytes"),
                        gpu_reserved_bytes=res.get("gpu_reserved_bytes"), rss_peak_kb=res.get("rss_peak_kb"),
                        procs=env.get("slots"),
                        note=f"post-seal measurement-only audit (audit_synth_windows.py, run.json {run.get('status')}): "
                        f"{cn.get('bases')} bases, {cn.get('keys')} keys D0-D7 re-rendered and re-encoded "
                        f"(batch {env.get('batch')}, {env.get('dtype')}); UTC {run.get('utc_start')} to "
                        f"{run.get('utc_end')}; encode_s and cpu_s (=compare_s) summed over the bases of the final "
                        f"invocation, {res.get('resumed_bases')} resumed bases not timed; peaks = max over worker "
                        f"processes; separate from predict"))
        files = run.get("files") or {}
        kp = src / "keys.csv.gz"
        if kp.is_file() and sha_file(kp) == files.get("keys.csv.gz"):
            for r in read_dicts(kp):
                add.append(dict(stage=stage, level="key", phase=PHASE, key=r["key"], kind="D", T=r["T"], W=r["W"],
                                encode_s=r["encode_s"], cpu_s=r["compare_s"],
                                note=f"audit {r['variant']} vs {r['d0_key']}; encode_s render+encode, cpu_s compare; "
                                "from keys.csv.gz"))
            per_key = "keys.csv.gz verified"
        else:
            per_key = "keys.csv.gz absent or not as run.json; per-key rows skipped"
        items.append(item("audit_time", "run.json resources in time.csv", dict(
            wall_s=res.get("wall_s"), encode_s=res.get("encode_s"), compare_s=res.get("compare_s"),
            gpu_peak_bytes=res.get("gpu_peak_bytes"), rss_peak_kb=res.get("rss_peak_kb"), per_key=per_key),
            "PASS" if res else "FAIL", stage, f"private audit_synth/{stage}/run.json"))
    done = {i["stage"] for i in items if i["status"] != "NOT_RUN"}
    kept = [r for r in rows if not (r[ix["phase"]] == PHASE and r[ix["stage"]] in done)]
    out = kept + [[_cell(c, r.get(k)) for k in TIME_COLS] for r in add]
    safe_write(c, p, csv_bytes(TIME_COLS, out), "time.csv")
    update_checks(c, "time", items)
    return 0, items


# ----------------------------------------------------------------------------- main
def main(argv=None):
    if not __debug__:
        raise RuntimeError("run without -O")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("all", "audit", "mreceipts", "tests", "time"))
    ap.add_argument("--work", default=None)
    ap.add_argument("--public", default=None)
    ap.add_argument("--stages", default="dev,confirm")
    ap.add_argument("--allow-not-ok", action="store_true", help="publish a verified run whose status is not OK")
    ap.add_argument("--replace", action="store_true", help="replace a different existing public audit copy")
    ap.add_argument("--m-rows", type=int, default=10240)
    a = ap.parse_args(argv)
    a.stages = [s for s in a.stages.split(",") if s]
    if not set(a.stages) <= set(STAGES):
        ap.error("stages: dev and/or confirm only (synthetic)")
    os.umask(0o077)
    c = Ctx(a)
    if not (c.pub / "checks.json").is_file():
        print("WARNING: no checks.json in the public tree (run assemble.py first); a new one is created")
    steps = ("audit", "mreceipts", "tests", "time") if a.step == "all" else (a.step,)
    rc = 0
    for s in steps:
        try:
            r, items = globals()["step_" + s](c, a)
        except PrivacyError as e:
            print("PRIVACY", s, e)
            return 1
        rc |= r
        for i in items:
            obs = json.dumps(i["observed"], ensure_ascii=False, default=str)
            print(f"{i['status']:8s} {s:9s} {i['stage'] or '-':8s} {i['id']}  {c.envify(obs)[:300]}")
    print("SUPPLEMENT", "OK" if rc == 0 else "FAILED", dict(steps=list(steps), stages=a.stages))
    return rc


if __name__ == "__main__":
    sys.exit(main())
