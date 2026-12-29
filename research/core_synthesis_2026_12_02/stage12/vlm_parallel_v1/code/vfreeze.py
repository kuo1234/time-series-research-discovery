"""VLM pre-confirmation freeze (RETURN §1). Source env.sh; use $PY -B.

freeze [--dry-run]  Require completed DEV and no confirm/U. Default: hash every
                    weight, then exclusively create freeze.json and freeze.sha256.
verify [--expect-sha256 HEX]  Rebuild all sections including weight hashes. Keep
                    the original printed SHA separately for independent verification.
DEV, code, tests, prompts, serving receipts, model, software and plan must remain
immutable. Only two record kinds are append-only (frozen prefix re-hashed, growth
reported, never silent): code/*.md (post-freeze deviations go to DECISIONS.md, cf.
PACKAGING.md) and logs/tests_* (new test-log files are reported as added).
Later stages may add outputs outside these inputs. No model, GPU or scoring calls.
"""

import argparse
from collections import Counter, defaultdict
import csv
import getpass
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone

SCHEMA = "vfreeze-v1"
PLAN_COMMIT = "b88c05505bbe33d4280ebe4d16aefd1e1a9433bf"
# git blob SHA-1 of each file at PLAN_COMMIT (git ls-tree), relative to $VPLAN and $TSB_SPEC
PLAN_PINS = {
    "PROMPTS.md": "13c4dd01f97c036d35ca358c1ce80cde285c117a",
    "README.md": "4eec7f868e5554f646206ed1b3ac7a35081f11c1",
    "RETURN.md": "6e81c97b0d4d7cd65d1f813cafa4c9be43199e95",
    "RUN.md": "d9bb317e3818778546bc771a2e836123eb106bcf",
    "SYNTH.md": "1c99ba5a19275e8b1eb1b3b0ab6a58de56ef21fd",
    "protocol.json": "fe2d67e7ef2ee5975e6e4b605e600fb36355a915",
}
SPEC_PINS = {
    "tsb_score.py": "4e988e76abe6bacb81e152ed1ea8925712135e64",
    "upstream.sha256": "4dbf3e8e628c84cb13a98eeaf8bbed81c84eb15f",
    "protocol.json": "61e1f6f00b4d8ef3b1a891a0455e311b310568eb",
    "u_final/RUN.md": "22cb2962e0d03b76eee3cc329397cd237cf3143b",
    "u_final/protocol.json": "47345d39125fc653f832d19a8e85ce86ed6ee4bd",
    "u_final/review/AUDIT.md": "f56457cd74c795202bbbad29eb82c4a66124e4f3",
}
TSB_UPSTREAM = "2d7471eb05d94061bdb5ffbbc38741201124e9e9"
MODEL_REPO = "Qwen/Qwen4-35B-A3B-FP8"
MODEL_REV = "4d35041fcd017a5608bd83bb65388757919d029c"
VLLM_VERSION = "0.1.dev26393+gf247de72b"
IMAGE = "vllm/vllm-openai:qwen4"
IMAGE_ID = "sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2"
OFFLINE_SHA = "75e734bb671c07ce0d1bbd18ea8d4bd7b262ca206e0e8720844ec1bc71daf1f6"
# Original anonymous metadata only; no rows, labels or previous predictions are opened.
U_PATHS = {"roster": "public/tsb_u_detector_v1/roster.csv", "overlap": "public/tsb_u_detector_v1/overlap.csv",
           "inputs_csv": "private/inputs.csv", "old_private_freeze": "private/freeze.json"}
U_PINS = {"roster": "bd136641ae2dc9b955f0b1f2bfac073e85c3b5408712105f09f60d299712cbc0",
          "overlap": "04cce9b79c0156f027beb2e0b910f59cca223f5ab04addfd893d98c7c9c4fce0",
          "inputs_csv": "280519e487d902471c55ebe0f658641ba226f2b0c8d80c69e7519762e36d7156",
          "old_private_freeze": "607111448d0e4b7438b1b405b8f0734781491814bcdf8fa77540c06ad29e3326"}
# This round's already materialized DEV split, before N0 and scoring.
SYNTH_PINS = {"inputs/synth/dev": "55ca756e22a20af679032fa7597168133047bc75b6702733999884e843cf1a0e",
              "private/synth/dev": "7dbe4711d8a2f075a7d466dfdb0f86b0812a075ed712b194220f9b13a64daa83"}
N0_PINS = {
    "mp/tri_validation/driver/predict.py": "5b712575fab326ada928b6a7b0e4ead6cf1feb5e304a239e44e096a2193638a0",
    "mp/tri_validation/driver/scores.py": "8b81d5f9af697f67ac91d1f3a7661e4986642e2d874a12c5b00670ab39cd16ab",
    "mp/signals.py": "103d3517b65e8dbaaf7e8f43217f5d655aee04707d031360077ce6fe0f23000d",
    "encode.py": "8597adbf866ba038b1c2fbc30db9323ee9eca36194232c39a6d1d61b16a032b8",
    "multiscale.py": "7d2b415f94556be9e053877086a39b7d780754c9041c269d907e0036aa4188da",
    "trial.py": "f7b31abfb1f12c9348630408e1e3d9a29c735fb260f3d6842de29832c2b88094",
    "nf.py": "349bf2529d10f1ca07104cb6c31e813683b0039e5187f09607b19de74a19d879",
    "nf_export.py": "409b0dbcc4dd124eedb7c765118aa9a323290571f4dd3b5001678f7e7912596e",
    "NF_EU": "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae",
    "VIT_MODEL": "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba",
}
N0_REUSED = ("mp/tri_validation/driver/predict.py", "mp/tri_validation/driver/scores.py",
             "mp/signals.py", "encode.py", "multiscale.py", "trial.py")     # relative to TRI.parents[2]
NF_FILES = ("nf.py", "nf_export.py")
MODEL_REQUIRED = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json",
                  "preprocessor_config.json", "processor_config.json", "tiktoken.model", "tokenization_qwen4.py",
                  "processing_qwen4.py", "encoding_qwen4.py", "tokenizer-compat/chat_template.jinja",
                  "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/tokenizer.json", "configuration.json",
                  "qwen4_detector.py", "video_preprocessor_config.json", "tokenizer-compat/merges.txt",
                  "tokenizer-compat/vocab.json")
PACKAGES = ("torch", "open_clip_torch", "numpy", "pandas", "scipy", "matplotlib", "pillow")
REQUIRED_CODE = ("gen_synth.py", "n0.py", "propose.py", "render.py", "ask_local.py", "parse.py", "apply.py",
                 "audit.py", "serve.sh", "smoke.py", "call_stage.py", "test_call_stage.py", "test_vpack.py", "vfreeze.py", "vp_common.py", "veval.py", "veval_u.py",
                 "vaggregate.py", "vassemble.py", "vcheck_bundle.py", "vpack.sh", "tsb_score_vlm.py",
                 "tsb_worker_vlm.py", "tsb_protocol_vlm.json", "start_scoring_vlm.sh", "claim_vlm.py", "merge_vlm.py",
                 "test_vfreeze.py", "test_apply.py", "test_gen.py", "test_n0.py", "test_propose.py", "test_ask.py",
                 "test_render.py", "test_veval.py", "test_vp_vm.py", "vp_testlib.py", "DECISIONS.md", "FORMATS.md",
                 "PACKAGING.md", "tsb_vlm.diff")
# macOS copy artefacts: frozen and verified, but listed apart (never treated as source; vassemble skips them)
METADATA_FILE = re.compile(r"(?:prompts/)?(?:\._.*|\.DS_Store)")
PIP_LINE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9.+!_-]*)")
PROMPT_FILES = ("system.txt", "R.txt", "P.txt", "schema_R.json", "schema_P_template.json", "layout.json")
DEV_TREES = ("private/pilot", "inputs/synth/dev", "private/synth/dev", "private/n0/dev", "private/queue/dev",
             "private/render/dev", "private/answers/dev", "private/pred/dev", "private/audit/dev",
             "private/smoke/dev", "private/eval/dev")
SERVE_LOGS = ("logs/serve_args.txt", "logs/vllm_version.json", "logs/structured_check.json")
ROOT_VARS = ("VWORK", "VPLAN", "TSB_SPEC", "UFINAL", "NF_DRIVER", "TRI_PIN", "TRI", "TSB_SRC", "U_PREV",
             "NF_EU", "VIT_MODEL", "PY", "HF_HOME")


class Refuse(Exception):
    """A precondition failed."""


def require(ok, message):
    if not ok:
        raise Refuse(message)


def obj(path):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
        return dict(pairs)
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, strict=True))


def jsonlines(path):
    return [json.loads(ln) for ln in path.read_bytes().splitlines()]



# ------------------------------------------------------------------ hashing
def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p, limit=None):
    h = hashlib.sha256()
    left = limit
    with open(p, "rb") as f:
        while True:
            n = 1 << 22 if left is None else min(1 << 22, left)
            if n == 0:
                break
            blk = f.read(n)
            if not blk:
                break
            h.update(blk)
            if left is not None:
                left -= len(blk)
    if left:
        raise Refuse("short file")
    return h.hexdigest()


def git_blob(p):
    p = Path(p)
    h = hashlib.sha1(b"blob %d\0" % p.stat().st_size)
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def dumps(obj):
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ context (hooks replaced by tests)
class Ctx:
    def __init__(self, env=None):
        env = dict(os.environ if env is None else env)
        self.env = env
        need = ("VWORK", "VPLAN", "TSB_SPEC", "NF_DRIVER", "TRI_PIN", "TRI", "TSB_SRC", "U_PREV", "NF_EU",
                "VIT_MODEL")
        miss = [v for v in need if not env.get(v)]
        if miss:
            raise Refuse("env not loaded: " + ",".join(miss))
        self.W = Path(env["VWORK"])
        self.hf = Path(env.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
        self.roots = []
        for v in ROOT_VARS:
            p = self.hf if v == "HF_HOME" else (Path(env[v]) if env.get(v) else None)
            if p is not None:
                self.roots.append((v, Path(os.path.abspath(p))))
        self.roots.sort(key=lambda t: -len(str(t[1])))

    def p(self, var, rel=""):
        base = self.hf if var == "HF_HOME" else Path(self.env[var])
        return base / rel if rel else base

    # external probes (no GPU, no network)
    def docker_inspect(self):
        out = subprocess.run(["docker", "image", "inspect", "--format", "{{json .}}", IMAGE],
                             capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            raise Refuse("docker image inspect failed")
        d = json.loads(out.stdout)
        return {"id": d["Id"], "repo_digests": sorted(d.get("RepoDigests") or []), "created": d.get("Created")}

    def pip_freeze(self):
        out = subprocess.run([sys.executable, "-B", "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                             timeout=300)
        if out.returncode != 0:
            raise Refuse("pip freeze failed")
        return out.stdout

    def packages(self):
        r = {}
        for n in PACKAGES:
            try:
                r[n] = md.version(n)
            except md.PackageNotFoundError:
                r[n] = None
        return r

    def origins(self):
        """Where each key package is imported from, as a class only (no path): venv, user_site, base, other.
        The venv sees the user site-packages, so a --user upgrade would silently change N0/scoring."""
        import site
        usr = Path(site.getusersitepackages()).resolve() if site.ENABLE_USER_SITE else None
        venv, base = Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()
        out = {}
        for n in PACKAGES:
            try:
                loc = Path(md.distribution(n).locate_file("")).resolve()
            except md.PackageNotFoundError:
                out[n] = None
                continue
            out[n] = ("user_site" if usr and loc.is_relative_to(usr) else "venv" if venv != base and
                      loc.is_relative_to(venv) else "base" if loc.is_relative_to(base) else "other")
        return {"packages": out, "user_site_enabled": bool(usr), "venv": venv != base}

    def git_head(self, repo):
        out = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=60)
        st = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, timeout=300)
        if out.returncode or st.returncode:
            raise Refuse("git failed on TSB_SRC")
        return out.stdout.strip(), len([ln for ln in st.stdout.splitlines() if ln.strip()])

    def python(self):
        return {"version": platform.python_version(), "implementation": platform.python_implementation(),
                "machine": platform.machine(), "system": platform.system()}


# ------------------------------------------------------------------ helpers
def need_file(p, what):
    if Path(p).is_symlink() or not Path(p).is_file():
        raise Refuse("missing " + what)
    return Path(p)


def entry(ctx, p, blob=False):
    p = Path(p)
    e = {"sha256": sha_file(p), "bytes": p.stat().st_size}
    if blob:
        e["git_blob"] = git_blob(p)
    return e


def walk_files(d, *, code=False):
    def unreadable(_):
        raise Refuse("unreadable directory")
    d = Path(d)
    require(d.is_dir() and not d.is_symlink(), "missing or linked input directory")
    out = []
    for root, dirs, files in os.walk(d, onerror=unreadable):
        require(not any((Path(root)/x).is_symlink() for x in dirs), "linked directory")
        for f in files:
            p = need_file(Path(root) / f, "regular input")
            if not code and f == ".index.lock" and p.stat().st_size == 0:
                continue
            out.append(p.relative_to(d).as_posix())
    return sorted(out)


def tree(d, what):
    d = Path(d)
    if not d.is_dir():
        raise Refuse("missing " + what)
    files = walk_files(d)
    if not files:
        raise Refuse("empty " + what)
    bad = [f for f in files if f.endswith((".tmp", ".partial")) or "/.tmp" in f]
    if bad:
        raise Refuse(f"unfinished write in {what}")
    h = hashlib.sha256()
    total = 0
    for f in files:
        p = d / f
        n = p.stat().st_size
        total += n
        h.update(f"{f}\t{sha_file(p)}\t{n}\n".encode())
    return {"files": len(files), "bytes": total, "digest": h.hexdigest()}


def read_keys(p, pattern):
    lines = Path(p).read_text(encoding="ascii").splitlines()
    if not lines or len(set(lines)) != len(lines) or not all(re.fullmatch(pattern, k) for k in lines):
        raise Refuse("bad key list " + Path(p).name)
    return lines


def check_seal(ctx, part, names):
    d = ctx.W / "private" / part / "dev"
    path = d / ("QUEUE_SEAL.json" if part == "queue" else "SEAL.json")
    require(set(walk_files(d)) == names | {path.name}, part + " DEV file set incomplete or unsealed")
    s = obj(path)
    require(s.get("stage") == "dev" and s.get("plan") == PLAN_COMMIT[:8], part + " seal provenance")
    require(datetime.fromisoformat(s["utc"]).tzinfo == timezone.utc, part + " seal UTC")
    prefix = "n0/dev/" if part == "n0" else ""
    # Check exact membership before opening anything named in an untrusted seal.
    require(set(s["files"]) == {prefix + f for f in names}, part + " DEV seal coverage")
    for f in names | {path.name}:
        p = d / f
        require((p.stat().st_mode & 0o777) == 0o400, part + " DEV file not sealed read-only")
        if f != path.name:
            require(sha_file(p) == s["files"][prefix + f], part + " DEV sealed file changed")
    module = {"n0":"n0.py", "queue":"propose.py", "pred":"apply.py"}[part]
    for f in (module, "vp_common.py"):
        h = sha_file(ctx.W / "code" / f)
        require((s["config"]["code"].get("CODE/"+f) if part == "n0" else s["code"].get(f)) == h,
                part + " DEV code changed")
    if part != "n0":
        require(s["tasks"] == ["P", "R"], part + " DEV needs both tasks")
    return s, {"sha256":sha_file(path), "utc":s["utc"], "files":len(names)}


def prompt_blocks(text):
    return re.findall(r"^~~~text\n(.*?)\n~~~$", text, re.S | re.M)


# ------------------------------------------------------------------ sections
def sec_plan(ctx):
    plan = {}
    for rel, pin in PLAN_PINS.items():
        e = entry(ctx, need_file(ctx.p("VPLAN", rel), "plan file " + rel), blob=True)
        if e["git_blob"] != pin:
            raise Refuse(f"plan file {rel} differs from commit {PLAN_COMMIT[:8]}")
        plan["$VPLAN/" + rel] = e
    extra = sorted(set(walk_files(ctx.p("VPLAN"))) - set(PLAN_PINS))
    if extra:
        raise Refuse("unexpected files in $VPLAN")
    spec = {}
    for rel, pin in SPEC_PINS.items():
        e = entry(ctx, need_file(ctx.p("TSB_SPEC", rel), "spec file " + rel), blob=True)
        if e["git_blob"] != pin:
            raise Refuse(f"spec file {rel} differs from commit {PLAN_COMMIT[:8]}")
        spec["$TSB_SPEC/" + rel] = e
    head, dirty = ctx.git_head(ctx.p("TSB_SRC"))
    if head != TSB_UPSTREAM or dirty:
        raise Refuse("TSB_SRC not at the pinned clean upstream")
    return plan, spec, {"commit": head, "tracked_changes": dirty}


def sec_code(ctx):
    code_dir = ctx.W / "code"
    cats = {"code": {}, "tests": {}, "docs": {}, "prompts": {}, "other": {}, "macos_metadata": {}}
    for rel in walk_files(code_dir, code=True):
        p = code_dir / rel
        name = Path(rel).name
        require(re.fullmatch(r"(?:prompts/)?[.A-Za-z0-9_-]+", rel) and not rel.endswith(".pyc"),
                "unexpected code path or bytecode; use -B")
        lab = "$VWORK/code/" + rel
        if rel.endswith((".tmp", ".partial")):
            raise Refuse("unfinished write in code/")
        if METADATA_FILE.fullmatch(rel):
            cats["macos_metadata"][lab] = entry(ctx, p)
        elif rel.startswith("prompts/"):
            cats["prompts"][lab] = entry(ctx, p)
        elif name.startswith("test_") or "testlib" in name:
            cats["tests"][lab] = entry(ctx, p)
        elif name.endswith(".md"):
            cats["docs"][lab] = entry(ctx, p)
        elif name.endswith((".py", ".sh")):
            cats["code"][lab] = entry(ctx, p)
        else:
            cats["other"][lab] = entry(ctx, p)
    return cats


def check_code_complete(ctx, cats):
    found = {k.removeprefix("$VWORK/code/") for c,cat in cats.items() if c != "macos_metadata"
             for k,e in cat.items() if e["bytes"]}
    miss = sorted(set(REQUIRED_CODE) - found)
    require(not miss, "missing or empty code: " + ",".join(miss))


def sec_prompts(ctx, protocol):
    pd = ctx.W / "code" / "prompts"
    for f in PROMPT_FILES:
        if not (pd / f).is_file() or (pd / f).stat().st_size == 0:
            raise Refuse("missing or empty prompt file " + f)
    blocks = prompt_blocks(ctx.p("VPLAN", "PROMPTS.md").read_text(encoding="utf-8"))
    if len(blocks) != 3:
        raise Refuse("PROMPTS.md text blocks not found")
    for f, b in zip(("system.txt", "R.txt", "P.txt"), blocks):
        if (pd / f).read_bytes() != (b + "\n").encode("utf-8"):
            raise Refuse(f"prompt {f} differs from PROMPTS.md")
    sch = protocol["vlm"]["schemas"]
    if json.loads((pd / "schema_R.json").read_bytes()) != sch["R"]:
        raise Refuse("schema_R differs from protocol.json")
    if json.loads((pd / "schema_P_template.json").read_bytes()) != sch["P_template"]:
        raise Refuse("schema_P_template differs from protocol.json")
    lay = json.loads((pd / "layout.json").read_bytes())
    require(lay.get("layout_version") == "vlm1-layout-v1" and lay.get("font") and lay.get("mode") == "RGB"
            and [lay.get("width"),lay.get("height")] == protocol["vlm"]["image_px"], "unlocked DEV layout")
    measured = lay["processor"].get("measured_image_tokens")
    require(isinstance(measured, int) and measured > 0, "missing measured processor token count")
    return {"matches_PROMPTS_md": True, "schemas_match_protocol": True,
            "layout_version": lay["layout_version"], "measured_image_tokens": measured}


def sec_n0(ctx, n0seal):
    tri, pin = ctx.p("TRI").parents[2], ctx.p("TRI_PIN").parents[2]
    out = {}
    for rel in N0_REUSED:
        a = entry(ctx, need_file(tri / rel, "TRI module"))
        b = entry(ctx, need_file(pin / rel, "TRI_PIN module"))
        if a["sha256"] != b["sha256"]:
            raise Refuse("TRI differs from TRI_PIN: " + rel)
        out[rel] = b
    for f in NF_FILES:
        p = need_file(ctx.p("NF_DRIVER", f), "NF_DRIVER " + f)
        out[f] = entry(ctx, p)
    eu = entry(ctx, need_file(ctx.p("NF_EU"), "NF_EU"))
    vit = entry(ctx, need_file(ctx.p("VIT_MODEL"), "VIT_MODEL"))
    out["NF_EU"], out["VIT_MODEL"] = eu, vit
    require({k:e["sha256"] for k,e in out.items()} == N0_PINS, "pinned N0 dependency drift")
    m = re.search(r'^WEIGHTS = "([0-9a-f]{64})"', (ctx.W / "code" / "n0.py").read_text(), re.M)
    if not m or m.group(1) != vit["sha256"]:
        raise Refuse("VIT_MODEL differs from the n0.py weight pin")
    cfg = n0seal.get("config", {})
    if cfg.get("weights_sha256") != vit["sha256"] or \
            cfg.get("evaluator_sha256") != eu["sha256"]:
        raise Refuse("N0 dev seal used other weights/evaluator")
    # Match the loaded pinned modules by their relative suffixes, without opening
    # paths supplied by the seal. The full import list remains in the private seal.
    used = cfg["code"]
    for rel in N0_REUSED + ("nf.py",):
        matches = [h for name,h in used.items() if name.endswith("/"+rel)]
        require(matches and set(matches) == {N0_PINS[rel]}, "DEV N0 loaded source mismatch: " + rel)
    out["loaded_sources_sha256"] = sha_bytes(dumps(used))
    return out


def sec_model(ctx, deep=True):
    man = need_file(ctx.W / "logs/offline_snapshot_full.json", "offline snapshot manifest")
    raw = man.read_bytes()
    require(sha_bytes(raw) == OFFLINE_SHA, "wrong offline snapshot manifest SHA-256")
    m = json.loads(raw)
    mf = m["files"]
    require(m["revision"] == MODEL_REV and m["image"] == IMAGE_ID and m["shards"] == 33 and len(mf) == 51
            and set(MODEL_REQUIRED) <= set(mf), "incomplete offline snapshot manifest")
    base = ctx.p("HF_HOME", "hub/models--" + MODEL_REPO.replace("/", "--"))
    snap = base / "snapshots" / MODEL_REV
    require(snap.is_dir() and not snap.is_symlink(), "pinned model snapshot missing")
    docs = {".gitattributes", "README.md", "README-tokenizer.md", "LICENSE"}
    present = set()
    def unreadable(_):
        raise Refuse("unreadable model snapshot")
    for d, dirs, files in os.walk(snap, onerror=unreadable):
        require(not any((Path(d)/n).is_symlink() for n in dirs), "linked model directory")
        present.update((Path(d)/f).relative_to(snap).as_posix() for f in files)
    require(present - docs == set(mf), "snapshot operational file set mismatch")
    shards = {f for f in mf if f.endswith(".safetensors")}
    require(len(shards) == 33, "weight shard count mismatch")
    for rel, e in mf.items():
        p = snap / rel
        require(p.is_file() and p.stat().st_size == e["bytes"], "model file size mismatch: " + rel)
        if p.is_symlink():
            require(p.resolve().parent == (base / "blobs").resolve(), "invalid snapshot link")
        if rel in shards:
            require(p.resolve().name == e["sha256"], "weight address mismatch")
        if deep or rel not in shards:
            require(sha_file(p) == e["sha256"], "model content mismatch: " + rel)
    require(set(obj(snap / "model.safetensors.index.json")["weight_map"].values()) == shards,
            "model index differs from pinned shards")
    template = "tokenizer-compat/chat_template.jinja"
    return dict(repo=MODEL_REPO, revision=MODEL_REV, offline_manifest_sha256=OFFLINE_SHA,
                files=mf, shards=len(shards), weight_bytes=sum(mf[k]["bytes"] for k in shards),
                chat_template=dict(file=template,sha256=mf[template]["sha256"],override=None))


def sec_serving(ctx):
    img = ctx.docker_inspect()  # metadata only; never starts a container
    require(img["id"] == IMAGE_ID, "serving image id differs from pin")
    ap, vp, sp = [need_file(ctx.W / name, name) for name in SERVE_LOGS]
    args = ap.read_text().splitlines()
    require(len(args) > 7 and args[:3] == [IMAGE_ID, IMAGE, MODEL_REV] and args[4] == "SPEC_DEC=0",
            "invalid DEV serving receipt")
    util, seq, batch = args[3].removeprefix("UTIL="), args[5].removeprefix("MAX_SEQS="), args[6].removeprefix("MAX_BATCHED=")
    require(re.fullmatch(r"0[.]\d+", util) and 0 < float(util) < 1 and seq.isdecimal() and batch.isdecimal()
            and int(seq)>0 and int(batch)>0, "invalid serving limits")
    expected = [IMAGE_ID, IMAGE, MODEL_REV, "UTIL="+util, "SPEC_DEC=0", "MAX_SEQS="+seq, "MAX_BATCHED="+batch,
                MODEL_REPO, "--revision", MODEL_REV, "--served-model-name", "qwen4-35b-a3b-fp8", "--trust-remote-code",
                "--enable-prefix-caching", "--tensor-parallel-size", "1", "--max-model-len", "16384",
                "--disable-flashinfer-autotune", "--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8",
                "--gpu-memory-utilization", util, "--max-num-seqs", seq, "--max-num-batched-tokens", batch,
                "--reasoning-parser", "qwen4", "--limit-mm-per-prompt", '{"image":1}', "--seed", "26011"]
    require(args == expected, "unexpected DEV serving flags or template override")
    require(obj(vp).get("version") == VLLM_VERSION and obj(sp), "missing vLLM version or structured check")
    return dict(image=IMAGE, image_id=IMAGE_ID, image_metadata_sha256=sha_bytes(dumps(img)),
                vllm_version=VLLM_VERSION, serve_args=expected, serve_args_sha256=sha_file(ap),
                vllm_version_sha256=sha_file(vp), structured_check_sha256=sha_file(sp),
                serve_sh_sha256=sha_file(ctx.W / "code/serve.sh"), offline=True, speculative_decoding=False)


def sec_software(ctx):
    raw = ctx.pip_freeze()
    packages = ctx.packages()
    require(raw.strip() and packages and all(packages.values()),
            "missing software dependency (run with $PY -B, not -I: torch/numpy may live in the user site)")
    inv, other = {}, []
    for ln in raw.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        m = PIP_LINE.fullmatch(ln)
        if m:
            inv.setdefault(m.group(1).lower(), set()).add(m.group(2))
        else:
            other.append(ln)   # local paths, VCS or editable installs: digest only (may name private paths)
    inv = {k: (min(v) if len(v) == 1 else sorted(v)) for k, v in sorted(inv.items())}
    return {"python":ctx.python(), "packages":packages, "origins":ctx.origins(),
            "pip_freeze_sha256":sha_bytes(raw.encode()), "pip_inventory":inv,
            "pip_unlisted_lines":len(other), "pip_unlisted_sha256":sha_bytes("\n".join(other).encode())}


def allowed_versions(snap):
    """Version strings published on purpose; only these may look like dotted quads (e.g. 9~V1~d1~V1~d0~V1~d70)."""
    sw = snap.get("software") or {}
    out = set()
    for v in list((sw.get("pip_inventory") or {}).values()) + list((sw.get("packages") or {}).values()):
        out.update(v if isinstance(v, list) else [v])
    return {v for v in out if isinstance(v, str) and re.fullmatch(r"[0-9][A-Za-z0-9.+!_-]*", v)}


def expected_jobs(priv, keys, n0, queue, pred, caps):
    jobs = {(t,i,"main") for t in ("FR","FP") for i in keys[t]}
    counts, main, far_candidates = {}, set(), set()
    audit = priv / "audit/dev"
    summaries = obj(audit / "summary.json")
    for name in ("R", "P", "R_far"):
        t, v = name[0], "far" if name == "R_far" else "main"
        questions = jsonlines(priv / "queue/dev" / (name + ".jsonl"))
        counts[name] = n = len(questions)
        require(n == queue["counts"][name] == pred["counts"][name + "_questions"], "DEV queue counts mismatch")
        ids = set()
        for q in questions:
            k, i = q["key"], q["question_id"]
            require(q["stage"] == "dev" and q["task"] == t and q["variant"] == v and k in keys["T"] and
                    re.fullmatch(f"{t}/{k}/[0-9]+", i) and i not in ids, "bad DEV queue identity")
            require(q["n0_sha256"] == n0["files"][f"n0/dev/{k}.npz"] and
                    q["input_sha256"] == n0["counts"]["inputs"][k], "bad DEV queue input digest")
            ids.add(i)
            jobs.add((t,i,v))
            if name == "R" and q["far_eligible"]:
                far_candidates.add(i)
        if v == "far":
            pick = sorted(far_candidates, key=lambda i:sha_bytes(f"far|{i}|62101".encode()))[:caps["far_max_per_split"]]
            require(ids == set(pick), "incomplete DEV far selection")
            continue
        main.update(ids)
        per_key = Counter(q["key"] for q in questions)
        require(max(per_key.values(), default=0) <= caps["per_file"][t], "DEV per-file budget exceeded")
        # Every DEV series has at least 60 complete tiles and two disjoint references per target.
        if t == "R":
            require(n == caps["dev"]["R"], "incomplete DEV R queue")
        pick = sorted(ids, key=lambda i:sha_bytes(f"audit|{t}|{i}|62101".encode()))[:caps["audit_max_per_task_split"]]
        require((audit / (t + "_qids.txt")).read_text().split() == pick, "incomplete DEV audit selection")
        for alt in ("audit_swap" if t == "R" else "audit_cycle", "audit_repeat"):
            summary = summaries[t + "/" + alt]
            require(summary["n"] == summary["compared"] == len(pick), "incomplete DEV audit")
            jobs.update((t,i,alt) for i in pick)
    pool = rows(priv / "queue/dev/pool.csv")
    require(Counter(r["question_id"] for r in pool if r["sent_planned"] == "1") == Counter(main),
            "DEV queue disagrees with pool")
    compared = rows(audit / "consistency.csv")
    require(Counter((r["task"],r["question_id"],r["kind"]) for r in compared) ==
            Counter(j for j in jobs if j[2].startswith("audit_")), "incomplete DEV consistency table")
    smoke = {("smoke"+t, f"S-{t}-{i:02}") for t in "RP" for i in range(1,10)}
    for report in (obj(priv / "smoke/dev/cases.json"),rows(priv / "smoke/dev/smoke_report.csv")):
        require(Counter((r["task"], r["question_id"]) for r in report if r.get("status") != "not_asked") ==
                Counter(smoke), "incomplete DEV smoke")
    jobs.update((t,i,"smoke") for t,i in smoke)
    return jobs,counts


def check_calls(priv, jobs):
    render, ans = priv / "render/dev", priv / "answers/dev"
    images = {}
    for r in rows(render / "render_index.csv"):
        j = (r["task"], r["question_id"], r["variant"])
        p = priv.parent / r["path"]
        require(j not in images and j in jobs and p.resolve().is_relative_to(render.resolve()) and
                r["stage"] == "dev" and r["layout_version"] == "vlm1-layout-v1" and
                (r["width"],r["height"]) == ("1344","1008") and sha_file(p) == r["image_sha256"],
                "bad DEV render record or image digest")
        images[j] = r["image_sha256"]
    require(set(images) == {j for j in jobs if j[2] != "audit_repeat"}, "incomplete DEV render index")
    tasks = {t for t,_,_ in jobs}
    expected = {t+".jsonl" for t in tasks} | {"runs.jsonl", "answers_index.csv"}
    receipts = {s+".done.json" for s in ("smoke","pilot","main","audits","verify")} | {"call_ledger.json","audit_ledger.json"}
    expected.update(receipts)
    actual = set(walk_files(ans))
    # With zero P proposals no invocation is needed, hence no P attempt file.
    if "P" not in tasks and "P.jsonl" in actual:
        require(not (ans / "P.jsonl").stat().st_size, "unexpected DEV P answers")
        actual.remove("P.jsonl")
    require(actual - {".call_stage.lock"} == expected, "missing, extra or quarantined DEV answer files")
    require(all((ans/f).stat().st_mode & 0o777 == 0o400 for f in receipts), "unsealed DEV call receipt")
    plan = obj(ans / "call_ledger.json")
    prompts = {n:sha_file(priv.parent / "code/prompts" / n) for n in PROMPT_FILES if n != "layout.json"}
    require(plan["stage"] == "dev" and sorted(plan["tasks"]) == ["P","R"] and plan["revision"] == MODEL_REV and
            plan["prompts"] == prompts and plan["queue_sha256"] == sha_file(priv / "queue/dev/QUEUE_SEAL.json") and
            plan["first_T"] == sorted((priv / "pilot/first_T.txt").read_text().split()), "DEV call ledger mismatch")
    require(Counter((r["task"],r["question_id"],r["variant"]) for r in obj(ans / "audit_ledger.json")) ==
            Counter(j for j in images if j[2].startswith("audit_")), "DEV audit ledger mismatch")
    attempts = defaultdict(list)
    usage = Counter()
    settings = None
    for t in tasks:
        for r in jsonlines(ans / (t+".jsonl")):
            j = (r["task"],r["question_id"],r["variant"])
            require(j in jobs and r["task"] == t and r["stage"] == "dev" and r["status"] in
                    ("ok","invalid","abstain_valid","no_http","timeout","other"), "unknown DEV answer")
            req = r["request"]
            image = images[(t,j[1],"main") if j[2] == "audit_repeat" else j]
            require(req["image_sha256"] == image and req["task"] == t and req["question_id"] == j[1] and
                    req["repo"] == MODEL_REPO and req["revision"] == MODEL_REV and req["model"] == "qwen4-35b-a3b-fp8"
                    and req["layout_version"] == "vlm1-layout-v1" and req["prompt_version"] == "vlm1-prompts-v1",
                    "DEV request identity mismatch")
            if settings is None:
                form = req["settings"]["structured"]
                require(form in ("response_format.json_schema.strict","structured_outputs.json","guided_json"),
                        "unknown structured request mode")
                settings = dict(temperature=0,top_p=1,seed=26011,max_tokens=96,enable_thinking=False,n=1,
                                timeout_s=600,structured=form,images=1,history=False)
            require(req["settings"] == settings, "DEV inference settings changed")
            attempts[j].append(r)
            usage[f"{t}|{j[2]}|{r['status']}"] += 1
    index = rows(ans / "answers_index.csv")
    require(Counter((r["task"],r["question_id"],r["variant"]) for r in index) == Counter(jobs)
            and set(attempts) == jobs, "incomplete or duplicate DEV answers")
    for r in index:
        j = (r["task"],r["question_id"],r["variant"])
        flow = attempts[j]
        first, last = flow[0],flow[-1]
        retry = first["http_status"] is None and first["status"] in ("timeout","no_http")
        require([x["attempt"] for x in flow] == ([1,2] if retry else [1]) and
                first["body_sha256"] == last["body_sha256"] and first["cache_key"] == last["cache_key"] == r["cache_key"]
                and last["status"] == r["status"] and last["request"]["image_sha256"] == r["image_sha256"]
                and int(r["attempts"]) == int(r["final_attempt"]) == len(flow), "DEV attempt/index mismatch")
        if j[2] == "audit_repeat":
            require(first["body_sha256"] == attempts[(j[0],j[1],"main")][0]["body_sha256"], "DEV replay changed")
    require(jsonlines(ans / "runs.jsonl"), "missing DEV run summaries")
    # Match call_stage.receipt: SHA of a canonical list of per-flow hashes, sorted
    # by task, variant, question_id. Only the final aggregate goes into the receipt.
    def canon_hash(o):
        return sha_bytes(json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    hashes = [canon_hash(attempts[k]) for k in sorted(jobs,key=lambda j:(j[0],j[2],j[1]))]
    done = obj(ans / "verify.done.json")
    require(done["index_sha256"] == sha_file(ans / "answers_index.csv") and done["attempts_sha256"] == canon_hash(hashes),
            "DEV final call receipt mismatch")
    return dict(usage),settings


def check_eval(priv, seals, keys):
    d = priv / "eval/dev"
    rec = obj(d / "seal_check.json")
    require(rec["stage"] == "dev" and rec["n0_verified"] is True and rec["seal_sha256"] == seals["pred"]["sha256"]
            and all(rec[k+"_seal_sha256"] == seals[k]["sha256"] for k in ("n0","queue")), "stale VE seal check")
    side = {str(p.relative_to(priv)):sha_file(p) for name in ("queue/dev","answers/dev")
            for p in (priv/name).rglob("*") if p.is_file()}
    require(side == {k:v["sha256"] for k,v in rec["side_files"].items()}, "DEV side files changed after VE check")
    require(sha_file(d / "ksel.json") == (d / "ksel.sha256").read_text().strip(), "matched K digest mismatch")
    synth, fixed, agg = [obj(d / name) for name in ("synth_done.json","fixed_done.json","agg.json")]
    require(all(r["stage"] == "dev" for r in (synth,fixed,agg)) and agg["exploratory"] is True and
            all(agg[t]["status"] for t in "RP"), "incomplete DEV aggregation")
    require(synth["keys"] == len(keys["T"]) and synth["errors"] == 0 and not rows(d / "errors.csv") and
            synth["official_rows"] > 0 and (d / "official.csv.gz").stat().st_size and
            Counter(r["key"] for r in rows(d / "series_info.csv")) == Counter(keys["T"]), "incomplete DEV scoring")
    tech = {(r["task"],r["denominator"]) for r in rows(d / "tech.csv")}
    for t,n in (("R",32),("P",16)):
        require(fixed[t]["questions"] == len(keys["F"+t]) and fixed[t]["pairs"] == n and
                {(t,"fixed"),(t,"full_sequence")} <= tech, "incomplete DEV fixed or technical evaluation")


def sec_dev(ctx, protocol):
    W, priv = ctx.W, ctx.W / "private"
    ind = W / "inputs/synth/dev"
    trees = {d:tree(W / d, "DEV " + d) for d in DEV_TREES}
    require(all(trees[d]["digest"] == h for d,h in SYNTH_PINS.items()), "original DEV split changed")
    keys, summary = {}, {}
    for t,n in (("T",128),("FR",72),("FP",44)):
        p = ind / f"keys_{t}.txt"
        keys[t] = read_keys(p, t+r"-dev-[0-9a-f]{8}")
        require(len(keys[t]) == n, "incomplete DEV split")
        summary[t],summary[f"keys_{t}_sha256"] = n,sha_file(p)
        pilot = priv / "pilot" / f"first_{t}.txt"
        subset = pilot.read_text().split()
        require(len(set(subset)) == len(subset) == {"T":32,"FR":24,"FP":20}[t] and set(subset) <= set(keys[t]),
                "invalid DEV pilot roster")
        summary[f"first_{t}_sha256"] = sha_file(pilot)
    gp = priv / "synth/dev/generator.json"
    gen = obj(gp)
    dd = gen["cross_split_dedup"]
    require(gen["generator_sha256"] == sha_file(W / "code/gen_synth.py") and gen["split"] == "dev"
            and gen["root"] == protocol["synthetic"]["dev"]["root"] and gen["self_checks"] == "passed"
            and dd["ok"] is True and dd["n_shared"] == 0 and dd["other_split"] == "confirm"
            and dd["other_built_in_memory_only"] is True, "DEV generator or dedup mismatch")
    npz = {k+".npz" for k in keys["T"]}
    seals = {}
    n0,seals["n0"] = check_seal(ctx,"n0",npz)
    queue,seals["queue"] = check_seal(ctx,"queue",{"R.jsonl","R_far.jsonl","P.jsonl","pool.csv"})
    pred,seals["pred"] = check_seal(ctx,"pred",npz | {"far/"+n for n in npz} |
                                  {"actions_R.csv","actions_P.csv","flips.csv","veto.csv"})
    cfg = n0["config"]
    settings = dict(window=240,stride=60,batch_size=16,dtype="float32",tf32=False,autocast=False)
    require(all(cfg[k] == v for k,v in settings.items()) and cfg["listing"]["keys_T_sha256"] == summary["keys_T_sha256"]
            and set(n0["counts"]["inputs"]) == set(keys["T"]) and cfg["n_jobs"] == 128 and
            all(s["counts"]["keys"] == 128 for s in (n0,queue,pred)), "DEV N0 config or counts mismatch")
    require(queue["n0_seal_sha256"] == pred["n0_seal_sha256"] == seals["n0"]["sha256"] and
            pred["queue_seal_sha256"] == seals["queue"]["sha256"] and pred["lam"] == protocol["R"]["lambda"] and
            pred["ramp"] == protocol["R"]["ramp_samples"] and
            pred["answers_index_sha256"] == sha_file(priv / "answers/dev/answers_index.csv"), "broken DEV seal chain")
    stamps = [datetime.fromisoformat(x) for x in [gen["first_read_utc"]]+[s["utc"] for s in seals.values()]]
    require(stamps == sorted(stamps) and stamps[-1] <= datetime.now(timezone.utc), "DEV seal order mismatch")
    jobs,counts = expected_jobs(priv,keys,n0,queue,pred,budgets(protocol))
    usage,request = check_calls(priv,jobs)
    check_eval(priv,seals,keys)
    metadata = {k:gen[k] for k in ("version","generator_sha256","root","first_read_utc")}
    metadata["generator_json_sha256"] = sha_file(gp)
    return dict(keys=summary,generator=metadata,seals=seals,n0_settings=settings,queue_counts=counts,
                answers_index_sha256=pred["answers_index_sha256"],answer_attempts=usage,request_settings=request,
                trees=trees),gen


def budgets(protocol):
    sy, ev = protocol["synthetic"], protocol["evaluation"]
    rmax, pmax = protocol["R"]["main_max_per_file"], protocol["P"]["main_max_per_file"]
    nv = len(sy["variants"])
    out = {"source": "protocol.json + RETURN.md section 1",
           "per_file": {"R": rmax, "P": pmax},
           "dev": {"R": sy["dev"]["families"] * sy["dev"]["bases_per_family"] * nv * rmax,
                   "P": sy["dev"]["families"] * sy["dev"]["bases_per_family"] * nv * pmax},
           "confirm": {"R": sy["confirm"]["families"] * sy["confirm"]["bases_per_family"] * nv * rmax,
                       "P": sy["confirm"]["families"] * sy["confirm"]["bases_per_family"] * nv * pmax},
           "U350": {"R": ev["U350"]["R_max"], "P": ev["U350"]["P_max"]},
           "fixed_main": {"dev":{"R":64,"P":32},"confirm":{"R":256,"P":128}},
           "audit_extra_per_selected_question": 2, "U_diagnostic_reasks": 0, "V_extra_calls": 0,
           "far_max_per_split": sy["far_max_per_split"],
           "audit_max_per_task_split": sy["audit_max_per_task_split"],
           "smoke_and_pollution_cap_per_task_dev": sy["smoke_and_pollution_cap_per_task_dev"],
           "retries_if_no_http_response": protocol["vlm"]["retries_if_no_http_response"],
           "timeout_seconds": protocol["vlm"]["timeout_seconds"], "max_tokens": protocol["vlm"]["max_tokens"],
           "max_technical_failure_rate": protocol["vlm"]["max_technical_failure_rate"]}
    lit = {"dev": {"R": 1024, "P": 512}, "confirm": {"R": 4096, "P": 2048}, "U350": {"R": 2800, "P": 1400}}
    for k, v in lit.items():
        if out[k] != v:
            raise Refuse("budget derivation differs from RETURN.md section 1")
    if ev["U350"]["files"] * rmax != 2800 or ev["U350"]["files"] * pmax != 1400:
        raise Refuse("U budget differs from per-file caps")
    return out


def sec_u(ctx, protocol):
    out = {k:entry(ctx,need_file(ctx.p("U_PREV",rel),"U metadata "+k)) for k,rel in U_PATHS.items()}
    require({k:e["sha256"] for k,e in out.items()} == U_PINS, "previous U metadata digest mismatch")
    ev = protocol["evaluation"]
    out["counts"] = dict(U350_files=ev["U350"]["files"],U350_datasets=ev["U350"]["datasets"],
                         U279_files=ev["U279"]["files"],U279_datasets=ev["U279"]["datasets"],
                         excluded=ev["U350"]["files"]-ev["U279"]["files"], U281_restore=ev["U281"]["restore"])
    out["counts_source"] = "protocol.json"
    return out


def later_stages(ctx):
    W = ctx.W
    def unreadable(_):
        raise Refuse("cannot inspect stage directory")
    pattern = re.compile(r"(^|[_.-])(confirm|u|u350|u279|u281)([_.-]|$)", re.I)
    for root,dirs,files in os.walk(W, onerror=unreadable):
        if Path(root) == W and "code" in dirs:
            dirs.remove("code")
        for name in dirs + files:
            if (pattern.search(name) or name in ("decision.json","release.json") or name.endswith(".zip")
                    or (Path(root) / name).is_symlink()):
                raise Refuse("confirm/U, release, package or linked path present before freeze")


def snapshot(ctx, deep):
    protocol = json.loads(need_file(ctx.p("VPLAN", "protocol.json"), "protocol.json").read_bytes())
    plan, spec, upstream = sec_plan(ctx)
    cats = sec_code(ctx)
    check_code_complete(ctx, cats)
    prompt_check = sec_prompts(ctx, protocol)
    dev, gen = sec_dev(ctx, protocol)
    n0s = json.loads((ctx.W / "private/n0/dev/SEAL.json").read_bytes())
    tests_logs = {p.name:entry(ctx,need_file(p,"test report")) for p in (ctx.W / "logs").glob("tests_*")
                  if p.suffix in (".jsonl",".csv")}
    require(tests_logs and all(x["bytes"] for x in tests_logs.values()), "missing or empty test reports")
    code_sha = {k.removeprefix("$VWORK/code/"):e["sha256"] for c,cat in cats.items() if c != "macos_metadata"
                for k,e in cat.items()}
    u = sec_u(ctx, protocol)
    dec = cats["docs"]["$VWORK/code/DECISIONS.md"]
    dec_lines = (ctx.W / "code/DECISIONS.md").read_bytes().decode("utf-8").splitlines()
    tags = Counter(m.group(1) for ln in dec_lines for m in [re.match(r"\d{4}-\d\d-\d\d \[(\w+)\]", ln)] if m)
    fixed = budgets(protocol)["fixed_main"]["dev"]
    snap = {
        "schema": SCHEMA, "id": protocol["id"], "stage": "pre_confirm", "pr": protocol["pr"],
        "plan_commit": PLAN_COMMIT, "protocol_sha256": plan["$VPLAN/protocol.json"]["sha256"],
        "plan": plan, "spec": spec, "tsb_upstream": upstream,
        "code": cats["code"], "tests": cats["tests"], "prompts": cats["prompts"], "other_code_files": cats["other"],
        "macos_metadata": cats["macos_metadata"],
        "docs": cats["docs"], "code_sha256": code_sha, "test_logs": tests_logs, "prompt_check": prompt_check,
        "n0_sources": sec_n0(ctx, n0s), "model": sec_model(ctx, deep), "serving": sec_serving(ctx),
        "env_sha256": sha_file(need_file(ctx.W / "env.sh", "env.sh")), "software": sec_software(ctx), "budgets": budgets(protocol), "dev": dev,
        "dev_seal_utc": {k: v["utc"] for k, v in dev["seals"].items()},
        "u": u, "overlap": {"frozen_list":71, "sha256":u["overlap"]["sha256"],
                            "constant_run_only":protocol["evaluation"]["U281"]["restore"]},
        "baseline":protocol["baseline"], "splits":protocol["synthetic"],
        "rules":{k:protocol[k] for k in ("R","V","P","selection_salt","evaluation")},
        "exposure": {
            "u_previous_round": "U350/U279 data, N0 and earlier methods were scored in previous rounds "
                                "(protocol evaluation.previously_exposed=true); this round reads only the "
                                "hashes of the anonymous roster, exclusion list, inputs.csv and previous freeze",
            "u_this_round_before_freeze": "metadata hashes only; no U stage at freeze",
            "u_n0_source": "U uses the previous round's stored same-version N0 A read-only (pinned scores.read); "
                           "not opened before freeze",
            "previous_vlm_round": "the same local Qwen snapshot answered 198 questions whose candidates were built "
                                  "from injection positions in an earlier round (PR #123); those questions, prompts "
                                  "and rosters are not reused; this model has not been run on U",
            "previous_u_review": "the plan cites the u_final review of U350 (fixed N2, one point per segment); "
                                 "N2 single-pick is not reopened",
            "dev": {"split": "dev", "root": protocol["synthetic"]["dev"]["root"],
                    "first_read_utc": dev["generator"]["first_read_utc"],
                    "seen": "inputs, truth, N0, queue, renders, answers, predictions, DEV evaluation",
                    "fixed_controls": {"FR": dev["keys"]["FR"] - fixed["R"], "FP": dev["keys"]["FP"] - fixed["P"]},
                    "smoke_attempts": {t: sum(n for k,n in dev["answer_attempts"].items() if k.startswith("smoke"+t+"|"))
                                    for t in "RP"}},
            "confirm": {"root": protocol["synthetic"]["confirm"]["root"], "written_to_VWORK": False,
                        "generator_code_sha256": sha_file(ctx.W / "code/gen_synth.py"),
                        "cross_split_dedup": {"ok": True, "n_shared": 0},
                        "temporary_generation": "only in-memory dedup and test temp dirs (structure/dedup "
                                                "checks, values not printed)"},
            "clip_this_round_results_used": False,
            "clip_code_copied": "only the CLIP line's frozen N0 predict path (into n0.py); no CLIP outputs read",
        },
        "deviations": {"file": "$VWORK/code/DECISIONS.md", "sha256": dec["sha256"], "bytes": dec["bytes"],
                       "dated_lines": sum(tags.values()), "by_agent": dict(sorted(tags.items())),
                       "rule": "plan ambiguities resolved before freeze; any later line is a post-freeze "
                               "deviation appended after this frozen prefix"},
    }
    return snap


def privacy_check(ctx, blob, versions=()):
    text = blob.decode("utf-8")
    # Published package versions may be dotted quads; blank exactly those JSON strings before the address scan.
    scan = text
    for v in sorted(versions, key=len, reverse=True):
        scan = scan.replace(json.dumps(v), '""')
    bad = ["/" + n + "/" for n in ("home", "Users", "private", "tmp", "root", "var", "mnt")]
    for pat in (r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",):
        if re.search(pat, scan):
            raise Refuse("freeze.json would contain a private path or address")
    bad += [r"[\w.+-]+@[\w-]+\.[\w.]+", r"://"]
    names = {str(Path.home())}
    for v, r in ctx.roots:
        names.add(str(r))
    for v in ROOT_VARS:
        if ctx.env.get(v):
            names.add(str(ctx.env[v]))
    for n in names:
        if len(n) > 1 and n in text:
            raise Refuse("freeze.json would contain a private path")
    for pat in bad:
        if re.search(pat, text):
            raise Refuse("freeze.json would contain a private path or address")
    ids = {getpass.getuser(), socket.gethostname(), socket.gethostname().split(".")[0]}
    for n in ids:
        if n and len(n) >= 3 and re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text):
            raise Refuse("freeze.json would contain an account or host name")


def out_paths(ctx):
    return ctx.W / "public" / "freeze.json", ctx.W / "private" / "freeze.sha256"


def write_once(path, data, mode):
    with path.open("xb") as f:
        os.fchmod(f.fileno(), mode)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def freeze(ctx, reason="DEV complete", dry_run=False):
    fj,fs = out_paths(ctx)
    def preflight():
        for p in (fj,fs):
            require(p.parent.is_dir() and not p.parent.is_symlink() and not os.path.lexists(p),
                    "missing output directory or freeze already exists (create-once)")
        later_stages(ctx)
    preflight()
    require(reason and reason.strip(), "empty reason")
    privacy_check(ctx, reason.encode())
    try:
        snap = snapshot(ctx, deep=not dry_run)
        # Weights can take minutes. Re-check mutable inputs before publication.
        if not dry_run:
            require(dumps(snapshot(ctx, deep=False)) == dumps(snap), "inputs changed during freeze")
    except Refuse:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, csv.Error) as e:
        raise Refuse("incomplete or malformed freeze inputs: " + type(e).__name__) from None
    snap["freeze_utc"] = utc()
    # Free-form comments are private. Only their digest enters the public receipt.
    snap["reason_sha256"] = sha_bytes(reason.strip().encode())
    blob = dumps(snap)
    privacy_check(ctx, blob, allowed_versions(snap))
    preflight()
    warn = []
    if snap["macos_metadata"]:
        warn.append(f"{len(snap['macos_metadata'])} macOS metadata files in code/ (frozen apart, not source)")
    user = sorted(k for k,v in snap["software"]["origins"]["packages"].items() if v == "user_site")
    if user:
        warn.append("imported from the user site-packages, outside the venv: " + ",".join(user))
    if dry_run:
        return {"status":"DRY_RUN_OK (nothing written; weight addresses checked without rehashing)",
                "would_be_bytes":len(blob),"dev_seal_utc":snap["dev_seal_utc"],"warnings":warn}
    digest = sha_bytes(blob)
    # A private orphan after an I/O failure blocks retries; never replace an existing output.
    write_once(fs, f"{digest}  freeze.json\n".encode(), 0o400)
    later_stages(ctx)
    write_once(fj, blob, 0o444)
    return {"status":"FROZEN","freeze_sha256":digest,"freeze_utc":snap["freeze_utc"],
            "dev_seal_utc":snap["dev_seal_utc"],"code_files":len(snap["code"]),"tests":len(snap["tests"]),
            "warnings":warn}


def accept_appends(ctx, old, cur):
    """Append-only records (code/*.md, logs/tests_*): an entry may only grow and its frozen prefix must be
    byte-identical. Accepted growth puts the frozen entry back into `cur`, so the receipt still matches, and
    is reported. A shrink, an in-place edit or a new code/*.md file remains a difference and fails."""
    grown = []

    def prefix_ok(path, o, e):
        return isinstance(o, dict) and e["bytes"] > o["bytes"] and sha_file(path, limit=o["bytes"]) == o["sha256"]
    for lab, e in list(cur["docs"].items()):
        o = old.get("docs", {}).get(lab)
        name = lab.removeprefix("$VWORK/code/")
        if o is not None and e != o and prefix_ok(ctx.W / "code" / name, o, e):
            cur["docs"][lab] = o
            cur["code_sha256"][name] = o["sha256"]
            if name == "DECISIONS.md":
                cur["deviations"] = old.get("deviations")
            grown.append({"file": lab, "frozen_bytes": o["bytes"], "bytes": e["bytes"]})
    for name, e in list(cur["test_logs"].items()):
        o = old.get("test_logs", {}).get(name)
        if o is None:
            del cur["test_logs"][name]
            grown.append({"file": "logs/" + name, "frozen_bytes": None, "bytes": e["bytes"]})
        elif e != o and prefix_ok(ctx.W / "logs" / name, o, e):
            cur["test_logs"][name] = o
            grown.append({"file": "logs/" + name, "frozen_bytes": o["bytes"], "bytes": e["bytes"]})
    return grown


def verify(ctx, deep=True, expected=None):
    try:
        fj,fs = out_paths(ctx)
        for p,mode in ((fj,0o444),(fs,0o400)):
            require(not p.parent.is_symlink() and need_file(p,"freeze receipt").stat().st_mode & 0o777 == mode,
                    "freeze mode or link changed")
        blob = fj.read_bytes()
        digest = sha_bytes(blob)
        require(fs.read_bytes() == f"{digest}  freeze.json\n".encode(), "private/public digest mismatch")
        require(expected is None or expected == digest, "external freeze SHA-256 mismatch")
        old = json.loads(blob)
        privacy_check(ctx, blob, allowed_versions(old))
        require(old["schema"] == SCHEMA and re.fullmatch("[0-9a-f]{64}",old["reason_sha256"]), "invalid receipt")
        t = datetime.fromisoformat(old["freeze_utc"])
        require(t.tzinfo == timezone.utc and t <= datetime.now(timezone.utc), "invalid freeze time")
        current = snapshot(ctx, deep=True)  # verify is always full, including equal-size shard changes
        require(datetime.fromisoformat(current["dev_seal_utc"]["pred"]).replace(microsecond=0) <= t,
                "prediction seal after freeze")
        current.update(freeze_utc=old["freeze_utc"],reason_sha256=old["reason_sha256"])
        grown = accept_appends(ctx, old, current)
        require(dumps(current) == blob, "frozen inputs changed: " + ",".join(k for k in current if current[k]!=old.get(k)))
        require(fj.read_bytes() == blob and fs.read_bytes() == f"{digest}  freeze.json\n".encode(),
                "receipt changed during verification")
        return {"status":"PASS","drift":[],"freeze_sha256":digest,"appended_after_freeze":grown}
    except Exception as e:
        return {"status":"FAIL","drift":[str(e) if isinstance(e,Refuse) else type(e).__name__]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--reason", default="DEV complete", help="only a SHA-256 digest is published")
    f.add_argument("--dry-run", action="store_true", help="check without writing or rehashing weight shards")
    v = sub.add_parser("verify")
    v.add_argument("--deep", action="store_true", help="compatibility flag; verification always rehashes all weights")
    v.add_argument("--expect-sha256", help="check against an independently saved original digest")
    a = ap.parse_args(argv)
    try:
        ctx = Ctx()
        require(Path(__file__).resolve() == (ctx.W / "code/vfreeze.py").resolve(), "use the VWORK verifier")
        require(ctx.env.get("PY") and os.path.samefile(sys.executable, ctx.env["PY"]), "run with PY")
        require(ctx.hf == Path.home()/".cache/huggingface", "HF_HOME differs from serving mount")
        result = freeze(ctx,a.reason,a.dry_run) if a.cmd == "freeze" else verify(ctx,expected=a.expect_sha256)
        print(json.dumps(result, sort_keys=True))
        return int(result["status"] == "FAIL")
    except Exception as e:
        print(json.dumps({"status":"REFUSED","reason":str(e) if isinstance(e,Refuse) else type(e).__name__}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
