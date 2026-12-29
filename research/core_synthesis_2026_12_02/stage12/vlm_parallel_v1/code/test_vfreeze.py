"""Tests for vfreeze.py on synthetic fixtures in a temp dir (agent VF).

    set -a; . $VWORK/env.sh; set +a
    $PY -B $VWORK/code/test_vfreeze.py          # needs only $VPLAN (plan files are copied into the fixture)

No GPU, no docker, no pip, no git, no model, no real $VWORK/$U_PREV/HF access: every external probe is a hook.
The answers index and the final call receipt are built by the producers' own parse.write_index and
call_stage.receipt (imported read-only from this code dir) so a contract drift shows up here.
Prints PASS/FAIL per case; exit 1 on any failure. Writes nothing outside its temp dir (set TMPDIR).
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vfreeze as vf  # noqa: E402

FAILS = []
IMG = "sha256:b20a53a612d55298b1c4fe27af64c9e41216928120adce6166129fbd0cfb56a2"


def record(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"), flush=True)
    if not ok:
        FAILS.append(name)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def gblob(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def w(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        os.chmod(p, 0o644)
    p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return p


def jdump(o):
    return json.dumps(o, sort_keys=True) + "\n"


def table(path, rows):
    with w(path, "").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return sha(path.read_bytes())


def sealed(path, **fields):
    w(path, jdump(dict(stage="dev", plan="b88c0550", **fields)))
    for f in path.parent.rglob("*"):
        if f.is_file():
            f.chmod(0o400)
    return digest(path)


def dev_run(W, kT, kR, kP):
    c = W / "code"
    priv = W / "private"
    n0, q, a, render, pred, audit, smoke, ev = [priv / d / "dev" for d in
        ("n0", "queue", "answers", "render", "pred", "audit", "smoke", "eval")]
    files = {f"n0/dev/{k}.npz": digest(w(n0 / (k + ".npz"), "n0" + k)) for k in kT}
    cfg = dict(weights_sha256=sha(b"weights"), evaluator_sha256=sha(b"eu"), n_jobs=len(kT),
               listing={"keys_T_sha256": digest(W / "inputs/synth/dev/keys_T.txt")},
               window=240, stride=60, batch_size=16, dtype="float32", tf32=False, autocast=False,
               code={"CODE/" + n: digest(c / n) for n in ("n0.py", "vp_common.py")})
    cfg["code"].update({"TRI/"+n:sha(f"# {n}\n".encode()) for n in vf.N0_REUSED})
    cfg["code"]["NF/nf.py"] = sha(b"# nf.py\n")
    ns = sealed(n0 / "SEAL.json", utc="2026-01-02T01:00:00.250000+00:00", files=files, config=cfg,
                counts=dict(keys=len(kT), inputs={k:sha(k.encode()) for k in kT}))
    queues = {"R": [f"R/{k}/{j}" for k in kT for j in range(8)], "P": [f"P/{k}/1" for k in kT[:2]]}
    queues["R_far"] = sorted(queues["R"], key=lambda i:sha(f"far|{i}|62101".encode()))[:64]
    for t, ids in queues.items():
        w(q / (t + ".jsonl"), "".join(jdump(dict(question_id=i, task=t[0], key=i.split("/")[1], stage="dev",
            far_eligible=True, n0_sha256=files["n0/dev/" + i.split("/")[1] + ".npz"], input_sha256=sha(i.split("/")[1].encode()),
            variant="far" if t == "R_far" else "main")) for i in ids))
    table(q / "pool.csv", [dict(question_id=i, sent_planned=1) for i in queues["R"] + queues["P"]])
    qs = sealed(q / "QUEUE_SEAL.json", utc="2026-01-02T02:00:00.250000+00:00", n0_seal_sha256=ns,
                tasks=["P", "R"], files={f.name:digest(f) for f in q.iterdir()},
                counts=dict(keys=len(kT), **{t:len(ids) for t,ids in queues.items()}),
                code={n:digest(c / n) for n in ("vp_common.py", "propose.py")})
    jobs = [(t, i, "main") for t, ids in dict(R=queues["R"], P=queues["P"], FR=kR, FP=kP).items() for i in ids]
    jobs.extend(("R", i, "far") for i in queues["R_far"])
    summaries, reports = {}, []
    for t, alt in (("R", "audit_swap"), ("P", "audit_cycle")):
        pick = sorted(queues[t], key=lambda i:sha(f"audit|{t}|{i}|62101".encode()))[:16]
        w(audit / f"{t}_qids.txt", "".join(i+"\n" for i in pick))
        for v in (alt, "audit_repeat"):
            jobs.extend((t,i,v) for i in pick)
            summaries[t+"/"+v] = dict(n=len(pick), compared=len(pick))
        for j in range(1,10):
            i = f"S-{t}-{j:02}"
            jobs.append(("smoke"+t,i,"smoke"))
            reports.append(dict(task="smoke"+t, question_id=i, status="ok"))
    w(audit / "summary.json", jdump(summaries))
    table(audit / "consistency.csv", [dict(task=t,question_id=i,kind=v) for t,i,v in jobs if v.startswith("audit")])
    w(smoke / "cases.json", jdump(reports))
    table(smoke / "smoke_report.csv", reports)
    images, logs = [], {}
    retry = ("FR", kR[0], "main")      # one no-HTTP first attempt followed by the single identical retry
    for t,i,v in jobs:
        png = i + ("main" if v == "audit_repeat" else v)
        h = sha(png.encode())
        if v != "audit_repeat":
            path = w(render / t / (png.replace("/", "__") + ".png"), png)
            images.append(dict(task=t,question_id=i,variant=v,path=str(path.relative_to(W)),image_sha256=h,
                               stage="dev",width=1344,height=1008,layout_version="vlm1-layout-v1"))
        ck = sha((i+v).encode())
        req = dict(task=t,question_id=i,image_sha256=h,repo=vf.MODEL_REPO,revision=vf.MODEL_REV,id_map={},ids=[],
                   model="qwen4-35b-a3b-fp8",layout_version="vlm1-layout-v1",prompt_version="vlm1-prompts-v1",
                   settings=dict(temperature=0,top_p=1,seed=26011,max_tokens=96,enable_thinking=False,n=1,
                                 timeout_s=600,structured="response_format.json_schema.strict",images=1,history=False))
        parsed = ({"b1":"match","b2":"match","extra":"no"} if t in ("R","FR","smokeR")
                  else {"choice":"none","recovery":"no"})
        common = dict(task=t,question_id=i,variant=v,cache_key=ck,stage="dev",request=req,body_sha256=h,detail="")
        flow = [dict(common,attempt=1,status="ok",http_status=200,parsed=parsed,raw_text="NEVER_PUBLISH",
                     latency_s=1.5)]
        if (t,i,v) == retry:
            flow = [dict(common,attempt=1,status="no_http",http_status=None,parsed=None,raw_text=None,latency_s=0.0),
                    dict(flow[0],attempt=2)]
        logs.setdefault(t,[]).extend(jdump(r) for r in flow)
    for t,lines in logs.items():
        w(a / (t+".jsonl"), "".join(lines))
    w(a / "runs.jsonl",jdump(dict(stage="dev",attempts=len(jobs))))
    for t,ks,n in (("T",kT,32),("FR",kR,24),("FP",kP,20)):
        w(priv / "pilot" / f"first_{t}.txt", "\n".join(ks[:n])+"\n")
    table(render / "render_index.csv",images)
    # the producers' own code builds the index and the final receipt (contract check, not a hand-made copy)
    import parse
    import call_stage
    parse.write_index("dev", W)
    w(a / ".call_stage.lock", "")
    prompts = {n:digest(c / "prompts" / n) for n in vf.PROMPT_FILES if n != "layout.json"}
    w(a / "call_ledger.json",jdump(dict(stage="dev", queue_sha256=qs,prompts=prompts, revision=vf.MODEL_REV,
                                       first_T=sorted(kT[:32]),tasks=["R","P"])))
    w(a / "audit_ledger.json",jdump([r for r in images if r["variant"].startswith("audit_")]))
    for name in ("pilot","main","smoke","audits"):
        w(a / (name+".done.json"),jdump(dict(attempts_sha256=sha(name.encode()))))
    flows = {}
    for t in logs:
        for r in parse.load_jsonl(a / (t+".jsonl")):
            flows.setdefault((r["task"],r["variant"],r["question_id"]),[]).append(r)
    call_stage.receipt(a, "verify", set(flows), flows, create=True)
    for f in a.glob("*.json"):
        f.chmod(0o400)
    for k in kT:
        for d in (pred, pred / "far"):
            w(d / (k+".npz"), "pred"+k)
    for f in ("actions_R.csv","actions_P.csv","veto.csv","flips.csv"):
        w(pred / f, "header\n")
    ps = sealed(pred / "SEAL.json", utc="2026-01-02T03:00:00.250000+00:00", tasks=["P","R"],lam=0.5,ramp=8,
                files={str(f.relative_to(pred)):digest(f) for f in pred.rglob("*") if f.is_file()},
                n0_seal_sha256=ns,queue_seal_sha256=qs,answers_index_sha256=digest(a / "answers_index.csv"),
                code={n:digest(c / n) for n in ("vp_common.py","apply.py")}, counts=dict(keys=len(kT),
                       **{t+"_questions":len(ids) for t,ids in queues.items()}))
    side = {str(f.relative_to(priv)):dict(sha256=digest(f)) for d in (q,a) for f in d.iterdir()}
    w(ev / "seal_check.json", jdump(dict(stage="dev",n0_verified=True,n0_seal_sha256=ns,queue_seal_sha256=qs,seal_sha256=ps,side_files=side)))
    w(ev / "ksel.sha256",digest(w(ev / "ksel.json","{}"))+"\n")
    w(ev / "fixed_done.json",jdump(dict(stage="dev",R=dict(questions=72,pairs=32),P=dict(questions=44,pairs=16))))
    w(ev / "synth_done.json",jdump(dict(stage="dev",keys=128,errors=0,official_rows=500)))
    w(ev / "agg.json",jdump(dict(stage="dev",exploratory=True,R=dict(status="STOP_R"),P=dict(status="STOP_P"))))
    w(ev / "tech.csv","task,denominator\nR,fixed\nP,fixed\nR,full_sequence\nP,full_sequence\n")
    w(ev / "errors.csv","stage,key,step,detail\n")
    table(ev / "series_info.csv",[dict(key=k) for k in kT])
    w(ev / "official.csv.gz",b"placeholder")


# ------------------------------------------------------------------ fixture
def build(tmp):
    tmp = Path(tmp)
    W = tmp / "vwork"
    env = {"VWORK": str(W), "VPLAN": str(tmp / "plan"), "TSB_SPEC": str(tmp / "spec"),
           "NF_DRIVER": str(tmp / "nf"), "TRI_PIN": str(tmp / "pin/v3_orig/mp/tri_validation/driver"),
           "TRI": str(tmp / "tri/v3_orig/mp/tri_validation/driver"), "TSB_SRC": str(tmp / "tsb"),
           "U_PREV": str(tmp / "uprev"), "NF_EU": str(tmp / "eu/eu.bin"), "VIT_MODEL": str(tmp / "vit/w.pt"),
           "HF_HOME": str(tmp / "hf")}
    src = Path(os.environ["VPLAN"])
    for f in vf.PLAN_PINS:
        w(tmp / "plan" / f, (src / f).read_bytes())
    protocol = json.loads((src / "protocol.json").read_bytes())
    spec = {}
    for rel in vf.SPEC_PINS:
        b = f"spec {rel}\n".encode()
        w(tmp / "spec" / rel, b)
        spec[rel] = gblob(b)
    (tmp / "tsb").mkdir()
    for rel in vf.N0_REUSED:
        w(tmp / "pin/v3_orig" / rel, f"# {rel}\n")
        w(tmp / "tri/v3_orig" / rel, f"# {rel}\n")
    for f in vf.NF_FILES:
        w(tmp / "nf" / f, f"# {f}\n")
    eu = w(tmp / "eu/eu.bin", b"eu")
    vit = w(tmp / "vit/w.pt", b"weights")
    # code
    c = W / "code"
    for n in vf.REQUIRED_CODE:
        w(c / n, f"# {n}\n")
    w(c / "n0.py", f'WEIGHTS = "{sha(b"weights")}"\n')
    w(c / "apply.py", "import vp_common\nimport pack_late  # resolved lazily\n")
    w(c / "vp_common.py", "# helpers\n")
    w(c / "veval.py", "# VE\n")
    w(c / "test_apply.py", "# t\n")
    w(c / "vp_testlib.py", "# t\n")
    w(c / "DECISIONS.md", "2026-12-22 [VF] fixture\n")
    w(c / "FORMATS.md", "# formats\n")
    w(c / "._apply.py", "applemeta\n")          # macOS AppleDouble copy artefact, as on the host
    blocks = vf.prompt_blocks((src / "PROMPTS.md").read_text(encoding="utf-8"))
    for f, b in zip(("system.txt", "R.txt", "P.txt"), blocks):
        w(c / "prompts" / f, b + "\n")
    w(c / "prompts/schema_R.json", json.dumps(protocol["vlm"]["schemas"]["R"]))
    w(c / "prompts/schema_P_template.json", json.dumps(protocol["vlm"]["schemas"]["P_template"]))
    w(c / "prompts/layout.json", jdump(dict(layout_version="vlm1-layout-v1",width=1344,height=1008,mode="RGB",font="sans",processor={"measured_image_tokens":1344})))
    # dev
    ind = W / "inputs/synth/dev"
    kT = [f"T-dev-{i:08x}" for i in range(128)]
    kR = [f"FR-dev-{i:08x}" for i in range(72)]
    kP = [f"FP-dev-{i:08x}" for i in range(44)]
    for sub, keys, ext in (("T", kT, ".npy"), ("FR", kR, ".npz"), ("FP", kP, ".npz")):
        w(ind / f"keys_{sub}.txt", "\n".join(keys) + "\n")
        for k in keys:
            w(ind / sub / (k + ext), k.encode())
    ps = W / "private/synth/dev"
    w(ps / "generator.json", jdump({"generator_sha256": sha((c / "gen_synth.py").read_bytes()), "root": 6211101,
                                   "version": "vg-1", "first_read_utc": "2026-01-01T00:00:00Z",
                                   "split":"dev", "self_checks":"passed", "cross_split_dedup": {"ok": True, "n_shared": 0, "other_split":"confirm", "other_built_in_memory_only":True}}))
    for f in ("manifest.csv", "events_T.csv", "answers_FR.csv", "answers_FP.csv"):
        w(ps / f, "h\n")
    for k in kT:
        w(ps / "truth_T" / (k + ".npy"), b"t")
    w(W / "env.sh", "# sourced outside this program\n")
    dev_run(W,kT,kR,kP)
    for d in ("public", "out"):
        (W / d).mkdir(parents=True, exist_ok=True)
    rev = vf.MODEL_REV
    w(W / "logs/serve_args.txt", "\n".join([IMG, "vllm/vllm-openai:qwen4", rev, "UTIL=0.75", "SPEC_DEC=0", "MAX_SEQS=16", "MAX_BATCHED=4096",
        vf.MODEL_REPO, "--revision",rev,"--served-model-name","qwen4-35b-a3b-fp8","--trust-remote-code",
        "--enable-prefix-caching","--tensor-parallel-size","1","--max-model-len","16384","--disable-flashinfer-autotune",
        "--kv-cache-dtype","fp8","--attention-config.indexer_kv_dtype","fp8","--gpu-memory-utilization","0.75",
        "--max-num-seqs","16","--max-num-batched-tokens","4096","--reasoning-parser","qwen4",
        "--limit-mm-per-prompt",'{"image":1}',"--seed","26011"]) + "\n")
    w(W / "logs/vllm_version.json", jdump({"version": vf.VLLM_VERSION}))
    w(W / "logs/tests_VP.jsonl", jdump({"status": "PASS"}))
    w(W / "logs/structured_check.json", "[{}]")
    # HF snapshot
    base = tmp / "hf/hub/models--Qwen--Qwen4-35B-A3B-FP8"
    snap = base / "snapshots" / rev
    w(base / "refs/main", rev)
    shards = {f"model-{i:05}-of-00033.safetensors":str(i).encode() for i in range(1,34)}
    contents = {f: f"content of {f}\n".encode() for f in vf.MODEL_REQUIRED}
    contents["model.safetensors.index.json"] = json.dumps({"weight_map":{str(i):s for i,s in enumerate(shards)}}).encode()
    mf = {f:dict(sha256=sha(b),bytes=len(b)) for f,b in (contents|shards).items()}
    w(W / "logs/offline_snapshot_full.json",jdump(dict(image=IMG,revision=rev,shards=33,files=mf)))
    w(snap / "README.md","not a model file")
    for f, b in list(contents.items()) + list(shards.items()):
        name = sha(b) if f in shards else gblob(b)
        w(base / "blobs" / name, b)
        dst = snap / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(base / "blobs" / name, dst.parent), dst)
    # U metadata (structure only, synthetic)
    pub = tmp / "uprev/public/tsb_u_detector_v1"
    ds = [f"d{(i - 1) % 21:02d}" for i in range(1, 331)] + ["d21"] * 10 + ["d22"] * 10
    keys = [f"u{i:04d}" for i in range(1, 351)]
    w(pub / "roster.csv", "order,key,dataset,overlap\n" + "".join(f"{i},{k},{d},0\n" for i, (k, d) in
                                                                   enumerate(zip(keys, ds), 1)))
    excl = keys[:51] + keys[330:]
    w(pub / "overlap.csv", "key,dataset\n" + "".join(f"{k},x\n" for k in excl))
    w(pub / "freeze.json", "{}\n")
    w(tmp / "uprev~V1~sprivate/inputs.csv", "key,T,windows,input_sha256\n" + "".join(f"{k},1,1,x\n" for k in keys))
    w(tmp / "uprev~V1~sprivate/freeze.json", "{}\n")
    w(tmp / "uprev~V1~sprivate/vlm/vlm_freeze.json", "{}\n")
    return W, env, spec


class Fx:
    """Fresh fixture + context with fake probes."""

    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="vf_test_"))
        self.W, self.env, self.spec = build(self.tmp)
        self.pins = {k:digest(Path(self.env["U_PREV"]) / rel) for k,rel in vf.U_PATHS.items()}
        self.synth = {d:vf.tree(self.W/d, "fixture")["digest"] for d in vf.SYNTH_PINS}
        self.man = digest(self.W / "logs/offline_snapshot_full.json")
        self.image = {"id": IMG, "repo_digests": ["vllm/vllm-openai@sha256:aa"], "created": "2026-01-01"}
        self.pip = "numpy==1.26.4\ntorch==2.9.0\n"
        self.origins = {"packages": {"numpy": "venv"}, "user_site_enabled": True, "venv": True}

    def ctx(self):
        vf.SPEC_PINS = self.spec
        vf.U_PINS, vf.SYNTH_PINS, vf.OFFLINE_SHA = self.pins, self.synth, self.man
        vf.N0_PINS = {n:sha(f"# {n}\n".encode()) for n in vf.N0_REUSED + vf.NF_FILES}
        vf.N0_PINS.update(VIT_MODEL=sha(b"weights"), NF_EU=sha(b"eu"))
        c = vf.Ctx(self.env)
        c.docker_inspect = lambda: dict(self.image)
        c.pip_freeze = lambda: self.pip
        c.packages = lambda: {"numpy": "1.26.4"}
        c.origins = lambda: json.loads(json.dumps(self.origins))
        c.git_head = lambda repo: (vf.TSB_UPSTREAM, 0)
        c.python = lambda: {"version": "3.12.0", "machine": "aarch64"}
        return c

    def listing(self):
        return sorted(str(p.relative_to(self.W)) for p in self.W.rglob("*"))

    def close(self):
        for p in self.tmp.rglob("*"):
            if not p.is_symlink():
                try:
                    os.chmod(p, 0o755 if p.is_dir() else 0o644)
                except OSError:
                    pass
        shutil.rmtree(self.tmp)


SAVED = {k:getattr(vf,k) for k in ("SPEC_PINS","U_PINS","SYNTH_PINS","OFFLINE_SHA","N0_PINS")}


def refused(fn):
    try:
        fn()
    except vf.Refuse as e:
        return str(e)
    return None


def outputs(W):
    return [p for p in (W / "public/freeze.json", W / "private/freeze.sha256") if p.exists()]


# ------------------------------------------------------------------ cases
def t_freeze_ok():
    fx = Fx()
    try:
        before = fx.listing()
        r = vf.freeze(fx.ctx(), "pre-confirm freeze (test)")
        fj, fs = fx.W / "public/freeze.json", fx.W / "private/freeze.sha256"
        blob = fj.read_bytes()
        d = json.loads(blob)
        record("freeze writes both files", r["status"] == "FROZEN" and fj.is_file() and fs.is_file())
        record("freeze modes 444/400", stat.S_IMODE(fj.stat().st_mode) == 0o444 and
               stat.S_IMODE(fs.stat().st_mode) == 0o400)
        record("sha256 file matches", fs.read_text() == f"{sha(blob)}  freeze.json\n")
        need = {"plan_commit", "protocol_sha256", "plan", "spec", "code", "tests", "docs", "prompts", "n0_sources",
                "model", "serving", "software", "budgets", "dev", "dev_seal_utc", "u", "exposure", "freeze_utc",
                "deviations", "macos_metadata", "rules", "baseline", "splits", "prompt_check", "test_logs"}
        record("freeze fields present", need <= set(d), sorted(need - set(d)))
        record("VE code lookup and privacy", d["code_sha256"]["veval.py"] == digest(fx.W/"code/veval.py")
               and "NEVER_PUBLISH" not in blob.decode() and ("/"+"private"+"/") not in blob.decode())
        record("plan commit pinned", d["plan_commit"] == "b88c05505bbe33d4280ebe4d16aefd1e1a9433bf")
        record("chat template and tokenizer files covered",
               d["model"]["chat_template"]["sha256"] == d["model"]["files"]["tokenizer-compat/chat_template.jinja"]
               ["sha256"] and all(f in d["model"]["files"] for f in vf.MODEL_REQUIRED))
        record("budgets match RETURN section 1", d["budgets"]["dev"] == {"R": 1024, "P": 512} and
               d["budgets"]["confirm"] == {"R": 4096, "P": 2048} and d["budgets"]["U350"] == {"R": 2800, "P": 1400})
        record("U counts", d["u"]["counts"]["excluded"] == 71 and d["u"]["counts"]["U279_datasets"] == 21)
        txt = blob.decode()
        record("no private paths in freeze.json", str(fx.tmp) not in txt and "/tmp" not in txt and
               "vf_test_" not in txt)
        after = fx.listing()
        record("only the two outputs were created (no confirm/U generated)",
               sorted(set(after) - set(before)) == ["private/freeze.sha256", "public/freeze.json"])
        v = vf.verify(fx.ctx())
        record("verify PASS right after freeze", v["status"] == "PASS", v)
        v = vf.verify(fx.ctx(), deep=True)
        record("verify --deep PASS right after freeze", v["status"] == "PASS", v)
        record("verify independent pin", vf.verify(fx.ctx(), expected=sha(blob))["status"] == "PASS")
        record("verify rejects wrong independent pin", vf.verify(fx.ctx(), expected="0"*64)["status"] == "FAIL")
        d["budgets"]["dev"]["R"] += 1
        forged = vf.dumps(d)
        w(fj,forged).chmod(0o444)
        w(fs,sha(forged)+"  freeze.json\n").chmod(0o400)
        record("verify rejects rewritten public and private hashes",vf.verify(fx.ctx())["status"] == "FAIL")
    finally:
        fx.close()


def t_overwrite():
    fx = Fx()
    try:
        vf.freeze(fx.ctx(), "first")
        b0 = (fx.W / "public/freeze.json").read_bytes()
        record("second freeze refused", refused(lambda: vf.freeze(fx.ctx(), "second")) is not None)
        record("second freeze left freeze.json intact", (fx.W / "public/freeze.json").read_bytes() == b0)
        os.chmod(fx.W / "public/freeze.json", 0o644)
        (fx.W / "public/freeze.json").unlink()
        record("freeze refused when only freeze.sha256 exists",
               refused(lambda: vf.freeze(fx.ctx(), "third")) is not None and
               not (fx.W / "public/freeze.json").exists())
        v = vf.verify(fx.ctx())
        record("verify FAIL when freeze.json missing", v["status"] == "FAIL")
    finally:
        fx.close()


def t_early_confirm():
    cases = {"inputs/synth/confirm": "dir", "private/synth/confirm": "dir", "private/n0/confirm": "dir",
             "private/answers/U": "dir", "private/pred/confirm": "dir", "logs/n0_confirm.jsonl": "file",
             "logs/ask_U.log": "file", "public/decision.json": "file", "out/vlm_parallel_v1.zip": "file"}
    for rel, kind in cases.items():
        fx = Fx()
        try:
            p = fx.W / rel
            if kind == "dir":
                p.mkdir(parents=True)
            else:
                w(p, "x")
            msg = refused(lambda: vf.freeze(fx.ctx(), "x"))
            record(f"early confirm/U refused: {rel}", msg is not None and not outputs(fx.W), msg)
        finally:
            fx.close()


def _mut_incomplete():
    def rm(rel):
        return lambda W, fx: (os.chmod(W / rel, 0o644), (W / rel).unlink())

    def edit(rel, data=b"tampered"):
        return lambda W, fx: w(W / rel, data)

    return {
        "pred SEAL missing": rm("private/pred/dev/SEAL.json"),
        "N0 SEAL missing": rm("private/n0/dev/SEAL.json"),
        "sealed N0 file missing": lambda W, fx: (W / "private/n0/dev" / "T-dev-00000005.npz").unlink(),
        "sealed queue file tampered": edit("private/queue/dev/R.jsonl", '{"q":9}\n'),
        "sealed pred file tampered": edit("private/pred/dev/T-dev-00000001.npz"),
        "unfinished .tmp in answers": edit("private/answers/dev/R.jsonl.tmp", "x"),
        "answers index missing": rm("private/answers/dev/answers_index.csv"),
        "render index missing": rm("private/render/dev/render_index.csv"),
        "empty answer index": edit("private/answers/dev/answers_index.csv", "task\n"),
        "truncated attempt log": edit("private/answers/dev/FP.jsonl", ""),
        "render missing image": lambda W,fx: next((W/"private/render/dev/FR").glob("*.png")).unlink(),
        "missing pilot": rm("private/pilot/first_FR.txt"),
        "missing call ledger": rm("private/answers/dev/call_ledger.json"),
        "missing final call receipt": rm("private/answers/dev/verify.done.json"),
        "bad final call receipt": edit("private/answers/dev/verify.done.json", "{}"),
        "missing agg": rm("private/eval/dev/agg.json"),
        "incomplete scoring": edit("private/eval/dev/synth_done.json",'{"keys":2}'),
        "missing manifest": rm("logs/offline_snapshot_full.json"),
        "manifest hash tamper": lambda W,fx:w(W/"logs/offline_snapshot_full.json",(W/"logs/offline_snapshot_full.json").read_bytes()+b" "),
        "early release": edit("private/eval/release.json", "{}"),
        "dangling output": lambda W,fx: (W/"private/freeze.sha256").symlink_to("missing"),
        "audit missing": rm("private/audit/dev/summary.json"),
        "smoke missing": rm("private/smoke/dev/smoke_report.csv"),
        "eval dev missing": lambda W, fx: shutil.rmtree(W / "private/eval/dev"),
        "layout.json empty": edit("code/prompts/layout.json", b""),
        "prompt R.txt drifted": edit("code/prompts/R.txt", b"other prompt\n"),
        "schema drifted": edit("code/prompts/schema_R.json", b'{"type":"object"}'),
        "gen_synth.py changed after DEV": edit("code/gen_synth.py", b"# v2\n"),
        "T input missing": lambda W, fx: (W / "inputs/synth/dev/T/T-dev-00000003.npy").unlink(),
        "extra T input": edit("inputs/synth/dev/T/T-dev-ffffffff.npy", b"x"),
        "serve_args missing": rm("logs/serve_args.txt"),
        "chat template override": lambda W, fx: w(W / "logs/serve_args.txt", (W / "logs/serve_args.txt")
                                                  .read_text() + "--chat-template\nx.jinja\n"),
        "serve seed differs": lambda W, fx: w(W / "logs/serve_args.txt", (W / "logs/serve_args.txt")
                                              .read_text().replace("26011", "1")),
        "vllm version differs": edit("logs/vllm_version.json", jdump({"version": "0.2"})),
        "scoring code missing": rm("code/veval.py"),
        "DECISIONS.md missing": rm("code/DECISIONS.md"),
        "no test logs": rm("logs/tests_VP.jsonl"),
        "plan file drifted": lambda W, fx: w(fx.tmp / "plan/RUN.md", (fx.tmp / "plan/RUN.md").read_bytes() + b"x"),
        "extra plan file": lambda W, fx: w(fx.tmp / "plan/NOTES.md", "x"),
        "spec file drifted": lambda W, fx: w(fx.tmp / "spec/tsb_score.py", "y"),
        "TRI differs from TRI_PIN": lambda W, fx: w(fx.tmp / "tri/v3_orig/encode.py", "# changed\n"),
        "ViT weights differ from n0 pin": lambda W, fx: w(fx.tmp / "vit/w.pt", b"other"),
        "N0 seal used other evaluator": lambda W, fx: w(fx.tmp / "eu/eu.bin", b"eu2"),
        "model tokenizer blob tampered": lambda W, fx: _tamper_blob(fx, "tiktoken.model"),
        "model shard tampered (deep)": lambda W, fx: _tamper_blob(fx, "model-00002-of-00033.safetensors"),
        "chat template missing": lambda W, fx: (fx.tmp / "hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" /
                                                vf.MODEL_REV / "tokenizer-compat/chat_template.jinja").unlink(),
        "offline manifest disagrees": edit("logs/offline_snapshot_full.json",
                                           jdump({"files": {"config.json": {"bytes": 1, "sha256": "0"}},
                                                  "revision": vf.MODEL_REV, "shards": 2})),
        "U roster count wrong": lambda W, fx: w(fx.tmp / "uprev/public/tsb_u_detector_v1/overlap.csv",
                                                "key,dataset\nu0001,x\n"),
        "U inputs.csv keys differ": lambda W, fx: w(fx.tmp / "uprev~V1~sprivate/inputs.csv", "key,T\nu0001,1\n"),
    }


def _tamper_blob(fx, rel):
    p = fx.tmp / "hf/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" / vf.MODEL_REV / rel
    real = Path(os.path.realpath(p))
    real.write_bytes(b"X" * real.stat().st_size)


def t_incomplete_or_pinned():
    for name, mut in _mut_incomplete().items():
        fx = Fx()
        try:
            mut(fx.W, fx)
            msg = refused(lambda: vf.freeze(fx.ctx(), "x"))
            record(f"freeze refused: {name}", msg is not None and not outputs(fx.W), msg or "not refused")
        finally:
            fx.close()
    for name, hook in (("docker image id differs", lambda fx: fx.image.update(id="sha256:deadbeef")),
                       ("TSB_SRC not pinned", None)):
        fx = Fx()
        try:
            c = fx.ctx()
            if hook:
                hook(fx)
            else:
                c.git_head = lambda repo: ("0" * 40, 0)
            msg = refused(lambda: vf.freeze(c, "x"))
            record(f"freeze refused: {name}", msg is not None and not outputs(fx.W), msg or "not refused")
        finally:
            fx.close()


def t_good_manifest():
    fx = Fx()
    try:
        c = fx.ctx()
        original = vf.snapshot
        def late_marker(*args,**kw):
            snap = original(*args,**kw)
            w(fx.W/"logs/confirm.log","marker only")
            return snap
        try:
            vf.snapshot = late_marker
            msg = refused(lambda:vf.freeze(c,"x"))
            record("stage marker during hashing blocks publication", msg is not None and not outputs(fx.W))
        finally:
            vf.snapshot = original
            (fx.W/"logs/confirm.log").unlink(missing_ok=True)
        record("dry run leaves no output", vf.freeze(c,"x",True)["status"].startswith("DRY_RUN_OK") and not outputs(fx.W))
        vf.freeze(c, "x")
        d = json.loads((fx.W / "public/freeze.json").read_bytes())
        record("matching offline manifest accepted and pinned", d["model"]["offline_manifest_sha256"] == fx.man and len(d["model"]["files"]) == 51)
    finally:
        fx.close()


def t_privacy():
    fx = Fx()
    try:
        msg = refused(lambda: vf.freeze(fx.ctx(), f"see {fx.W}/logs"))
        record("privacy: path in reason refused", msg is not None and not outputs(fx.W), msg)
        w(fx.W / "logs/serve_args.txt", (fx.W / "logs/serve_args.txt").read_text() + "--host\n" + ".".join(("10","1","2","3")) + "\n")
        msg = refused(lambda: vf.freeze(fx.ctx(), "x"))
        record("privacy: IP in serve args refused", msg is not None and not outputs(fx.W), msg)
    finally:
        fx.close()
    fx = Fx()
    try:
        fx.pip = "numpy==1.26.4\nmypkg @ file:" + "/".join(("", "home", "someone", "mypkg")) + "\nnvidia-cudnn-cu12==" + ".".join(("9","1","0","70")) + "\n"
        vf.freeze(fx.ctx(), "x")
        txt = (fx.W / "public/freeze.json").read_text()
        record("privacy: pip local paths sanitized", "someone" not in txt and "mypkg" not in txt)
    finally:
        fx.close()


def t_software_and_metadata():
    fx = Fx()
    try:
        fx.pip = ("numpy==1.26.4\nnvidia-cudnn-cu12==" + ".".join(("9", "1", "0", "70")) + "\nlocalpkg @ file:" +
                  "/".join(("", "home", "someone", "x")) + "\n")
        fx.origins["packages"]["numpy"] = "user_site"
        r = vf.freeze(fx.ctx(), "x")
        blob = (fx.W / "public/freeze.json").read_bytes()
        d = json.loads(blob)
        sw = d["software"]
        record("software: pip inventory with a dotted-quad version",
               sw["pip_inventory"].get("nvidia-cudnn-cu12") == ".".join(("9", "1", "0", "70")) and
               sw["pip_inventory"]["numpy"] == "1.26.4" and sw["pip_unlisted_lines"] == 1 and
               b"someone" not in blob and b"localpkg" not in blob, sw)
        record("software: package origin recorded and warned", sw["origins"]["packages"]["numpy"] == "user_site"
               and any("user site" in x for x in r["warnings"]), r)
        lab = "$VWORK/code/._apply.py"
        record("macOS metadata frozen apart from source", lab in d["macos_metadata"] and lab not in d["code"] and
               "._apply.py" not in d["code_sha256"] and any("macOS" in x for x in r["warnings"]))
        record("deviations record", d["deviations"]["by_agent"] == {"VF": 1} and
               d["deviations"]["sha256"] == digest(fx.W / "code/DECISIONS.md"))
        record("exposure documented", {"u_previous_round", "previous_vlm_round", "dev", "confirm",
                                       "clip_this_round_results_used"} <= set(d["exposure"]))
        v = vf.verify(fx.ctx())
        record("verify PASS with inventory and metadata", v["status"] == "PASS" and v["appended_after_freeze"] == [], v)
        c = fx.ctx()
        q = ".".join(("9", "1", "0", "70"))
        ip = ".".join(("10", "1", "2", "3"))
        record("privacy: only the listed version may look like an address",
               refused(lambda: vf.privacy_check(c, vf.dumps({"v": q}), {q})) is None and
               refused(lambda: vf.privacy_check(c, vf.dumps({"v": q, "h": ip}), {q})) is not None and
               refused(lambda: vf.privacy_check(c, vf.dumps({"v": q}))) is not None)
    finally:
        fx.close()


def _frozen():
    fx = Fx()
    vf.freeze(fx.ctx(), "x")
    return fx


def t_verify():
    def edit(rel, data):
        return lambda fx: w(fx.W / rel, data)

    def append(rel, data):
        return lambda fx: w(fx.W / rel, (fx.W / rel).read_bytes() + data)

    def chmod_edit(rel, fn):
        def f(fx):
            p = fx.W / rel
            os.chmod(p, 0o644)
            p.write_bytes(fn(p.read_bytes()))
        return f

    fail = {
        "export.py packaging file": edit("code/export.py", "print(1)\n"),
        "packaging test + commands.txt": lambda fx: (w(fx.W / "code/test_export.py", "x\n"),
                                                     w(fx.W / "code/commands.txt", "cmd\n")),
        "new doc": edit("code/PACKAGE.md", "# pkg\n"),
        "DECISIONS appended after a prefix edit": lambda fx: w(fx.W / "code/DECISIONS.md",
                                                             b"2026-12-22 [VF] fixturE\n2026-12-23 [VF] x\n"),
        "doc rewritten with equal size": edit("code/FORMATS.md", "# formatS\n"),
        "test log appended after a prefix edit": edit("logs/tests_VP.jsonl", jdump({"status": "FAIL"}) + "x\n"),
        "metadata file changed": edit("code/._apply.py", "other\n"),
        "env changed": edit("env.sh", "# new settings"),
        "code file changed": edit("code/propose.py", "# changed\n"),
        "code file deleted": lambda fx: (fx.W / "code/render.py").unlink(),
        "new helper module": edit("code/helper.py", "x=1\n"),
        "new packaging file imported by frozen code": edit("code/pack_late.py", "x=1\n"),
        "test file changed": edit("code/test_apply.py", "# t2\n"),
        "new prompt file": edit("code/prompts/R2.txt", "x\n"),
        "prompt changed": edit("code/prompts/layout.json", jdump({"layout_version": "v2"})),
        "DECISIONS prefix edited": edit("code/DECISIONS.md", "2026-12-22 [VF] rewritten\n"),
        "test log truncated": edit("logs/tests_VP.jsonl", ""),
        "dev answers changed": edit("private/answers/dev/R.jsonl", "{}\n"),
        "dev pred file added": edit("private/pred/dev/extra.npz", "x"),
        "dev truth changed": edit("private/synth/dev/truth_T/T-dev-00000000.npy", "u"),
        "dev render added": edit("private/render/dev/R/y.png", "png"),
        "dev eval rewritten": edit("private/eval/dev/agg.json", '{"a":1}\n'),
        "serve args changed": append("logs/serve_args.txt", b"UTIL=0.9\n"),
        "freeze.json edited": chmod_edit("public/freeze.json", lambda b: b.replace(b'"stage": "pre_confirm"', b'"stage": "pre_confirmx"')),
        "freeze.sha256 edited": chmod_edit("private/freeze.sha256", lambda b: b"0" * 64 + b"  freeze.json\n"),
        "U roster changed": lambda fx: w(fx.tmp / "uprev/public/tsb_u_detector_v1/roster.csv",
                                         (fx.tmp / "uprev/public/tsb_u_detector_v1/roster.csv").read_bytes()
                                         .replace(b",d00,", b",dX0,", 1)),
        "old freeze digest changed": edit("../uprev~V1~sprivate/freeze.json", '{"a":1}\n'),
        "N0 source changed": lambda fx: w(fx.tmp / "nf/nf.py", "# v2\n"),
        "plan changed": lambda fx: w(fx.tmp / "plan/SYNTH.md", (fx.tmp / "plan/SYNTH.md").read_bytes() + b" "),
        "model config changed": lambda fx: _tamper_blob(fx, "config.json"),
        "docker image changed": lambda fx: fx.image.update(repo_digests=["other"]),
        "pip env changed": lambda fx: setattr(fx, "pip", fx.pip + "newpkg==1.0\n"),
    }
    for name, mut in fail.items():
        fx = _frozen()
        try:
            mut(fx)
            v = vf.verify(fx.ctx())
            record(f"verify rejects: {name}", v["status"] == "FAIL" and v["drift"], v)
        finally:
            fx.close()
    fx = _frozen()
    try:
        _tamper_blob(fx, "model-00001-of-00033.safetensors")
        v0, v1 = vf.verify(fx.ctx()), vf.verify(fx.ctx(), deep=True)
        record("verify --deep rejects a same-size weight shard swap", v0["status"] == v1["status"] == "FAIL", (v0, v1))
    finally:
        fx.close()
    ok = {
        "confirm and U stages after freeze": (lambda fx: [(fx.W / d).mkdir(parents=True) for d in
                                                          ("inputs/synth/confirm", "private/n0/confirm",
                                                           "private/pred/U")], 0),
        "public tables written": (edit("public/metrics.csv", "a\n"), 0),
        "other logs written": (edit("logs/ask_dev2.log", "x\n"), 0),
        "DECISIONS appended (post-freeze deviation)": (append("code/DECISIONS.md",
                                                              b"2026-12-23 [VF] post-freeze deviation\n"), 1),
        "FORMATS appended": (append("code/FORMATS.md", b"more\n"), 1),
        "test log appended": (append("logs/tests_VP.jsonl", jdump({"status": "PASS"}).encode()), 1),
        "new test log": (edit("logs/tests_VE.jsonl", jdump({"status": "PASS"})), 1),
    }
    for name, (mut, n) in ok.items():
        fx = _frozen()
        try:
            mut(fx)
            v = vf.verify(fx.ctx())
            record(f"verify allows: {name}", v["status"] == "PASS" and len(v["appended_after_freeze"]) == n, v)
        finally:
            fx.close()


def t_cli_guard():
    fx = Fx()
    saved = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(fx.env)
        rc = vf.main(["freeze", "--reason", "x"])     # this vfreeze.py is not inside the fixture's $VWORK/code
        record("CLI refuses a vfreeze.py outside $VWORK/code", rc == 2 and not outputs(fx.W))
        os.environ.clear()
        rc = vf.main(["verify"])
        record("CLI refuses without env", rc == 2)
    finally:
        os.environ.clear()
        os.environ.update(saved)
        fx.close()


def main():
    if not os.environ.get("VPLAN"):
        print("source env.sh first (needs $VPLAN)")
        return 2
    for t in (t_freeze_ok, t_overwrite, t_early_confirm, t_incomplete_or_pinned, t_good_manifest, t_privacy,
              t_software_and_metadata, t_verify, t_cli_guard):
        try:
            t()
        except Exception as e:      # a crashing case is a failure, never a pass
            record(t.__name__ + " crashed", False, repr(e))
        finally:
            vars(vf).update(SAVED)
    print("FAILED:" if FAILS else "ALL PASS", FAILS, flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
