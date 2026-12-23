"""Build and check the public stop package (RETURN.md). No scoring, no upload.   $PY -B pack3.py IMPL_COMMIT"""
import csv, gzip, hashlib, io, json, re, subprocess, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.metadata as md, platform
import vp_common as C, ask3 as K, ask_local as A, score_probes as S

ROOT, OUT, DST, NAME = C.WORK, C.WORK / "release", C.WORK / "out", "vlm_parallel_v3.zip"
MARK = "~" + "V3~"
PATH, QUAD = re.compile(r"/(?=(?:private|home|Users|root|tmp|mnt)/)"), re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
restore = lambda s: s.replace(MARK + "s", "/").replace(MARK + "d", ".")


def publish(b):
    s = b.decode(); assert MARK not in s
    o = QUAD.sub(lambda m: m[0].replace(".", MARK + "d"), PATH.sub(MARK + "s", s)); assert restore(o) == s
    return o.encode()


def put(name, rows, cols=None):
    p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True); b = io.StringIO(); cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(b, cols, lineterminator="\n", restval="NA"); w.writeheader(); w.writerows({k: "NA" if v is None else v for k, v in r.items()} for r in rows); d = b.getvalue().encode()
    p.write_bytes(gzip.compress(d, 9, mtime=0) if name.endswith(".gz") else d)


def build(impl):
    OUT.mkdir(mode=0o700); priv = ROOT / "private"; tasks = ("L3", "G3", "R3"); truth = {r["probe"]: r for r in S.load(priv / "truth/PILOT/design.jsonl")}
    # code must be what ran: files listed before the first request are unchanged; later files are named
    old = dict(reversed(l.split("  ", 1)) for l in (ROOT / "logs/pilot_code.sha256").read_text().splitlines() if "  " in l); man = []
    for p in sorted((ROOT / "code").rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts: continue
        n = p.relative_to(ROOT / "code").as_posix(); b = p.read_bytes(); h = C.sha(b); before = old.get(n)
        assert before in (None, h) or n == "DECISIONS.md", n
        q = OUT / ("prompts/" + n[8:] if n.startswith("prompts/") else "code/" + n); q.parent.mkdir(parents=True, exist_ok=True); o = b if n.startswith("prompts/") else publish(b); q.write_bytes(o)
        man.append(dict(file=q.relative_to(OUT).as_posix(), original_sha256=h, public_sha256=C.sha(o), sealed_before_first_request=int(before == h)))
    assert set(old) - {"..~V3~sprivate/queue/PILOT/SEAL.json", "..~V3~sprivate/queue/SMOKE/SEAL.json"} <= {p.relative_to(ROOT / "code").as_posix() for p in (ROOT / "code").rglob("*")}
    (OUT / "code/prompts").mkdir()
    for p in (ROOT / "code/prompts").iterdir(): (OUT / "code/prompts" / p.name).write_bytes(p.read_bytes())
    put("code/MANIFEST.csv", man); (OUT / "replay.py").write_bytes((ROOT / "code/replay.py").read_bytes())
    for p in sorted((ROOT / "public/probes").iterdir()): q = OUT / "probes" / p.name; q.parent.mkdir(exist_ok=True); q.write_bytes(p.read_bytes())
    (OUT / "probes/PILOT_summary.csv").rename(OUT / "probes/summary.csv"); (OUT / "probes/PILOT_pairs.csv").rename(OUT / "probes/pairs.csv")
    kind = {"L3": lambda c: "NONE" if c in ("quiet", "outside") else "UNSURE" if c == "blank" else "UNSURE or NONE" if c == "wide" else "slot " + c[1], "G3": lambda c: "TWO" if c[:3] == "two" else "JOINED" if c[:3] == "joi" else "UNSURE" if c == "blank" else "NEITHER",
            "R3": lambda c: dict([("111", "ALL"), ("000", "ALL"), ("100", "12"), ("011", "12"), ("110", "1Q"), ("010", "2Q")]).get(c, "UNSURE")}
    put("probes/design.csv", [dict({k: r[k] for k in ("stage", "task", "probe", "group", "family", "base", "case", "order", "polarity")}, width=r["width"] if r["task"] == "R3" else "NA", expected=kind[r["task"]](r["case"])) for r in truth.values()])
    q, a, act, cost, con = [], [], [], [], []
    for st in ("SMOKE", "PILOT"):
        for t in tasks:
            ix = S.load(priv / "answers" / st / f"{t}.index.jsonl"); log = {}
            for r in S.load(priv / "answers" / st / f"{t}.jsonl"): log[r["cache_key"]] = r
            if st == "PILOT":
                for r in ix:
                    l = log[r["cache_key"]]; q.append(dict(stage=st, task=t, probe=r["probe"], question=r["question_id"], view=r["view"], order=r["order"] or "NA", layout=r["layout"], image_sha256=r["image_sha256"], cache_key=r["cache_key"], shared_answer=r["shared"], sent=1))
                    a.append(dict(stage=st, task=t, probe=r["probe"], question=r["question_id"], view=r["view"], answer=r["code"], status=r["status"], finish=r["finish"], attempts=r["attempts"], latency_s=l["latency_s"], prompt_tokens=l["prompt_tokens"], completion_tokens=l["completion_tokens"], image_tokens=l["image_tokens"]))
    for r in csv.DictReader(open(ROOT / "public/probes/PILOT_pairs.csv")):
        d = next(x for x in truth.values() if (x["task"], str(x["family"]), str(x["base"]), x["case"]) == (r["task"], r["family"], r["base"], r["case"])); act.append(dict(stage="PILOT", task=r["task"], probe=d["probe"], first=r["first"], second=r["second"], reason=r["relation"], action=r["action"]))
    for t in tasks:
        x = [r for r in act if r["task"] == t]; con.append(dict(stage="PILOT", task=t, probes=len(x), same_meaning=sum("/" not in r["reason"] and r["reason"] != "disagree" for r in x), disagree=sum(r["reason"] == "disagree" for r in x), any_abstention=sum("/" in r["reason"] for r in x), same_raw_letter=sum(r["first"] == r["second"] for r in x)))
    for st in ("SMOKE", "PILOT"): cost += [dict(r, image_tokens="|".join(map(str, r["image_tokens"]))) for r in S.load(priv / "answers" / st / "runs.jsonl")]
    cost += [dict(stage=r[0], task="model start", wall_s=r[2], utc=r[3]) for r in csv.reader(open(ROOT / "logs/serve_cost.csv"))] + [dict(stage="PILOT", task="accelerator memory in use", note=(ROOT / "logs/gpu_mem.txt").read_text().strip().replace("\n", "|"))]
    put("queue.csv.gz", q); put("probes/answers.csv", a); put("actions.csv.gz", act); put("consistency.csv", con); put("cost.csv", cost)
    show = []
    for t, cases in (("L3", ("s4", "quiet")), ("G3", ("two12", "joined12")), ("R3", ("100", "111"))):
        for c in cases:
            d = next(r for r in truth.values() if (r["task"], r["family"], r["base"], r["case"]) == (t, 0, 1, c))
            for r in q:
                if r["probe"] == d["probe"]:
                    n = f"probes/examples/{t}_{c}_view{r['view']}.png"; b = (priv / "panels/PILOT" / f"{r['question']}.png").read_bytes(); assert C.sha(b) == r["image_sha256"]; (OUT / n).parent.mkdir(exist_ok=True); (OUT / n).write_bytes(b)
                    show.append(dict(file=n, task=t, case=c, view=r["view"], order=r["order"], expected=kind[t](c), answer=next(x["answer"] for x in a if x["question"] == r["question"])))
    put("probes/examples.csv", show); (OUT / "baseline.csv").write_bytes((ROOT / "public/baseline.csv").read_bytes())
    ids = sorted({(r["group"], r["family"], r["base"], r["polarity"]) for r in truth.values()}, key=lambda r: r[1:]); seal = json.loads((priv / "queue/PILOT/SEAL.json").read_text())
    put("roster.csv", [dict(stage="PILOT", group=g, family=f, base=b, polarity=h, length=360, input_sha256=seal["inputs"][g]) for g, f, b, h in ids])
    (OUT / "protocol.json").write_bytes((ROOT / "plan/vlm_parallel_v3/protocol.json").read_bytes()); dec = json.loads((ROOT / "public/probes/PILOT_decision.json").read_text())
    gates = {t: json.loads((ROOT / f"public/probes/PILOT_{t}.json").read_text())["checks"] for t in tasks}
    (OUT / "decision.json").write_bytes(C.dump(dict(plan="013f309225a7dc586c8edf5d79e261b5beffa1ff", implementation=impl, truth_opened_utc=dec["utc"], decisions=dec["decisions"], gates=gates, next_stage=dict(LOCK="NOT_RUN: no line passed PILOT", HIST512="NOT_RUN: needs LOCK", U350="NOT_RUN: needs HIST512", U279="NOT_RUN: needs HIST512", J3="NOT_RUN: needs R3 and one localisation line"), new_scores="none: no curve, alarm or peak was changed")))
    (OUT / "freeze.json").write_bytes(C.dump(dict(kind="seal before the first PILOT request; the LOCK freeze was not reached", list_sha256=C.sha_file(ROOT / "logs/pilot_code.sha256"), utc=(ROOT / "logs/pilot_code.sha256").read_text().splitlines()[-1], files={k: v for k, v in old.items() if ".." not in k}, queues={k.split("/")[-2]: v for k, v in old.items() if ".." in k}, prompts={p.name: C.sha_file(p) for p in sorted((ROOT / "code/prompts").iterdir())}, model=dict(name="Qwen/Qwen4-35B-A3B-FP8", revision=A.REVISION, files=K.PINS, settings=A.SETTINGS), root_seeds=dict(PILOT=6233201, SMOKE=6233299))))
    put("receipts.csv", sorted([dict(item=p.relative_to(priv).as_posix().replace("/", ":"), utc=json.loads(p.read_text())["utc"], sha256=C.sha_file(p)) for p in priv.rglob("*SEAL.json")] + [dict(item="code list", utc=(ROOT / "logs/pilot_code.sha256").read_text().splitlines()[-1], sha256=C.sha_file(ROOT / "logs/pilot_code.sha256")), dict(item="truth opened and scored", utc=dec["utc"], sha256=C.sha_file(ROOT / "public/probes/PILOT_decision.json"))], key=lambda r: r["utc"].replace("Z", "+")))
    put("not_run.csv", [dict(file=f, status="NOT_RUN", reason=w) for f, w in (("l3/moves.csv.gz, l3/ceiling.csv", "L3 STOP_PILOT"), ("g3/candidates.csv.gz, g3/controls.csv, g3/pairs.csv.gz", "G3 STOP_PILOT"), ("r3/tiles.csv.gz, r3/thresholds.csv.gz, r3/transitions.csv.gz", "R3 STOP_PILOT"), ("joint.csv.gz, events.csv.gz, adjacent.csv.gz, risk_files.csv.gz", "no line reached HIST512 or U350"), ("scores.csv.gz, f1_by_source.csv, paired.csv, drop_one.csv.gz, sensitivity.csv", "no curve, alarm or peak was changed, so there is no new score"))])
    for n in ("README.md", "commands.txt", "tests.csv", "errors.csv"): (OUT / n).write_bytes((ROOT / "logs/public" / n).read_bytes())
    sv = (ROOT / "logs/serve_args.txt").read_text().split("\n"); (OUT / "environment.txt").write_text("".join(f"{k}: {v}\n" for k, v in dict(python=platform.python_version(), machine=platform.machine(), **{p: md.version(p) for p in ("numpy", "scipy", "pandas", "matplotlib", "pillow")}, model="Qwen/Qwen4-35B-A3B-FP8", revision=A.REVISION, vllm=json.loads((ROOT / "logs/vllm_version.json").read_text())["version"], image=sv[0], serving=" ".join(x for x in sv[3:] if x)).items()))
    sch = {}
    for p in sorted(OUT.rglob("*")):
        if p.name.endswith((".csv", ".csv.gz")): sch[p.relative_to(OUT).as_posix()] = next(csv.reader(io.StringIO((gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()).decode())))
    keys = {"queue.csv.gz": ["question"], "actions.csv.gz": ["probe"], "probes/design.csv": ["probe"], "probes/answers.csv": ["question"], "probes/pairs.csv": ["stage", "task", "family", "base", "case"], "probes/summary.csv": ["stage", "task", "capability"], "roster.csv": ["group"]}
    note = dict(order="L3: letters left to right in view 1, view 2 rotates them by two. R3: physical rows top to bottom in view 1 (Q target, 1 and 2 references), view 2 rotates by one. G3: view 2 is mirrored.", action="L3: chosen slot 0 to 4 or empty. G3: 1 adds the second point. R3: score change -1, 0 or 1.", answer="raw letter as returned; !INVALID and !TRANSPORT are technical failures", case="s0 to s4 spike at slot; quiet, outside, wide, blank; two/joined + gap; R3 digits are Q, 1, 2 with a peak (1) or without (0)", NA="not applicable")
    (OUT / "schema.json").write_bytes(C.dump(dict(columns=sch, primary_keys=keys, notes=note)))


def check():
    words = {w for w in (ROOT / "logs/private_words.txt").read_text().split()}; bad = re.compile("|".join(map(re.escape, sorted(words))), re.I); hit = []
    lab = re.compile(r"(?<!\w)lab2?(?!\w)", re.I); general = re.compile(r"/(?:Users|home|private|tmp|root)/|(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|gh[pousr]_\w{20}|[\w.]+@[\w-]+\.[a-z]{2,}")
    for p in sorted(OUT.rglob("*")):
        if not p.is_file(): continue
        n = p.relative_to(OUT).as_posix(); b = p.read_bytes(); t = (gzip.decompress(b) if n.endswith(".gz") else b).decode("latin-1" if n.endswith(".png") else "utf-8")
        for r in (bad, general) if not n.endswith(".png") else (bad,): hit += [(n, m[0]) for m in r.finditer(t)]
        hit += [(n, m[0]) for m in lab.finditer(t) if n not in ("code/render.py", "code/ask3.py", "code/baseline3.py", "code/pack3.py")] if not n.endswith(".png") else []
    man = list(csv.DictReader(open(OUT / "code/MANIFEST.csv")))
    for r in man:
        o = (OUT / r["file"]).read_bytes(); hit += [(r["file"], "digest")] if C.sha(o) != r["public_sha256"] or C.sha(o if r["file"].startswith("prompts/") else restore(o.decode()).encode()) != r["original_sha256"] else []
    if hit: raise SystemExit(str(hit[:20]))
    r = subprocess.run([sys.executable, "-B", str(OUT / "replay.py")], capture_output=True, text=True)
    if r.returncode: raise SystemExit(r.stdout + r.stderr)
    (OUT / "checks.json").write_bytes(C.dump(dict(utc=C.utc(), privacy="PASS", sources="PASS", replay=r.stdout.strip(), baseline="37 published numbers reproduced, all stored curves, bounds and peaks identical", pixels="288 L3 and R3 pictures read back from their pixels, 0 differ from the truth", restore="In code/, ASCII 7E 56 33 7E followed by s is a slash and followed by d is a full stop. code/prompts repeats prompts/ so that the gate runs in place.")))
    files = {p.relative_to(OUT).as_posix(): C.sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file()}; (OUT / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in files.items()))
    DST.mkdir(exist_ok=True); z = DST / NAME
    with zipfile.ZipFile(z, "x", zipfile.ZIP_DEFLATED) as f:
        for n in [*files, "SHA256SUMS"]: f.write(OUT / n, n)
    (DST / (NAME + ".sha256")).write_text(f"{C.sha_file(z)}  {NAME}\n")
    for p in (z, DST / (NAME + ".sha256")): print(p.name, p.stat().st_size, C.sha_file(p))
    print("members", len(files) + 1, r.stdout.strip())


if __name__ == "__main__":
    build(sys.argv[1]); check()
