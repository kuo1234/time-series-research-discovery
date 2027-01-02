"""One-pass lab runner. Default is a request budget, never a model call."""
import argparse
import base64
import csv
import gzip
import http.client
import io
import json
import platform
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from suite import CFG, HERE, MAIN, diagnostics, digest, encode, jobs, meaning, next_arms, score

FILES = ("suite.py", "protocol.json", "pictures.py", "batch.py", "test_suite.py", "replay.py", "image_check.py", "run_lab.sh")
INVALID = "!INVALID"
FAILED = "!TRANSPORT"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def seal(path, obj):
    b = (encode(obj) + "\n").encode()
    if path.exists() and path.read_bytes() != b:
        raise RuntimeError(f"changed sealed {path.name}, start a new work directory")
    if not path.exists():
        save(path, b)


def csv_bytes(rows):
    buf = io.StringIO()
    out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode()


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def parse(prompt, raw):
    try:
        x = json.loads(raw, object_pairs_hook=unique)
        if isinstance(x, dict) and set(x) == {"answer"} and x["answer"] in CFG["prompts"][prompt]["answers"]:
            return x["answer"]
    except (TypeError, ValueError, RecursionError):
        pass
    return INVALID


def payload(prompt, png):
    p, m = CFG["prompts"][prompt], CFG["model"]
    schema = dict(type="object", properties=dict(answer=dict(type="string", enum=p["answers"])),
                  required=["answer"], additionalProperties=False)
    data = "data:image/png;base64," + base64.b64encode(png).decode()
    user = [dict(type="image_url", image_url=dict(url=data)), dict(type="text", text=p["user"])]
    return encode(dict(model=CFG["served"], messages=[dict(role="system", content=CFG["system"]),
                       dict(role="user", content=user)], temperature=m["temperature"], top_p=m["top_p"],
                       seed=m["seed"], max_tokens=m["max_tokens"], n=1, stream=False,
                       chat_template_kwargs=dict(enable_thinking=False),
                       response_format=dict(type="json_schema", json_schema=dict(name="answer", schema=schema,
                                                                               strict=True)))).encode()


def connect(port):
    return http.client.HTTPConnection("127.0.0.1", port, timeout=CFG["model"]["timeout_s"])


def preflight(port):
    conn = connect(port)
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        if response.status != 200 or CFG["served"] not in [x["id"] for x in json.loads(response.read())["data"]]:
            raise RuntimeError("served model name does not match protocol")
    finally:
        conn.close()


def transmit(port, body, prompt):
    """At most one retry before HTTP response. No retry of received model decisions."""
    start = time.monotonic()
    for attempt in (1, 2):
        conn, status, result = connect(port), 0, FAILED
        info = dict(attempts=attempt, utc=now(), finish="", model="", prompt_tokens=None,
                    completion_tokens=None, text_sha256="", reason="")
        try:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            status = response.status
            if status == 429:
                raise RuntimeError("429, pause and resume with the same directory")
            if status != 200:
                raise RuntimeError(f"HTTP {status}, check the service before resuming")
            result = INVALID
            data = json.loads(response.read())
            choice = data["choices"][0]
            raw = choice["message"]["content"]
            usage = data.get("usage", {})
            info.update(finish=choice.get("finish_reason"), model=data["model"],
                        text_sha256=digest(raw or ""), prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"))
            if info["model"] != CFG["served"]:
                raise RuntimeError("model changed during batch")
            if info["finish"] == "stop":
                result = parse(prompt, raw)
        except (http.client.HTTPException, OSError) as ex:
            info["reason"] = type(ex).__name__
            if not status and attempt == 1:
                continue
        except (IndexError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as ex:
            info["reason"] = type(ex).__name__
        finally:
            conn.close()
        return dict(info, answer=result, http=status, seconds=round(time.monotonic() - start, 4))


def paint(args):
    import pictures
    location, queries = args
    cache, out = {}, []
    for q in queries:
        k = pictures.visual_key(q)
        if k not in cache:
            png = pictures.render(q)
            image = digest(png)
            save(location / (q["qid"] + ".png"), png)
            cache[k] = (q["qid"], image, png)
        file, image, png = cache[k]
        out.append(dict(q, file=file, image_sha256=image, body_sha256=digest(payload(q["prompt"], png))))
    return out


def init_render(root):
    import pictures
    pictures.load(root)


def prepare(args, directory, stage, arms):
    packs = defaultdict(list)
    for q in jobs(stage, arms):
        packs[q["f"], q["b"]].append(q)
    raw = directory / "panels"
    raw.mkdir(parents=True, exist_ok=True)
    design = []
    with ProcessPoolExecutor(args.renderers, initializer=init_render, initargs=(args.v3,)) as pool:
        for rows in pool.map(paint, [(raw, pack) for pack in packs.values()]):
            design.extend(rows)
            print(stage, "prepared", len(design), flush=True)
    design.sort(key=lambda q: digest("send/" + q["qid"]))
    seal(directory / "design.json", design)
    return design


def ask(args, folder, q, key):
    path = folder / "receipts" / (key + ".json")
    body_hash = q["body_sha256"]
    if path.exists():
        rec = json.loads(path.read_bytes())
        if rec["body_sha256"] != body_hash or rec["request_id"] != key:
            raise RuntimeError("receipt mismatch")
        return rec
    png = (folder / "panels" / (q["file"] + ".png")).read_bytes()
    body = payload(q["prompt"], png)
    if digest(png) != q["image_sha256"] or digest(body) != body_hash:
        raise RuntimeError("panel or payload mismatch")
    rec = dict(transmit(args.port, body, q["prompt"]), body_sha256=body_hash, request_id=key)
    seal(path, rec)
    return rec


def execute(args, folder, stage, design):
    """Send shuffled content once. The intentional serial/parallel replicates bypass coalescing."""
    groups, ids = defaultdict(dict), {}
    for q in design:
        repeat = stage == "REPEAT"
        k = q["qid"] if repeat else q["body_sha256"]
        mode = "serial" if repeat and q["view"] < 8 else "parallel"
        groups[mode].setdefault(k, q)
        ids[q["qid"]] = k
    receipts = {}
    for mode in ("serial", "parallel"):
        with ThreadPoolExecutor(1 if mode == "serial" else 8) as pool:
            futures = [pool.submit(ask, args, folder, q, key) for key, q in groups[mode].items()]
            try:
                for future in as_completed(futures):
                    rec = future.result()
                    receipts[rec["request_id"]] = rec
                    if len(receipts) % 200 == 0:
                        print(stage, "complete", len(receipts), flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    seal(folder / "sealed.json", receipts)
    return [dict(q, **receipts[ids[q["qid"]]]) for q in design]


def run_stage(args, stage, arms):
    folder = args.work / stage
    report = args.work / "report" / stage
    preflight(args.port)
    if not (folder / "design.json").exists():
        design = prepare(args, folder, stage, arms)
    else:
        design = json.loads((folder / "design.json").read_bytes())
    original = sorted(jobs(stage, arms), key=lambda q: digest("send/" + q["qid"]))
    if len(design) != len(original) or any(any(q[k] != r[k] for k in r) for q, r in zip(design, original)):
        raise RuntimeError("stage design mismatch")
    seal(report / "queue.json", dict(arms=arms, count=len(design), sha256=digest(encode(design))))
    if not (report / "start.json").exists():
        seal(report / "start.json", dict(utc=now()))
    records = execute(args, folder, stage, design)
    if not (report / "end.json").exists():
        seal(report / "end.json", dict(utc=now()))
    for r in records:
        r["meaning"] = meaning(r, r["answer"])
    save(report / "answers.csv.gz", gzip.compress(csv_bytes(records), mtime=0))
    seal(report / "totals.json", dict(logical=len(records), images=len({r["image_sha256"] for r in records}),
                                      bodies=len({r["body_sha256"] for r in records}),
                                      requests=len({r["request_id"] for r in records}),
                                      answers=Counter(r["answer"] for r in records)))
    examples = set()
    for q in design:
        # A complete paired synthetic base per arm. No source traces or host logs.
        if q["f"] == q["b"] == 0 and q["view"] < 2 and q["image_sha256"] not in examples:
            examples.add(q["image_sha256"])
            png = (folder / "panels" / (q["file"] + ".png")).read_bytes()
            if digest(png) != q["image_sha256"]:
                raise RuntimeError("example mismatch")
            save(report / "examples" / (q["image_sha256"] + ".png"), png)
    if stage == "REPEAT":
        counts = defaultdict(Counter)
        for r in records:
            counts[r["case"] + ("_serial" if r["view"] < 8 else "_parallel")][r["answer"]] += 1
        result = dict(counts)
        if any(r["answer"].startswith("!") for r in records):
            raise RuntimeError("repeat transport/schema error, keep receipts and diagnose before SCREEN")
    else:
        result = score(stage, arms, records)
        save(report / "diagnostics.csv", csv_bytes(diagnostics(records)))
    seal(report / "decision.json", result)
    return result


def finish(work, summary):
    report = work / "report"
    seal(report / "summary.json", summary)
    for f in FILES:
        save(report / "code" / f, (HERE / f).read_bytes())
    # Include only generated receipts, synthetic examples and the fixed source list.
    paths = [report / "freeze.json", report / "summary.json"] + [report / "code" / f for f in FILES]
    stages = ["REPEAT", "SCREEN"] + (["CHECK"] if summary["status"] in ("SYNTHETIC_ONLY", "STOP_CHECK") else [])
    for stage in stages:
        names = ["queue.json", "start.json", "end.json", "answers.csv.gz", "totals.json", "decision.json"]
        if stage != "REPEAT":
            names.append("diagnostics.csv")
        paths.extend(report / stage / n for n in names)
        for png in sorted((report / stage / "examples").glob("*.png")):
            if digest(png.read_bytes()) != png.stem:
                raise ValueError("unexpected example")
            paths.append(png)
    files = {p.relative_to(report).as_posix(): p.read_bytes() for p in paths}
    files["SHA256SUMS"] = "".join(f"{digest(b)}  {n}\n" for n, b in files.items()).encode()
    out = work / "vlm_parallel_v4_results.zip"
    if out.exists():
        raise FileExistsError(out)
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    with zipfile.ZipFile(out) as z:
        if any(z.read(k) != v for k, v in files.items()):
            raise RuntimeError("ZIP readback failure")
    save(work / (out.name + ".sha256"), f"{digest(out.read_bytes())}  {out.name}\n".encode())
    print("Packaged locally", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="use an already running local vLLM service")
    ap.add_argument("--screen-only", action="store_true")
    ap.add_argument("--v3", type=Path, help="trusted pinned v3 code directory")
    ap.add_argument("--work", type=Path, help="dedicated new directory, or same unfinished run")
    ap.add_argument("--port", type=int, default=8013)
    ap.add_argument("--renderers", type=int, default=4)
    args = ap.parse_args()
    if not args.run:
        for stage in CFG["roots"]:
            counts = Counter(q["arm"] for q in jobs(stage))
            print(stage, sum(counts.values()), dict(counts))
        return
    if not args.work or not args.v3 or not 1 <= args.renderers <= 8:
        ap.error("--run requires --work, --v3 and 1 to 8 renderers")
    import fcntl
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / ".running").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze = args.work / "report" / "freeze.json"
        if (args.work / "vlm_parallel_v4_results.zip").exists():
            raise FileExistsError("already packaged, preserve this run")
        if not freeze.exists() and any(p.name != ".running" for p in args.work.iterdir()):
            raise ValueError("use an empty work directory")
        init_render(args.v3)
        seal(freeze, dict(screen_only=args.screen_only, code={f: digest((HERE / f).read_bytes()) for f in FILES},
                          python=platform.python_version(), dependencies={n: version(n) for n in
                          ("numpy", "matplotlib", "pillow", "scipy")}, protocol=CFG["version"]))
        run_stage(args, "REPEAT", MAIN)
        screen = run_stage(args, "SCREEN", MAIN)
        nominated = next_arms(screen)
        passed = [k for k, v in screen.items() if v["passed"]]
        summary = dict(screen_pass=passed, nominated=nominated, status="STOP_SCREEN", confirmed=[])
        if nominated:
            if args.screen_only:
                summary["status"] = "DEFERRED_CHECK"
            else:
                check = run_stage(args, "CHECK", nominated)
                summary["confirmed"] = [k for k in passed if check[k]["passed"]]
                summary["status"] = "SYNTHETIC_ONLY" if summary["confirmed"] else "STOP_CHECK"
        finish(args.work, summary)


if __name__ == "__main__":
    main()
