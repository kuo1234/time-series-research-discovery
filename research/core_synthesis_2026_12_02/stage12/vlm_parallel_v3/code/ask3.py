"""Send one sealed v3 question list to the local server and seal the raw answers. Transport is the v1 ask_local.

    $PY -B ask3.py STAGE TASK [--workers 8]

Identical requests (all settings, texts, image, view and map) are sent once. A second attempt is made only when no
HTTP response arrived. Restarting continues with the questions that were never sent.
"""
import argparse, base64, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_local as A, vp_common as C, decision as D

HERE = Path(__file__).resolve().parent
PROMPT_VERSION, PORT = "vlm_parallel_v3@013f3092", 8013
URL = A.DEFAULT_URL.replace(":8000", f":{PORT}")
sha = lambda b: hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()
canon = lambda o: json.dumps(o, sort_keys=True, separators=(",", ":"))


class P:
    """The parts of the old parser module that ask_local.one_attempt calls."""
    sha = staticmethod(sha)

    @staticmethod
    def parse_text(text, task, ids=()):
        st, lab = D.parse(task, text)
        return (None if lab is None else {"answer": lab}), "invalid" if st == "transport" else st, ""


A.P = P


def text(name):
    b = (HERE / "prompts" / name).read_bytes()
    if not b.endswith(b"\n") or b.endswith(b"\n\n"):
        raise ValueError("prompt must end with one LF: " + name)
    return b.decode()


def request(q):
    s, u, sc, st = text("system.txt"), text(q["task"] + ".txt"), D.SCHEMAS[q["task"]], A.SETTINGS
    body = {"model": A.MODEL, "messages": [{"role": "system", "content": s}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,{IMAGE}"}}, {"type": "text", "text": u}]}],
            "temperature": st["temperature"], "top_p": st["top_p"], "seed": st["seed"], "max_tokens": st["max_tokens"], "n": 1, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": sc, "strict": True}}}
    dg = dict(stage=q["stage"], task=q["task"], view=q["view"], prompt_version=PROMPT_VERSION, system_sha256=sha(s), user_sha256=sha(u), schema_sha256=sha(canon(sc)),
              image_sha256=q["image_sha256"], layout=q["layout"], map_sha256=sha(q["order"]), model=A.MODEL, revision=A.REVISION, model_files=PINS, settings=st)
    return dg, body, sha(canon(dg))


def pins():
    d = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots" / A.REVISION
    return {n: C.sha_file(d / n) for n in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "chat_template.jinja") if (d / n).exists()}


PINS = pins()


def final(recs):
    recs = sorted(recs, key=lambda r: r["attempt"])
    if [r["attempt"] for r in recs] not in ([1], [1, 2]):
        raise ValueError("attempt log is damaged")
    if recs[0]["http_status"] is None and recs[0]["status"] in ("no_http", "timeout"):
        return recs[1] if len(recs) == 2 else None
    if len(recs) == 2:
        raise ValueError("a received answer was asked again")
    return recs[0]


def code(r):
    """Raw letter for probe_gate: the enum, !INVALID for a malformed or cut answer, !TRANSPORT without a model answer."""
    if r["status"] in ("no_http", "timeout", "other"):
        return "!TRANSPORT"
    return "!INVALID" if r["status"] == "invalid" or r["finish_reason"] == "length" else r["parsed"]["answer"]


def run(root, stage, task, workers=8, url=URL, fake=False):
    qd, d = root / "private/queue" / stage, root / "private/answers" / stage
    seal, log = d / f"{task}.SEAL.json", d / f"{task}.jsonl"
    if seal.exists():
        print("already sealed", stage, task); return
    s = C.check_seal(qd / "SEAL.json", qd); d.mkdir(parents=True, exist_ok=True); A.check_url(url)
    if not 1 <= workers <= 8:
        raise SystemExit("at most 8 workers")
    if not fake and not A.gpu_ok(root):
        raise SystemExit("GPU_OK missing")
    qs = [json.loads(l) for l in open(qd / f"{task}.jsonl")]; assert len(qs) == s["counts"][task]
    req = [request(q) for q in qs]; todo, by = {}, {}
    for q, (dg, body, ck) in zip(qs, req):
        todo.setdefault(ck, (q, dg, body))
    for l in open(log) if log.exists() else []:
        r = json.loads(l); by.setdefault(r["cache_key"], []).append(r)
    if set(by) - set(todo):
        raise SystemExit("answers exist under other settings")
    m = req[0][1]["messages"]
    st, o, _, kind = A.post(url.rsplit("/v1", 1)[0] + "/tokenize", json.dumps(dict(model=A.MODEL, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False},
                            messages=[m[0], dict(role="user", content=[m[1]["content"][1]])])).encode(), 60)
    words = int(o["count"]) if kind == "ok" and "count" in o else None
    lock, stop, t0, n = threading.Lock(), threading.Event(), time.monotonic(), [0]

    def one(ck):
        q, dg, body = todo[ck]; recs = by.get(ck, [])
        if stop.is_set() or recs and final(recs) is not None:
            return
        png = (root / q["path"]).read_bytes()
        if sha(png) != q["image_sha256"]:
            stop.set(); raise SystemExit("image digest mismatch")
        data = json.dumps(body, sort_keys=True, separators=(",", ":")).replace("{IMAGE}", base64.b64encode(png).decode(), 1).encode()
        for at in range(len(recs) + 1, 3):
            if not fake and not A.gpu_ok(root):
                stop.set(); return
            r = A.one_attempt(url, task, q["question_id"], q["view"], at, dg, ck, data, (), A.SETTINGS["timeout_s"], words)
            with lock:
                if r["http_status"] != 429:
                    with open(log, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"); fh.flush(); os.fsync(fh.fileno())
                    by.setdefault(ck, []).append(r)
                n[0] += 1
                if n[0] % 100 == 0:
                    print(task, n[0], round(time.monotonic() - t0), "s", flush=True)
            if r["http_status"] == 429:
                stop.set(); return
            if r["http_status"] is not None:
                return
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    lat = sorted(r["latency_s"] for rs in by.values() for r in rs)
    with open(d / "runs.jsonl", "a") as fh:
        fh.write(json.dumps(dict(utc=C.utc(), stage=stage, task=task, questions=len(qs), unique_requests=len(todo), attempts=n[0], workers=workers, wall_s=round(time.monotonic() - t0, 2), p50_s=lat[len(lat) // 2] if lat else None,
                                 p95_s=lat[int(.95 * (len(lat) - 1))] if lat else None, image_tokens=sorted({r["image_tokens"] for rs in by.values() for r in rs if r["image_tokens"]}))) + "\n")
    if stop.is_set() or any(final(by.get(ck, [])) is None if ck in by else True for ck in todo):
        raise SystemExit("stopped before the end; rerun to continue")
    out = []
    for q, (dg, _, ck) in zip(qs, req):
        r = final(by[ck])
        out.append(dict({k: v for k, v in q.items() if k != "path"}, cache_key=ck, code=code(r), status=r["status"], detail=r["detail"], finish=r["finish_reason"], attempts=len(by[ck]), shared=int(todo[ck][0]["question_id"] != q["question_id"])))
    ix = d / f"{task}.index.jsonl"
    C.atomic_bytes(ix, "".join(json.dumps(r, sort_keys=True) + "\n" for r in out).encode())
    C.atomic_bytes(seal, C.dump(dict(utc=C.utc(), stage=stage, task=task, queue_seal=C.sha_file(qd / "SEAL.json"), files={p.name: C.sha_file(p) for p in (log, ix)}, questions=len(out), code=C.code_sha(("ask3.py", "ask_local.py", "decision.py")))))
    for p in (log, ix, seal):
        os.chmod(p, 0o400)
    print("SEALED", stage, task, len(out), "technical", sum(r["code"][0] == "!" for r in out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("task", choices=("L3", "G3", "R3")); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    run(C.WORK, a.stage, a.task, a.workers)
