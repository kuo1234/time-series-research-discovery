"""Send one sealed batch to the local server and seal the decisions. Transport and retry rule are v1 ask_local.

    $PY -B ask2.py {R,P,L,audit,smoke} {dev,confirm,U} [--workers 8]

One request per question. Only a request without any HTTP response is sent a second time. Finished questions are
skipped on restart; a question answered under other settings, image or prompt stops the run.
"""
import argparse, base64, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_local as A, vlm2 as V, vp_common as C, questions as Q, zoom as Z

A.P = V


def request(q):
    s, u, sc = V.system_text(q["task"]), V.user_text(q["task"], q["ids"]), V.schema(q["task"], q["ids"])
    st = A.SETTINGS
    body = {"model": A.MODEL, "messages": [{"role": "system", "content": s}, {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,{IMAGE}"}}, {"type": "text", "text": u}]}],
            "temperature": st["temperature"], "top_p": st["top_p"], "seed": st["seed"], "max_tokens": st["max_tokens"], "n": 1, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": sc, "strict": True}}}
    dg = dict(stage=q["stage"], task=q["task"], key=q.get("key"), question_id=q["question_id"], variant=q["variant"], prompt_version=V.PROMPT_VERSION, system_sha256=V.sha(s),
              user_sha256=V.sha(u), schema_sha256=V.sha(V.canon(sc)), image_sha256=q["image_sha256"], layout_version=q["layout_version"],
              ids=q["ids"], id_map=q["id_map"], model=A.MODEL, revision=A.REVISION, settings=st)
    return dg, body, V.sha(V.canon(dg))


def primary(recs):
    recs = sorted(recs, key=lambda r: r["attempt"])
    if [r["attempt"] for r in recs] not in ([1], [1, 2]):
        raise ValueError("attempt log is damaged")
    f = recs[0]
    if f["http_status"] is None and f["status"] in ("no_http", "timeout"):
        return recs[1] if len(recs) == 2 else None
    if len(recs) == 2:
        raise ValueError("a received answer was asked again")
    return f


def run(batch, stage, root, workers=8, url=A.DEFAULT_URL, fake=False):
    d = root / "private/answers" / stage
    d.mkdir(parents=True, exist_ok=True)
    seal, log = d / f"{batch}.SEAL.json", d / f"{batch}.jsonl"
    if seal.exists():
        print("already sealed", batch); return
    if not fake and not A.gpu_ok(root):
        raise SystemExit("GPU_OK missing")
    A.check_url(url)
    qs = Q.queue_of(root, stage, batch); req = [request(q) for q in qs]; by = {}
    if len({ck for *_, ck in req}) != len(req):
        raise ValueError("two questions share one cache key")
    for r in Z.jsonl(log) if log.exists() else []:
        by.setdefault(r["cache_key"], []).append(r)
    if set(by) - {ck for *_, ck in req}:
        raise SystemExit("answers exist under other settings")
    lock, stop, t0, n = threading.Lock(), threading.Event(), time.monotonic(), [0]
    tok = {}
    for q in qs:
        k = (V.KIND[q["task"]], len(q["ids"]))
        if k not in tok:
            _, body, _ = request(q); m = body["messages"]
            st, o, _, kind = A.post(url.rsplit("/v1", 1)[0] + "/tokenize", json.dumps(dict(model=A.MODEL, add_generation_prompt=True, chat_template_kwargs={"enable_thinking": False},
                                    messages=[m[0], dict(role="user", content=[m[1]["content"][1]])])).encode(), 60)
            tok[k] = int(o["count"]) if kind == "ok" and "count" in o else None

    def one(i):
        q, (dg, body, ck) = qs[i], req[i]
        recs = by.get(ck, [])
        if stop.is_set() or recs and primary(recs) is not None:
            return
        png = (root / q["path"]).read_bytes()
        if V.sha(png) != q["image_sha256"]:
            stop.set(); raise SystemExit("image digest mismatch " + q["question_id"])
        data = json.dumps(body, sort_keys=True, separators=(",", ":")).replace("{IMAGE}", base64.b64encode(png).decode(), 1).encode()
        for at in range(len(recs) + 1, 3):
            if not fake and not A.gpu_ok(root):
                stop.set(); return
            r = A.one_attempt(url, q["task"], q["question_id"], q["variant"], at, dg, ck, data, q["ids"], A.SETTINGS["timeout_s"], tok[V.KIND[q["task"]], len(q["ids"])])
            with lock:
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n"); fh.flush(); os.fsync(fh.fileno())
                by.setdefault(ck, []).append(r); n[0] += 1
                if n[0] % 200 == 0:
                    print(n[0], round(time.monotonic() - t0), "s", flush=True)
            if r["http_status"] == 429:
                stop.set(); return
            if r["http_status"] is not None:
                return
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(qs))))
    with open(d / "runs.jsonl", "a") as fh:
        lat = sorted(r["latency_s"] for rs in by.values() for r in rs)
        fh.write(json.dumps(dict(utc=C.utc(), batch=batch, attempts=n[0], wall_s=round(time.monotonic() - t0, 2), workers=workers, p50_s=lat[len(lat) // 2] if lat else None,
                                 p95_s=lat[int(.95 * (len(lat) - 1))] if lat else None, image_tokens=sorted({r["image_tokens"] for rs in by.values() for r in rs if r["image_tokens"]}))) + "\n")
    if stop.is_set():
        raise SystemExit("stopped; rerun to resume")
    out = []
    for q, (dg, _, ck) in zip(qs, req):
        r = primary(by[ck])
        if r is None:
            raise SystemExit("unfinished question; rerun")
        o = r["parsed"]
        if o is not None and q["variant"] == "swap":
            o = dict(o, b1=o["b2"], b2=o["b1"])
        out.append(dict({k: v for k, v in q.items() if k not in ("path", "view", "B1", "B2")}, cache_key=ck, attempts=len(by[ck]), status=r["status"], detail=r["detail"],
                        answer=o, action=V.action(o, q["task"], q["id_map"])))
    Z.write_jsonl(d / f"{batch}.index.jsonl", out)
    st = {}
    for r in out:
        k = f"{r['task']}/{r['variant']}/{r['status']}"; st[k] = st.get(k, 0) + 1
    files = [f"{batch}.jsonl", f"{batch}.index.jsonl"]
    if not log.exists():
        log.touch()
    C.atomic_bytes(seal, C.dump(dict(utc=C.utc(), stage=stage, batch=batch, queue_seal=C.sha_file(root / "private/queue" / stage / f"{batch}.SEAL.json"),
                                     files={f: C.sha_file(d / f) for f in files}, counts=st, code=C.code_sha(("ask2.py", "ask_local.py", "vlm2.py")))))
    for f in files + [seal.name]:
        os.chmod(d / f, 0o400)
    print(batch, stage, "SEALED", json.dumps(st))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("batch", choices=("R", "P", "L", "audit", "smoke")); ap.add_argument("stage", choices=("dev", "confirm", "U")); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); run(a.batch, a.stage, C.WORK, a.workers)
