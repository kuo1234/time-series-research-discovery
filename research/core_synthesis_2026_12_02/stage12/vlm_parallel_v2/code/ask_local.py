"""Ask the local vLLM server (IPv4 loopback only) once per (question, variant); log every attempt.

    python ask_local.py --stage dev --task R|P|FR|FP|smokeR|smokeP --variant main|audit_swap|audit_cycle|
           audit_repeat|far|smoke [--qids FILE] [--workers 8] [--limit N] [--url http://<loopback>:8000/v1]

Requests come from private/render/<stage>/render_index.csv (rows of this task and variant; audit_repeat re-sends
the identical main request under a new cache key).  One image, system + user text, enum-constrained JSON schema,
temperature 0, top_p 1, seed 26011, thinking off, max_tokens 96, timeout 600 s, no history.  The identical
request body is re-sent once only when attempt 1 got no HTTP response (connection error or timeout before a
status line); a received status (also 3xx, 5xx, or a body that times out after the status) is final.
Transport: IPv4 loopback literal only (built at runtime), explicit numeric port, no userinfo, no proxy (also
ignores *_proxy env), redirects are never followed.
Attempts are appended to private/answers/<stage>/<task>.jsonl (one JSON line each); resume skips cache keys
whose first flow is finished, and aborts on mixed tasks, changed settings for a finished question, image
digest mismatches, HTTP 429, or a missing $VWORK/GPU_OK.
"""
import argparse
import base64
import csv
import http.client
import ipaddress
import json
import os
import socket
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import parse as P

MODEL = "qwen4-35b-a3b-fp8"
REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
SETTINGS = dict(temperature=0, top_p=1, seed=26011, max_tokens=96, enable_thinking=False, n=1,
                timeout_s=600, structured="response_format.json_schema.strict", images=1, history=False)
VARIANTS = ("main", "audit_swap", "audit_cycle", "audit_repeat", "far", "smoke")
LOOPBACK = str(ipaddress.IPv4Address(0x7F000001))      # no IP literal in source
DEFAULT_URL = f"http://{LOOPBACK}:8000/v1"


def check_url(url):
    """Accept only http://<IPv4 loopback>:<numeric port>[/path] with no userinfo, query or fragment."""
    u = urllib.parse.urlsplit(url)
    host, _, port = u.netloc.rpartition(":")
    if (u.scheme != "http" or "@" in u.netloc or host != LOOPBACK or not port.isdigit() or
            not 0 < int(port) < 65536 or u.query or u.fragment or u.hostname != LOOPBACK):
        raise ValueError("local loopback URL required (http://<loopback>:<port>/...)")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None              # 3xx is surfaced as an HTTPError (a received status, final)


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


class Abort(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def build(task, row, settings=SETTINGS):
    """(request digest dict, body bytes) for one render-index row; deterministic."""
    ids = json.loads(row["ids"]) if row["ids"] else []
    idm = json.loads(row["id_map"]) if row["id_map"] else {}
    sysmsg, user, sch = P.system_text(), P.user_text(task, ids), P.schema(task, ids)
    body = {"model": MODEL,
            "messages": [{"role": "system", "content": sysmsg},
                         {"role": "user", "content": [
                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,{IMAGE}"}},
                             {"type": "text", "text": user}]}],
            "temperature": settings["temperature"], "top_p": settings["top_p"], "seed": settings["seed"],
            "max_tokens": settings["max_tokens"], "n": settings["n"], "stream": False,
            "chat_template_kwargs": {"enable_thinking": settings["enable_thinking"]}}
    so = settings["structured"]
    if so == "response_format.json_schema.strict":
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "answer", "schema": sch, "strict": True}}
    elif so == "structured_outputs.json":
        body["structured_outputs"] = {"json": sch}
    elif so == "guided_json":
        body["guided_json"] = sch
    else:
        raise ValueError(so)
    digest = dict(task=task, question_id=row["question_id"], prompt_version=P.PROMPT_VERSION,
                  system_sha256=P.sha(sysmsg), user_sha256=P.sha(user), prompt_sha256=P.sha(sysmsg + user),
                  schema_sha256=P.sha(P.canon(sch)), image_sha256=row["image_sha256"],
                  layout_version=row["layout_version"], id_map=idm, ids=ids, model=MODEL, repo=REPO,
                  revision=REVISION, settings=settings)
    return digest, body


def cache_key(digest, variant):
    return P.sha(P.canon(dict(digest, variant=variant)))


def body_bytes(body, png):
    s = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return s.replace("{IMAGE}", base64.b64encode(png).decode("ascii"), 1).encode("utf-8")


def post(url, data, timeout):
    """-> (http_status or None, payload dict or None, error str, kind) with kind in ok/http_error/no_http/timeout/other."""
    check_url(url)
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        resp = _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = e.read()[:500].decode("utf-8", "replace")
        except Exception:
            msg = ""
        return e.code, None, msg, "http_error"
    except (socket.timeout, TimeoutError) as e:
        return None, None, "TIMEOUT " + repr(e)[:200], "timeout"
    except urllib.error.URLError as e:
        r = getattr(e, "reason", e)
        if isinstance(r, (socket.timeout, TimeoutError)) or "timed out" in str(r):
            return None, None, "TIMEOUT " + repr(r)[:200], "timeout"
        return None, None, repr(r)[:200], "no_http"
    except (ConnectionError, http.client.HTTPException, OSError) as e:
        return None, None, repr(e)[:200], "no_http"
    status = resp.status
    try:
        raw = resp.read()
    except (socket.timeout, TimeoutError) as e:
        return status, None, "TIMEOUT_READING_BODY " + repr(e)[:200], "timeout"
    except Exception as e:
        return status, None, "READ " + repr(e)[:200], "other"
    try:
        return status, json.loads(raw), "", "ok"
    except ValueError:
        return status, None, "BODY_NOT_JSON " + raw[:200].decode("utf-8", "replace"), "other"


def one_attempt(url, task, qid, variant, attempt, digest, ck, data, ids, timeout, text_tokens):
    t0 = time.monotonic()
    status, out, err, k = post(url.rstrip("/") + "/chat/completions", data, timeout)
    lat = round(time.monotonic() - t0, 3)
    rec = dict(question_id=qid, task=task, variant=variant, attempt=attempt, cache_key=ck, request=digest,
               body_sha256=P.sha(data), http_status=status, raw_text=None, finish_reason=None, parsed=None,
               status=None, detail="", error=err, latency_s=lat, prompt_tokens=None, completion_tokens=None,
               image_tokens=None, reasoning_chars=None, response_model=None, utc=utc())
    if k in ("no_http", "timeout"):
        rec["status"] = k
        return rec
    if k != "ok":
        rec["status"] = "other"
        rec["detail"] = "HTTP_%s" % status if k == "http_error" else "BAD_BODY"
        return rec
    try:
        c = out["choices"][0]
        m = c.get("message") or {}
        u = out.get("usage") or {}
        rc = m.get("reasoning_content") or m.get("reasoning") or ""
        rec.update(raw_text=m.get("content"), finish_reason=c.get("finish_reason"), reasoning_chars=len(rc),
                   prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                   response_model=out.get("model"))
    except Exception as e:
        rec.update(status="other", detail="BAD_PAYLOAD", error=repr(e)[:200])
        return rec
    if rec["response_model"] != MODEL:
        rec.update(status="other", detail="MODEL_MISMATCH")
        return rec
    if text_tokens is not None and rec["prompt_tokens"] is not None:
        rec["image_tokens"] = rec["prompt_tokens"] - text_tokens
    obj, st, det = P.parse_text(rec["raw_text"], task, ids)
    if rc:                      # thinking must be off; flagged (smoke checks it), the answer itself is kept
        det = (det + ";" if det else "") + "REASONING_PRESENT"
    if rec["finish_reason"] not in (None, "stop") and st != "invalid":
        det = (det + ";" if det else "") + "FINISH_" + str(rec["finish_reason"])
    rec.update(parsed=obj, status=st, detail=det)
    return rec


def text_only_tokens(url, task, ids):
    """Prompt tokens of the same chat without the image (vLLM /tokenize); None if unavailable."""
    body = {"model": MODEL, "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": P.system_text()},
                         {"role": "user", "content": [{"type": "text", "text": P.user_text(task, ids)}]}]}
    base = url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    st, out, _, k = post(base + "/tokenize", json.dumps(body).encode(), 60)
    if k == "ok" and isinstance(out, dict) and "count" in out:
        return int(out["count"])
    return None


def gpu_ok(root):
    return (root / "GPU_OK").exists()


def load_rows(root, stage, task, variant, qids):
    want_task = task
    want_var = "main" if variant == "audit_repeat" else variant
    rows = [r for r in csv_rows(root / "private" / "render" / stage / "render_index.csv")
            if r["task"] == want_task and r["variant"] == want_var]
    if qids is not None:
        rows = [r for r in rows if r["question_id"] in qids]
    return sorted(rows, key=lambda r: r["question_id"])


def csv_rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(a):
    root = Path(os.environ["VWORK"])
    try:
        check_url(a.url)
    except ValueError as e:
        raise Abort(str(e))
    if not a.no_gpu_check and not gpu_ok(root):
        raise Abort("NO_GPU_OK")
    P.kind(a.task)
    settings = dict(SETTINGS, structured=a.structured)
    out_dir = root / "private" / "answers" / a.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.task}.jsonl"
    qids = set(Path(a.qids).read_text().split()) if a.qids else None
    rows = load_rows(root, a.stage, a.task, a.variant, qids)
    old = P.load_jsonl(out)
    if any(r["task"] != a.task for r in old):
        raise Abort("answer file contains other tasks")
    by_ck, by_qv = {}, {}
    for r in old:
        by_ck.setdefault(r["cache_key"], []).append(r)
        by_qv.setdefault((r["question_id"], r["variant"]), set()).add(r["cache_key"])
    todo = []
    for row in rows:
        digest, body = build(a.task, row, settings)
        ck = cache_key(digest, a.variant)
        png = (root / row["path"]).read_bytes()
        if P.sha(png) != row["image_sha256"]:
            quarantine(out_dir, dict(question_id=row["question_id"], variant=a.variant, task=a.task,
                                     error="IMAGE_DIGEST_MISMATCH", path=row["path"], utc=utc()))
            raise Abort("IMAGE_DIGEST_MISMATCH " + row["question_id"])
        others = by_qv.get((row["question_id"], a.variant), set()) - {ck}
        if others:
            raise Abort("existing answers for %s/%s under different settings" % (row["question_id"], a.variant))
        recs = by_ck.get(ck, [])
        if recs and P.primary(recs) is not None:
            continue
        nxt = 1 if not recs else 2
        if len(recs) >= 2:
            raise Abort("unexpected attempts for " + ck)
        todo.append((row, digest, ck, body, png, nxt))
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f"TODO {len(todo)} of {len(rows)} ({a.task}/{a.variant}); workers={a.workers}", flush=True)
    tok_cache = {}
    lock = threading.Lock()
    stop = threading.Event()
    done_recs = []
    t_start = time.monotonic()

    def text_tokens(ids):
        k = tuple(ids)
        with lock:
            if k in tok_cache:
                return tok_cache[k]
        v = text_only_tokens(a.url, a.task, ids)
        with lock:
            tok_cache[k] = v
        return v

    def write(rec):
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            done_recs.append(rec)
            n = len(done_recs)
            if n % 50 == 0:
                print(f"{n} attempts {time.monotonic() - t_start:.0f}s", flush=True)

    def job(item):
        row, digest, ck, body, png, nxt = item
        if stop.is_set():
            return
        if not a.no_gpu_check and not gpu_ok(root):
            stop.set()
            return
        ids = digest["ids"]
        data = body_bytes(body, png)
        tt = text_tokens(ids)
        for attempt in range(nxt, 3):
            rec = one_attempt(a.url, a.task, row["question_id"], a.variant, attempt, digest, ck, data, ids,
                              a.timeout, tt)
            rec["stage"] = a.stage
            write(rec)
            if rec["http_status"] == 429:
                stop.set()
                return
            if rec["status"] not in ("no_http", "timeout") or rec["http_status"] is not None:
                return

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job, todo))
    wall = time.monotonic() - t_start
    lats = sorted(r["latency_s"] for r in done_recs if r["http_status"] is not None)
    st = {}
    for r in done_recs:
        st[r["status"]] = st.get(r["status"], 0) + 1
    summ = dict(utc=utc(), stage=a.stage, task=a.task, variant=a.variant, workers=a.workers, attempts=len(done_recs),
                wall_s=round(wall, 2), status=st,
                p50_s=round(statistics.median(lats), 3) if lats else None,
                p95_s=round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 3) if lats else None,
                per_request_s=round(wall / len(done_recs), 3) if done_recs else None,
                image_tokens=sorted({r["image_tokens"] for r in done_recs if r["image_tokens"] is not None}),
                prompt_tokens=sorted({r["prompt_tokens"] for r in done_recs if r["prompt_tokens"] is not None}),
                completion_tokens_max=max([r["completion_tokens"] or 0 for r in done_recs], default=None),
                text_only_tokens={",".join(k): v for k, v in tok_cache.items()})
    with open(out_dir / "runs.jsonl", "a") as f:
        f.write(json.dumps(summ, sort_keys=True) + "\n")
    print("RUN", json.dumps(summ, sort_keys=True), flush=True)
    if any(r["http_status"] == 429 for r in done_recs):
        raise Abort("HTTP 429 quota/rate limit: stopped")
    if stop.is_set():
        raise Abort("GPU_OK disappeared: stopped after in-flight requests")
    return summ


def quarantine(out_dir, rec):
    with open(out_dir / "quarantine.jsonl", "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--task", required=True, choices=P.R_TASKS + P.P_TASKS)
    ap.add_argument("--variant", default="main", choices=VARIANTS)
    ap.add_argument("--qids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=float, default=SETTINGS["timeout_s"])
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--structured", default=SETTINGS["structured"],
                    choices=("response_format.json_schema.strict", "structured_outputs.json", "guided_json"))
    ap.add_argument("--no-gpu-check", action="store_true", help="tests only (fake server)")
    a = ap.parse_args(argv)
    if a.timeout != SETTINGS["timeout_s"] and not a.no_gpu_check:
        sys.exit("timeout is fixed at 600 s")
    try:
        run(a)
    except Abort as e:
        print("ABORT", e, flush=True)
        sys.exit(10)


if __name__ == "__main__":
    main()
