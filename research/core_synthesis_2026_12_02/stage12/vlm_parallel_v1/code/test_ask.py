"""CPU tests for parse.py, ask_local.py and audit.py with a fake local HTTP server.
    $PY -B test_ask.py      (or pytest -q test_ask.py)"""
import base64
import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_local as AL  # noqa: E402
import audit as AU  # noqa: E402
import parse as P  # noqa: E402

R_OK = '{"b1":"match","b2":"match","extra":"no"}'


# ------------------------------------------------------------------ prompts and schemas
def test_prompts_verbatim():
    for n in ("system.txt", "R.txt", "P.txt"):
        b = (P.PROMPTS / n).read_bytes()
        assert b.endswith(b"\n") and not b.endswith(b"\n\n") and b"\r" not in b
        b.decode("utf-8")
    plan = os.environ.get("VPLAN")
    if plan:
        src = (Path(plan) / "PROMPTS.md").read_text(encoding="utf-8")
        blocks = re.findall(r"^~~~text\n(.*?)\n~~~$", src, flags=re.S | re.M)
        assert [b + "\n" for b in blocks] == [P.system_text(), P.user_text("R"), (P.PROMPTS / "P.txt").read_text()]
        proto = json.loads((Path(plan) / "protocol.json").read_text())
        assert P.schema("R") == proto["vlm"]["schemas"]["R"]
        assert P.schema("P", ["b1", "b2", "b3"]) == proto["vlm"]["schemas"]["P_template"]
    u = P.user_text("P", ["b1", "b2"])
    assert "Candidate IDs: b1, b2." in u and "{ids}" not in u
    s = P.schema("P", ["b1"])
    assert s["properties"]["choice"]["enum"] == ["b1", "none", "unsure"]
    assert s["additionalProperties"] is False and s["required"] == ["choice", "recovery"]
    for bad in ([], ["b2", "b1"], ["c1"], ["b1", "b1"]):
        try:
            P.user_text("P", bad)
        except ValueError:
            continue
        raise AssertionError(bad)


# ------------------------------------------------------------------ parser edge cases
def test_parser():
    ids = ["b1", "b2"]
    cases = [
        ("R", R_OK, "ok", ""),
        ("R", " \n" + R_OK + "\n", "ok", ""),
        ("R", '{"b1":"mismatch","b2":"unsure","extra":"yes"}', "abstain_valid", "UNSURE"),
        ("R", "", "invalid", "EMPTY"),
        ("R", None, "invalid", "EMPTY"),
        ("R", '{"b1":"match","b2":"match"', "invalid", "NOT_JSON"),                      # truncated
        ("R", R_OK + R_OK, "invalid", "TRAILING_TEXT"),                                   # double JSON
        ("R", R_OK + " ok", "invalid", "TRAILING_TEXT"),
        ("R", "```json\n" + R_OK + "\n```", "invalid", "NOT_JSON"),
        ("R", '{"b1":"match","b1":"match","b2":"match","extra":"no"}', "invalid", "DUPLICATE_KEY"),
        ("R", '{"b1":"match","b2":"match","extra":"no","why":"x"}', "invalid", "KEYS"),
        ("R", '{"b1":"match","b2":"match"}', "invalid", "KEYS"),
        ("R", '{"choice":"b1","recovery":"yes"}', "invalid", "KEYS"),                     # opposite fields
        ("R", '{"b1":"same","b2":"match","extra":"no"}', "invalid", "UNKNOWN_CODE:b1"),
        ("R", '{"b1":1,"b2":"match","extra":"no"}', "invalid", "UNKNOWN_CODE:b1"),
        ("R", '[1]', "invalid", "NOT_OBJECT"),
        ("P", '{"choice":"b1","recovery":"yes"}', "ok", ""),
        ("P", '{"choice":"none","recovery":"no"}', "ok", ""),
        ("P", '{"choice":"b3","recovery":"yes"}', "invalid", "UNKNOWN_CODE:choice"),      # unknown ID
        ("P", '{"choice":"A","recovery":"yes"}', "invalid", "UNKNOWN_CODE:choice"),
        ("P", '{"choice":"unsure","recovery":"unsure"}', "abstain_valid", "UNSURE"),
        ("P", '{"b1":"match","b2":"match","extra":"no"}', "invalid", "KEYS"),             # opposite fields
    ]
    for task, text, st, det in cases:
        obj, s, d = P.parse_text(text, task, ids)
        assert (s, d) == (st, det), (task, text, s, d)
        assert (obj is None) == (st == "invalid")


def test_actions():
    assert P.r_e({"b1": "match", "b2": "match", "extra": "no"}) == -1
    assert P.r_e({"b1": "mismatch", "b2": "mismatch", "extra": "yes"}) == 1
    for t in (("match", "mismatch", "no"), ("match", "match", "unsure"), ("mismatch", "mismatch", "no"),
              ("match", "match", "yes"), ("unsure", "unsure", "unsure")):
        assert P.r_e(dict(zip(P.R_FIELDS, t))) == 0
    assert P.r_e(None) == 0
    assert P.r_consistent({"b1": "match", "b2": "match", "extra": "yes"}) is False
    m = {"b1": 40, "b2": 77}
    assert P.p_add({"choice": "b2", "recovery": "yes"}, m) == 77
    assert P.p_add({"choice": "b2", "recovery": "no"}, m) is None
    assert P.p_add({"choice": "none", "recovery": "yes"}, m) is None
    assert P.p_add({"choice": "unsure", "recovery": "yes"}, m) is None
    assert P.p_add(None, m) is None
    assert P.swap_back_r({"b1": "match", "b2": "mismatch", "extra": "no"}) == \
        {"b1": "mismatch", "b2": "match", "extra": "no"}


def test_primary_first_flow():
    r = lambda a, h, s: dict(attempt=a, http_status=h, status=s)  # noqa: E731
    assert P.primary([r(1, 200, "invalid"), r(2, 200, "ok")])["status"] == "invalid"
    assert P.primary([r(1, None, "no_http")]) is None
    assert P.primary([r(1, None, "timeout"), r(2, 200, "ok")])["attempt"] == 2
    assert P.primary([r(1, None, "no_http"), r(2, None, "no_http")])["attempt"] == 2
    assert P.primary([r(1, 500, "other")])["status"] == "other"
    assert P.primary([r(1, 200, "timeout")])["attempt"] == 1          # status received, body timed out: final
    assert P.primary([r(1, 302, "other")])["attempt"] == 1


def test_url_policy():
    lo = AL.LOOPBACK
    assert lo == str(ipaddress.ip_address(2130706433)) and ipaddress.ip_address(lo).is_loopback
    assert AL.check_url(AL.DEFAULT_URL) and AL.check_url(f"http://{lo}:1234")
    other = str(ipaddress.IPv4Address(0x0A000001))
    for bad in ("http://localhost:8000/v1", f"https://{lo}:8000/v1", f"http://user@{lo}:8000/v1",
                f"http://u:pw@{lo}:8000/v1", f"http://{lo}/v1", f"http://{lo}:80a/v1", f"http://{lo}:0/v1",
                f"http://{lo}:99999/v1", f"http://{lo}.example:8000/v1", "http://[::1]:8000/v1",
                f"http://{lo}:8000/v1?x=1", f"http://{lo}:8000/v1#f", f"http://{other}:8000/v1",
                "http://2130706433:8000/v1", f"http://{lo}:+80/v1", f"ftp://{lo}:21/"):
        try:
            AL.check_url(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    tmp, rows = _setup(1)
    f = Fake()
    try:
        for bad in ("http://localhost:" + f.url.rsplit(":", 1)[1], f.url.replace("http://", "http://u@")):
            args = ["--stage", "dev", "--task", "FR", "--url", bad, "--no-gpu-check", "--timeout", "1"]
            try:
                AL.main(args)
            except SystemExit as e:
                assert e.code == 10
            else:
                raise AssertionError(bad)
        assert not f.seen
    finally:
        f.close()


def test_no_proxy_no_redirect_and_body_timeout_final():
    tmp, rows = _setup(3)
    f, proxy = Fake(), Fake()
    keep = {k: os.environ.get(k) for k in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY", "no_proxy", "NO_PROXY")}
    try:
        for k in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ[k] = proxy.base
        for k in ("no_proxy", "NO_PROXY"):
            os.environ.pop(k, None)
        sh = [r["image_sha256"] for r in rows]
        f.beh[sh[0]] = ["redirect", "ok:" + R_OK]
        f.beh[sh[1]] = ["slowbody", "ok:" + R_OK]
        assert _ask(f) == 0
        assert not proxy.seen and not proxy.gets, "proxy must never be used"
        assert not f.gets, "redirect must not be followed"
        recs = P.load_jsonl(tmp / "private" / "answers" / "dev" / "FR.jsonl")
        by = {}
        for r in recs:
            by.setdefault(r["question_id"], []).append(r)
        q = [r["question_id"] for r in rows]
        assert [(r["attempt"], r["http_status"], r["status"], r["detail"]) for r in by[q[0]]] == \
            [(1, 302, "other", "HTTP_302")]
        assert [(r["attempt"], r["http_status"], r["status"]) for r in by[q[1]]] == [(1, 200, "timeout")]
        assert "TIMEOUT_READING_BODY" in by[q[1]][0]["error"]
        assert [r["status"] for r in by[q[2]]] == ["ok"]
        n = len(f.seen)
        assert _ask(f) == 0 and len(f.seen) == n                 # resume: both received statuses are final
        idx = {r["question_id"]: r for r in P.index_rows(recs)}
        assert (idx[q[1]]["status"], idx[q[1]]["final_attempt"], idx[q[1]]["e"]) == ("timeout", 1, 0)
        assert (idx[q[0]]["status"], idx[q[0]]["http_status"]) == ("other", 302)
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        f.close()
        proxy.close()


# ------------------------------------------------------------------ fake server
class Fake:
    """behaviours[image_sha] = list consumed per request: 'ok:<text>', 'nohttp', 'sleep', 'http500', 'http429',
    'len:<text>' (finish_reason length).  Default: R_OK."""

    def __init__(self):
        self.beh, self.seen, self.gets, self.lock = {}, [], [], threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                with fake.lock:
                    fake.gets.append(self.path)
                self._send(200, {"followed": True})

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                raw = self.rfile.read(n)
                body = json.loads(raw)
                if self.path.endswith("/tokenize"):
                    return self._send(200, {"count": 100})
                url = body["messages"][1]["content"][0]["image_url"]["url"]
                img = hashlib.sha256(base64.b64decode(url.split(",", 1)[1])).hexdigest()
                with fake.lock:
                    fake.seen.append((img, hashlib.sha256(raw).hexdigest(), body))
                    q = fake.beh.get(img) or []
                    b = q.pop(0) if q else "ok:" + R_OK
                if b == "nohttp":
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return
                if b == "redirect":
                    self.send_response(302)
                    self.send_header("Location", fake.base + "/followed")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if b == "slowbody":            # status line + headers, then the body stalls past the timeout
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.flush()
                    time.sleep(2.5)
                    return
                if b == "sleep":
                    time.sleep(2.5)
                    return self._send(200, {"choices": []})
                if b.startswith("http"):
                    return self._send(int(b[4:]), {"error": "x"})
                fin = "length" if b.startswith("len:") else "stop"
                text = b.split(":", 1)[1]
                self._send(200, {"model": AL.MODEL, "choices": [{"message": {"content": text}, "finish_reason": fin}],
                                 "usage": {"prompt_tokens": 1500, "completion_tokens": 12}})

            def _send(self, code, obj):
                d = json.dumps(obj).encode()
                try:
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(d)))
                    self.end_headers()
                    self.wfile.write(d)
                except OSError:
                    pass

        self.srv = ThreadingHTTPServer((AL.LOOPBACK, 0), H)
        self.base = f"http://{AL.LOOPBACK}:{self.srv.server_address[1]}"
        self.url = self.base + "/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def _setup(n=4, task="FR"):
    import render as RD
    import numpy as np
    tmp = Path(tempfile.mkdtemp())
    os.environ["VWORK"] = str(tmp)
    rows = []
    for i in range(n):
        v = np.linspace(0, 1, 180) * (i + 1) / n
        if task in ("FR", "R"):
            png = RD.render_r(v, v[::-1], v)
            ids, idm = [], {"B1": "b1", "B2": "b2"}
        else:
            png = RD.render_p(np.tile(v, 2), [100, 200], 150, {"b1": 160, "b2": 140})
            ids, idm = ["b1", "b2"], {"b1": 160, "b2": 140}
        qid = f"{task}-dev-{i:08x}"
        path, h = RD.write_png(tmp, "dev", task, qid, "main", png)
        rows.append(RD._row("dev", task, qid, "main", path, h, ids, idm, None, "x"))
    RD.merge_index(tmp, "dev", rows)
    return tmp, rows


def _ask(fake, task="FR", variant="main", extra=()):
    args = ["--stage", "dev", "--task", task, "--variant", variant, "--url", fake.url, "--no-gpu-check",
            "--timeout", "1", "--workers", "3"] + list(extra)
    try:
        AL.main(args)
    except SystemExit as e:
        return e.code
    return 0


def test_run_resume_retry_and_failures():
    tmp, rows = _setup(5)
    f = Fake()
    try:
        sh = [r["image_sha256"] for r in rows]
        f.beh[sh[1]] = ["nohttp", "ok:" + R_OK]                  # retried once, identical body
        f.beh[sh[2]] = ["http500"]                               # HTTP answer: no retry
        f.beh[sh[3]] = ["sleep", "sleep"]                        # timeout twice -> 2 attempts, then stop
        f.beh[sh[4]] = ['len:{"b1":"match","b2":"ma']           # truncated by length: invalid, no retry
        assert _ask(f) == 0
        recs = P.load_jsonl(tmp / "private" / "answers" / "dev" / "FR.jsonl")
        by = {}
        for r in recs:
            by.setdefault(r["question_id"], []).append(r)
        q = [r["question_id"] for r in rows]
        assert [r["status"] for r in by[q[0]]] == ["ok"]
        assert [r["status"] for r in by[q[1]]] == ["no_http", "ok"]
        assert by[q[1]][0]["body_sha256"] == by[q[1]][1]["body_sha256"]
        assert [r["status"] for r in by[q[2]]] == ["other"] and by[q[2]][0]["http_status"] == 500
        assert [r["status"] for r in by[q[3]]] == ["timeout", "timeout"]
        assert [(r["status"], r["detail"]) for r in by[q[4]]] == [("invalid", "NOT_JSON")]
        assert by[q[0]][0]["image_tokens"] == 1400
        sent = [s for s in f.seen if s[0] == sh[1]]
        assert len(sent) == 2 and sent[0][1] == sent[1][1]
        b = f.seen[0][2]
        assert b["temperature"] == 0 and b["top_p"] == 1 and b["seed"] == 26011 and b["max_tokens"] == 96
        assert b["chat_template_kwargs"] == {"enable_thinking": False}
        assert b["response_format"]["json_schema"]["schema"] == P.schema("FR")
        assert b["messages"][0]["content"] == P.system_text()
        assert b["messages"][1]["content"][1]["text"] == P.user_text("FR") and len(b["messages"]) == 2
        n = len(f.seen)
        assert _ask(f) == 0                                       # resume: nothing re-asked
        assert len(f.seen) == n
        P.write_index("dev")
        import csv
        idx = list(csv.DictReader(open(tmp / "private/answers/dev/answers_index.csv")))
        assert len(idx) == 5
        st = {r["question_id"]: (r["status"], r["final_attempt"], r["e"]) for r in idx}
        assert st[q[0]] == ("ok", "1", "-1") and st[q[1]] == ("ok", "2", "-1") and st[q[3]] == ("timeout", "2", "0")
        # identical repeat bypasses the cache under a new key, same body
        assert _ask(f, variant="audit_repeat", extra=["--limit", "1"]) == 0
        assert len(f.seen) == n + 1 and f.seen[-1][1] in {s[1] for s in f.seen[:n]}
    finally:
        f.close()


def test_resume_after_crash_does_attempt_two_only():
    tmp, rows = _setup(1)
    f = Fake()
    try:
        f.beh[rows[0]["image_sha256"]] = ["nohttp"]
        # simulate a crash after attempt 1: run with --limit and a server that drops, then truncate attempt 2
        assert _ask(f) == 0
        p = tmp / "private/answers/dev/FR.jsonl"
        lines = p.read_text().splitlines()
        assert len(lines) == 2
        p.write_text(lines[0] + "\n")
        n = len(f.seen)
        assert _ask(f) == 0
        recs = P.load_jsonl(p)
        assert [r["attempt"] for r in recs] == [1, 2] and len(f.seen) == n + 1
        assert _ask(f) == 0 and len(f.seen) == n + 1
    finally:
        f.close()


def test_aborts_digest_mixing_settings_429():
    tmp, rows = _setup(2)
    f = Fake()
    try:
        p = tmp / rows[0]["path"]
        good = p.read_bytes()
        p.write_bytes(good + b"x")                                 # image digest mismatch
        assert _ask(f) == 10 and not f.seen
        assert (tmp / "private/answers/dev/quarantine.jsonl").exists()
        p.write_bytes(good)
        out = tmp / "private/answers/dev/FR.jsonl"
        out.write_text(json.dumps(dict(task="FP", question_id="x", variant="main", cache_key="k", attempt=1)) + "\n")
        assert _ask(f) == 10 and not f.seen                       # mixed tasks
        out.unlink()
        assert _ask(f) == 0
        n = len(f.seen)
        assert _ask(f, extra=["--structured", "guided_json"]) == 10 and len(f.seen) == n   # changed settings
        tmp2, rows2 = _setup(1)
        f.beh[rows2[0]["image_sha256"]] = ["http429"]
        assert _ask(f) == 10
    finally:
        f.close()


def test_p_task_and_audit_consistency():
    tmp, rows = _setup(3, task="P")
    f = Fake()
    try:
        for r in rows:
            f.beh[r["image_sha256"]] = ['ok:{"choice":"b1","recovery":"yes"}'] * 3
        assert _ask(f, task="P") == 0
        b = f.seen[0][2]
        assert b["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"] == \
            ["b1", "b2", "none", "unsure"]
        assert "Candidate IDs: b1, b2." in b["messages"][1]["content"][1]["text"]
        sel = AU.select("dev")
        assert len(sel["P"]) == 3 and sel["R"] == []
        assert sel["P"] == sorted(sel["P"], key=lambda q: AU.audit_rank("P", q))
        assert _ask(f, task="P", variant="audit_repeat", extra=["--qids", str(tmp / "private/audit/dev/P_qids.txt")]) == 0
        rows_c, summ = AU.consistency("dev")
        s = summ["P/audit_repeat"]
        assert s["compared"] == 3 and s["agree"] == 3 and s["same_image"] == 3
        assert summ["P/audit_cycle"]["compared"] == 0
        idx = {(r["question_id"], r["variant"]): r for r in P.index_rows(P.load_jsonl(tmp / "private/answers/dev/P.jsonl"))}
        assert all(r["add_t"] == 160 for r in idx.values())
    finally:
        f.close()


if __name__ == "__main__":
    k = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            k += 1
            print("ok", name, flush=True)
    print("PASSED", k)
