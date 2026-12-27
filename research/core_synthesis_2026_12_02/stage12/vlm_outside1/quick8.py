"""Standalone synthetic missing-box probe. Run build, send and score separately."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import base64
import hashlib
import http.client
import json
import os
import socket
import sys
import time

ROOT = 7622719
MODEL = "qwen4-35b-a3b-fp8"
OPTIONS = list("ABCD") + ["NONE", "UNSURE"]
PROMPT = """The three plots show the SAME repeating signal, divided into four lettered zones.
Audit the CURRENT detector (blue boxes). The PRIOR detector (orange) may be wrong.
Is a sustained abnormal segment missing from CURRENT? Look for a sustained change
of baseline, amplitude or oscillation rate relative to the usual cycles in this trace.
Ignore isolated spikes and ordinary cycle variation. A box alone is not evidence.
Choose the letter of the zone containing the middle of the missing sustained change.
Choose NONE if no such change is missing, UNSURE if unclear. Return JSON only."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(name, data):
    with Path(name).open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    return sha(Path(name).read_bytes())


def load(name, pin):
    data = Path(name).read_bytes()
    assert sha(data) == pin
    return json.loads(data)


def draw(series, prior, current, view):
    from PIL import Image, ImageDraw, ImageFont
    import io
    im = Image.new("RGB", (1120, 660), "white")
    g = ImageDraw.Draw(im)
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
    labels = "DCBA" if view else "ABCD"
    rows = [("PRIOR", prior, "#b85b00"), ("CURRENT", current, "#1265bd")]
    if view:
        rows.reverse()
    for i, (tag, box, color) in enumerate([("SIGNAL", None, "#182634"), *rows]):
        y = 36 + 214*i
        g.text((8, y+83), tag, fill=color, font=font, anchor="lm")
        for j, letter in enumerate(labels):
            left = 120+240*j
            g.rectangle((left, y, left+240, y+166), outline="#a8b7c3")
            g.text((left+120, y-17), letter, fill="black", font=font, anchor="mm")
        if box:
            g.rectangle((120+2*box[0], y+2, 120+2*box[1], y+164), outline=color, width=4)
        g.line([(121+2*j, y+83-round(37*x)) for j, x in enumerate(series)], fill="#151e28", width=2)
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def payload(image):
    schema = dict(type="object", properties=dict(answer=dict(type="string", enum=OPTIONS)),
                  required=["answer"], additionalProperties=False)
    content = [dict(type="image_url", image_url=dict(url="data:image/png;base64,"+
               base64.b64encode(image).decode())), dict(type="text", text=PROMPT)]
    return json.dumps(dict(model=MODEL, messages=[dict(role="user", content=content)],
                           temperature=0, top_p=1, seed=26011, max_tokens=96, n=1, stream=False,
                           chat_template_kwargs=dict(enable_thinking=False),
                           response_format=dict(type="json_schema", json_schema=dict(
                               name="answer", schema=schema, strict=True))), sort_keys=True).encode()


def build():
    import numpy as np
    rng = np.random.default_rng(ROOT)
    Path("requests").mkdir()
    truth, queue = {}, []
    for j, kind in enumerate(("shift", "damped", "faster", "weak_shift")):
        for inject in (True, False):
            key = rng.bytes(8).hex()
            zone = (2, 0, 3, 1)[j]
            start = zone*120+int(rng.integers(14, 27))
            spike = ((zone+2) % 4)*120+int(rng.integers(42, 80))
            t = np.arange(480)
            phase = 2*np.pi*t/24 + rng.uniform(0, 2*np.pi)
            wave = .60*np.sin(phase)
            x = wave + .08*np.sin(t/32) + rng.normal(0, .047, len(t))
            x[spike] += 1.3
            if inject:
                sl = slice(start, start+84)
                x[sl] += (1.0, -.85*wave[sl], .6*np.sin(2*phase[sl])-wave[sl], -.35)[j]
            assert np.max(abs(x)) < 2.16
            truth[key] = dict(kind=kind, zone=zone if inject else None, decoy=zone)
            for mode in ("removed", "absent"):
                for view in (0, 1):
                    png = draw(x, (start-4, start+88) if mode == "removed" else None,
                               (spike-5, spike+6), view)
                    body = payload(png)
                    with (Path("requests")/sha(body)).open("xb") as f:
                        f.write(body)
                    queue.append(dict(key=key, mode=mode, view=view, body=sha(body), image=sha(png)))
    assert len(set(r["image"] for r in queue)) == len(queue) == 32
    rng.shuffle(queue)
    truth_hash = save("truth.json", truth)
    print("BUILT", save("inputs.json", dict(code=sha(Path(__file__).read_bytes()), root=ROOT,
                                             truth=truth_hash, queue=queue)))


def call(method, endpoint, body=None):
    conn = http.client.HTTPConnection(socket.inet_ntoa(socket.INADDR_LOOPBACK.to_bytes(4, "big")),
                                      8013, timeout=600)
    try:
        conn.request(method, endpoint, body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        data = res.read()
        assert res.status == 200
        return json.loads(data)
    finally:
        conn.close()


def ask(r):
    body = (Path("requests")/r["body"]).read_bytes()
    assert sha(body) == r["body"]
    start = time.time()
    result = call("POST", "/v1/chat/completions", body)
    h = save(Path("receipts")/r["body"], dict(start=start, end=time.time(), result=result))
    assert result["model"] == MODEL
    ch, = result["choices"]
    answer = json.loads(ch["message"]["content"])["answer"]
    assert ch["finish_reason"] == "stop" and answer in OPTIONS
    return dict(r, receipt=h, answer=answer)


def send(pin):
    cfg = load("inputs.json", pin)
    assert cfg["code"] == sha(Path(__file__).read_bytes())
    assert not Path("opened.json").exists()
    assert [m["id"] for m in call("GET", "/v1/models")["data"]] == [MODEL]
    Path("receipts").mkdir()
    with ThreadPoolExecutor(8) as workers:
        rows = list(workers.map(ask, cfg["queue"]))
    assert len({r["body"] for r in rows}) == len(rows) == 32
    print("SEALED", save("pred.json", dict(inputs=pin, rows=rows, end=time.time())))


def score(pin):
    pred = load("pred.json", pin)
    cfg = load("inputs.json", pred["inputs"])
    assert cfg["code"] == sha(Path(__file__).read_bytes())
    pairs = {}
    for q, r in zip(cfg["queue"], pred["rows"], strict=True):
        assert all(q[k] == r[k] for k in q)
        rec = load(Path("receipts")/r["body"], r["receipt"])
        assert rec["end"] <= pred["end"]
        assert json.loads(rec["result"]["choices"][0]["message"]["content"])["answer"] == r["answer"]
        tag = (r["key"], r["mode"])
        val = r["answer"]
        pairs.setdefault(tag, {})[r["view"]] = ("DCBA" if r["view"] else "ABCD").index(val) if val in list("ABCD") else val
    assert len(pairs) == 16 and all(set(x) == {0, 1} for x in pairs.values())
    save("opened.json", dict(seal=pin, at=time.time()))
    truth = load("truth.json", cfg["truth"])
    report = {}
    for (key, mode), votes in pairs.items():
        t = truth[key]
        answer = votes[0] if votes[0] == votes[1] else "split"
        outcome = ("abstain" if answer in ("split", "UNSURE") else
                   "none" if answer == "NONE" else "hit" if answer == t["zone"] else "wrong_zone")
        group = mode + ("_normal" if t["zone"] is None else "_long")
        report.setdefault(group, {})[t["kind"]] = outcome
    print("RESULT", save("result.json", report), report)
    for group, cases in sorted(report.items()):
        print(group, dict(Counter(cases.values())))


if __name__ == "__main__":
    if not __debug__ or os.nice(0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("use isolated CPU client")
    os.umask(0o077)
    {"build": build, "send": send, "score": score}[sys.argv[1]](*sys.argv[2:])
