"""One full-series image per arm, real development split only. No model fitting."""
import base64
import csv
import io
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from quick8 import MODEL, call, load, save, sha


ZONES = "ABCDEFGHIJKLMNOPQRST"
PROMPT = """Study the entire time series. The 20 equal time regions A through T
run from left to right. Find isolated ONE-SAMPLE anomalies, up or down: an
unexpected spike or dip with immediate return to the surrounding pattern.
Ignore sustained changes, ordinary noise and repeated normal peaks. Blue
outlines, when present, are fallible detector proposals. Search outside too.
Report the region letters of the three most convincing isolated anomalies,
strongest first, at most once per region. Use NONE for every unused field,
including all three when there is no convincing isolated anomaly."""
DETAIL = """
The four lower plots magnify parts of the same signal. Also answer each
inset independently. Which numbered sample (1 through 5) is an isolated
anomaly? Choose NONE if none of the numbered samples qualify. Select MULTIPLE
if more than one qualifies. Do not report unnumbered samples in these fields."""


def select(table):
    assert sha(table.read_bytes()) == "438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    blocked = {r["input_sha"] for r in rows if r["scope"] != "tune"}
    chosen = []
    for src, count in dict(YAHOO=3, Stock=2, TAO=1, WSD=1, SMD=1, SMAP=1).items():
        pool = [r for r in rows if r["source"] == src and r["scope"] == "tune"
                and "Synthetic" not in r["file"] and r["input_sha"] not in blocked]
        pool.sort(key=lambda r: sha(("OVERVIEW1|" + r["input_sha"]).encode()))
        assert len(pool) >= count
        chosen.extend(pool[:count])
    assert len({r["input_sha"] for r in chosen}) == 9
    return chosen


def proposals(outside, v4, v3):
    seal = load(outside/"seal.json", "5574c8d2b05190158a5de276bce4ab5ffe2bfb7ff11707b1765a199537d7b551")
    data = load(outside/"inputs.json", seal["input"])
    index = load(outside/"mapping.json", data["mapping"])
    maps = []
    for root, pin in ((v4, "ba66788e2be5a9b40c0c43b60abf764065791d93771d58d8dc5cd114719bf87f"),
                      (v3, "391f9371c8cfcfd38c5b2401d558d93451256ceaecc730328a6ccfacb915c2ed")):
        meta = load(root/"out/REAL_input.json", pin)
        maps.append(load(root/"private/REAL/mapping.json", meta["mapping"]))
    ids = {maps[1][maps[0][k]]: i for i, (panel, k) in index.items() if panel == "REAL"}
    assert len(ids) == 870

    def one(key, n):
        i = ids[key]
        rec = load(outside/"pred"/(i+".json"), seal["files"][i])
        path = outside/"blind"/(i+".npz")
        assert sha(path.read_bytes()) == data["files"][i]
        with np.load(path) as f:
            d = f["d"]
        boxes = rec["boxes"]
        assert len(d) == n and rec["p0"] == [l+int(d[l:r].argmax()) for l, r in boxes]
        inside = sorted(rec["p0"], key=lambda p: -d[p])
        outside_pts = rec["out"]["RAW"]
        points = []
        for pool in (inside, outside_pts, inside, outside_pts, outside_pts, inside):
            p = next((p for p in pool if 10 <= p < n-10 and all(abs(p-q) >= 21 for q in points)), None)
            if p is not None:
                points.append(p)
            if len(points) == 4:
                break
        assert len(points) == 4
        return boxes, sorted(points)
    return one


def render(x, boxes, points, arm):
    image = Image.new("RGB", (1400, 784), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    dark, blue = "#172338", "#2676c8"

    def text(xp, yp, s):
        draw.text((xp, yp), s, fill=dark, anchor="mm", font=font)

    def line(values, xp, top, bottom):
        lo, hi = float(values.min()), float(values.max())
        yp = bottom - (values-lo)/max(hi-lo, 1e-14)*(bottom-top)
        xy = [(round(float(i)), round(float(j))) for i, j in zip(xp, yp, strict=True)]
        draw.line(xy, fill=dark, width=2)
        return xy

    n = len(x)
    for i, name in enumerate(ZONES):
        l = 20+68*i
        draw.rectangle((l, 56, l+68, 464), outline="#b5bdca")
        text(l+34, 28, name)
    if arm in "BC":
        for a, b in boxes:
            l = round(20+1360*a/n)
            draw.rectangle((l, 61, max(l+2, round(20+1360*b/n)), 459), outline=blue, width=3)
    line(x, 20+1360*(np.arange(n)+.5)/n, 75, 445)
    if arm == "C":
        for i, p in enumerate(points):
            l = 16+345*i
            text(l+166, 502, f"Zoom {i+1}   /   {ZONES[p*20//n]}")
            draw.rectangle((l, 530, l+332, 726), outline="#b5bdca")
            xy = line(x[p-10:p+11], l+16+15*np.arange(21), 543, 711)
            for j, (a, b) in enumerate(xy[8:13], 1):
                draw.ellipse((a-4, b-4, a+4, b+4), fill="#b54212")
                text(a, 749, str(j))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def payload(png, zoom):
    fields = {k: [*ZONES, "NONE"] for k in ("first", "second", "third")}
    if zoom:
        fields.update({f"zoom{i}": [*"12345", "NONE", "MULTIPLE"] for i in range(1, 5)})
    schema = dict(type="object", required=list(fields), additionalProperties=False,
                  properties={k: dict(type="string", enum=v) for k, v in fields.items()})
    content = [dict(type="image_url", image_url=dict(url="data:image/png;base64,"+
                    base64.b64encode(png).decode())), dict(type="text", text=PROMPT+(DETAIL if zoom else ""))]
    return json.dumps(dict(model=MODEL, messages=[dict(role="user", content=content)],
                           temperature=0, top_p=1, seed=26011, max_tokens=128, n=1, stream=False,
                           chat_template_kwargs=dict(enable_thinking=False),
                           response_format=dict(type="json_schema", json_schema=dict(
                               name="locations", schema=schema, strict=True))), sort_keys=True).encode()


def build(data, outside, v4, v3):
    import pandas as pd
    pick = proposals(outside, v4, v3)
    queue, cases = [], {}
    Path("requests").mkdir()
    for r in select(data/"list.csv"):
        k = r["key"]
        x = pd.read_csv(Path(os.environ["U_DATA"])/r["file"], usecols=[0]).iloc[:, 0].dropna().to_numpy("<f8")
        assert np.isfinite(x).all() and sha(x.tobytes()) == r["input_sha"]
        boxes, points = pick(k, len(x))
        cases[k] = dict(n=len(x), boxes=boxes, points=points, source=r["source"])
        assert boxes
        for arm in "ABC":
            png = render(x, boxes, points, arm)
            body = payload(png, arm == "C")
            with (Path("requests")/sha(body)).open("xb") as f:
                f.write(body)
            queue.append(dict(key=k, arm=arm, body=sha(body), image=sha(png)))
    assert len({r["image"] for r in queue}) == len(queue) == 27
    np.random.default_rng(4218441).shuffle(queue)
    print("BUILT", save("inputs.json", dict(code=sha(Path(__file__).read_bytes()), queue=queue, cases=cases)))


def ask(q):
    body = (Path("requests")/q["body"]).read_bytes()
    assert sha(body) == q["body"]
    start = time.time()
    res = call("POST", "/v1/chat/completions", body)
    h = save(Path("receipts")/q["body"], dict(start=start, end=time.time(), result=res))
    assert res["model"] == MODEL and res["choices"][0]["finish_reason"] == "stop"
    return dict(q, receipt=h)


def send(pin):
    meta = load("inputs.json", pin)
    assert sha(Path(__file__).read_bytes()) == meta["code"]
    assert [m["id"] for m in call("GET", "/v1/models")["data"]] == [MODEL]
    Path("receipts").mkdir()
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(ask, meta["queue"]))
    assert len({r["body"] for r in rows}) == len(rows) == 27
    print("SEALED", save("pred.json", dict(rows=rows, inputs=pin, end=time.time())))


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    if sys.argv[1] == "build":
        build(*map(Path, sys.argv[2:]))
    else:
        assert sys.argv[1] == "send"
        send(sys.argv[2])
