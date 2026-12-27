"""OVERVIEW1-D: paper-era VLM4TS handoff on the same nine development inputs."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from overview import MODEL, ask, call, load, save, select, sha
from overview_score import INPUTS

PROMPT_SHA = "194674ba24f5945abfbcd411f1cc4f7f47d6c5eee3c4eaef07e55994215b887b"


def inclusive(boxes, n):
    assert all(0 <= a < b <= n for a, b in boxes)
    return [[a, b-1] for a, b in boxes]


def plot(x):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3.425), dpi=100)
    ax.plot(np.arange(len(x)), x, color="black", label="Time Series")
    lo, hi = ax.get_xlim()
    ticks = ax.get_xticks()
    ticks = ticks[(ticks >= lo) & (ticks <= hi)]
    ax.set_xticks(np.sort(np.r_[ticks, (ticks[1:] + ticks[:-1])/2]))
    ax.set_xlim(lo, hi)
    ax.set(xlabel="Time", ylabel="Value", title="Time Series")
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.legend(fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def build(previous, data):
    import pandas as pd
    prompt = Path("prompt.txt").read_bytes()
    assert sha(prompt) == PROMPT_SHA
    cases = load(previous/"inputs.json", INPUTS)["cases"]
    Path("requests").mkdir()
    queue = []
    for r in select(data/"list.csv"):
        key = r["key"]
        c = cases[key]
        raw = pd.read_csv(Path(os.environ["U_DATA"])/r["file"], usecols=[0])
        x = raw.iloc[:, 0].dropna().to_numpy("<f8")
        assert len(x) == c["n"] and sha(x.tobytes()) == r["input_sha"]
        boxes = inclusive(c["boxes"], len(x))
        text = prompt.decode() + f"\nVision-based model detected intervals (alpha=0.1): {boxes}"
        png = plot(x)
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        content = [dict(type="text", text=text), dict(type="image_url", image_url=dict(url=url))]
        body = json.dumps(dict(model=MODEL, messages=[dict(role="user", content=content)],
                               temperature=0, top_p=1, seed=26011, max_tokens=1024, n=1,
                               stream=False, chat_template_kwargs=dict(enable_thinking=False)),
                          sort_keys=True).encode()
        with (Path("requests")/sha(body)).open("xb") as f:
            f.write(body)
        queue.append(dict(key=key, body=sha(body), image=sha(png)))
    assert len(queue) == len(cases) == len({q["image"] for q in queue}) == 9
    print("BUILT", save("inputs.json", dict(parent=INPUTS, code=sha(Path(__file__).read_bytes()),
                                            queue=queue, prompt=PROMPT_SHA)))


def send(pin):
    meta = load("inputs.json", pin)
    assert meta["code"] == sha(Path(__file__).read_bytes())
    assert [m["id"] for m in call("GET", "/v1/models")["data"]] == [MODEL]
    assert len(meta["queue"]) == 9
    Path("receipts").mkdir()
    with ThreadPoolExecutor(9) as pool:
        rows = list(pool.map(ask, meta["queue"]))
    print("SEALED", save("pred.json", dict(inputs=pin, rows=rows, end=time.time())))


if __name__ == "__main__":
    assert __debug__ and os.nice(0) == 19 and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    if sys.argv[1] == "build":
        build(*map(Path, sys.argv[2:]))
    else:
        assert sys.argv[1] == "send"
        send(sys.argv[2])
