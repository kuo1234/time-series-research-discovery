"""Original machine only. Prepare a PRIVATE queue; do not transmit, train or open labels."""
import json
import os
from pathlib import Path
import sys
from hashlib import sha256

from protocol import ARMS, decode_pair, digest, load, point, predictions, relation, require, supply, write

REL_PROMPT = (
    "The top trace shows two shaded candidate regions in time order. The lower panels "
    "magnify X and Y. A vertical dashed line, if present, marks an existing suggestion "
    "which can be wrong. Judge each candidate using the intervening trace. Use NEW for "
    "a separate departure after or before a return toward background, FIX for a better "
    "location when the suggestion misses the departure, SAME for continuation of the same "
    "departure, BG for background, UNCLEAR if evidence is insufficient. With no marker "
    "use NEW for a distinct departure. Do not infer an event from a marker. Return "
    "exactly two space-separated codes in X then Y order."
)
POINT_PROMPT = (
    "Find a single isolated departure from the visible local pattern. Return only the "
    "letter directly below the strongest sample if it lies in the five marked samples. "
    "Otherwise use NONE, MULTIPLE for separate departures or UNSURE if ambiguous."
)


def marker(plan, row):
    l, r, p = plan["parents"][row["i"]]
    blocked = {a+j for a in row["starts"] for j in range(5)}
    options = [x for x in range(l, r) if x not in blocked and abs(x-p) >= 5]
    if not options:
        return None
    tag = json.dumps([l, r, p, row["starts"]], separators=(",", ":")).encode()
    return options[int(sha256(tag).hexdigest(), 16) % len(options)]


def render(x, plan, row, arm, order, png):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import NullLocator
    starts = row["starts"]
    is_micro = arm.startswith("micro")
    box = plan["parents"][row["i"]]
    if is_micro:
        fig, ax = plt.subplots(figsize=(9, 4), dpi=120)
        s = starts[int(arm[-1])]
        labels = ["ABCDE"[order.index(i)] for i in range(5)]
        panels = [(ax, s, labels)]
        limits = None
    else:
        fig = plt.figure(figsize=(12, 6), dpi=120)
        top = fig.add_subplot(211)
        lo, hi, p = box
        lo, hi = max(0, lo-6), min(len(x), hi+6)
        # Display ALL samples on the bridge, with no path simplification.
        line, = top.plot(range(lo, hi), x[lo:hi], color="#213b55", lw=1.1)
        line.get_path().should_simplify = False
        top.set_xlim(lo-.5, hi-.5)
        anchor = p if arm == "true" else marker(plan, row) if arm == "sham" else None
        if anchor is not None:
            top.axvline(anchor, ls="--", color="#ce4d21", lw=1.5)
        panels = []
        for j, slot in enumerate(order):
            s = starts[slot]
            top.axvspan(s-.5, s+4.5, alpha=.18, color="#047d80")
            top.text(s+2, 1.01 + .08*j, "XY"[j], ha="center", transform=top.get_xaxis_transform())
            panels.append((fig.add_subplot(223+j), s, "XY"[j]))
        top.set_axis_off()
        limits = top.get_ylim()
    for ax, s, label in panels:
        ax.plot(range(13), x[s-4:s+9], "o-", color="#213b55", lw=2)
        ax.axvspan(3.5, 8.5, alpha=.18, color="#047d80")
        ax.yaxis.set_major_locator(NullLocator())
        if limits is not None:
            ax.set_ylim(*limits)
            ax.set_xticks([])
            ax.set_title(label)
        else:
            ax.set_xticks(range(4, 9), label, fontsize=15)
    fig.subplots_adjust(top=.89, bottom=.13, hspace=.32)
    fig.savefig(png)
    plt.close(fig)


def prepare(index, pin, out):
    import numpy as np
    rows = load(index, pin)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    queue, plans = [], {}
    for r in rows:
        require(set(r) == {"key", "file", "sha256"}, "check blind index")
        k = r["key"]
        require(k not in plans and isinstance(k, str) and k, "duplicate key")
        p = index.parent/r["file"]
        require(digest(p) == r["sha256"], "input mismatch")
        with np.load(p, allow_pickle=False) as f:
            require(set(f.files) == {"trace", "d", "parents"}, "unapproved columns")
            x, d = f["trace"], f["d"]
            require(x.ndim == d.ndim == 1 and len(x) == len(d) and np.isfinite(x).all(), "trace")
            plan = supply(d, f["parents"].tolist())
        plans[k] = plan
        for row in plan["pool"]:
            row["sham_ok"] = marker(plan, row) is not None
            for arm in (*ARMS, "micro0", "micro1"):
                micro = arm.startswith("micro")
                orders = [[0, 1, 2, 3, 4], [2, 3, 4, 0, 1]] if micro else [[0, 1], [1, 0]]
                prompt = POINT_PROMPT if micro else REL_PROMPT
                for order in orders:
                    path = out/f"{len(queue):08d}.png"
                    render(x, plan, row, arm, order, path)
                    h = sha256((prompt+"\n"+digest(path)).encode()).hexdigest()
                    queue.append(dict(key=k, i=row["i"], arm=arm, order=order, image=path.name,
                                      png_sha=digest(path), prompt=prompt, request=h))
    require(plans, "empty input")
    print("PRIVATE QUEUE SHA256", write(out/"queue.json", dict(index=pin, plans=plans, queue=queue)))


def collect(path, pin, answers, answer_pin, out):
    data = load(path, pin)
    responses = load(answers, answer_pin)
    lookup = {}
    for r in responses:
        require(r["request"] not in lookup and r["finish"] == "stop" and r["status"] == 200,
                "duplicate or failed request")
        lookup[r["request"]] = r["answer"]
    require(set(lookup) == {q["request"] for q in data["queue"]}, "request roster")
    grouped = {}
    for q in data["queue"]:
        require(digest(path.parent/q["image"]) == q["png_sha"], "image changed")
        grouped.setdefault((q["key"], q["i"], q["arm"]), []).append((lookup[q["request"]], q["order"]))
    saved = {}
    for k, plan in data["plans"].items():
        votes = {}
        for row in plan["pool"]:
            i = row["i"]
            def read(arm, reader):
                group = grouped[k, i, arm]
                return decode_pair([v for v, _ in group], [o for _, o in group], reader)
            votes[i] = {a: read(a, relation) for a in ARMS}
            votes[i]["offset"] = [read("micro0", point), read("micro1", point)]
        saved[k] = dict(plan=plan, votes=votes, arms=predictions(plan, votes))
    print("PRIVATE PREDICTION SHA256", write(out, dict(queue=pin, receipts=answer_pin, files=saved)))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1] == "collect":
        collect(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), sys.argv[5], Path(sys.argv[6]))
    else:
        raise SystemExit("prepare INDEX PIN OUT | collect QUEUE PIN RECEIPTS RECEIPT_PIN PREDICTIONS")
