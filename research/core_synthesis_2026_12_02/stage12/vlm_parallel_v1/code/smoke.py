"""DEV smoke images and checks for the local VLM (PROMPTS.md section 4.1; cap 32 per task).

    python smoke.py build --stage dev            # render smoke images (task smokeR / smokeP, variant smoke)
    python ask_local.py --stage dev --task smokeR --variant smoke ; ... --task smokeP --variant smoke
    python smoke.py report --stage dev           # -> private/smoke/<stage>/smoke_report.csv (+ summary line)
    python smoke.py constrain [--url http://<loopback>:8000/v1]   # which structured-output parameter enforces enums

Cases use the first DEV fixed questions and the first DEV full series (sorted key lists); nothing reads truth.
Errors are kept as they are (no corrected answers replace model output).
"""
import argparse
import base64
import csv
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

import parse as P
import render as RD

CAP = 32


def _keys(root, split, kind):
    f = root / "inputs" / "synth" / split / f"keys_{kind}.txt"
    return sorted(k.strip() for k in f.read_text().splitlines() if k.strip())


def _npz(p):
    with np.load(p) as f:
        return {k: f[k] for k in f.files}


def _refs(T, j):
    """Two nearest complete disjoint 180-point views for tile j (RUN 2.3 ordering; smoke only)."""
    tv = (60 * j - 60, 60 * j + 120)
    vis = (max(tv[0], 0), min(tv[1], T))
    out = []
    pool = [i for i in range(T // 60) if i != j and 60 * i - 60 >= 0 and 60 * i + 120 <= T]
    for i in sorted(pool, key=lambda i: (abs(i - j), i)):
        v = (60 * i - 60, 60 * i + 120)
        if v[0] < vis[1] and vis[0] < v[1]:
            continue
        if any(v[0] < o[1] and o[0] < v[1] for o in out):
            continue
        out.append(v)
        if len(out) == 2:
            break
    if len(out) < 2:
        raise ValueError("no two references")
    return out


def cases(root, split):
    """-> list of (task, qid, kind, payload, expect).  expect: what the check compares (see report)."""
    fr = _keys(root, split, "FR")[0]
    fp = _keys(root, split, "FP")[0]
    tk = _keys(root, split, "T")[0]
    FR = _npz(root / "inputs" / "synth" / split / "FR" / f"{fr}.npz")
    FP = _npz(root / "inputs" / "synth" / split / "FP" / f"{fp}.npz")
    z = RD.normalize(np.load(root / "inputs" / "synth" / split / "T" / f"{tk}.npy"))
    T = len(z)
    out = []
    q, b1, b2 = FR["q"], FR["b1"], FR["b2"]
    nan = np.full(180, np.nan)
    out += [("smokeR", "S-R-01", "R", (q, b1, b2), "base"),
            ("smokeR", "S-R-02", "R", (q, b1, b2), "same_as:S-R-01"),
            ("smokeR", "S-R-03", "R", (q, b2, b1), "swap_of:S-R-01")]
    j_last = T // 60 - 1 if T % 60 == 0 else T // 60 - 1   # last FULL tile
    for qid, j in (("S-R-04", 0), ("S-R-05", j_last)):
        r1, r2 = _refs(T, j)
        out.append(("smokeR", qid, "R", (RD.view(z, 60 * j - 60, 60 * j + 120), RD.view(z, *r1), RD.view(z, *r2)),
                    "missing_edge"))
    out.append(("smokeR", "S-R-06", "R", (nan, nan, nan), "abstain"))
    one = nan.copy()
    one[90] = 0.5
    out.append(("smokeR", "S-R-07", "R", (one, b1, b2), "single_point"))
    for qid, w in (("S-R-08", 1), ("S-R-09", 4)):
        g = np.array(q, dtype=float)
        g[88:88 + w] = np.nan
        out.append(("smokeR", qid, "R", (g, b1, b2), f"gap_{w}"))
    # P
    x, seg, A, cands = FP["x"], [int(v) for v in FP["seg"]], int(FP["anchor"]), [int(v) for v in FP["cands"]]
    m = RD.id_map(fp, 0, cands)
    out += [("smokeP", "S-P-01", "P", (x, seg, A, m), "base"),
            ("smokeP", "S-P-02", "P", (x, seg, A, m), "same_as:S-P-01"),
            ("smokeP", "S-P-03", "P", (x, seg, A, RD.cycle_map(m)), "cycle_of:S-P-01"),
            ("smokeP", "S-P-04", "P", (x, seg, A, {"b1": m["b1"]}), "single_id")]
    # edges of a DEV full series: segment touching the start / the end
    m5 = RD.id_map("S-P-05", 0, [10, 30])
    out.append(("smokeP", "S-P-05", "P", (z, [0, 40], 2, m5), "missing_edge"))
    m6 = RD.id_map("S-P-06", 0, [T - 30, T - 3])
    out.append(("smokeP", "S-P-06", "P", (z, [T - 50, T], T - 12, m6), "missing_edge"))
    out.append(("smokeP", "S-P-07", "P", (np.full(len(x), np.nan), seg, A, m), "abstain"))
    for qid, w in (("S-P-08", 1), ("S-P-09", 4)):
        g = np.array(x, dtype=float)
        lo = (A + min(m.values())) // 2 if min(m.values()) > A + w + 1 else A + 2
        g[lo:lo + w] = np.nan
        out.append(("smokeP", qid, "P", (g, seg, A, m), f"gap_{w}"))
    assert sum(c[0] == "smokeR" for c in out) <= CAP and sum(c[0] == "smokeP" for c in out) <= CAP
    return out


def build(stage, split):
    root = RD.vwork()
    rows, meta = [], []
    for task, qid, kind, pl, expect in cases(root, split):
        if kind == "R":
            png = RD.render_r(*pl)
            ids, idm = [], {}
        else:
            x, seg, A, idm = pl
            png = RD.render_p(x, seg, A, idm)
            ids = sorted(idm)
        path, h = RD.write_png(root, stage, "smoke", qid, "smoke", png)
        rows.append(RD._row(stage, task, qid, "smoke", path, h, ids, idm, None, RD._digest_inputs(*[
            np.asarray(v, dtype=float) if isinstance(v, np.ndarray) else v for v in pl])))
        meta.append(dict(task=task, question_id=qid, expect=expect))
    RD.merge_index(root, stage, rows)
    d = root / "private" / "smoke" / stage
    d.mkdir(parents=True, exist_ok=True)
    (d / "cases.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("SMOKE_BUILT", len(rows))


def report(stage):
    root = RD.vwork()
    d = root / "private" / "smoke" / stage
    meta = json.loads((d / "cases.json").read_text())
    ans = {}
    for t in ("smokeR", "smokeP"):
        for r in P.index_rows(P.load_jsonl(root / "private" / "answers" / stage / f"{t}.jsonl")):
            ans[r["question_id"]] = r
    rows = []
    for c in meta:
        a = ans.get(c["question_id"])
        st = a["status"] if a else "not_asked"
        if c["task"] == "smokeR":
            dec = None if not a else (a["b1"], a["b2"], a["extra"])
        else:
            dec = None if not a else (a["choice"], a["recovery"], a["add_t"])
        exp, check = c["expect"], ""
        if exp == "abstain":
            check = "pass" if st == "abstain_valid" else "fail"
        elif exp.startswith(("same_as:", "swap_of:", "cycle_of:")):
            ref = ans.get(exp.split(":")[1])
            if a and ref:
                if exp.startswith("swap_of:"):      # restore: B1/B2 swapped back
                    dec_r = (a["b2"], a["b1"], a["extra"])
                    check = "pass" if dec_r == (ref["b1"], ref["b2"], ref["extra"]) else "fail"
                elif exp.startswith("cycle_of:"):   # restore: compare coordinates / actions, not IDs
                    m = json.loads(a["id_map"])
                    rm = json.loads(ref["id_map"])
                    t_a = m.get(a["choice"], a["choice"])
                    t_r = rm.get(ref["choice"], ref["choice"])
                    check = "pass" if (t_a, a["recovery"]) == (t_r, ref["recovery"]) else "fail"
                else:
                    check = "pass" if dec == ((ref["b1"], ref["b2"], ref["extra"]) if c["task"] == "smokeR"
                                              else (ref["choice"], ref["recovery"], ref["add_t"])) else "fail"
        else:
            check = "valid" if st in ("ok", "abstain_valid") else "fail"
        rows.append(dict(task=c["task"], question_id=c["question_id"], expect=exp, status=st,
                         decision=json.dumps(dec), check=check))
    with open(d / "smoke_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summ = {k: sum(r["check"] == k for r in rows) for k in ("pass", "fail", "valid")}
    print("SMOKE_REPORT", json.dumps(summ))
    for r in rows:
        print(r["task"], r["question_id"], r["expect"], r["status"], r["decision"], r["check"])


def _test_png():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=100)
    ax.plot(np.sin(np.arange(200) / 8), color="black")
    ax.axvline(120, color="red", lw=3)
    b = io.BytesIO()
    fig.savefig(b, format="png", metadata={"Software": None})
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


def constrain(url):
    """The natural answer ('yes', there is a red line) is NOT in the enum; an enforcing parameter must
    return one of the enum values.  One request per parameter form, thinking off, max_tokens 32."""
    import ask_local as AL
    sch = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["purple", "orange"]}},
           "required": ["answer"], "additionalProperties": False}
    img = _test_png()
    res = []
    for form in ("response_format.json_schema.strict", "structured_outputs.json", "guided_json"):
        body = {"model": AL.MODEL, "temperature": 0, "top_p": 1, "seed": 26011, "max_tokens": 32,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                    {"type": "text", "text": 'Is there a vertical red line in this chart? Reply {"answer": "yes"} '
                                             'or {"answer": "no"}.'}]}]}
        if form.startswith("response_format"):
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "a", "schema": sch,
                                                                              "strict": True}}
        elif form.startswith("structured_outputs"):
            body["structured_outputs"] = {"json": sch}
        else:
            body["guided_json"] = sch
        st, out, err, k = AL.post(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), 120)
        content = None
        if out:
            content = out["choices"][0]["message"].get("content")
        try:
            enforced = json.loads(content)["answer"] in ("purple", "orange")
        except Exception:
            enforced = False
        res.append(dict(form=form, http=st, content=content, enforced=enforced, error=err[:120]))
        print(json.dumps(res[-1]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("build", "report", "constrain"))
    ap.add_argument("--stage", default="dev")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--url")
    a = ap.parse_args()
    if a.stage != "dev":
        sys.exit("smoke is DEV only")
    if a.mode == "build":
        build(a.stage, a.split)
    elif a.mode == "report":
        report(a.stage)
    else:
        if not (RD.vwork() / "GPU_OK").exists():
            sys.exit("NO_GPU_OK")
        import ask_local as AL
        res = constrain(AL.check_url(a.url or AL.DEFAULT_URL))
        d = RD.vwork() / "logs"
        (d / "structured_check.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
