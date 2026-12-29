"""v2 question lists and images. Each batch is written once and sealed before anything is sent. No truth.

    $PY -B questions.py {R,P,L,audit,smoke} {dev,confirm,U}

R: R2 on every sendable tile, R1 on keys_R1 (same image), fixed FR with both prompts. P: G on every scheduled
segment with a Z60 candidate, fixed FG and FL. L: segments approved by G with two or more candidates.
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, propose as pr, render as R, panels as PN, zoom as Z, vlm2 as V

SMOKE = 16


def save(root, stage, name, png):
    p = root / "private/render" / stage / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.read_bytes() != png:
        raise ValueError("image differs from the stored one: " + name)
    C.atomic_bytes(p, png)
    return p.relative_to(root).as_posix(), C.sha(png)


def row(stage, task, qid, img, layout, variant="main", id_map=None, **kw):
    ids = sorted(id_map or {}) if V.KIND[task] == "L" else []
    return dict(kw, stage=stage, task=task, question_id=qid, variant=variant, path=img[0], image_sha256=img[1], layout_version=layout,
                ids=ids, id_map=(id_map or {}) if ids else {})


def _r_key(a):
    root, stage, key, both = a
    f = C.load_npz(root / "private/n0" / stage / f"{key}.npz")
    x = np.load(pr.x_source(stage, key)[1]); z = R.normalize(x)
    qs, pool = pr.r_questions(key, f["a"], len(x), {})
    out = []
    for q in qs:
        img = save(root, stage, f"R/{key}__{q['j']}.png", R.render_r(R.view(z, *q["view"]), R.view(z, *q["B1"]), R.view(z, *q["B2"])))
        for t in ("R2", "R1") if both else ("R2",):
            out.append(row(stage, t, q["question_id"], img, R.LAYOUT_VERSION, key=key, unit=q["j"], ref_tiles=q["ref_tiles"], B1=q["B1"], B2=q["B2"], view=q["view"]))
    return out, pool


def _fr(a):
    root, stage, k = a
    q = np.load(root / "inputs/synth" / stage / "FR" / f"{k}.npz")
    img = save(root, stage, f"FR/{k}.png", R.render_r(q["q"], q["b1"], q["b2"]))
    return [row(stage, t, k, img, R.LAYOUT_VERSION, key=k, unit=0) for t in ("FR1", "FR2")]


def _g_key(a):
    root, stage, key, rows = a
    z = R.normalize(np.load(pr.x_source(stage, key)[1])); out = []
    for r in rows:
        c = r["Z60"]["top"]
        img = save(root, stage, f"G/{key}__{r['alarm_id']}.png", PN.png(z, r["seg"], r["anchor"], c))
        out.append(row(stage, "G", f"P/{key}/{r['alarm_id']}", img, PN.LAYOUT, key=key, unit=r["alarm_id"], seg=r["seg"], anchor=r["anchor"], cands=c))
    return out


def _fp(a):
    root, stage, t, k = a
    q = np.load(root / "inputs/synth" / stage / t / f"{k}.npz"); seg, A, c = q["seg"].tolist(), int(q["anchor"]), q["cands"].tolist()
    m = pr.id_map(str(q["group"]), 0, c)
    img = save(root, stage, f"{t}/{k}.png", PN.png(q["x"], seg, A, c, m if t == "FL" else None))
    return [row(stage, t, k, img, PN.LAYOUT, id_map=m, key=k, unit=0, seg=seg, anchor=A, cands=c)]


def _l(a):
    root, stage, q = a
    z = R.normalize(np.load(pr.x_source(stage, q["key"])[1])); m = pr.id_map(q["key"], q["unit"], q["cands"])
    img = save(root, stage, f"L/{q['key']}__{q['unit']}.png", PN.png(z, q["seg"], q["anchor"], q["cands"], m))
    return [row(stage, "L", q["question_id"], img, PN.LAYOUT, id_map=m, **{k: q[k] for k in ("key", "unit", "seg", "anchor", "cands")})]


def _audit(a):
    root, stage, q = a
    z = R.normalize(np.load(pr.x_source(stage, q["key"])[1]))
    keep = {k: v for k, v in q.items() if k not in ("stage", "task", "question_id", "variant", "path", "image_sha256", "layout_version", "ids", "id_map")}
    same = dict(q, variant="repeat"); name = f"audit/{q['task']}_{q['key']}__{q['unit']}.png"
    if q["task"] == "R2":
        img = save(root, stage, name, R.render_r(R.view(z, *q["view"]), R.view(z, *q["B2"]), R.view(z, *q["B1"])))
        alt = row(stage, "R2", q["question_id"], img, R.LAYOUT_VERSION, "swap", **keep)
    elif q["task"] == "G":
        img = save(root, stage, name, PN.png(*PN.mirror(z, q["seg"], q["anchor"], q["cands"])))
        alt = row(stage, "G", q["question_id"], img, PN.LAYOUT, "mirror", **keep)
    else:
        m = R.cycle_map(q["id_map"]); img = save(root, stage, name, PN.png(z, q["seg"], q["anchor"], q["cands"], m))
        alt = row(stage, "L", q["question_id"], img, PN.LAYOUT, "cycle", id_map=m, **keep)
    return [same, dict(alt, image_changed=int(alt["image_sha256"] != q["image_sha256"]))]


def pick_audit(rows, task, n=16):
    q = sorted((r for r in rows if r["task"] == task), key=lambda r: C.sha_key(f"audit2|{task}|{r['question_id']}|{Z.SALT2}"))
    if task == "R2":
        return q[:n]
    lay = [[r for r in q if len(r["cands"]) == k] for k in (1, 2, 3)]
    out = []
    while len(out) < n and any(lay):
        for x in lay:
            if x and len(out) < n:
                out.append(x.pop(0))
    return out


def smoke_cases():
    """Images that no action should follow from, plus ordinary shapes. (task, name, png, id_map, expectation)."""
    t = np.arange(180); base = .5 + .15 * np.sin(2 * np.pi * t / 60); nan = np.full(180, np.nan); cut = base.copy(); cut[:70] = np.nan
    pulse = base.copy(); pulse[85:96] += .2; mid = base.copy(); mid[60:120] = np.nan
    out = [("smokeR2", n, R.render_r(*v), {}, e) for n, v, e in (
        ("all_blank", (nan, nan, nan), "none"), ("target_blank", (nan, base, base), "none"), ("references_blank", (base, nan, nan), "none"),
        ("middle_missing", (mid, base, base), "none"), ("edge_missing", (cut, base, base), ""), ("identical", (base, base, base), ""),
        ("regular_peak", (pulse, pulse, pulse), ""), ("flat", (nan * 0 + .5,) * 3, "") if False else ("flat", (np.full(180, .5),) * 3, ""))]
    x = np.full(300, .4) + .02 * np.sin(np.arange(300) / 9); two = x.copy(); two[140:145] += .3; two[149:154] += .3
    gone = two.copy(); gone[145:149] = np.nan; left = two.copy(); left[:135] = np.nan; reg = x.copy()
    for s in (60, 142, 224):
        reg[s:s + 5] += .2
    for n, v, A, c, e in (("gap_missing", gone, 142, [151, 190], "none"), ("edge_missing", left, 142, [151, 190], ""), ("regular_peak", reg, 144, [120, 190], "none"),
                          ("flat_tie", np.full(300, .4), 142, [120, 151, 190], "none"), ("one_candidate", two, 142, [151], ""), ("three_candidates", two, 142, [110, 151, 190], "")):
        m = pr.id_map("smoke-" + n, 0, c)
        out += [("smokeG", n, PN.png(v, (100, 220), A, c), {}, e), ("smokeL", n, PN.png(v, (100, 220), A, c, m), m, e)]
    fig = R._new_fig(); blank = R._png(fig); m = {"b1": 1, "b2": 2}
    return out + [("smokeG", "pure_blank", blank, {}, "none"), ("smokeL", "pure_blank", blank, m, "none"), ("smokeR2", "pure_blank", blank, {}, "none")]


def index_of(root, stage, batch):
    d = root / "private/answers" / stage
    s = json.loads((d / f"{batch}.SEAL.json").read_text())
    for f, h in s["files"].items():
        if C.sha_file(d / f) != h:
            raise ValueError("answers changed: " + f)
    return Z.jsonl(d / f"{batch}.index.jsonl")


def queue_of(root, stage, batch):
    d = root / "private/queue" / stage
    s = json.loads((d / f"{batch}.SEAL.json").read_text())
    for f, h in s["files"].items():
        if C.sha_file(d / f) != h:
            raise ValueError("queue changed: " + f)
    return Z.jsonl(d / f"{batch}.jsonl")


def main(batch, stage, root, workers=6):
    d = root / "private/queue" / stage
    d.mkdir(parents=True, exist_ok=True)
    if (d / f"{batch}.SEAL.json").exists():
        raise FileExistsError("batch already sealed")
    syn, keys, extra, src = stage != "U", pr.keys_for(stage), [], {}
    fixed = lambda t: (root / "inputs/synth" / stage / f"keys_{t}.txt").read_text().split()
    with ProcessPoolExecutor(workers) as ex:
        if batch == "R":
            C.check_seal(root / "private/n0" / stage / "SEAL.json", root / "private")
            r1 = set(fixed("R1")) if syn else set(); rows, pool = [], []
            for a, b in ex.map(_r_key, [(root, stage, k, k in r1) for k in keys], chunksize=4):
                rows += a; pool += b
            C.atomic_bytes(d / "pool_R.csv", pr.pool_csv(pool)); extra = ["pool_R.csv"]
            if syn:
                rows += [r for x in ex.map(_fr, [(root, stage, k) for k in fixed("FR")], chunksize=8) for r in x]
        elif batch == "P":
            cd = root / "private/cands" / stage; C.check_seal(cd / "SEAL.json", cd); src["cands_seal"] = C.sha_file(cd / "SEAL.json"); by = {}
            for r in Z.jsonl(cd / "cands.jsonl"):
                if r["Z60"]["top"]:
                    by.setdefault(r["key"], []).append(r)
            rows = [r for x in ex.map(_g_key, [(root, stage, k, by[k]) for k in sorted(by)], chunksize=4) for r in x]
            if syn:
                rows += [r for x in ex.map(_fp, [(root, stage, t, k) for t in ("FG", "FL") for k in fixed(t)], chunksize=8) for r in x]
        elif batch == "L":
            ok = {r["question_id"] for r in index_of(root, stage, "P") if r["task"] == "G" and r["action"] == 1}
            q = [r for r in queue_of(root, stage, "P") if r["task"] == "G" and r["question_id"] in ok and len(r["cands"]) >= 2]
            src["G_answers"] = C.sha_file(root / "private/answers" / stage / "P.SEAL.json")
            rows = [r for x in ex.map(_l, [(root, stage, r) for r in q], chunksize=4) for r in x]
        elif batch == "audit":
            if not syn:
                raise SystemExit("U is never asked twice")
            have = {t: b for b, t in (("R", "R2"), ("P", "G"), ("L", "L")) if (d / f"{b}.SEAL.json").exists()}
            q = [r for t, b in have.items() for r in pick_audit(queue_of(root, stage, b), t)]
            rows = [r for x in ex.map(_audit, [(root, stage, r) for r in q]) for r in x]
        else:
            if stage != "dev":
                raise SystemExit("smoke is DEV only")
            rows = [dict(row(stage, t, n, save(root, stage, f"smoke/{t}_{n}.png", b), PN.LAYOUT if t != "smokeR2" else R.LAYOUT_VERSION, id_map=m), expect=e)
                    for t, n, b, m, e in smoke_cases()]
    n = {t: sum(r["task"] == t for r in rows) for t in sorted({r["task"] for r in rows})}
    if max([v for k, v in n.items() if k.startswith("smoke")], default=0) > SMOKE or len({(r["task"], r["question_id"], r["variant"]) for r in rows}) != len(rows):
        raise ValueError("bad batch")
    rows.sort(key=lambda r: C.sha_key(f"ask|{r['task']}|{r['question_id']}|{r['variant']}|{Z.SALT2}"))
    Z.write_jsonl(d / f"{batch}.jsonl", rows)
    files = [f"{batch}.jsonl"] + extra
    C.atomic_bytes(d / f"{batch}.SEAL.json", C.dump(dict(utc=C.utc(), stage=stage, batch=batch, counts=n, files={f: C.sha_file(d / f) for f in files},
                                                         code=C.code_sha(("questions.py", "panels.py", "render.py", "propose.py", "vlm2.py")), **src)))
    for f in files + [f"{batch}.SEAL.json"]:
        os.chmod(d / f, 0o400)
    print(batch, stage, json.dumps(n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("batch", choices=("R", "P", "L", "audit", "smoke")); ap.add_argument("stage", choices=("dev", "confirm", "U"))
    a = ap.parse_args(); main(a.batch, a.stage, C.WORK)
