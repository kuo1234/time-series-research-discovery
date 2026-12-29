"""Deterministic 1344x1008 RGB panels for the local VLM (PROMPTS.md section 2).  Only series values are drawn.

R panel: rows Q, B1, B2.  Left = 180-point view (middle 60 bracketed below the frame), right = the middle 60
enlarged.  P panel: overview (segment +/-60, bracketed), one continuous close view from min(shown)-16 to
max(shown)+16 with A and candidate IDs marked above the frame, and +/-16 zooms of A and each candidate.
All panels of one image share one y range; same-kind panels share one x scale.  Out-of-range or NaN samples
are hatched (never zero-filled, never interpolated).  No numbers, dates, scores, ranks or method names.

Full-sequence questions plot z = normalize(x) (the N0 path: scipy detrend then min-max over the whole series,
copied from the pinned encode.normalize) on the fixed y range [-0.1, 1.1]; fixed questions (FR/FP) are
already on that range and are not normalised.

    python render.py fixed --stage dev [--split dev] [--workers 16]
    python render.py queue --stage dev --task R|P [--variant main|audit_swap|audit_cycle|far] [--qids FILE]
    python render.py smoke --stage dev                     # smoke images (smoke.py builds the cases)
Outputs: private/render/<stage>/<task>/<qid_safe>[__<variant>].png + private/render/<stage>/render_index.csv
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.signal import detrend  # noqa: E402

LAYOUT_VERSION = "vlm1-layout-v1"
W_PX, H_PX, DPI = 1344, 1008, 100
YLIM = (-0.1, 1.1)
SALT = 62101
CTX = 60
HALF = 16
LINE_PX, MARK_PX = 2.0, 3.5
PT = 72.0 / DPI                      # points per pixel
FRAME = "#404040"
HATCH = "#9a9a9a"
MARK = "#1f4fd1"
BRACKET = "#202020"
MARKER_MAX_SAMPLES = 400             # longer views: line only (isolated samples still get a marker)
FONT = "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 12, "path.simplify": False, "svg.hashsalt": "vlm1",
                     "hatch.color": HATCH, "hatch.linewidth": 1.0, "axes.unicode_minus": False})


def normalize(x):
    """Verbatim copy of the pinned v3_orig encode.normalize (test_render.py checks equality)."""
    z = detrend(np.array(x, dtype=float))
    return (z - z.min()) / np.ptp(z) if np.ptp(z) else np.zeros_like(z)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def safe(qid):
    return qid.replace("/", "__")


# ------------------------------------------------------------------ registered SHA rules (PROMPTS section 2)
def order_swap(key, j):
    """True = show the two references in swapped order.  First byte of SHA256("order|key|j|62101") odd."""
    return bool(hashlib.sha256(f"order|{key}|{int(j)}|{SALT}".encode("ascii")).digest()[0] & 1)


def id_map(key, alarm_id, cands):
    """Candidates sorted by SHA256("id|key|alarm_id|t|62101") hex ascending (ties by t) -> {'b1': t, ...}."""
    ts = sorted({int(t) for t in cands})
    if len(ts) != len(list(cands)) or not 1 <= len(ts) <= 3:
        raise ValueError("candidates must be 1..3 distinct positions")
    r = sorted(ts, key=lambda t: (hashlib.sha256(f"id|{key}|{int(alarm_id)}|{t}|{SALT}".encode("ascii"))
                                  .hexdigest(), t))
    return {f"b{i + 1}": t for i, t in enumerate(r)}


def cycle_map(m):
    """Cyclic ID permutation for the P audit: b_i -> position of b_(i+1 mod k)."""
    ids = sorted(m)
    return {ids[i]: m[ids[(i + 1) % len(ids)]] for i in range(len(ids))}


def view(z, s, e):
    out = np.full(e - s, np.nan)
    lo, hi = max(s, 0), min(e, len(z))
    if hi > lo:
        out[lo - s:hi - s] = z[lo:hi]
    return out


# ------------------------------------------------------------------ drawing primitives
def _ax(fig, x0, y0, w, h):
    """Axes at pixel box (x0, y0 from the TOP edge, width, height)."""
    return fig.add_axes([x0 / W_PX, 1 - (y0 + h) / H_PX, w / W_PX, h / H_PX])


def _runs(mask):
    """Half-open [i, j) runs where mask is True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _series(ax, pos, vals, xlim, tick_step, markers=None):
    """Plot samples vals at integer positions pos (NaN = missing, hatched); frame, ticks top and bottom."""
    pos = np.asarray(pos, dtype=float)
    vals = np.asarray(vals, dtype=float)
    miss = ~np.isfinite(vals)
    for i, j in _runs(miss):
        ax.axvspan(pos[i] - 0.5, pos[j - 1] + 0.5, facecolor="white", edgecolor=HATCH, hatch="///", lw=0,
                   zorder=0.5)
    if markers is None:
        markers = len(vals) <= MARKER_MAX_SAMPLES
    lw = LINE_PX * PT
    ax.plot(pos, vals, color="black", lw=lw, marker="o" if markers else None, ms=MARK_PX * PT,
            mfc="black", mec="black", zorder=2, solid_joinstyle="miter", antialiased=True)
    if not markers:          # isolated finite samples would vanish without a marker
        fin = np.isfinite(vals)
        left = np.concatenate([[False], fin[:-1]])
        right = np.concatenate([fin[1:], [False]])
        iso = fin & ~left & ~right
        if iso.any():
            ax.plot(pos[iso], vals[iso], ls="none", marker="o", ms=MARK_PX * PT, color="black", zorder=2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM)
    ax.set_yticks([])
    lo = int(np.ceil(xlim[0]))
    ax.set_xticks(np.arange(lo, int(np.floor(xlim[1])) + 1, tick_step))
    ax.tick_params(axis="x", which="both", direction="out", length=4, width=1, color=FRAME, top=True,
                   bottom=True, labeltop=False, labelbottom=False)
    for s in ax.spines.values():
        s.set_color(FRAME)
        s.set_linewidth(1.5)
    ax.set_facecolor("white")


def _bracket(ax, a, b, h_px):
    """Bracket below the frame spanning samples [a, b) (edges at a-0.5 and b-0.5)."""
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    y_hook, y_bar = -9.0 / h_px, -18.0 / h_px
    x0, x1 = a - 0.5, b - 0.5
    ax.plot([x0, x0, x1, x1], [y_hook, y_bar, y_bar, y_hook], transform=tr, color=BRACKET, lw=2.0 * PT,
            clip_on=False, solid_capstyle="butt", zorder=3)


def _mark(ax, t, label, level, h_px, fontsize=15):
    """Label above the frame at sample t with a thin leader down to a small triangle on the top edge."""
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    y_tri = 1.0 + 5.0 / h_px
    y_txt = 1.0 + (14.0 + 24.0 * level) / h_px
    ax.plot([t], [y_tri], transform=tr, marker="v", ms=8 * PT, color=MARK, clip_on=False, zorder=4)
    if level:
        ax.plot([t, t], [y_tri + 3.0 / h_px, y_txt], transform=tr, color=MARK, lw=1.0 * PT, clip_on=False,
                zorder=3)
    ax.text(t, y_txt, label, transform=tr, ha="center", va="bottom", color=MARK, fontsize=fontsize,
            fontweight="bold", clip_on=False, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


def _new_fig():
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor="white")
    return fig


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    from PIL import Image
    im = Image.open(io.BytesIO(buf.getvalue()))
    if im.mode != "RGB":            # flatten to 24-bit RGB (white background, no alpha)
        out = io.BytesIO()
        im.convert("RGB").save(out, format="PNG", optimize=False)
        return out.getvalue()
    return buf.getvalue()


# ------------------------------------------------------------------ R panel
R_GEOM = dict(label_x=40, left_x=90, left_w=750, right_x=900, right_w=420, top=24, row_h=278, gap=55)


def r_figure(q, b1, b2):
    """q, b1, b2: float arrays [180] (NaN = missing); middle = samples 60..119.  Returns the Figure."""
    rows = [("Q", q), ("B1", b1), ("B2", b2)]
    for _, v in rows:
        if np.shape(v) != (3 * CTX,):
            raise ValueError("R views must have 180 samples")
    g = R_GEOM
    fig = _new_fig()
    pos = np.arange(3 * CTX)
    for r, (name, v) in enumerate(rows):
        y0 = g["top"] + r * (g["row_h"] + g["gap"])
        axl = _ax(fig, g["left_x"], y0, g["left_w"], g["row_h"])
        _series(axl, pos, v, (-0.5, 3 * CTX - 0.5), 10, markers=True)
        _bracket(axl, CTX, 2 * CTX, g["row_h"])
        axr = _ax(fig, g["right_x"], y0, g["right_w"], g["row_h"])
        _series(axr, pos[CTX:2 * CTX], v[CTX:2 * CTX], (CTX - 0.5, 2 * CTX - 0.5), 10, markers=True)
        fig.text(g["label_x"] / W_PX, 1 - (y0 + g["row_h"] / 2) / H_PX, name, ha="center", va="center",
                 fontsize=22, fontweight="bold", color="black")
    return fig


def render_r(q, b1, b2):
    return _png(r_figure(q, b1, b2))


# ------------------------------------------------------------------ P panel
P_GEOM = dict(x=40, w=1264, ov_top=22, ov_h=215, cl_top=370, cl_h=250, zm_top=700, zm_h=265, zm_gap=40, slots=4)


def _step(n):
    for s in (2, 4, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000):
        if n / s <= 40:
            return s
    return 10 ** int(np.ceil(np.log10(n / 40)))


def p_figure(x, seg, anchor, idm):
    """x: plotted series (already on the plotting scale), seg = [a, b) in x, anchor = A position,
    idm = {'b1': t, ...} shown IDs.  Positions outside [0, len(x)) are hatched."""
    a, b = int(seg[0]), int(seg[1])
    A = int(anchor)
    cands = sorted(idm.items())
    if not cands or len(cands) > 3:
        raise ValueError("1..3 candidates")
    shown = [A] + [int(t) for _, t in cands]
    if len(set(shown)) != len(shown) or not (a <= A < b) or any(not (a <= t < b) for t in shown):
        raise ValueError("A and candidates must be distinct and inside the segment")
    g = P_GEOM
    fig = _new_fig()
    z = np.asarray(x, dtype=float)
    # overview
    s, e = a - CTX, b + CTX
    ax = _ax(fig, g["x"], g["ov_top"], g["w"], g["ov_h"])
    _series(ax, np.arange(s, e), view(z, s, e), (s - 0.5, e - 0.5), _step(e - s) if e - s > 400 else 10)
    _bracket(ax, a, b, g["ov_h"])
    # continuous close view
    s, e = min(shown) - HALF, max(shown) + HALF + 1
    ax = _ax(fig, g["x"], g["cl_top"], g["w"], g["cl_h"])
    _series(ax, np.arange(s, e), view(z, s, e), (s - 0.5, e - 0.5), 4 if e - s <= 80 else 10, markers=True)
    labels = [("A", A)] + [(i, int(t)) for i, t in cands]
    for lvl, (lab, t) in enumerate(sorted(labels, key=lambda u: (u[1], u[0]))):
        _mark(ax, t, lab, lvl, g["cl_h"])
    # zooms: A, b1, b2, b3 in ID order, same x and y scale
    zw = (g["w"] - (g["slots"] - 1) * g["zm_gap"]) / g["slots"]
    for k, (lab, t) in enumerate(labels):
        ax = _ax(fig, g["x"] + k * (zw + g["zm_gap"]), g["zm_top"], zw, g["zm_h"])
        _series(ax, np.arange(t - HALF, t + HALF + 1), view(z, t - HALF, t + HALF + 1),
                (t - HALF - 0.5, t + HALF + 0.5), 4, markers=True)
        _mark(ax, t, lab, 0, g["zm_h"], fontsize=17)
    return fig


def render_p(x, seg, anchor, idm):
    return _png(p_figure(x, seg, anchor, idm))


def fig_texts(fig):
    """All non-empty visible strings in a figure (tests: no leaks)."""
    from matplotlib.text import Text
    return sorted(t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip())


# ------------------------------------------------------------------ IO helpers
def vwork():
    return Path(os.environ["VWORK"])


INDEX_COLS = ("question_id", "variant", "task", "stage", "path", "image_sha256", "layout_version", "width",
              "height", "ids", "id_map", "order_swap", "input_sha256", "utc")


def _digest_inputs(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(np.ascontiguousarray(p, dtype="<f8").tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, separators=(",", ":")).encode())
        h.update(b"|")
    return h.hexdigest()


def write_png(root, stage, task, qid, variant, png):
    d = root / "private" / "render" / stage / task
    d.mkdir(parents=True, exist_ok=True)
    name = safe(qid) + ("" if variant == "main" else "__" + variant) + ".png"
    p = d / name
    h = sha(png)
    if p.exists():
        if sha(p.read_bytes()) != h:
            raise RuntimeError(f"render not reproducible / immutable image differs: {task}/{name}")
    else:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(png)
        os.replace(tmp, p)
    return p.relative_to(root).as_posix(), h


def merge_index(root, stage, rows):
    """Upsert rows by (question_id, variant) into private/render/<stage>/render_index.csv (file-locked)."""
    d = root / "private" / "render" / stage
    d.mkdir(parents=True, exist_ok=True)
    p = d / "render_index.csv"
    with open(d / ".index.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        old = {}
        if p.exists():
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    old[(r["question_id"], r["variant"])] = r
        for r in rows:
            k = (r["question_id"], r["variant"])
            if k in old and old[k]["image_sha256"] != r["image_sha256"]:
                raise RuntimeError(f"index conflict for {k}")
            old[k] = {c: r.get(c, "") for c in INDEX_COLS}
        tmp = p.with_name("render_index.csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, INDEX_COLS, lineterminator="\n")
            w.writeheader()
            for k in sorted(old):
                w.writerow(old[k])
        os.replace(tmp, p)


def read_index(root, stage):
    p = root / "private" / "render" / stage / "render_index.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _row(stage, task, qid, variant, path, h, ids, idm, swap, dig):
    return dict(question_id=qid, variant=variant, task=task, stage=stage, path=path, image_sha256=h,
                layout_version=LAYOUT_VERSION, width=W_PX, height=H_PX, ids=json.dumps(ids),
                id_map=json.dumps(idm, sort_keys=True), order_swap="" if swap is None else int(swap),
                input_sha256=dig, utc=utc())


# ------------------------------------------------------------------ fixed questions (agent VG)
def _fixed_one(args):
    root, stage, split, kind_, qid, variant = args
    src = root / "inputs" / "synth" / split / kind_ / f"{qid}.npz"
    with np.load(src) as f:
        d = {k: f[k] for k in f.files}
    if kind_ == "FR":
        q, b1, b2 = (np.asarray(d[k], dtype=np.float64) for k in ("q", "b1", "b2"))
        swap = order_swap(qid, 0)
        if variant == "audit_swap":
            swap = not swap
        elif variant != "main":
            raise ValueError(variant)
        refs = (b2, b1) if swap else (b1, b2)
        idm = {"B1": "b2" if swap else "b1", "B2": "b1" if swap else "b2"}
        png = render_r(q, *refs)
        ids, dig = [], _digest_inputs(q, *refs)
    else:
        x = np.asarray(d["x"], dtype=np.float64)
        seg, A, cands = [int(v) for v in d["seg"]], int(d["anchor"]), [int(v) for v in d["cands"]]
        idm = id_map(qid, 0, cands)
        if variant == "audit_cycle":
            idm = cycle_map(idm)
        elif variant != "main":
            raise ValueError(variant)
        png = render_p(x, seg, A, idm)
        ids, swap, dig = sorted(idm), None, _digest_inputs(x, seg, A, idm)
    path, h = write_png(root, stage, kind_, qid, variant, png)
    return _row(stage, kind_, qid, variant, path, h, ids, idm, swap, dig)


def render_fixed(stage, split, workers, variant="main", qids=None):
    root = vwork()
    jobs = []
    for kind_ in ("FR", "FP"):
        kf = root / "inputs" / "synth" / split / f"keys_{kind_}.txt"
        keys = [k.strip() for k in kf.read_text().splitlines() if k.strip()]
        if qids is not None:
            keys = [k for k in keys if k in qids]
        if variant == "audit_swap" and kind_ == "FP" or variant == "audit_cycle" and kind_ == "FR":
            continue
        jobs += [(root, stage, split, kind_, k, variant) for k in keys]
    rows = _pool(_fixed_one, jobs, workers)
    merge_index(root, stage, rows)
    return rows


# ------------------------------------------------------------------ queue questions (agent VP)
def _pair(v):
    v = [int(u) for u in v]
    if len(v) != 2 or v[1] - v[0] != 3 * CTX:
        raise ValueError("view must be [s, s+180)")
    return v


def series_path(root, stage, key, series_dir=None):
    if series_dir:
        return Path(series_dir) / f"{key}.npy"
    split = {"dev": "dev", "confirm": "confirm"}.get(stage)
    if split is None:
        raise ValueError("pass --series-dir for stage " + stage)
    return root / "inputs" / "synth" / split / "T" / f"{key}.npy"


def _queue_key(args):
    """All questions of one series: load x once, z = normalize(x), draw each requested variant."""
    root, stage, task, key, recs, series_dir = args
    x = np.load(series_path(root, stage, key, series_dir))
    if x.dtype != np.float64 or x.ndim != 1:
        raise ValueError("series must be float64 1-D")
    z = normalize(x)
    xsha = sha(x.tobytes())
    rows = []
    for rec, variant in recs:
        qid = rec["question_id"]
        if rec["key"] != key or rec["task"] != ("R" if task in ("R", "R_far") else "P"):
            raise ValueError("queue record mismatch " + qid)
        if "input_sha256" in rec and rec["input_sha256"] != xsha or "T" in rec and int(rec["T"]) != len(x):
            raise ValueError("series digest/length differs from the queue record " + qid)
        if task == "R_far" and (variant != "far" or rec.get("variant", "far") != "far"):
            raise ValueError("R_far queue renders only the far variant")
        if task in ("R", "R_far"):
            j = int(rec["j"])
            tv = _pair(rec["view"])
            if tv[0] != 60 * j - CTX or list(map(int, rec["middle"])) != [60 * j, 60 * j + CTX]:
                raise ValueError("target view / middle mismatch " + qid)
            swap = bool(rec["order_swap"])
            if swap != order_swap(key, j):
                raise ValueError("queue order flag disagrees with the SHA rule " + qid)
            refs = [_pair(v) for v in (rec["spares"] if variant == "far" else rec["refs"])]
            if len(refs) != 2:
                raise ValueError("need two references " + qid)
            if variant == "audit_swap":
                swap = not swap
            elif variant not in ("main", "far"):
                raise ValueError(variant)
            q = view(z, *tv)
            shown = refs[::-1] if swap else refs
            if variant in ("main", "far") and "B1" in rec and [list(rec["B1"]), list(rec["B2"])] != shown:
                raise ValueError("queue B1/B2 display order disagrees " + qid)
            bv = [view(z, *r) for r in shown]
            png = render_r(q, *bv)
            idm = {"B1": shown[0], "B2": shown[1]}
            ids, dig = [], _digest_inputs(q, *bv, idm)
        else:
            alarm = int(rec["alarm_id"])
            seg, A = [int(v) for v in rec["seg"]], int(rec["anchor"])
            cands = [int(t) for t in rec["cands"]]
            idm = {k: int(v) for k, v in rec["id_map"].items()}
            if idm != id_map(key, alarm, cands):
                raise ValueError("queue ID map disagrees with the SHA rule " + qid)
            if variant == "audit_cycle":
                idm = cycle_map(idm)
            elif variant != "main":
                raise ValueError(variant)
            png = render_p(z, seg, A, idm)
            swap, ids = None, sorted(idm)
            dig = _digest_inputs(view(z, seg[0] - CTX, seg[1] + CTX), seg, A, idm)
        path, h = write_png(root, stage, "R" if task == "R_far" else task, qid, variant, png)
        rows.append(_row(stage, "R" if task == "R_far" else task, qid, variant, path, h, ids, idm, swap, dig))
    return rows


def load_queue(root, stage, task):
    p = root / "private" / "queue" / stage / f"{task}.jsonl"
    with open(p, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def render_queue(stage, task, variant, workers, qids=None, series_dir=None):
    root = vwork()
    if (variant == "far") != (task == "R_far"):
        raise ValueError("the far variant is rendered from R_far.jsonl only")
    recs = load_queue(root, stage, task)
    if qids is not None:
        recs = [r for r in recs if r["question_id"] in qids]
    by = {}
    for r in recs:
        by.setdefault(r["key"], []).append((r, variant))
    jobs = [(root, stage, task, k, v, series_dir) for k, v in sorted(by.items())]
    rows = [r for rs in _pool(_queue_key, jobs, workers) for r in rs]
    merge_index(root, stage, rows)
    return rows


def _pool(fn, jobs, workers):
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=4))


def layout_spec():
    """Locked layout description written to prompts/layout.json (processor fields filled after the vLLM run)."""
    return dict(layout_version=LAYOUT_VERSION, width=W_PX, height=H_PX, dpi=DPI, mode="RGB",
                background="white", font=FONT, matplotlib=matplotlib.__version__, line_px=LINE_PX,
                marker_px=MARK_PX, marker="o", marker_max_samples=MARKER_MAX_SAMPLES, frame=FRAME,
                hatch=dict(color=HATCH, pattern="///"), mark_color=MARK, bracket=BRACKET, ylim=list(YLIM),
                context=CTX, zoom_half=HALF, R=R_GEOM, P=P_GEOM,
                rules=dict(order="SHA256('order|key|j|62101') first byte odd -> swap B1/B2",
                           ids="SHA256('id|key|alarm_id|t|62101') hex ascending (tie t) -> b1..b3",
                           fixed="FR/FP: key = question id, j = alarm_id = 0",
                           scale="full series: z = encode.normalize(x) over the whole series; fixed: as given"),
                ticks="x only, top and bottom, outward, no labels; R step 10; P close step 4 or 10, zoom 4",
                processor=dict(source="snapshot preprocessor_config.json: Qwen2VLImageProcessorFast, patch 16, "
                                      "merge 2, shortest_edge 65536 px, longest_edge 16777216 px",
                               expected_resized=[1344, 1024], expected_visual_tokens=42 * 32,
                               note="smart_resize rounds 1008/32=31.5 up to 32 -> height 1024 (1.6% vertical "
                                    "stretch); measured values go to measured_* after the first vLLM run",
                               measured_image_tokens=None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("fixed", "queue", "layout"))
    ap.add_argument("--stage", default="dev")
    ap.add_argument("--split")
    ap.add_argument("--task", choices=("R", "P", "R_far"))
    ap.add_argument("--variant", default="main", choices=("main", "audit_swap", "audit_cycle", "far"))
    ap.add_argument("--qids", type=Path, help="file with one question_id per line")
    ap.add_argument("--series-dir")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    qids = set(a.qids.read_text().split()) if a.qids else None
    if a.mode == "layout":
        print(json.dumps(layout_spec(), indent=1))
        return
    if a.mode == "fixed":
        rows = render_fixed(a.stage, a.split or a.stage, a.workers, a.variant, qids)
    else:
        if a.task is None:
            sys.exit("--task required")
        rows = render_queue(a.stage, a.task, a.variant, a.workers, qids, a.series_dir)
    print("RENDERED", len(rows), a.mode, a.task or "", a.variant, flush=True)


if __name__ == "__main__":
    main()
