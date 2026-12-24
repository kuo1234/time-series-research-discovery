"""CPU tests for render.py:  $PY -B -m pytest -q test_render.py   (or $PY -B test_render.py)"""
import hashlib
import inspect
import io
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render as RD  # noqa: E402
from PIL import Image  # noqa: E402

RNG = np.random.default_rng(6211101)
T0 = np.arange(1200)
X = 0.5 + 0.15 * np.sin(2 * np.pi * T0 / 180) + RNG.normal(0, 0.01, T0.size)
Z = RD.normalize(X)


def _img(png):
    im = Image.open(io.BytesIO(png))
    return im, np.asarray(im)


def _r3(q=None):
    q = RD.view(Z, 300, 480) if q is None else q
    return q, RD.view(Z, 540, 720), RD.view(Z, 720, 900)


def _box(fig, ax):
    """Axes box in image pixel coordinates (x0, y0 from top, x1, y1)."""
    bb = ax.get_window_extent(fig.canvas.get_renderer())
    H = fig.get_figheight() * fig.dpi
    return int(round(bb.x0)), int(round(H - bb.y1)), int(round(bb.x1)), int(round(H - bb.y0))


def test_size_mode_and_determinism():
    for png in (RD.render_r(*_r3()), RD.render_p(Z, [500, 600], 540, {"b1": 560, "b2": 520})):
        im, a = _img(png)
        assert im.size == (1344, 1008) and im.mode == "RGB" and a.shape == (1008, 1344, 3)
    assert RD.render_r(*_r3()) == RD.render_r(*_r3())
    assert RD.render_p(Z, [500, 600], 540, {"b1": 560}) == RD.render_p(Z, [500, 600], 540, {"b1": 560})


def test_normalize_is_pinned_copy():
    pin = os.environ.get("TRI_PIN")
    src = inspect.getsource(RD.normalize)
    body = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith('"""'))
    if pin:
        enc = (Path(pin).parents[2] / "encode.py").read_text()
        m = re.search(r"^def normalize\(x\):\n(?:    .*\n)+", enc, flags=re.M)
        assert m and m.group(0).rstrip("\n") == body.rstrip("\n")
        ns = {}
        exec("import numpy as np\nfrom scipy.signal import detrend\n" + m.group(0), ns)
        for x in (X, np.ones(300), np.arange(500.0) ** 2):
            assert np.array_equal(ns["normalize"](x), RD.normalize(x))
    assert Z.min() == 0 and Z.max() == 1


def test_r_shared_scales_brackets_and_texts():
    fig = RD.r_figure(*_r3())
    axs = fig.axes
    assert len(axs) == 6
    assert all(ax.get_ylim() == RD.YLIM for ax in axs)
    left, right = axs[0::2], axs[1::2]
    assert all(ax.get_xlim() == (-0.5, 179.5) for ax in left)
    assert all(ax.get_xlim() == (59.5, 119.5) for ax in right)
    fig.canvas.draw()
    for grp in (left, right):
        boxes = [_box(fig, ax) for ax in grp]
        assert len({(b[2] - b[0], b[3] - b[1]) for b in boxes}) == 1      # same pixel size -> same scale
        assert len({b[0] for b in boxes}) == 1
    for ax in left:   # one bracket per left panel at the middle 60 samples
        br = [ln for ln in ax.lines if list(ln.get_xdata()) == [59.5, 59.5, 119.5, 119.5]]
        assert len(br) == 1 and min(br[0].get_ydata()) < 0
    for ax in axs:
        assert all(t.get_text() == "" for t in ax.get_xticklabels() + ax.get_yticklabels())
        assert len(ax.get_yticks()) == 0
    assert RD.fig_texts(fig) == ["B1", "B2", "Q"]
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_r_rejects_wrong_length():
    try:
        RD.render_r(np.zeros(179), np.zeros(180), np.zeros(180))
    except ValueError:
        return
    raise AssertionError


def test_hatching_never_zero():
    q = RD.view(Z, -60, 120)                 # first tile: left 60 samples missing
    assert np.isnan(q[:60]).all() and np.isfinite(q[60:]).all()
    fig = RD.r_figure(*_r3(q))
    fig.canvas.draw()
    x0, y0, x1, y1 = _box(fig, fig.axes[0])
    a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
    pxs = (x1 - x0) / 180.0
    miss = a[y0 + 4:y1 - 4, x0 + 4:int(x0 + 59 * pxs)]
    dark = (miss.sum(axis=2) < 150).sum()
    grey = ((np.abs(miss - np.array([0x9a, 0x9a, 0x9a])).sum(axis=2) < 60)).sum()
    assert dark == 0, "no line/zero fill inside the hatched area"
    assert grey > 0.03 * miss.shape[0] * miss.shape[1], "hatch visible"
    present = a[y0 + 4:y1 - 4, int(x0 + 61 * pxs):x1 - 4]
    assert (present.sum(axis=2) < 150).sum() > 100
    hl = fig.axes[0].patches
    assert len(hl) == 1
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_gaps_break_line_and_single_point_marker():
    q = np.array(_r3()[0])
    q[88:92] = np.nan     # 4-point gap
    q[100] = np.nan       # 1-point gap
    fig = RD.r_figure(q, *_r3()[1:])
    ax = fig.axes[0]
    y = ax.lines[0].get_ydata()
    assert np.isnan(y[88:92]).all() and np.isnan(y[100])       # no interpolation
    assert len(ax.patches) == 2                               # two hatched gaps
    import matplotlib.pyplot as plt
    plt.close(fig)
    one = np.full(180, np.nan)
    one[90] = 0.5
    fig = RD.r_figure(one, *_r3()[1:])
    assert fig.axes[0].lines[0].get_marker() == "o"
    plt.close(fig)
    # long overview without markers still marks an isolated sample
    z = Z.copy()
    z[200:240] = np.nan
    z[220] = 0.5
    fig = RD.p_figure(z, [0, 700], 300, {"b1": 310})
    ov = fig.axes[0]
    iso = [ln for ln in ov.lines if ln.get_linestyle() == "None" and ln.get_marker() == "o"]
    assert len(iso) == 1 and list(iso[0].get_xdata()) == [220]
    plt.close(fig)


def test_p_layout_close_view_ids_and_texts():
    idm = RD.id_map("T-dev-0000abcd", 3, [560, 520, 590])
    assert sorted(idm) == ["b1", "b2", "b3"] and sorted(idm.values()) == [520, 560, 590]
    fig = RD.p_figure(Z, [500, 600], 540, idm)
    ov, cl, *zm = fig.axes
    assert all(ax.get_ylim() == RD.YLIM for ax in fig.axes)
    assert ov.get_xlim() == (439.5, 659.5)
    br = [ln for ln in ov.lines if list(ln.get_xdata()) == [499.5, 499.5, 599.5, 599.5]]
    assert len(br) == 1
    assert cl.get_xlim() == (520 - 16 - 0.5, 590 + 16 + 0.5)
    xd = cl.lines[0].get_xdata()
    assert list(xd) == list(range(504, 607))                 # continuous: every sample between
    assert len(zm) == 4
    fig.canvas.draw()
    assert len({(_box(fig, a)[2] - _box(fig, a)[0]) for a in zm}) == 1
    for a, t in zip(zm, [540] + [idm[k] for k in ("b1", "b2", "b3")]):
        assert a.get_xlim() == (t - 16.5, t + 16.5)
    assert set(RD.fig_texts(fig)) == {"A", "b1", "b2", "b3"}
    assert RD.fig_texts(fig).count("A") == 2
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_p_validation_and_edges():
    for seg, A, m in (([500, 600], 640, {"b1": 560}), ([500, 600], 540, {"b1": 540}),
                      ([500, 600], 540, {"b1": 620}), ([500, 600], 540, {})):
        try:
            RD.render_p(Z, seg, A, m)
        except ValueError:
            continue
        raise AssertionError((seg, A, m))
    fig = RD.p_figure(Z, [0, 40], 2, {"b1": 30})
    assert fig.axes[1].patches, "left edge hatched in the close view"
    assert fig.axes[0].patches
    import matplotlib.pyplot as plt
    plt.close(fig)
    fig = RD.p_figure(Z, [1150, 1200], 1190, {"b1": 1170})
    assert fig.axes[0].patches and fig.axes[1].patches     # right edge hatched (overview and close view)
    assert not fig.axes[3].patches                           # zoom b1 fully inside the series
    plt.close(fig)


def test_fp_nan_prefix_is_hatched():
    """FP missing_edge control layout: x [300] with x[:95] = NaN, bracket [115,196), A 132."""
    x = 0.5 + 0.1 * np.sin(np.arange(300) / 9)
    x[:95] = np.nan
    fig = RD.p_figure(x, [115, 196], 132, {"b1": 141, "b2": 186})
    ov, cl, za, z1, z2 = fig.axes
    assert len(ov.patches) == 1
    r = ov.patches[0]
    assert (r.get_x(), r.get_x() + r.get_width()) == (54.5, 94.5)                 # overview [55,256): 55..94 hatched
    y = ov.lines[0].get_ydata()
    assert np.isnan(y[:40]).all() and np.isfinite(y[40:]).all()
    assert not cl.patches and not za.patches and not z1.patches and not z2.patches
    fig.canvas.draw()
    x0, y0, x1, y1 = _box(fig, ov)
    a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].astype(int)
    pxs = (x1 - x0) / 201.0
    miss = a[y0 + 4:y1 - 4, x0 + 4:int(x0 + 39 * pxs)]
    assert (miss.sum(axis=2) < 150).sum() == 0
    assert (np.abs(miss - 0x9a).sum(axis=2) < 60).sum() > 0.03 * miss.shape[0] * miss.shape[1]
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_sha_rules():
    k = "T-dev-1234abcd"
    for j in range(5):
        b = hashlib.sha256(f"order|{k}|{j}|62101".encode()).digest()[0]
        assert RD.order_swap(k, j) == bool(b & 1)
    m = RD.id_map(k, 0, [7, 3, 11])
    hs = {t: hashlib.sha256(f"id|{k}|0|{t}|62101".encode()).hexdigest() for t in (3, 7, 11)}
    assert [m[f"b{i}"] for i in (1, 2, 3)] == sorted(hs, key=hs.get)
    c = RD.cycle_map(m)
    assert c == {"b1": m["b2"], "b2": m["b3"], "b3": m["b1"]}
    assert RD.cycle_map({"b1": 5}) == {"b1": 5}
    try:
        RD.id_map(k, 0, [3, 3])
    except ValueError:
        pass
    else:
        raise AssertionError


def test_queue_render_end_to_end(tmp_path=None):
    """Fake queue + series in a temp VWORK: index rows, immutability, swap/cycle variants."""
    import json
    import tempfile
    tmp = Path(tmp_path or tempfile.mkdtemp())
    os.environ["VWORK"] = str(tmp)
    (tmp / "inputs/synth/dev/T").mkdir(parents=True)
    key = "T-dev-00000001"
    np.save(tmp / "inputs/synth/dev/T" / f"{key}.npy", X)
    qd = tmp / "private/queue/dev"
    qd.mkdir(parents=True)
    j = 5
    sw = RD.order_swap(key, j)
    rr = dict(question_id=f"R/{key}/{j}", task="R", key=key, j=j, view=[240, 420], middle=[300, 360],
              refs=[[420, 600], [60, 240]], spares=[[600, 780], [780, 960]], order_swap=sw,
              input_sha256=hashlib.sha256(X.tobytes()).hexdigest(), T=len(X))
    rr.update(B1=rr["refs"][1 if sw else 0], B2=rr["refs"][0 if sw else 1])
    rf = dict(rr, variant="far", B1=rr["spares"][1 if sw else 0], B2=rr["spares"][0 if sw else 1])
    cands = [710, 690]
    pr = dict(question_id=f"P/{key}/0", task="P", key=key, alarm_id=0, seg=[650, 760], anchor=700, cands=cands,
              id_map=RD.id_map(key, 0, cands))
    (qd / "R.jsonl").write_text(json.dumps(rr) + "\n")
    (qd / "P.jsonl").write_text(json.dumps(pr) + "\n")
    (qd / "R_far.jsonl").write_text(json.dumps(rf) + "\n")
    a = RD.render_queue("dev", "R", "main", 1)
    b = RD.render_queue("dev", "R", "audit_swap", 1)
    c = RD.render_queue("dev", "P", "main", 1)
    d = RD.render_queue("dev", "P", "audit_cycle", 1)
    f = RD.render_queue("dev", "R_far", "far", 1)
    for bad_call in (("R", "far"), ("R_far", "main")):
        try:
            RD.render_queue("dev", *bad_call, 1)
        except ValueError:
            continue
        raise AssertionError(bad_call)
    (qd / "R_far.jsonl").write_text(json.dumps(dict(rf, B1=rr["B1"], B2=rr["B2"])) + "\n")
    try:
        RD.render_queue("dev", "R_far", "far", 1)
    except ValueError:
        pass
    else:
        raise AssertionError("far display check")
    assert a[0]["image_sha256"] != b[0]["image_sha256"] != f[0]["image_sha256"]
    assert json.loads(b[0]["id_map"]) == {"B1": json.loads(a[0]["id_map"])["B2"], "B2": json.loads(a[0]["id_map"])["B1"]}
    assert json.loads(d[0]["id_map"]) == RD.cycle_map(pr["id_map"])
    assert c[0]["image_sha256"] != d[0]["image_sha256"]
    RD.render_queue("dev", "R", "main", 1)                    # idempotent
    idx = RD.read_index(tmp, "dev")
    assert {(r["question_id"], r["variant"]) for r in idx} == {
        (rr["question_id"], "main"), (rr["question_id"], "audit_swap"), (rr["question_id"], "far"),
        (pr["question_id"], "main"), (pr["question_id"], "audit_cycle")}
    p = tmp / idx[0]["path"]
    assert Image.open(p).size == (1344, 1008)
    for bad in (dict(rr, input_sha256="0" * 64), dict(rr, B1=rr["B2"], B2=rr["B1"])):
        (qd / "R.jsonl").write_text(json.dumps(bad) + "\n")
        try:
            RD.render_queue("dev", "R", "main", 1)
        except ValueError:
            continue
        raise AssertionError("queue cross-checks")
    bad = dict(rr, order_swap=not rr["order_swap"])
    (qd / "R.jsonl").write_text(json.dumps(bad) + "\n")
    try:
        RD.render_queue("dev", "R", "main", 1)
    except ValueError:
        pass
    else:
        raise AssertionError("order flag check")
    one = dict(pr, cands=[710], id_map={"b1": 710})
    (qd / "P.jsonl").write_text(json.dumps(one) + "\n")
    import shutil
    shutil.rmtree(tmp / "private/render")
    m1 = RD.render_queue("dev", "P", "main", 1)
    m2 = RD.render_queue("dev", "P", "audit_cycle", 1)
    assert m1[0]["image_sha256"] == m2[0]["image_sha256"]    # single ID: cycle == same-image replay


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok", name)
    print("PASSED", n)
