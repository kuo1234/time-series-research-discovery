"""Staged CPU checks, plus the same x30/readout fixtures on the lab GPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import check_v1 as audit
import numpy as np
import s4_vit4ts as s4
import s7_p1 as b0
import torch
import xlib

import bundle as store
import design as d
import operators as op
from design import require


def device_checks(device):
    dist = np.ones((3, 1, 1500), dtype="f")
    dist[1, 0, :50] = np.arange(1, 51)
    mask = np.arange(1500)[None, :] < np.array([1500, 50, 0])[:, None]
    ans = b0.x30_patch_reduce_many(dist, mask, device=device)
    np.testing.assert_array_equal(ans[:, 0], np.array([450 / 451, 8.5, 0], dtype="f"))
    rng = np.random.default_rng(123)
    g = rng.random((11, 225)).astype("f")
    out = op.readout(g, "V4", device)
    ref = np.stack([audit.read_local(v.reshape(15, 15)) for v in g])
    np.testing.assert_allclose(out, ref, atol=1e-6, rtol=0)
    g[:] = 0
    g[0, :45] = 1
    g[1].reshape(15, 15)[9:12, 4] = 1
    local = op.readout(g, "V4", device)
    require(
        not local[0].any() and op.readout(g, "pano", device)[0].min() == 1, "panorama"
    )
    np.testing.assert_array_equal(np.flatnonzero(local[1]), np.arange(134, 142))
    np.testing.assert_array_equal(
        local[1, 134:142], np.array([1, 3, 5, 7, 7, 5, 3, 1]) / 8
    )
    t = 60 * 14 + 59
    g = rng.random((11, 225)).astype("f")
    left = op.stitch(op.readout(g, "B0", device), t).astype("f")
    right = b0.patch_grids_to_official_points(
        g, d.views(t), t, store.ROOT, device=device
    )
    np.testing.assert_array_equal(left, right)


def images():
    z = np.linspace(0, 1, 360)
    z[[0, 15, 16, 59, 60, 119, 120, 179, 180, 239]] = 0.5
    s = d.views(len(z))
    for arm in d.SYNTH:
        a = next(op.render(z, s, arm, xlib))[1]
        require(a.shape == (3, 3, 240, 240) and a.dtype == np.float32, arm)
        if arm == "B0":
            _, b = s4.render_views(z, lambda x: x, None, 0.1, None)
            np.testing.assert_array_equal(a, b)
        if arm == "V4":
            for i, j in enumerate(s):
                np.testing.assert_array_equal(
                    a[i],
                    audit.layout(z[j : j + 240]).transpose(2, 0, 1).astype("f") / 255,
                )
        if arm == "V4mask":
            require((a[:, :, :48] == np.float32(128 / 255)).all(), "mask")
        if arm == "V3":
            z2 = z.copy()
            z2[59] = 0
            b = next(op.render(z2, s, arm, xlib))[1]
            require(
                (a[0, :, 48:96] != b[0, :, 48:96]).any()
                and (a[0, :, 96:] == b[0, :, 96:]).all(),
                "V3 seam",
            )


def controlled(n):
    # Reconstruct point scores giving exact prescribed 240-point means.
    y = np.zeros(4800 + 60 * (n + 3))
    target = np.zeros(n)
    target[[10, 11, 12, 18]] = [4, 3, 2, 1]
    for j, m in enumerate(target):
        start = 4800 + 60 * j
        y[start + 239] = 240 * m - y[start : start + 239].sum()
    return y


def selection():
    for gap, next_start in [(0, 5460), (120, 5520), (480, 5880)]:
        for n, expected in [(77, [5400]), (101, [5400, next_start])]:
            s, _score, rank, picks, block = op.select(controlled(n), 4800, gap)
            require(s[picks].tolist() == expected, "quota / NMS")
            if n == 101 and gap:
                require(
                    block[11] == 10 and block[20] == -1 and rank[11] == 2,
                    "conflict vs quota",
                )
    y = controlled(101)
    trace = op.trace_pair(y, 4800, [(5400, 5404), (5640, 5644)])
    require(
        trace[120]["split"] and trace[480]["events"][1]["gap_delta"] == -1,
        "second lost",
    )
    trace = op.trace_pair(y, 4800, [(5400, 5404), (5460, 5464)])
    require(trace[120]["shared_first"] and not trace[120]["second_adds"], "one shared")
    y[:] = 0
    y[4800] = np.nan
    s, _, rank, picks, _ = op.select(y, 4800)
    require(
        rank[0] == 0 and s[picks].tolist() == [4860, 4980], "invalid counted, tie early"
    )
    require(op.union([0, 120, 360, 660]) == [[0, 600], [660, 900]], "union")
    require(op.event_metrics([[0, 600]], 599, 601) == (1, 1, 1, 0.5), "left midpoint")
    require(len(d.candidates(9600, 4801)) == 76, "tail")


def phase_checks():
    v = np.random.default_rng(12345).random((157, 240))
    y = op.stitch(v, 9600)

    def means(v, r):
        return op.select(op.stitch(v, 9600), 4800, grid=4800 + r + 60 * np.arange(76))[
            1
        ]

    gap = 0.0
    for r in range(60):
        gap = max(
            gap, float(np.max(abs(means(v, r) - means(op.transform(v, "split", r), r))))
        )
    for opid in [4, 12, 20, 60, "reverse"]:
        require(
            np.max(abs(means(v, 0) - means(op.transform(v, opid), 0))) < 1e-12,
            "alignment",
        )
    for opid in [16, "swap"]:
        require(
            np.max(abs(means(v, 0) - means(op.transform(v, opid), 0))) > 1e-5,
            "positive control",
        )
    require(gap < 1e-12 and np.isfinite(y).all(), "phase invariant")
    v[:] = 0
    v[110, 0] = 1
    for values, expected in [(v, 0), (op.transform(v, "reverse"), 59)]:
        require(
            op.peak(op.stitch(values, 9600), 6600, 6601, 4800)[1] == expected,
            "peak distance",
        )
    print("FP64 split maximum across 60 phases", gap)


def inventory():
    rows = d.roster(store.ROOT / "index.csv")
    require(d.digest(d.canonical(rows)) == store.ROSTER, "roster")
    jobs = [list(d.cases(rows, s)) for s in store.STAGES]
    require(list(map(len, jobs)) == [40, 9760, 2236], "jobs")
    require(sum(len(d.views(r["T"])) for _, r, _ in jobs[0]) == 283392, "pilot")
    count = d.inventory(rows)
    require(sum(c["images"] for c in count.values()) == 3930948, "images")
    rounded = overflow = 0
    for row in rows:
        if row["set"] != "D":
            continue
        n = len(d.views(row["T"]))
        _, legal, k, c = store.geometry(n)
        exact = audit.x30_counts(n)
        np.testing.assert_array_equal(legal, exact[0])
        rounded += int((k != exact[1]).sum())
        overflow += int((k > c).sum())
    require((rounded, overflow) == (32719, 19989), "x30 counts")
    for i in range(32):
        a = rows[i * 53 : (i + 1) * 53]
        require({v["injections"][0][0] % 4 for v in a[3:]} == set(range(4)), "phase")
        b = rows[1696 + i * 8 : 1696 + (i + 1) * 8]
        for j in (2, 4, 6):
            np.testing.assert_allclose(
                d.signal(b[j + 1]) - d.signal(b[1]),
                d.signal(b[j]) - d.signal(b[0]),
                atol=1e-12,
            )
    print("roster", store.ROSTER, count)


def io_test():
    import lab

    class Fake:
        def encode_image(self, x, p, use_mask):
            return None, None, torch.zeros((len(x), 225, 1, 896))

    row = {
        "set": "A",
        "seed": 120400,
        "period": 60,
        "variant": "clean",
        "T": 660,
        "train_end": 300,
        "injections": [],
    }
    x = d.signal(row)
    starts = d.views(len(x))
    raw, pix, log = lab.encode(Fake(), x, starts, "V4", True, "cpu")
    refs, legal, k, _ = store.geometry(len(starts))
    extra = lab.differences(raw, pix, (raw, pix))
    data = dict(
        starts=starts,
        grid=np.zeros((len(starts), 225), "f"),
        refs=refs,
        legal=legal,
        k=k,
        vectors=np.ones((len(starts), 240), "f"),
        points=np.ones(len(x), "f"),
        **extra,
    )
    with TemporaryDirectory() as tmp, patch.object(store, "SCORES", Path(tmp)):
        args = ("demo", row, "V4", "key")
        store.commit_score(*args, d.digest(x.tobytes()), data, log)
        store.check_score(*args, full=True)
        store.paths("demo")[0].write_bytes(b"truncated")
        with np.testing.assert_raises_regex(ValueError, "SHA256"):
            store.check_score(*args)


if __name__ == "__main__":
    inventory()
    images()
    device_checks("cpu")
    phase_checks()
    selection()
    io_test()
    print("PASS CPU — no model or score evaluation")
