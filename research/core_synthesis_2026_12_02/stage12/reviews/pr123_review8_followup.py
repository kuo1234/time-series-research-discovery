"""Extra diagnostics on research commit 2c74742 (path to stage12 as argument)."""

import argparse
import csv
import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def lag(curves, mode):
    h = []
    for values in curves:
        legal = values[6:]
        a = values[5] if mode not in ("veto", "original") else -np.inf
        valid = (legal >= np.r_[a, legal[:-1]]) & (legal >= np.r_[legal[1:], -np.inf])
        if mode == "first":
            valid &= legal >= 0.25
        elif mode == "relative":
            valid &= legal >= max(0.25, 0.8 * legal.max())
        elif mode == "multiples":
            valid &= legal >= 0.25
            if not valid.any():
                return None
            merits = np.full(len(legal), -np.inf)
            for j in np.flatnonzero(valid):
                # Use the best value within one grid step at 2h and 3h.
                seq = [legal[j]]
                for step in (2, 3):
                    target = (j + 8) * step - 8
                    if target < len(legal):
                        seq.append(legal[target - 1 : target + 2].max())
                merits[j] = np.mean(seq)
            valid &= merits >= merits.max() - 0.05
        else:
            valid &= legal >= legal.max() - 0.05
        if not valid.any():
            return None
        i = np.flatnonzero(valid)[0]
        if (mode == "veto" and i == 0 and values[5] > legal[0]) or legal[i] < 0.25:
            return None
        h.append(32 + 4 * int(i))
    return h[0] if max(abs(x - h[0]) for x in h) <= max(8, 0.1 * h[0]) else None


def period(root):
    folder = root / "S12_X/P1B_P2A"
    data = read(folder / "validation7.csv")
    source = read(folder / "curves8.csv")
    curves = {
        (r["key"], r["sha"], r["part"]): np.fromstring(r["curve"], sep=" ")
        for r in source
    }
    assert len(curves) == len(source) == 3 * len(data) == 792
    runs = {}
    for r in data:
        z = np.stack([curves[r["key"], r["sha"], k] for k in ("full", "left", "right")])
        assert z.shape == (3, 149) and np.isfinite(z).all()
        full = lag(z, "original")
        assert full == (int(r["full"]) if int(r["active"]) else None)
        runs.setdefault(r["seed"], {})[int(r["i"])] = z
    cases = sorted(
        [r for r in data if r["seed"] == min(runs)], key=lambda r: int(r["i"])
    )
    assert (
        len(cases) == 88
        and len(runs) == 3
        and len({r["input_sha"] for r in data}) == 88
    )
    runs["median"] = {
        i: np.median([s[i] for s in runs.values()], axis=0) for i in range(88)
    }
    print(
        "P1b. seed policy | stable correct/40 | stable active | speed active/8 | white/walk active per 20 | missed stable (P,h)"
    )
    for seed, rows in runs.items():
        for mode in ["original", "veto", "neighbor", "first", "relative", "multiples"]:
            lags = [lag(rows[i], mode) for i in range(88)]
            missed = [
                (int(r["p"]), h)
                for r, h in zip(cases, lags, strict=True)
                if r["kind"] == "stable"
                and (not h or abs(h - int(r["p"])) > 0.1 * int(r["p"]))
            ]
            print(
                seed,
                mode,
                40 - len(missed),
                *[
                    sum(h is not None for h in lags[a:b])
                    for a, b in ((0, 40), (40, 48), (48, 68), (68, 88))
                ],
                missed,
            )
    print(
        "walk 28>32 on full/left/right for every origin",
        sum(
            (
                runs[r["seed"]][int(r["i"])][:, 5] > runs[r["seed"]][int(r["i"])][:, 6]
            ).all()
            for r in data
            if r["kind"] == "walk"
        ),
    )


def whiten(root):
    targets = json.loads((root / "S12_X/WHITEN/summary.json").read_text())
    meta = {r["id"]: r for r in read(root / "reviews/pr123_review6_aliases.csv")}
    assert len({r["id"] for r in targets}) == len(targets) == 106
    print(
        "WHITEN. mode weighting n | SS SC CS CC | SC-SS CS-SS CC-CS | SS+CC-SC-CS | units with positive interaction, SC below SS, CS below SS"
    )
    for mode in ["L2", "pos", "PCW"]:
        auc = []
        for r in targets:
            cells = {
                (c["bank"], c["arm"]): c["auc"] for c in r["cells"] if c["mode"] == mode
            }
            assert len(cells) == 16
            auc.append(
                [
                    [cells[b, arm] for arm in ["SS", "SC", "CS", "CC"]]
                    for b in ["v3", "A", "B", "C"]
                ]
            )
        x = np.array(auc)
        for unit in ["id", "input_sha256", "group"]:
            u = np.array([meta[r["id"]][unit] for r in targets])
            ss, sc, cs, cc = np.stack(
                [x[u == v].mean(axis=(0, 1)) for v in np.unique(u)]
            ).T
            diff = ss + cc - sc - cs
            print(
                mode,
                unit,
                len(ss),
                *[
                    f"{v.mean():.5f}"
                    for v in (ss, sc, cs, cc, sc - ss, cs - ss, cc - cs, diff)
                ],
                (diff > 1e-10).sum(),
                (sc < ss).sum(),
                (cs < ss).sum(),
            )
        print(
            mode,
            "SC<SS for all banks",
            np.all(x[:, :, 1] < x[:, :, 0], axis=1).sum(),
            "CS>.5 for all banks",
            np.all(x[:, :, 2] > 0.5, axis=1).sum(),
        )


def synthetic(root):
    # Execute the real SHORT reader on an isolated fixture, never a lab cache.
    sys.path.insert(0, str(root / "S12_X/SHORT"))
    import run_gpu as gpu

    cpu = gpu.cpu
    n = 600
    grid = np.arange(0, n - 120 + 1, 30)
    base = np.linspace(-1, 1, n, dtype=np.float32)
    local = np.sin(np.arange(n) * 0.1).astype("f")
    meta = gpu.fingerprint("toy", 120, grid, np.ones(n))
    expected = gpu.fingerprint("toy", 120, grid, np.zeros(n))

    def sha(x):
        return hashlib.sha256(x.tobytes()).hexdigest()

    meta.update(T=n, n_views=len(grid), points_sha256=sha(local), usable_ref=1)
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "toy").mkdir()
        path = d / "toy/G120.npz"
        np.savez(path, points=local, meta_json=json.dumps(meta))
        assert gpu.valid_point_output(path, expected) is None
        pts, m = cpu.gpu_branch(d, "toy", "toy", "G120", n)
        assert (
            m["weights_sha256"] == gpu.WEIGHTS
            and m["starts_sha256"] == sha(grid)
            and m["n_views"] == len(grid)
        )
        assert m["input_sha256"] != expected["input_sha256"]
        pair, ok = cpu.fuse_pair(base, pts, 240, "G120", {"": 0.5})
        assert ok and len({sha(x) for x in pair.values()}) == 2
        print(
            "R2 toy. Stale z rejected by GPU resume, accepted by CPU loader + current metadata checks."
        )
        print(
            "Raw local hash, final mean, final max, forced fallback to B0",
            sha(local)[:12],
            *[sha(v)[:12] for v in pair.values()],
            sha(base)[:12],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("research_stage12", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("Do not run with -O")
    with redirect_stdout(io.StringIO()) as log:
        for check in (period, whiten, synthetic):
            check(a.research_stage12.resolve())
    if a.check:
        assert log.getvalue() == Path(__file__).with_suffix(".txt").read_text()
        print("Review 8 supplementary result reproduced")
    else:
        print(log.getvalue(), end="")


if __name__ == "__main__":
    main()
