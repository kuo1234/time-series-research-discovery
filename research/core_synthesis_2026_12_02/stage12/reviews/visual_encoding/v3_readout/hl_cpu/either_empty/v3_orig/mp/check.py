"""Operator tests, with no labels or fitted thresholds."""

import itertools

import numpy as np
import signals as sg
import torch


def main():
    # Exhaustive single-cell probes. No image model or time-series assumptions.
    pulse = torch.eye(225, dtype=torch.float64)
    shifts = torch.nan_to_num(sg.shifted(pulse))
    assert shifts[:, 224].count_nonzero() == 0
    for code in sg.BITS:
        out = pulse[:, sg.indices(code)]
        assert out.shape == (225, 45)
        for j in range(45):
            part = 2 if j == 44 else 1 if j % 15 == 14 else 0
            assert torch.equal(out[:, j], pulse[:, j + int(code[part])])
    assert torch.equal(shifts[:, :45], pulse[:, sg.indices("111")])
    assert torch.equal(pulse[:, :45], pulse[:, sg.indices("000")])
    assert not sg.overview(pulse[224:], "111").any()
    assert not sg.overview(pulse[224:], "000").any()
    # Each single hot cell at an interior column translates exactly 16 pixels.
    for pos in (7, 22, 37):
        old = sg.overview(pulse[pos : pos + 1], "000")[0]
        new = sg.overview(pulse[pos : pos + 1], "111")[0]
        np.testing.assert_array_equal(new, np.roll(old, -16))
    inp = sg.overview(pulse[45:46], "000")[0]
    leak = sg.overview(pulse[45:46], "001")[0]
    assert not inp.any() and leak[-1] > 0 and not leak[:216].any()
    for k in (2, 3):
        ids = sg.ms.mask(k)
        keep = ids[:, 0] // 45 == ids[:, -1] // 45
        assert int((~keep).sum()) == {2: 56, 3: 104}[k]
        dis = torch.rand((3, len(ids)), generator=torch.Generator().manual_seed(12))
        for subset in [torch.ones_like(keep), keep]:
            g = sg.ms.harmonic(dis[:, subset], ids[subset], 0)
            assert g.isfinite().all()
            one = sg.ms.harmonic(dis[:, subset], ids[subset], 1)
            torch.testing.assert_close(
                one, sg.shifted(g), rtol=0, atol=0, equal_nan=True
            )

    # Compare the complete native and diagnostic paths with the pilot implementation.
    raw = torch.randn(6, 225, 896, generator=torch.Generator().manual_seed(123))
    old = dict(sg.ms.grids(raw, True))
    p, m, l, within = sg.distances(raw, True)
    for name, g in (
        ("P", p.double()),
        ("MS", sg.fuse(sg.shifted(l), sg.shifted(m), p)),
        ("zero", sg.fuse(l, m, p)),
        ("Mzero", m),
        ("Mwithin", within),
    ):
        torch.testing.assert_close(g.reshape(-1, 15, 15), old[name], rtol=0, atol=0)
    print(
        "225 unit impulses, 8 address maps, 16-column translation, row wrap, seam, corner, both masks and native fusion OK"
    )
    # Cross-check marker capacity against exhaustive assignment on a small domain.
    from evaluate import capacity

    bits = list(itertools.product([0, 1], repeat=5))
    for a, b in itertools.product(bits, repeat=2):
        alarms = sg.trial.intervals(a)
        events = sg.trial.intervals(b)
        edges = [
            [(i, j) for j, (t, u) in enumerate(events) if x < u and t < y] + [(i, None)]
            for i, (x, y) in enumerate(alarms)
        ]
        expected = max(
            len({j for i, j in q if j is not None}) for q in itertools.product(*edges)
        )
        assert capacity(alarms, events) == expected
    print("1,024 capacity checks OK")


if __name__ == "__main__":
    main()
