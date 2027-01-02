"""Cross-check exact quota expectations and bounds by enumerating all tie resolutions."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("review", Path(__file__).with_name("audit.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
audit.sizes = {("file", "s"): 0, ("file", "t"): 2, ("file", "l"): 3}
if not __debug__:
    raise RuntimeError("Assertions required")


def test_bounds():
    seen = 0
    for p0 in ["s", "l", "NORMAL"]:
        for pool in itertools.product(["NORMAL", "s", "t", "l"], repeat=4):
            slots = list(zip([0, 0, 1, 1, 2, 2], [p0, "NORMAL", *pool]))
            for cap in range(2, len(slots) + 1):
                for mode in ["prefix", "extras"]:
                    actual = audit.thin("file", slots, cap, mode)
                    possibilities = []
                    for ids in itertools.combinations(range(2, 6), cap - 2):
                        if mode == "prefix" and sum(i < 4 for i in ids) != min(2, cap - 2):
                            continue
                        chosen = [slots[i][1] for i in (0, 1, *ids)]
                        hits = set(chosen) - {"NORMAL"}
                        short, one, long = audit.count_events("file", hits)
                        normal = chosen.count("NORMAL")
                        possibilities.append([short, one, long, normal, cap - normal - len(hits)])
                    for metric, values in zip(
                        ["short", "one", "long", "normal", "repeat"], zip(*possibilities)
                    ):
                        assert abs(np.mean(values) - actual[metric]) < 1e-12
                        if metric in ("short", "one", "long"):
                            assert min(values) == actual[metric + "_min"]
                            assert max(values) == actual[metric + "_max"]
                    seen += 1
    assert seen == 7680
    print("PASS", seen, "quota cases")


if __name__ == "__main__":
    test_bounds()
