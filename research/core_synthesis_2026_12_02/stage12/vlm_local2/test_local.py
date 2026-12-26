"""Run against the immutable plan fixtures; also works in the public package."""
import json
import sys
from pathlib import Path
import numpy as np
import localize as L


def run(path):
    cases = json.loads(Path(path).read_text())["cases"]
    passed = []
    for i, c in enumerate(cases, 1):
        e = c.get("expected")
        b = c.get("parent")
        ev = c.get("events", [])
        if i == 1:
            def read(cell):
                return {k: L.readout(*c["B"], c["d"], c["changed"], [cell], k) for k in e}
            assert read(c["cell"]) == e
            for bad in [None, True, 9, -1, "LEFT"]:
                assert read(dict(c["cell"], micro=bad)) == c["without_micro"]
            assert L.readout(0, 10, c["d"], [], None, "old") == 8
            try:
                L.readout(0, 10, c["d"], [], [], "other")
            except ValueError:
                pass
            else:
                raise AssertionError("illegal mode")
        elif i == 2:
            assert L.decode(c["seed"], c["slots"], c["answers"]) == c["expected_position"]
            assert L.decode(c["seed"], c["slots"], c["disagree_answers"]) == c["expected_disagree"]
        elif i == 3:
            pool = L.inside(b, c["micro_in_schedule"])
            assert pool == e["unique_inside"] and b[1] not in pool
            assert L.move(b, pool, 4) == e["M4"] and L.move(b, pool, 4, True) == e["NEAR4"]
        elif i in (4, 5):
            a = [L.kind(ev, *v) for v in c["cells"]]
            assert a.count("long") == c["expected_long_cells"]
            assert a == c["expected_classes"] if i == 4 else len(a)-a.count("normal") == c["expected_event_cells"]
        elif i in (6, 7):
            old = [p for _, _, p in c.get("parents", [b])]
            new = [c["candidate"]] if i == 6 else c["proposed"]
            h = L.delta(ev, old, new)
            assert h["long_lost"] == 1
            if i == 6:
                assert h["short_gain"] == 1
                z = L.delta(ev, old, old+new)
                assert z["long_lost"] == 0 and z["short_gain"] == 1
            else:
                assert h["long_gain"] == 1
        elif i == 8:
            assert L.maxima(c["d"], *b[:2]) == e["local_maxima"]
            a = L.add(b, [c["micro"]], c["d"])
            for k in ["ADD1", "HEIGHT", "ADD_FREE"]:
                assert a[k] == e[k+"_extra"]
        elif i == 9:
            old = [p for _, _, p in c["parents"]]
            extra = list(dict.fromkeys(x for x in c["extra_input"] if x not in old))
            h = L.account(ev, old, extra)
            assert all(h[k] == v for k, v in e.items())
        elif i in (10, 11):
            if i == 10:
                assert L.cut(b, c["children"][1][2], [], "MID") == c["children"]
                for k in ("pair", "held"):
                    h = L.split_score(c["events_"+k], b, c["children"])
                    assert all(h[n] == v for n, v in c["expected_"+k].items())
            else:
                d = np.ones(100)
                d[50] = 0
                assert L.cut(b, 75, d, "VALLEY") == c["children"]
                assert L.split_score(ev, b, c["children"])["removed_long_points"] == 1
        elif i == 12:
            assert L.pairs(ev) == [0] and [b[0]-a[1] for a,b in zip(ev,ev[1:])] == e["gaps"]
        elif i == 13:
            assert L.trim(b, 1, 2, c["locked_extra"]) == e["output"]
        elif i == 14:
            assert L.move(b, [], 4) == 3 and not L.add(b, [], np.arange(4))["ADD1"]
            assert L.trim(b, 1, 1, []) == b[:2] and not L.cut(b, None, [], "MID")
        elif i == 15:
            masks = L.masks(np.array(c["H"]), np.array(c["H_up"]))
            assert [bool(masks[k][1]) for k in ("base", "fixed", "refit")] == [True, True, False]
        elif i == 16:
            assert L.rate(0, 0) is None
        elif i in (17, 18):
            a, z, _ = L.cert(c["T"], c["P0"], c["proposed"])
            assert a == e["PARENT"] and z == e["SET"]
            if i == 17:
                assert L.cert(200, [90], [91])[1] == [90]
        elif i == 19:
            ids = ["LOCK", "LONG_HIT"]
            rows = [(k, True, 1) for k in ids]
            check = lambda t: L.accept("v", "CHECK2", "ADD1", ids, t)
            assert check(("v","CHECK2","ADD1", rows))
            for bad in (rows[:1], rows+rows, [rows[0], ("LONG_HIT","false",1)], [rows[0],("LONG_HIT",True,0)]):
                assert not check(("v","CHECK2","ADD1", bad))
            assert not check(("v","SHIFT2","ADD1",rows)) and not check(("v","CHECK2","",rows))
        else:
            raise AssertionError(c["id"])
        passed.append(c["id"])
    assert len(set(passed)) == 19 and __debug__
    return passed


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1])))
