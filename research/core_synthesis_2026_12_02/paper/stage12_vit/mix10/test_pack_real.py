"""Small invented files in the host layout. No lab data or production pin overrides on CLI."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pack_real as p


def sample(i):
    # Edges, widths 60/1/61, unsorted positions within the first box.
    boxes = [(0, 20), (30, 50), (70, 90), (99, 105), (235, 248), (259, 276)]
    pts = [8, 2, 40, 80, 100, 240, 270]
    if i < 4:
        boxes.append((280, 300))
        pts.append(299)
    t = np.arange(300)
    y = ((t < 60) | (t == 100) | (t >= 239)).astype(np.uint8)
    x = dict(d=t.astype("f4"), fine=(t % 4).astype("f8"), local=(t // 4).astype("f4"),
             boxes=np.array(boxes), pts=np.array(pts), p0=np.array(pts[:1]+pts[2:]))
    return x, y


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    path.write_bytes(raw)
    return p.digest(raw)


def fixture(root, bad=False):
    pins, truth, base = {}, {}, {}
    csv = ["scope,key,source"]
    for work, panels in [("mix10", ["MIX10"]), ("night01", ["SINGLE10", "MIX10-B"])]:
        folder = root / work
        files, roster, groups = {}, {}, {}
        for panel in panels:
            groups[panel] = []
            base[panel] = (10, 2, 3000, 74, 20, 10, 10, 20, 10, 10, 10, 34)
            for i in range(10):
                x, y = sample(i)
                key = f"private_{panel}_{i}"
                label, vec = "label_" + key, "vec_" + key
                groups[panel].append(key)
                roster[key] = ["outside", label, "slot", vec]
                csv.append(f"old,{vec},private_source_{i % 2}")
                files[key] = put(folder / "in" / (key+".npz"), p.encode(**x, dual=y, starts=y))
                if bad:
                    y = y.astype(float)
                    y[0] = 0.5
                truth[label] = put(root / "vit_parallel4/private/REAL/labels" / (label+".npz"),
                                   p.encode(y=y, secret=y))
        keypin = put(folder / "private.json", roster)
        index = put(folder / "inputs.json", dict(files=files, roster=keypin))
        if work == "mix10":
            pins.update(MIX_INDEX=index, MIX_ROSTER=keypin)
        else:
            g = put(folder / "groups.json", dict(panels=groups))
            pins["NIGHT_FREEZE"] = put(folder / "freeze.json", dict(groups=g, inputs=index))
    pins["OPENED"] = put(root / "vit_parallel4/out/REAL_opened.json", dict(truth=truth))
    pins["SOURCES"] = put(root / "vec870/private/list.csv", "\n".join(csv).encode("utf-8-sig"))
    return patch.multiple(p, BASE=base, **pins)


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "lab"
        self.output = Path(tmp.name) / "out"

    def test_both_sizes(self):
        with fixture(self.root):
            for night in (False, True):
                dest = self.output / str(night)
                totals = p.create(self.root, dest, night)
                self.assertEqual(p.verify(dest), totals)
                self.assertEqual(len(totals), 3 if night else 1)
                self.assertEqual(totals["MIX10"]["p0"], 64)
                with ZipFile(dest / p.NAME) as z:
                    self.assertEqual(len(z.namelist()), 62 if night else 22)
                    for name in z.namelist():
                        self.assertNotIn(b"private_", z.read(name))
                    x = p.decode(z.read("inputs/C001.npz"), p.VIEWS)
                    self.assertEqual(x["pts"][:2].tolist(), [8, 2])
                    self.assertEqual(x["fine"].dtype, np.float64)
                    self.assertEqual(x["d"].dtype, np.float32)
                    self.assertEqual(x["fine"].tobytes(), sample(0)[0]["fine"].tobytes())
                    self.assertEqual(set(p.decode(z.read("scoring/C001.npz"), ["y"])), {"y"})
                with self.assertRaisesRegex(p.Invalid, "new"):
                    p.create(self.root, dest, night)

    def test_bad_original_and_no_partial_output(self):
        with fixture(self.root, bad=True):
            with self.assertRaisesRegex(p.Invalid, "non-binary"):
                p.create(self.root, self.output, False)
        with fixture(self.root):
            path = self.root / "mix10/in/private_MIX10_0.npz"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(p.Invalid, "SHA-256"):
                p.create(self.root, self.output, False)
        self.assertFalse(self.output.exists())

    def test_zip_integrity_and_allow_list(self):
        with fixture(self.root):
            p.create(self.root, self.output, False)
            path = self.output / p.NAME
            with ZipFile(path, "a") as z:
                z.writestr("../unwanted", "x")
            with self.assertRaisesRegex(p.Invalid, "ZIP SHA-256"):
                p.verify(self.output)
            with self.assertRaises(p.Invalid):
                p.verify_zip(path)
            with self.assertRaises(p.Invalid):
                p.decode(p.encode(y=np.array([1]), key=np.array([1])), ["y"])

    def test_invalid_coordinates_and_maps(self):
        for field in ("p0", "boxes", "pts", "d", "local", "extra"):
            x, y = sample(0)
            if field == "p0":
                x["p0"][0] = 2
            elif field == "boxes":
                x["boxes"][1, 0] = 19
            elif field == "pts":
                x["pts"][1] = 8
            elif field == "d":
                x["d"][10] = np.nan
            else:
                x[field] = y[:-1]
            with self.subTest(field=field), self.assertRaises(p.Invalid):
                p.statistics(x, y)

    def test_view_replay(self):
        from transfer import propose
        with fixture(self.root):
            p.create(self.root, self.output, False)
            with ZipFile(self.output / p.NAME) as z:
                x = p.decode(z.read("inputs/C001.npz"), p.VIEWS)
            arms, counts = propose(x["d"], x["fine"], x["local"], x["pts"], x["p0"], x["boxes"])
            self.assertEqual(arms["D"], sorted(x["pts"]))
            self.assertEqual(counts["K"], len(x["pts"]))
            self.assertTrue(all(len(q) == counts["K"] and set(x["p0"]) <= set(q)
                                for q in arms.values()))

    def test_wrong_baseline(self):
        with fixture(self.root):
            p.BASE["MIX10"] = (10, 2, 3000, 74, 20, 10, 10, 19, 10, 10, 10, 34)
            with self.assertRaisesRegex(p.Invalid, "hit_s"):
                p.create(self.root, self.output, False)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
