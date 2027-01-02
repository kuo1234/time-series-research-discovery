"""Trusted, private adapter. Build a new index for stage15 without touching VP2."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "night15_plan"))
import seal15 as io
import stage15

# Historical ink01/replay/predict.py and night01/guard/PLAN.json pins.
PINS = {
    "OLD": "59c25eb00067a3d84ed29a05e369c6dce6adb98547967f45b461c650ff9d4145",
    "OVER": "f32821b3f6bd25a930aa94a242c9776360ac04717c0a2242bfcd3617d58a882d",
    "REST": "22d68183e666162ff9f0d1e50482dd55c2bfbcbf91beeda86d022e7c5693b581",
}


def merge(joined, files):
    if joined.keys() & files.keys():
        raise ValueError("duplicate VP2 key")
    joined.update(files)


def build(dest):
    root = HERE.parent
    vp = root / "vit_parallel2"
    target = dest / "vit_parallel2"
    maps = target / "private/REAL/maps"
    dest.mkdir()
    maps.mkdir(parents=True)
    (target / "out").mkdir()
    for name in ("night11", "night10u"):
        (dest / name).symlink_to(root / name, target_is_directory=True)
    joined = {}
    for stage, pin in PINS.items():
        index = io.read(vp / f"out/{stage}_maps.json", pin)
        io.check(vp / "code/maps3.py", index["code"])
        io.check(vp / f"out/{stage}_input.json", index["input"])
        gpu = io.read(vp / f"private/gpu3/{stage}.json", index["gpu"])
        io.check(vp / f"private/gpu3/{stage}.tar", gpu["archive"])
        merge(joined, index["files"])
        for key, row in index["files"].items():
            p = vp / f"private/{stage}/maps/{key}.npz"
            (maps / p.name).symlink_to(io.check(p, row["sha"]))
    roster = io.read(root / "night10u/links.json", stage15.ORIGIN)
    if {v["key"] for v in roster.values()} != joined.keys() or len(joined) != 350:
        raise ValueError("incomplete VP2 union")
    return io.save(target / "out/REAL_maps.json", dict(pins=PINS, files=joined))


if __name__ == "__main__":
    os.umask(0o077)
    print("UNION", build(HERE / "union"))
