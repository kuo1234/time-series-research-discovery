"""Read the answer back from the sent PNG files alone and compare it with the sealed truth (no model answers used)."""
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_common as C, panels3 as PN, render as R

stage = sys.argv[1]; T = {}
for l in open(C.WORK / "private/truth" / stage / "design.jsonl"): r = json.loads(l); T[r["probe"]] = r
n = bad = 0
def curve(a, x, y, w, h):
    """mean dark row per column inside a frame"""
    b = a[y + 4:y + h - 4, x + 4:x + w - 4].astype(int).sum(2) < 380; r = np.arange(b.shape[0])[:, None]
    return np.where(b.any(0), (b * r).sum(0) / np.maximum(b.sum(0), 1), np.nan)
for t in ("L3", "R3"):
    for l in open(C.WORK / "private/queue" / stage / f"{t}.jsonl"):
        q = json.loads(l); d = T[q["probe"]]; a = np.asarray(Image.open(C.WORK / q["path"]))
        assert C.sha((C.WORK / q["path"]).read_bytes()) == q["image_sha256"]
        if t == "L3" and d["case"] in ("s0", "s1", "s2", "s3", "s4"):
            y, h = PN.L3["boxes"][2]; x, w = PN.L3["x"], PN.L3["w"]; c = curve(a, x, y, w, h); step = w / 13
            v = [np.nanmean(c[int((i + .5) * step) - 6:int((i + .5) * step) - 2]) for i in range(13)]; k = int(np.argmax(np.abs(v - np.median(v)))) - 4
            n += 1; bad += k != int(d["case"][1])
        if t == "R3" and d["case"] != "blank":
            g = R.R_GEOM; o = d["order"] if q["view"] == 1 else d["order"][1:] + d["order"][:1]; have = dict(zip("Q12", d["case"])); cs = [curve(a, g["right_x"], g["top"] + r * (g["row_h"] + g["gap"]), g["right_w"], g["row_h"]) for r in range(3)]
            mid = slice(int(.36 * len(cs[0])), int(.66 * len(cs[0]))); amp = [np.nanmax(np.abs(c[mid] - np.nanmedian(np.array(cs), 0)[mid])) for c in cs]; m = sum(have[k] == "1" for k in o)
            if m == 1: n += 1; bad += int(np.argmax(amp)) != [have[k] for k in o].index("1")
            if m == 2: n += 1; bad += int(np.argmax(amp)) != [have[k] for k in o].index("0")
print("PIXEL_CHECK", stage, "pictures", n, "mismatch", bad)
sys.exit(bad > 0)
