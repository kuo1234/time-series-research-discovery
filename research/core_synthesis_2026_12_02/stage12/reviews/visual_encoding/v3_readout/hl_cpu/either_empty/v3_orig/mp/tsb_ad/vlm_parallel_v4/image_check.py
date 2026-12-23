"""Local preflight for drawing only. Use a fixture root outside all study stages."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import pictures
import suite


def check(directory):
    pictures.load(directory)
    suite.CFG["roots"]["SCREEN"] = 98217623
    bank = {}
    for q in suite.jobs("SCREEN"):
        if (q["f"], q["b"]) != (0, 0):
            break
        bank.setdefault((q["arm"], q["case"], q["view"]), q)

    def get(a, c, v=0, **overrides):
        png = pictures.render(dict(bank[a, c, v], **overrides))
        im = Image.open(io.BytesIO(png))
        if im.mode != "RGB" or im.size != (1344, 1008):
            raise ValueError("unexpected chart format")
        return np.asarray(im)

    for arm, case in (("LC", "s2"), ("LG", "s1"), ("LM", "s3"), ("LS", "s0"),
                      ("GX", "4"), ("GZ", "xoff"), ("RF", "displaced"), ("RP", "partial")):
        if np.array_equal(get(arm, case), get(arm, case, 1)):
            raise ValueError("view did not change: " + arm)
    for a, b, c in (("LV", "LF", "s4"), ("GV", "GS", "wrong"), ("RP", "RO", "100")):
        if not np.array_equal(get(a, c), get(b, c)):
            raise ValueError("prompt-only contrast changed pixels")
    x, y = get("XP", "100", labels="ABC"), get("XP", "100", labels="CBA")
    if np.array_equal(x, y) or not np.array_equal(x[:, 80:], y[:, 80:]):
        raise ValueError("letter change also modified a trace")
    a, b = get("GV", "two12"), get("GV", "bothoff")
    for top, height in pictures.pn.G3["boxes"]:
        if not np.array_equal(a[top:top+height], b[top:top+height]):
            raise ValueError("fixed-crop marker control moved the underlying line")
    if np.array_equal(get("GZ", "two1"), get("GZ", "joined1")):
        raise ValueError("one-sample bridge invisible in raster")
    print("PASS fixture-only drawing checks")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
