"""Assert the rendered window count equals the prepared expectation. Usage: python check_windows.py <E>"""
import sys, json, pathlib, numpy as np
e = pathlib.Path(sys.argv[1])
n = sum(np.load(p, mmap_mode="r").shape[0] for p in (e / "VLM4TS" / "results").glob("*/*/*_line_img.npy"))
exp = json.load(open(e / "prepare.json"))["windows"]
print("windows", n, "expected", exp); sys.exit(0 if n == exp else 4)
