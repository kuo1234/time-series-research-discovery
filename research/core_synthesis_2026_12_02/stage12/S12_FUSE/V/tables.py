"""Rebuild or check the label-free review 6 summary without reading scores."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
here = Path(__file__).resolve().parent
data = json.loads((here/"eval_review6.json").read_text())
n = len(data["scores"])
lines = ["|系統|序列|起點集合改變|僅換序|", "|---|---:|---:|---:|"]
for system in data["systems"]:
    changes = [c for c in data["changes"] if c["system"] == system]
    swaps = sum(set(c["old"]) != set(c["new"]) for c in changes)
    lines.append(f"|{system}|{n}|{swaps}|{len(changes)-swaps}|")
table = "\n".join(lines)
if args.check:
    sha = hashlib.sha256((here/"eval_part_v.py").read_bytes()).hexdigest()
    if sha != data["new"] or sha not in (here/"EVAL.md").read_text():
        raise SystemExit("evaluator SHA mismatch")
    if table not in (here/"EVAL_FIX_REVIEW6.md").read_text():
        raise SystemExit("selection table mismatch")
else:
    print(table)
