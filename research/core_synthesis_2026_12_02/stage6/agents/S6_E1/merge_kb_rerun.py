#!/usr/bin/env python3
"""Merge per-backbone KB_TARGET re-run JSONs: merge_kb_rerun.py OUT.json IN1.json IN2.json ..."""
import json
import sys

out, ins = sys.argv[1], sys.argv[2:]
merged = {"status": "E1_KEYBLOCK_RERUN_DESCRIPTIVE_RESULT", "backbones": {}, "compare_with_main": {}, "contracts": []}
for path in ins:
    d = json.load(open(path))
    for key in ("batch_size", "conditions"):
        merged.setdefault(key, d[key])
        assert merged[key] == d[key], (key, path)
    merged["backbones"].update(d["backbones"])
    merged["compare_with_main"].update(d.get("compare_with_main", {}))
    merged["contracts"].append(d["contract"])
json.dump(merged, open(out, "w"), indent=2, sort_keys=True, allow_nan=False)
print(sorted(merged["backbones"]), merged["compare_with_main"])
