"""Cumulative / pooled MGH A1 readout (PREREG_S12_R1_MGH §4.2 step 3, §4.3, §2.1).

Main model, written after B2 reveal and before B3 lock. Reuses the delivered
readouts.py verbatim: each batch is re-verified (manifest SHA, every NPZ SHA,
frozen selection, events SHA) exactly as readouts.main does, then all person
rows are concatenated and passed to readouts.summarize (same estimator, same
SEED 202712161000, same resampling). Nothing here changes scoring or rules.

Run from a directory holding the delivered readouts.py and windows.py:
  python -B pooled.py OUT  BATCH_DIR MANIFEST_SHA EVENTS_JSON EVENTS_SHA  [...repeat per batch]
With all of B1, B2, B3 it also writes the single §2.1 verdict; with fewer
batches the output is descriptive only.
"""
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

import readouts as R
from windows import select

SD = 10.53920          # fixed SD, PREREG §2.1 / §4.1
Z = 1.959963984540054 + 0.8416212335729143   # two-sided 5%, 80% power


def batch_rows(batch, manifest_sha, events, events_sha):
    """Same checks and evaluation as readouts.main, without writing."""
    manifest = json.loads(R.verified(batch/"manifest.json", manifest_sha),
                          object_pairs_hook=R.unique)
    R.verified(Path(R.__file__).with_name("windows.py"), manifest["code"]["windows.py"])
    frozen = {}
    for sid, meta in manifest["rows"].items():
        R.check(Path(sid).name == sid and sid, "unsafe ID")
        raw = R.verified(batch/(sid+".npz"), meta["output_sha"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            B, O, c = z["B"], z["O"], int(z["train_end"])
            picks, valid = select(B, O, c)
            R.check(len(B) == meta["T"] and c == meta["train_end"] and
                    len(picks["B0"]) == meta["K"] and np.array_equal(valid, z["valid"]) and
                    all(np.array_equal(z[k], v) for k, v in picks.items()), "selection mismatch")
            frozen[sid] = B, O, c, {k: z[k] for k in picks}
    labels = json.loads(R.verified(events, events_sha), object_pairs_hook=R.unique)
    R.check(labels.keys() == frozen.keys(), "ID mismatch")
    rows = []
    for s, args in frozen.items():
        R.check(isinstance(labels[s], dict) and set(labels[s]) == {"events", "unscored"},
                "need both +1 and -1 intervals")
        rows.append(dict(id=s, unit=manifest["rows"][s]["unit"], **R.evaluate(*args, **labels[s])))
    return rows


def verdict(row):
    n = row["units"]
    lo, hi = row["hit_lo"], row["hit_hi"]
    if n < 30:
        call = "不判定（n < 30）"
    elif lo > 0:
        call = "支持"
    elif hi < 0:
        call = "有害"
    else:
        call = "不確定"
    return dict(pair=row["pair"], n=n, estimate_pp=row["hit"], ci95_pp=[lo, hi], call=call,
                underpowered=n < 252, mde_pp=Z*SD/math.sqrt(n))


def main():
    out, rest = Path(sys.argv[1]), sys.argv[2:]
    R.check(rest and len(rest) % 4 == 0, "need BATCH MANIFEST_SHA EVENTS EVENTS_SHA groups")
    names, rows = [], []
    out.mkdir()
    for i in range(0, len(rest), 4):
        batch, msha, ev, esha = Path(rest[i]), rest[i+1], Path(rest[i+2]), rest[i+3]
        part = batch_rows(batch, msha, ev, esha)
        name = batch.parent.name if batch.name == "batch" else batch.name
        (out/name).mkdir()
        R.write(out/name/"series.csv", part)      # must equal that batch's own series.csv
        names.append(name)
        rows += part
    R.check(len({r["id"] for r in rows}) == len(rows), "ID shared across batches")
    R.write(out/"series.csv", rows)
    summary = list(R.summarize(rows))
    R.check(summary, "no eventful units; recall undefined")
    R.write(out/"estimates.csv", summary)
    primary = next(r for r in summary if r["subset"] == "all" and r["pair"] == "R1-B0")
    result = dict(batches=names, persons=len(rows), seed=R.SEED, primary=verdict(primary))
    if names != ["B1", "B2", "B3"]:
        result["primary"]["call"] = "描述（未完成 B1–B3 預定樣本，不判定）"
    (out/"verdict.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
