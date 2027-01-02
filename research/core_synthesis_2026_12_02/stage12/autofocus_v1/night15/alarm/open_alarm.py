"""One worker. Requires separate authorization and the published rank seal."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from alarm15 import HERE, ROOT, ARMS, s, score
import report15
import verify_alarm


def save_case(path, pin, rows):
    main, extra = {}, {}
    for key, row in rows.items():
        target = extra if key.split("/")[1] in ("fixed_cut", "fixed_boxes") else main
        target[key] = row
    with path.open("x", encoding="utf8") as f:
        json.dump(dict(pin=pin, book=s.BOOK, job="alarm", data=main, diagnostics=extra), f,
                  allow_nan=False, separators=(",", ":"), sort_keys=True, default=lambda x: x.item())
    return s.io.sha(path)


def check_base(row, prior):
    for field, val in prior["alarms"]["M2"].items():
        if field in row and row[field] != val:
            raise ValueError("baseline drift: "+field)
    if not prior["clean"]:
        for group in ("single", "short", "long"):
            if row["d0_"+group] != prior["reviews"]["L6"]["D_"+group]:
                raise ValueError("D0 localization drift")


def run(pin, authorized):
    if not authorized or not __debug__ or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("authorization and announced seal required")
    if Path.cwd() != ROOT/"night14":
        raise ValueError("wrong scoring directory")
    os.umask(0o077)
    pred, private, public = HERE.parent/"rank", HERE/"private_a", HERE/"public"
    if private.exists() or public.exists():
        raise FileExistsError("fresh outputs required")
    started = time.perf_counter()
    cpu = time.process_time()
    signature = {f.name: s.io.sha(f) for f in HERE.glob("*.py")}
    roster = s.io.blind(Path("../night11"))
    files = s.io.verify(pred, pin, "rank", roster)
    s.aliases(pred, files, "rank")
    sys.path.insert(0, str(Path.cwd()))
    import opening14 as op
    import score14
    import marks13
    book = op.load(s.BOOK)
    if book["duplicates"] != 30 or not book["rows"].keys() <= files.keys():
        raise ValueError("deduplication")
    vp = s.io.read(op.VP/"out/REAL_pred.json",
                   "a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519")["files"]
    private.mkdir()
    store = report15.Archive(366)
    done = {}
    for k, prior, y, meta, d0, _ in op.cases(book):
        rec = book["rows"][k]
        if k in done or rec["blind"] != roster[k] or rec["clean"] == bool(y.any()):
            raise ValueError("panel identity")
        x = op.blind(book, k)
        curves = op.curves(book, k)
        new = op.array(pred/(k+".npz"), files[k]["pred"])
        if tuple(new) != s.r.NEW or not np.array_equal(x["d"], curves["M2"]):
            raise ValueError("baseline or candidate mismatch")
        curves.update(new)
        if not np.array_equal(x["boxes"], np.asarray(meta["boxes"]).reshape(-1, 2)):
            raise ValueError("box alignment")
        if not rec["clean"]:
            windows, status = marks13.old_windows(rec["key"], x, d0, vp)
            if status != "ok" or [list(w) for w in windows] != rec["windows"]:
                raise ValueError("D0 window alignment")
        proposal = s.io.read(pred/(k+".json"), files[k]["meta"])
        rows = score(y, curves, d0, proposal["safe_weight"], original=x["boxes"])
        check_base(rows["Bi/0.1/M2/M2"], prior)
        if not done:
            # Independently rerun the complete prototype on one case before continuing.
            expected = s.alarms(y, curves, score14.alarm13.Truth(y, d0), score14.alarm13, score14.threshold)
            if len(expected) != len(ARMS)*20 or any(
                    rows[key][field] != v for key, d in expected.items() for field, v in d.items()):
                raise ValueError("prototype comparison")
        store.append(rows, dict(clean=rec["clean"], source=rec["source"], pilot=rec.get("pilot"),
                                outside=rec.get("outside"), duplicate_scale=proposal["duplicate_scale"]))
        done[k] = save_case(private/(k+".json"), pin, rows)
        if len(done) % 50 == 0:
            print("SCORED", len(done), flush=True)
    if done.keys() != book["rows"].keys():
        raise ValueError("incomplete alarm panel")
    panels, _ = report15.groups(store)
    if {k: len(v) for k, v in panels.items()} != verify_alarm.PANELS:
        raise ValueError("panel size")
    s.io.check(pred/"sealed.json", pin)
    if signature != {f.name: s.io.sha(f) for f in HERE.glob("*.py")}:
        raise ValueError("scorer changed")
    s.io.save(HERE/"private_alarm_receipt.json", dict(pin=pin, code=signature, files=done))
    print("PRIVATE_ROWS", len(done), flush=True)
    public.mkdir()
    report15.publish(public, store)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report15.cost(public, store, elapsed=time.perf_counter()-started, cpu=time.process_time()-cpu,
                  peak_mib=peak/(1024**2 if sys.platform == "darwin" else 1024))
    verify_alarm.verify(public)
    print("ALARM VERIFIED", len(list(public.glob("*.csv"))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pin")
    ap.add_argument("--authorized", action="store_true", required=True)
    args = ap.parse_args()
    try:
        run(args.pin, args.authorized)
    except Exception as error:
        # Host-only trace, with no private file names or data sent to stdout.
        if Path.cwd() == ROOT/"night14":
            os.umask(0o077)
            with (HERE/f"private_failure_{time.time_ns()}.log").open("x") as f:
                traceback.print_exc(file=f)
        print("ALARM STOP", type(error).__name__, flush=True)
        raise SystemExit(1)
