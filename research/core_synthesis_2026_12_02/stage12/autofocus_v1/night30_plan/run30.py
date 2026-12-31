"""Single-file blind reference. Private NPZ only. No renderer, labels or evaluation."""
from pathlib import Path
import argparse
import numpy as np
from visual30 import check, paint, pools, seats, SLOTS, stretches, supported, flanks
from rank30 import rerank, exchange, LISTS
from zoom30 import choose

KEYS = {"PIPE": "e q60 u f60 f240 f960 wide_rx w_rx lock parent",
        "E": "n starts0 starts1 e4_0 e8_0 e12_0 e4_1 e8_1 e12_1",
        "F": "n width starts0 starts1 cols0 cols1",
        "D": "e q60 u", "L": "e f240 f60 f960", "L240": "e f240",
        "RD": "base lock d", "RL": "base lock l f240",
        "RDL": "base lock d l f240", "PAY": "base lock parent d l",
        "Z": "base pool center scores"}


def integer(a):
    check(a.shape == () and a.dtype.kind in "iu", "integer scalar")
    return int(a)


def run(task, data):
    check(set(data) == set(KEYS[task].split()), "key whitelist")
    z = {}
    if task == "PIPE":
        # Convenience adapter for the primary arms, without labels or old hits.
        dd = run("D", {k: data[k] for k in KEYS["D"].split()})
        ll = run("L", {k: data[k] for k in KEYS["L"].split()})
        z.update({k: dd[k] for k in ("SPLIT", "MEAN", "SPLIT_VETO")})
        z.update(ll)
        inputs = dict(base=data["wide_rx"], lock=data["lock"], d=dd["SPLIT"],
                      l=ll["MAIN"], f240=data["f240"])
        for mode in ("RD", "RL", "RDL"):
            out = run(mode, {k: inputs[k] for k in KEYS[mode].split()})
            name = "R_" + mode[1:]
            z.update({name if k == "fixed" else name+"_"+k: v for k, v in out.items()})
        paid = run("PAY", dict(base=data["w_rx"], lock=data["lock"], parent=data["parent"],
                               d=dd["SPLIT"], l=ll["MAIN"]))
        z.update({"pay_"+k: v for k, v in paid.items()})
    elif task in ("E", "F"):
        n = integer(data["n"])
        def view(w, p, name):
            return paint(n, w, p, data[f"starts{p}"], data[f"{name}{p}"], task)
        if task == "E":
            z["e"] = np.array([[view(240, p, f"e{k}_") for p in (0, 1)] for k in (4, 8, 12)])
        else:
            w = integer(data["width"])
            z[f"f{w}"] = np.stack([view(w, p, "cols") for p in (0, 1)])
    elif task == "D":
        for suffix, reader, veto in (("", "u", False), ("_CENTER", "center", False),
                                     ("_VETO", "u", True)):
            banks = pools(**data, reader=reader, veto=veto)
            for k, b in banks.items():
                z[f"bank_{k}{suffix}"] = np.asarray(b, dtype=np.int64).reshape(-1, 4)
            for key, layout in SLOTS.items():
                key += suffix
                z[key], z[key+"_skips"] = seats(banks, layout)
    elif task in ("L", "L240"):
        extra = [data[k] for k in ("f60", "f960")] if task == "L" else []
        z["rows"] = stretches(data["e"], data["f240"], *extra)
        for arm in ("MAIN", "FREQ", "EDGES", "CROSS", "LOW", "BOTH"):
            if task == "L240" and arm not in ("FREQ", "EDGES", "LOW"):
                continue
            z[arm] = supported(z["rows"], arm)
        if task == "L":
            z["MAIN_FLANK"] = flanks(z["MAIN"], data["f240"])
    elif task.startswith("R"):
        x = data["base"]
        d = data.get("d", np.empty((0, 4), np.int64))
        l = data.get("l", np.empty((0, 2), np.int64))
        f = data["f240"] if "f240" in data else np.full((2, len(x)), np.nan)
        for name in ("fixed", "shadow"):
            z[name], log = rerank(x, data["lock"], d, l, f, freeze=name == "fixed")
            z.update({name+"_"+k: v for k, v in log.items()})
    elif task == "PAY":
        for which in LISTS:
            z[which], (t, s, reason) = exchange(**data, which=which)
            z[which+"_deal"] = np.array([t, s], np.int64)
            z[which+"_reason"] = ("paid", "no_donor", "no_entry", "run_increase").index(reason)
    elif task == "Z":
        for arm, values in choose(data["base"], data["pool"], integer(data["center"]),
                                  data["scores"]).items():
            z.update({arm+"_"+k: v for k, v in values.items()})
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog=str(KEYS))
    p.add_argument("task", choices=KEYS)
    p.add_argument("private_input", type=Path)
    p.add_argument("new_private_output", type=Path)
    args = p.parse_args()
    with np.load(args.private_input, allow_pickle=False) as f:
        check(len(f.files) == len(set(f.files)) and set(f.files) == set(KEYS[args.task].split()),
              "unexpected/duplicate private key")
        result = run(args.task, {k: f[k] for k in f.files})
    with args.new_private_output.open("xb") as stream:
        np.savez(stream, **result)


if __name__ == "__main__":
    main()
