"""Run the frozen A1 grid. Usage:
  python src/run_grid.py --candi-root <CANDI> --runs <RUNS_DIR> --jobs 5
  python src/run_grid.py --one '<json task>' ...   (internal)
Phase 1: OFFICIAL (policy=fpm) for every (machine, alpha, seed); unmodified official run
         for seed 0 of each condition (V2); permuted-label official run (V4).
Phase 2: arms that replay the phase-1 OFFICIAL ledger of the same (machine, alpha, seed).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def tasks(cfg):
    p1, p2 = [], []
    for m in cfg["cases"]:
        for a in cfg["alphas"]:
            for s in cfg["seeds"]:
                p1.append({"kind": "instr", "arm": "OFFICIAL", "m": m, "a": a, "s": s, "policy": "fpm"})
                p2 += [
                    {"kind": "instr", "arm": "ORACLE_CLEAN_REPLAY", "m": m, "a": a, "s": s, "policy": "replay", "drop": "oracle"},
                    {"kind": "instr", "arm": "PLACEBO_DROP_REPLAY", "m": m, "a": a, "s": s, "policy": "replay", "drop": "placebo",
                     "rng": 10000 + 100 * s + 2},
                    {"kind": "instr", "arm": "RANDOM_CM", "m": m, "a": a, "s": s, "policy": "random_cm", "rng": 10000 + 100 * s + 1},
                    {"kind": "instr", "arm": "SCORE_CM", "m": m, "a": a, "s": s, "policy": "score_cm"},
                    {"kind": "instr", "arm": "ORACLE_ENDO", "m": m, "a": a, "s": s, "policy": "fpm_oracle_endo", "drop": "oracle"},
                ]
                if s == 0:
                    p1.append({"kind": "official", "arm": "UNMODIFIED", "m": m, "a": a, "s": s})
                    p2.append({"kind": "instr", "arm": "REPLAY_ALL", "m": m, "a": a, "s": s, "policy": "replay"})
    p1.append({"kind": "official", "arm": "UNMODIFIED_PERMUTED", "m": "SMD_2-1", "a": "5.0", "s": 0, "perm": 777})
    return p1, p2


def outdir(runs, t):
    return os.path.join(runs, f"{t['m']}_a{t['a']}_s{t['s']}", t["arm"])


def run_one(t, candi_root, runs):
    import harness as H
    od = outdir(runs, t)
    if os.path.exists(os.path.join(od, "DONE")):
        return
    os.makedirs(od, exist_ok=True)
    if t["kind"] == "official":
        res, rd = H.run_official_unmodified(candi_root, t["m"], t["a"], t["s"], od, permute_labels_seed=t.get("perm"))
    else:
        ref = None
        if t["policy"] in ("replay", "random_cm", "score_cm"):
            ref = H.ref_from_ledger(os.path.join(outdir(runs, dict(t, arm="OFFICIAL")), "ledger.npz"))
        H.run_instrumented(candi_root, t["m"], t["a"], t["s"], od, t["policy"], ref=ref,
                           drop_mode=t.get("drop"), rng_seed=t.get("rng", 0),
                           need_labels=t.get("drop") is not None)
    json.dump(t, open(os.path.join(od, "task.json"), "w"))
    open(os.path.join(od, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def run_phase(ts, args):
    pending = list(ts)
    procs = []
    log = open(os.path.join(args.runs, "grid.log"), "a")
    while pending or procs:
        while pending and len(procs) < args.jobs:
            t = pending.pop(0)
            if os.path.exists(os.path.join(outdir(args.runs, t), "DONE")):
                continue
            os.makedirs(outdir(args.runs, t), exist_ok=True)
            lf = open(os.path.join(outdir(args.runs, t), "stdout.log"), "w")
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--one", json.dumps(t),
                                  "--candi-root", args.candi_root, "--runs", args.runs],
                                 stdout=lf, stderr=subprocess.STDOUT)
            procs.append((p, t, time.time()))
            log.write(f"{time.strftime('%H:%M:%S')} start {t['m']} a{t['a']} s{t['s']} {t['arm']}\n"); log.flush()
        time.sleep(5)
        still = []
        for p, t, t0 in procs:
            if p.poll() is None:
                still.append((p, t, t0))
            else:
                log.write(f"{time.strftime('%H:%M:%S')} end rc={p.returncode} {time.time()-t0:.0f}s {t['m']} a{t['a']} s{t['s']} {t['arm']}\n"); log.flush()
        procs = still


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candi-root", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--one", default=None)
    ap.add_argument("--phase", default="all", choices=["1", "2", "all"])
    args = ap.parse_args()
    args.candi_root = os.path.abspath(args.candi_root)
    args.runs = os.path.abspath(args.runs)
    if args.one:
        run_one(json.loads(args.one), args.candi_root, args.runs)
        sys.exit(0)
    cfg = json.load(open(os.path.join(HERE, "..", "config.json")))
    os.makedirs(args.runs, exist_ok=True)
    p1, p2 = tasks(cfg)
    # longest jobs first (SMD_2-1 uses STEPS=5)
    key = lambda t: (0 if t["m"] == "SMD_2-1" else 1)
    if args.phase in ("1", "all"):
        run_phase(sorted(p1, key=key), args)
    if args.phase in ("2", "all"):
        run_phase(sorted(p2, key=key), args)
