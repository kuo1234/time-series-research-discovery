"""S0a: semantic audit of the official CvLoss `fcv` loss (Issue #3). No training.
- Fetches the two official exp files + run.py at the pinned commit into cache/ (git-ignored).
- Extracts the `fcv` branch text verbatim and executes it UNMODIFIED on small known tensors.
- Tests: pair-sampling distribution / unique coverage vs closed form; zero-valid-edge cases;
  MC expectation vs exact complete-graph loss; channel-relabeling invariance; TSLib vs TimeFilter.
Writes results/s0a_audit.json.
"""
import json
import math
import os
import re
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / "config.json"))
SHA = CFG["official_code"]["commit"]
CACHE, RES = ROOT / "cache", ROOT / "results"
PATHS = {"TSLib": "Time-Series-Library/exp/exp_long_term_forecasting.py",
         "TimeFilter": "TimeFilter/exp/exp_long_term_forecasting.py"}
RUNPY = {"TSLib": "Time-Series-Library/run.py", "TimeFilter": "TimeFilter/run.py"}


def fetch(p):
    out = CACHE / p.replace("/", "__")
    if not out.exists():
        url = f"https://raw.githubusercontent.com/Day333/CvLoss/{SHA}/{p}"
        r = requests.get(url, timeout=60)
        if r.status_code != 200:  # fall back to the API (needs token in env if private-rate-limited)
            hdr = {"Accept": "application/vnd.github.raw"}
            if os.environ.get("GITHUB_TOKEN"):
                hdr["Authorization"] = "Bearer " + os.environ["GITHUB_TOKEN"]
            r = requests.get(f"https://api.github.com/repos/Day333/CvLoss/contents/{p}?ref={SHA}", headers=hdr, timeout=60)
        r.raise_for_status(); out.write_text(r.text)
    return out.read_text()


def extract_fcv(src):
    lines = src.splitlines()
    s = next(i for i, l in enumerate(lines) if 'self.args.add_loss == "fcv"' in l)
    e = next(i for i in range(s + 1, len(lines)) if 'if self.args.add_loss == "None"' in lines[i])
    body = textwrap.dedent("\n".join(lines[s + 1:e]))
    combo = textwrap.dedent("\n".join(lines[e:e + 4]))
    return body, combo


def run_official(body, outputs, batch_y, args):
    B, T, D = outputs.shape
    ns = {"torch": torch, "outputs": outputs, "batch_y": batch_y, "self": SimpleNamespace(args=args),
          "B": B, "T": T, "D": D, "device": outputs.device}
    exec(compile(body, "<official_fcv>", "exec"), ns)
    la = ns["loss_add"]
    nvalid = int(ns.get("num_valid_pairs", len(ns["idx_i"])))
    return float(la), ns["idx_i"].numpy(), ns["idx_j"].numpy(), nvalid, int(ns["N"]), int(ns["L"])


def exact_complete_graph(outputs, batch_y, P):
    """uniform mean over eligible unordered node pairs (all cross-variable pairs, any patch offsets)."""
    B, T, D = outputs.shape
    pl = T // P
    e = (outputs - batch_y).numpy().reshape(B, P, pl, D)  # residual patches
    nodes = e.transpose(0, 1, 3, 2).reshape(B, P * D, pl)  # node n = p*D + d (official ordering)
    N = P * D
    tot, cnt = 0.0, 0
    for a in range(N):
        for b in range(a + 1, N):
            if a % D == b % D:  # same variable (different patch) -> excluded
                continue
            tot += np.abs(nodes[:, a] - nodes[:, b]).sum(); cnt += 1
    return (tot / (B * cnt * pl) if cnt else 0.0), cnt


def coverage_closed_form(N, D, P):
    Q = N * (N - 1) // 2
    elig = N * (N - 1) // 2 - D * P * (P - 1) // 2
    p1 = 1.0 / N ** 2  # a given unordered pair appears as (i<j) with prob 1/N^2 per draw
    return {"N": N, "draws_Q": Q, "eligible_pairs": elig,
            "expected_unique_coverage": 1 - (1 - p1) ** Q,
            "expected_valid_draws": Q * elig / N ** 2,
            "expected_duplicate_valid_draws": Q * elig / N ** 2 - elig * (1 - (1 - p1) ** Q),
            "prob_zero_valid": (1 - elig / N ** 2) ** Q if elig > 0 else 1.0,
            "large_N_limit": 1 - math.exp(-0.5)}


def main():
    t0 = time.time()
    torch.manual_seed(CFG["S0a"]["seed"]); rng = np.random.default_rng(CFG["S0a"]["seed"])
    srcs = {k: fetch(v) for k, v in PATHS.items()}
    runs = {k: fetch(v) for k, v in RUNPY.items()}
    out = {"commit": SHA, "paths": {}}
    bodies = {}
    for k, s in srcs.items():
        body, combo = extract_fcv(s)
        bodies[k] = body
        rd = {a: re.search(rf"--{a}', type=\w+, default=([^,]+)", runs[k]).group(1)
              for a in ["add_loss", "num_pairs", "loss_patchlen", "alpha_add_loss", "beta_add_loss"]}
        out["paths"][k] = {
            "file": PATHS[k], "fcv_block_lines": len(body.splitlines()),
            "patch_len_rule": "patch_len = pred_len // loss_patchlen" if "pred_len // self.args.loss_patchlen" in body else "other",
            "honours_args_num_pairs": "self.args.num_pairs" in body,
            "chunk_size": int(re.search(r"chunk_size = (\d+)", body).group(1)),
            "normalisation": "sum|diff| / (B * num_valid_pairs * L)" if "(B * num_valid_pairs * L)" in body else "other",
            "combination": " ".join(combo.split()),
            "run_py_defaults": rd,
            "scaled_space": "loss on model outputs vs batch_y after dataset StandardScaler (no inverse transform before loss)",
        }
    # T1/T2: sampling distribution & coverage (official index-generation code path, executed)
    T1 = []
    args = SimpleNamespace(pred_len=None, loss_patchlen=None, num_pairs="max")
    for D, P in CFG["S0a"]["configs_DxP"]:
        T_ = P * 2  # patch_len 2
        args.pred_len, args.loss_patchlen = T_, P
        cf = coverage_closed_form(P * D, D, P)
        reps = 200 if P * D > 100 else 1000
        cov, nval, zero = [], [], 0
        for _ in range(reps):
            o = torch.zeros(1, T_, D); y = torch.zeros(1, T_, D)
            _, ii, jj, nv, N, L = run_official(bodies["TimeFilter"], o, y, args)
            if nv == 0:
                zero += 1
            pairs = set(zip(ii.tolist(), jj.tolist()))
            cov.append(len(pairs) / cf["eligible_pairs"] if cf["eligible_pairs"] else 0.0); nval.append(nv)
            assert all(a < b and not (a % D == b % D) for a, b in pairs)
        T1.append({"D": D, "P": P, **cf, "mc_reps": reps, "mc_unique_coverage": float(np.mean(cov)),
                   "mc_valid_draws": float(np.mean(nval)), "mc_zero_valid_frac": zero / reps})
    out["T1_coverage"] = T1
    # T3: MC expectation == exact complete-graph loss; T4: relabeling invariance
    T3 = []
    for D, P in [[3, 4], [7, 6], [11, 16]]:
        T_ = P * 6
        args.pred_len, args.loss_patchlen = T_, P
        g = torch.Generator().manual_seed(1)
        y = torch.randn(4, T_, D, generator=g)
        o = y + torch.randn(4, T_, D, generator=g) * torch.linspace(0.2, 1.5, D)  # heterogeneous residuals
        # plant a lagged driver: residual of var1 = residual of var0 shifted by 6 steps
        r = (o - y).clone(); r[:, 6:, 1] = r[:, :-6, 0]; o = y + r
        ex, cnt = exact_complete_graph(o, y, P)
        R = CFG["S0a"]["monte_carlo_draws_small"] if P * D <= 50 else 600
        vals = np.array([run_official(bodies["TimeFilter"], o, y, args)[0] for _ in range(R)])
        perm = torch.tensor(rng.permutation(D))
        exp_ = exact_complete_graph(o[:, :, perm], y[:, :, perm], P)[0]
        valsp = np.array([run_official(bodies["TimeFilter"], o[:, :, perm], y[:, :, perm], args)[0] for _ in range(R)])
        se, sep = vals.std(ddof=1) / np.sqrt(R), valsp.std(ddof=1) / np.sqrt(R)
        T3.append({"D": D, "P": P, "eligible": cnt, "exact": ex, "mc_mean": float(vals.mean()), "mc_se": float(se),
                   "single_draw_cv": float(vals.std() / vals.mean()),
                   "expectation_ok": abs(vals.mean() - ex) <= 4 * se,
                   "exact_after_relabel": exp_, "relabel_exact_equal": bool(np.isclose(ex, exp_, rtol=1e-6)),
                   "mc_mean_after_relabel": float(valsp.mean()),
                   "relabel_mc_ok": abs(valsp.mean() - vals.mean()) <= 4 * np.hypot(se, sep)})
    out["T3_T4_expectation_and_relabeling"] = T3
    # T4b: uniform weight per eligible pair => planted lagged pair gets the same weight as any other pair
    out["T4b_pair_weights"] = "every eligible unordered pair has selection probability 1/N^2 per draw (independent of data, channel identity or lag); hence the expected loss is the unweighted mean over eligible pairs and is invariant to channel relabeling"
    # T5: the two paths give identical loss for identical RNG state
    T5 = []
    for D, P in [[7, 6], [11, 16]]:
        T_ = P * 6; args.pred_len, args.loss_patchlen = T_, P
        g = torch.Generator().manual_seed(2); y = torch.randn(3, T_, D, generator=g); o = y + torch.randn(3, T_, D, generator=g)
        torch.manual_seed(7); a = run_official(bodies["TSLib"], o, y, args)[0]
        torch.manual_seed(7); b = run_official(bodies["TimeFilter"], o, y, args)[0]
        T5.append({"D": D, "P": P, "TSLib": a, "TimeFilter": b, "equal": bool(np.isclose(a, b, rtol=1e-6))})
    out["T5_paths_equal_same_seed"] = T5
    # T6: loss_patchlen semantics / failure cases
    T6 = []
    for pred_len, lp in [(96, 16), (96, 6), (96, 3), (96, 5), (192, 16), (336, 16), (720, 16)]:
        pl = pred_len // lp
        T6.append({"pred_len": pred_len, "loss_patchlen_arg": lp, "patch_len": pl, "P": pred_len // pl if pl else None,
                   "raises_ValueError": (pred_len - pl) % pl != 0 if pl else True})
    out["T6_loss_patchlen_semantics"] = T6
    ok = all(r["expectation_ok"] and r["relabel_exact_equal"] and r["relabel_mc_ok"] for r in T3) and all(r["equal"] for r in T5)
    out["status"] = "PASS" if ok else "S0_IMPLEMENTATION_BLOCKED"
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(RES / "s0a_audit.json", "w"), indent=2, default=float)
    print("S0a:", out["status"])
    for r in T1:
        print(f"D={r['D']:>2} P={r['P']:>2} N={r['N']:>4} cov_cf={r['expected_unique_coverage']:.4f} cov_mc={r['mc_unique_coverage']:.4f} "
              f"valid_cf={r['expected_valid_draws']:.1f} valid_mc={r['mc_valid_draws']:.1f} p0={r['prob_zero_valid']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
