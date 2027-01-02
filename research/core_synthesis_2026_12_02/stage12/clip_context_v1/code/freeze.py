"""Write public/freeze.json before the CONFIRM split exists (README step 2, EVALUATION §1.3).

python -B freeze.py            (run once; refuses to overwrite)

Records the locked design (plan 05350217 + pre-confirmation revision v1.1 of the M gate), code and
weight digests, pinned sources, environment, seeds, synthetic DEV receipts, U roster/input digests,
scorer digests, stop rules and the data already exposed. Paths are written as env-var names only.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

W = Path(os.environ["WORK"])
OUT = W / "public" / "freeze.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_rel(p, var):
    return "$" + var + "/" + str(Path(p).relative_to(os.environ[var]))


def main():
    if OUT.exists():
        sys.exit("freeze.json already exists; refusing to overwrite")
    if (W / "inputs" / "synth" / "confirm").exists() or (W / "private" / "synth" / "confirm").exists():
        sys.exit("CONFIRM already exists; freeze must precede it")
    plan = Path(os.environ["PLAN"])
    protocol = json.loads((plan / "protocol.json").read_text())
    code = {p.name: sha(p) for p in sorted((W / "code").iterdir()) if p.is_file()}
    tsb = Path(os.environ["TSB_SRC"])
    import torch, numpy, open_clip, pandas, scipy  # noqa: E401
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    dev_gen = W / "private" / "synth" / "dev" / "generator.json"
    prev = Path(os.environ["U_PREV"])
    prev_freeze = json.loads((prev / "private" / "freeze.json").read_text())
    import csv
    roster = list(csv.DictReader(open(prev / "public" / "tsb_u_detector_v1" / "roster.csv", encoding="utf-8")))
    excl71 = sorted(r["key"] for r in roster if r["overlap"] == "1")
    assert len(roster) == 350 and len(excl71) == 71 == prev_freeze["overlap"]["frozen_list"]
    rec = {
        "id": "clip-context-v1",
        "design_version": "v1.1",
        "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage": "locked before CONFIRM generation; CONFIRM and U not yet produced",
        "plan": {"commit": "053502173b7e92c0ac4344900319b5627afefac1", "protocol_sha256": sha(plan / "protocol.json"),
                 "files_sha256": {p.name: sha(p) for p in sorted(plan.iterdir()) if p.is_file()}},
        "amendments_before_confirm": [
            {"id": "v1.1-M-gate",
             "what": "SYNTH §1 M gate: 'accuracy_C > accuracy_G' and 'accuracy_C > accuracy_S' replaced by standardised-margin comparisons; 'accuracy_C > 0.5' kept; D, U and all other rules unchanged.",
             "definition": "For method m in {ctx_center, ctx_flank, ctx_swap}: s_m = median over all M query rows of the split of z_m(normal bank) (pre-mix new branch); std_delta_m = (z_m(anomalous) - z_m(normal)) / s_m; aggregate as v1 accuracy (within base: equal over 2 backgrounds x 2 widths per direction; then equal over bases). Pass per direction (extra and missing both): acc_C > 0.5, mean(std_delta_C - std_delta_G) > 0, mean(std_delta_C - std_delta_S) > 0. Paired 95% intervals (base within family, PCG64 6122103, 10,000 draws), drop-one-family, per-family/width and the v1 accuracy verdict are reported but not gating.",
             "why": "On DEV (root 6122101) the accuracy comparisons were saturated: acc C = G = N0 = 100% in both directions (S 86-93%), so C>G could only fail by a tie. Seen on DEV before any CONFIRM data existed; plan README step 2 allows versioned design changes before the first confirmation.",
             "approved_by": "user, 2026-12-22, before CONFIRM generation",
             "pr_comment": "https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7918910388"},
            {"id": "inputs-location", "what": "Synthetic input arrays live in $WORK/inputs/synth/<split>/ instead of public/ so raw waveforms are never packed. Path-only change; DEV files moved byte-identical."},
        ],
        "implementation_decisions": "code/DECISIONS.md (sha256 in code_sha256)",
        "code_sha256": code,
        "pinned_sources": {"tri_driver": "4841f6ead653b90b6573fee5dd7906f076c95838",
                           "nf_driver": "edfcc62793975e5aac13017b3f2fb9ee16e8c808",
                           "tsb_ad": "2d7471eb05d94061bdb5ffbbc38741201124e9e9",
                           "tsb_eva_csv_sha256": sha(tsb / "Datasets" / "File_List" / "TSB-AD-U-Eva.csv")},
        "encoder": {"model": "ViT-B-16-plus-240", "weights_sha256": sha(os.environ["VIT_MODEL"]),
                    "expected": protocol["encoder"]["weights_sha256"]},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
                        "open_clip": open_clip.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
                        "gpu_driver": gpu, "machine": platform.machine()},
        "seeds": {"synth_dev_root": 6122101, "synth_confirm_root": 6122102, "synth_bootstrap": 6122103,
                  "u_bootstrap": 4218402},
        "synth": {"dev_generator_json_sha256": sha(dev_gen),
                  "dev_manifest_sha256": sha(W / "private" / "synth" / "dev" / "manifest.csv"),
                  "dev_keys_D_sha256": sha(W / "inputs" / "synth" / "dev" / "keys_D.txt"),
                  "dev_keys_M_sha256": sha(W / "inputs" / "synth" / "dev" / "keys_M.txt"),
                  "dev_pred_seal_sha256": sha(W / "private" / "pred" / "dev" / "SEAL.json"),
                  "confirm_generator": "code/make_synth.py (sha256 in code_sha256), run once after this file with --split confirm"},
        "u": {"roster": "Datasets/File_List/TSB-AD-U-Eva.csv", "keys": "u0001..u0350 in roster order",
              "prev_inputs_csv_sha256": sha(prev / "private" / "inputs.csv"),
              "prev_freeze_sha256": sha(prev / "private" / "freeze.json"),
              "U279_exclude_count": len(excl71),
              "U279_exclude_source": "previous public roster.csv overlap == 1 (count checked against previous freeze.json)",
              "U279_exclude_keys_sha256": hashlib.sha256("\n".join(excl71).encode()).hexdigest(),
              "run_if": "CONFIRM valid and M (v1.1) and D pass", "rounds": 1},
        "scorer": {"tsb_score_ctx.py": code.get("tsb_score_ctx.py"), "tsb_protocol_ctx.json": code.get("tsb_protocol_ctx.json"),
                   "diff_vs_old": code.get("tsb_ctx.diff"),
                   "old_tsb_score.py": sha(Path(os.environ["TSB_SPEC"]) / "tsb_score.py")},
        "decision_rules": {"primary": protocol["primary"], "decision": protocol["decision"],
                           "synth_sequence_pass_all": protocol["synth"]["sequence"]["pass_all"],
                           "M_gate": "v1.1 (see amendments_before_confirm)"},
        "exposed_before_lock": [
            "TSB-AD-U Eva 350: exposed in earlier rounds (s12-tsb-u-detector-v1-8ba1cea: per-file official scores, N0 history, per-dataset results) and in the leaderboard survey 5d54f095.",
            "Synthetic DEV (root 6122101): generated, predicted and scored with all four methods (D: C Bi vs N0 Bi passed the D rules; M: v1 accuracy saturated). Used for debugging and for the v1.1 decision only.",
            "Synthetic CONFIRM (root 6122102): generated twice inside the generator unit test in a mode-700 temp dir for structure/determinism assertions only; no values, counts or digests were printed or kept; deleted at test end. Not predicted, not scored.",
            "U inputs x for 5 keys (u0007, u0030, u0153, u0178, u0311) were encoded for the N0 bit-exact replay test against the previous round's stored scores; no labels read.",
            "No U truth has been read in this round.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    os.chmod(OUT, 0o444)
    (W / "private" / "freeze.sha256").write_text(sha(OUT) + "  public/freeze.json\n")
    print(rec["written_utc"], sha(OUT))


if __name__ == "__main__":
    main()
