"""Registration before any formal prediction (RUN.md G1).

python nf_register.py SMOKE_WORK        # writes $NF_WORK/registration/registration.json
Binds plan, implementation, protocol, code, split, isolation, frozen registry (all
models and seeds), NF_QUIET calibration, the frozen V2 identity, the formal batch
rosters (inputs only, never truth), the arms, R_NF status and the SMOKE_NF result.
Refuses to overwrite an existing registration or to run after any formal prediction.
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

import legacy
import nf
import nf_cohorts
import nf_seal
import nf_v2
import registry


def roster_digest(batch):
    """Same formula as nf_layers.py cfg['manifest_sha256'] (formal mode)."""
    metas = {m["key"]: m for m, _ in nf_cohorts.inputs(batch)}
    assert len(metas) == nf_cohorts.EXPECTED[batch]
    d = pd.DataFrame([metas[k] for k in sorted(metas)])
    return dict(seed=nf_cohorts.SEEDS[batch], series=len(d),
                manifest_sha256=nf.sha(json.dumps([metas[k] for k in sorted(metas)], sort_keys=True).encode()),
                T=d["T"].value_counts().sort_index().to_dict(), sources=d.source.value_counts().sort_index().to_dict(),
                groups=int(d.group.nunique()), pairs=int((d.pair != "").sum() // 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("smoke_work", type=Path)
    a = ap.parse_args()
    W = legacy.work()
    out = W / "registration" / "registration.json"
    if out.exists():
        raise FileExistsError("already registered")
    for b in nf.TEST:
        if (W / "pred" / b).exists():
            raise PermissionError(f"formal batch {b} already has a prediction directory")
    sw = a.smoke_work
    smoke_seal = sw / "pred" / nf.SMOKE / "seal.json"
    sv = json.loads((sw / "verified" / f"{nf.SMOKE}.json").read_text())
    sap = json.loads((sw / "verified" / "all_pass.json").read_text())
    scored = sw / "scored" / nf.SMOKE / "per_series.csv.gz"
    smoke = dict(seal_sha256=nf.digest(smoke_seal), verify_status=sv["status"], verify_errors=sv["n_errors"],
                 all_pass_utc=sap["all_pass_utc"], scored=scored.exists(),
                 series=sv["series"], note="flow check only; SMOKE_NF never enters any result table")
    if smoke["verify_status"] != "PASS" or not smoke["scored"]:
        raise SystemExit("SMOKE_NF did not pass")
    reg = registry.load()
    cal = pd.read_csv(registry.cal_path(), dtype=str, keep_default_na=False)
    iso = json.loads((W / "cpu" / "isolation.json").read_text())
    rec = dict(
        plan_sha=nf.PLAN_SHA, impl_sha=os.environ["NF_IMPL"], protocol_sha256=nf.digest(nf.PROTOCOL),
        code=nf_seal.code_hashes(), env=nf.env_info(),
        split_manifest_sha256=nf.digest(W / "cpu" / "split_manifest.csv.gz"),
        isolation_sha256=nf.digest(W / "cpu" / "isolation.json"), isolation_gates=iso.get("gates"),
        archive_manifest_sha256=nf.digest(W / "cpu" / "archive_manifest.csv"),
        roles={k: list(v) for k, v in nf.ROLES.items()},
        registry_sha256=registry.sha(),
        models=[dict(model=r["model"], seed=r["seed"], purpose=r["purpose"], selected_epoch=r["selected_epoch"],
                     weights_sha256=r["weights_sha256"]) for r in reg],
        calibration_sha256=registry.calibration_sha(),
        calibration_cells=cal.groupby(["rho", "status"]).size().rename("cells").reset_index().to_dict("records"),
        primary=dict(model="N6", seed=nf.PRIMARY_SEED, direction="Bi", metric="author F1-max",
                     references=["N0_Bi", "V2_Bi"], beats_both="both references must pass"),
        arms=dict(training_free=list(nf.FREE), v2=list(nf_v2.ARMS) + [nf_v2.QUIET_ARM],
                  learned=sorted(f"{r['model']}/{r['seed']}" for r in reg)),
        v2=dict(status="FROZEN_PUBLISHED", impl_sha=nf_v2.V2_SHA, files=nf_v2.files(),
                calibration_sha256=nf_v2.V2_CAL_SHA, release=nf_v2.V2_RELEASE, cpu_zip_sha256=nf_v2.V2_CPU_ZIP_SHA,
                equivalence=json.loads((W / "cpu" / "v2_replay.json").read_text())["equivalence"]),
        batches={b: roster_digest(b) for b in nf.TEST},
        r_nf=dict(status="NOT_RUN", reason="no approved unseen real source list; prior real batches are DEV only"),
        not_run=["tri-v2 formal batches S7-S9, CLOSE2, Q3, SMOKE2 (tri-v2 track)", "EDB, PSM, CONFIRM (never touched)"],
        smoke=smoke, registration_utc=nf.utc())
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(rec, indent=1, sort_keys=True).encode() + b"\n"
    nf.atomic(out, data)
    nf.atomic(out.with_name("registration.json.sha256"), f"{nf.sha(data)}  registration.json\n".encode())
    print("REGISTERED", rec["registration_utc"], nf.sha(data), flush=True)


if __name__ == "__main__":
    main()
