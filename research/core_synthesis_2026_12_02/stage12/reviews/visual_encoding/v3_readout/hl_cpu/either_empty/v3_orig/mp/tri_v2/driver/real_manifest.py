"""Preflight without annotations. Store only aggregate counts and R_NEW status."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
from itertools import product
from importlib.metadata import version

import pandas as pd

import cohorts as c
import real
import scores


def check(root, impl_sha=None, calibration=None, smoke=False):
    import calibrate
    if impl_sha and not re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", impl_sha):
        raise ValueError("Expected full implementation SHA")
    root.mkdir(parents=True, exist_ok=True)
    status = root / "R_NEW"
    status.mkdir(exist_ok=True)
    with (status / "status.json").open("xb") as f:
        f.write(scores.dump(real.status()))
    seen = {"key": {}, "input_sha256": {}, "seed": {}}
    report = dict(utc=datetime.now(timezone.utc).isoformat(), batches={}, collisions=[])
    batches = [("ad", c.old.old, b) for b in ("OLD", "SMOKE", *c.old.LEGACY)]
    batches.extend(("tri-v1", c.old, b) for b in ("SMOKE", *c.old.FORMAL))
    batches.extend(("tri-v2", c, b) for b in c.PLAN["seeds"])
    roster = {}
    with (root / "isolation.json").open("xb") as f:
        for prefix, module, b in batches:
            name = f"{prefix}/{b}"
            seed = module.SEEDS[b]
            counts = report["batches"][name] = dict(seed=seed, n=0)

            def register(field, value):
                prior = seen[field].get(value)
                if prior is None:
                    seen[field][value] = name
                    return
                if prior == name == "ad/R_P11" and field == "input_sha256":
                    return  # The delegated loader validates the four registered pairs.
                report["collisions"].append(dict(field=field, prior=prior, batch=name))
                f.write(scores.dump(report))
                raise ValueError("Collision; stop and re-register")

            if seed is not None:
                register("seed", seed)
            rows = []
            for m, _ in module.inputs(b):
                if module is c:
                    rows.append(dict(m, status="pending"))
                counts["n"] += 1
                for field in ("key", "input_sha256"):
                    register(field, m[field])
            if module is c:
                assert counts["n"] == c.PLAN["expected_series"][b]
                counts["manifest_sha256"] = scores.manifest_hash(pd.DataFrame(rows))
                if (b == "SMOKE2") == smoke:
                    roster[b] = counts
        report["unique"] = {k: len(v) for k, v in seen.items()}
        report["known_repeated_values"] = {"R_P11": 4}
        f.write(scores.dump(report))
    assert set(roster) == ({"SMOKE2"} if smoke else set(c.FORMAL))
    cal = calibration or calibrate.PATH
    cal_sha = None
    if calibration or cal.exists() or not smoke:
        cal_sha = calibrate.digest(cal)
        thresholds = calibrate.load(cal)
        quiet = c.PLAN["quiet95"]
        expected = set(product(c.LENGTHS, quiet["methods"], c.PLAN["signals"]["directions"]))
        cells = pd.read_csv(cal)
        if (len(cells) != len(expected) or set(zip(cells["T"],cells.method,cells.direction)) != expected
                or not cells.alpha.eq(quiet["alpha"]).all() or not cells.n.eq(288).all()
                or not set(thresholds) <= expected):
            raise ValueError("Incomplete QUIET95 calibration inventory")
        target = root/"calibration.csv"
        if target.resolve() != cal.resolve():
            with target.open("xb") as f:
                f.write(cal.read_bytes())
        assert scores.digest(target) == cal_sha
    code = scores.code_hashes()
    code_sha = scores.sha(scores.dump(code))
    reg = dict(plan_sha=scores.PLAN_SHA, impl_sha=impl_sha or code_sha, code=code,
               code_sha256=code_sha, protocol_sha256=scores.digest(c.PROTOCOL),
               calibration_sha256=cal_sha, isolation_sha256=scores.digest(root/"isolation.json"),
               batches=roster, R_NEW=real.status(), smoke=smoke,
               python=platform.python_version(), system=platform.system(), kernel=platform.release(),
               architecture=platform.machine(), packages={n: version(n) for n in
                   ("numpy","scipy","pandas","torch","matplotlib")},
               registration_utc=datetime.now(timezone.utc).isoformat())
    with (root/"registration.json").open("xb") as f:
        f.write(scores.dump(reg))
    return report["unique"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--impl-sha")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--smoke", action="store_true")
    print("PASS", check(**vars(p.parse_args())))
