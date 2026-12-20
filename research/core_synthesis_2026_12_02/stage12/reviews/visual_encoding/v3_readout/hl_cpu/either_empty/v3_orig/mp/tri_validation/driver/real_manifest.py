"""Preflight without annotations. Store only aggregate counts and R_NEW status."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import cohorts as c
import real
import scores


def check(root):
    root.mkdir(parents=True, exist_ok=True)
    status = root / "R_NEW"
    status.mkdir(exist_ok=True)
    with (status / "status.json").open("xb") as f:
        f.write(scores.dump(real.status()))
    seen = {"key": {}, "input_sha256": {}, "seed": {}}
    report = dict(utc=datetime.now(timezone.utc).isoformat(), batches={}, collisions=[])
    batches = [(True, b) for b in ("OLD", "SMOKE", *c.LEGACY)]
    batches.extend((False, b) for b in c.PLAN["seeds"])
    with (root / "isolation.json").open("xb") as f:
        for legacy, b in batches:
            name = ("ad/" if legacy else "tri/") + b
            module = c.old if legacy else c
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
            for m, _ in module.inputs(b):
                counts["n"] += 1
                for field in ("key", "input_sha256"):
                    register(field, m[field])
            if not legacy:
                assert counts["n"] == c.PLAN["expected_series"][b]
        report["unique"] = {k: len(v) for k, v in seen.items()}
        f.write(scores.dump(report))
    return report["unique"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print("PASS", check(p.parse_args().root))
