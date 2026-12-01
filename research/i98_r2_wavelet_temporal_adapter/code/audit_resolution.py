"""Check whether a roundoff-relative MAD floor would affect any scored feature."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend

from bank import fit_scale, representations
from frequency_fixture import cases as frequency_cases
from probe import ARCHIVE, STRONG, core, fx, raw32z, read, write


def check_scale(features):
    current = fit_scale(features)
    peak = np.max(np.abs(features - current.center), axis=0)
    ulps = 64 * np.finfo(float).eps * np.maximum(np.abs(current.center), peak)
    return np.flatnonzero((current.scale <= ulps) & (np.asarray(current.method) == "mad")).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    counted, affected = Counter(), []
    dev = ((b.name, c, v["x"]) for b in fx.bases("DEV")
           for c, v in fx.conditions(b, fx.WEAK_CORE, STRONG, fx.POS_CORE).items())
    real = ((s, "REAL", pd.read_csv(Path(r["dir"]) / f"{s}.csv", usecols=["value"]).value.to_numpy(float))
            for s, r in read(ARCHIVE / "stageC/run_summary.json")["series"].items())
    frequency = ((r["base"], r["cond"], r["x"]) for r in frequency_cases())
    for dataset, rows in (("DEV", dev), ("REAL", real), ("FREQUENCY", frequency)):
        for unit, cond, x in rows:
            counted[dataset] += 1
            rep = representations(x)
            features = {k: rep[k] for k in ("HAAR", "DILATED", "FIR", "ROLL")}
            features["RAWZN32"] = raw32z(x)
            for arm, values in features.items():
                cols = check_scale(values)
                if cols:
                    affected.append(dict(dataset=dataset, unit=unit, cond=cond, arm=arm, columns=cols))
    x = np.r_[np.zeros(1439), 1.]
    stress = {mode: check_scale(representations(z)["HAAR"])
              for mode, z in (("raw", x), ("detrend", detrend(x)), ("OWN", core.pl.Own()(x)))}
    write(args.out, dict(series_conditions=dict(counted), affected_in_scored_raw_arms=affected,
                         artificial_impulse_probe_mad_columns_under_floor=stress))


if __name__ == "__main__":
    main()
