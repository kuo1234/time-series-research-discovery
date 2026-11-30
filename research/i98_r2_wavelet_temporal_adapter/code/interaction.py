"""Replay a single, fixed score interaction that protects sustained visual support."""
from argparse import ArgumentParser
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.ndimage import uniform_filter1d

from evaluate import load_unit
from probe import core, read, sha, write

KEEP = ("BASE_LMP", "HAAR", "FIR", "LMP_HAAR", "LMP_FIR")


def arms(lmp, haar, fir):
    lmp, haar, fir = [core.robust_z(x) for x in (lmp, haar, fir)]
    lamp = uniform_filter1d((lmp > 1).astype(float), size=61, mode="nearest")
    weight = np.clip(1 - lamp, 0, 1)
    h, f = np.maximum(haar, 0), np.maximum(fir, 0)
    return {
        "POS_HAAR": lmp + h,
        "POS_FIR": lmp + f,
        "GATED_HAAR": lmp + weight * h,
        "GATED_FIR": lmp + weight * f,
        "GATED_HAAR_SHIFT": lmp + weight * np.roll(h, 120),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = read(args.source / "manifest.json")
    for d in ("scores", "meta"):
        (args.out / d).mkdir(parents=True, exist_ok=True)
    entries = []
    for source in manifest["cases"]:
        unit = source["unit"]
        archive, metadata = load_unit(args.source, source)
        scores = {}
        for cond in metadata:
            current = {name: archive[f"{name}|{cond}"] for name in KEEP}
            extra = arms(current["BASE_LMP"], current["HAAR"], current["FIR"])
            scores.update({f"{name}|{cond}": v for name, v in {**current, **extra}.items()})
        name = f"{unit}.npz"
        path = args.out / "scores" / name
        np.savez_compressed(path, **scores)
        meta = f"{unit}.json"
        shutil.copyfile(args.source / "meta" / meta, args.out / "meta" / meta)
        entries.append(dict(unit=unit, conditions=len(metadata), n_scores=len(scores),
                            score_sha256=sha(path), meta_sha256=source["meta_sha256"],
                            source_scores_sha256=source["score_sha256"]))
    write(args.out / "manifest.json", dict(mode=manifest["mode"], cases=entries,
                                           wall_seconds=time.monotonic() - start,
                                           source_manifest_sha256=sha(args.source / "manifest.json"),
                                           code_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    main()
