"""W240/stride60 global-only frozen CLIP reference for the new frequency fixture."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from frequency_fixture import cases
from probe import core, raw_sha, sha, write

IMAGE_BUDGET = 60 * 21


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("src", "weights", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    for sub in ("tokens", "scores"):
        (args.out / sub).mkdir()
    git_sha = subprocess.check_output(["git", "-C", str(args.src), "rev-parse", "HEAD"], text=True).strip()
    assert git_sha.startswith("0be0fc5"), git_sha
    paths = ("models/model_utils.py", "models/clip_vision.py")
    subprocess.run(["git", "-C", str(args.src), "diff", "--quiet", "HEAD", "--", *paths], check=True)
    records = list(cases())
    assert len(records) * len(core.STARTS60) == IMAGE_BUDGET
    version = dict(
        upstream=git_sha, checkpoint_sha256=sha(args.weights), device=torch.cuda.get_device_name(),
        starts=core.STARTS60, layer=12, dtype="float32", shape=[21, 15, 15, 896], budget=IMAGE_BUDGET,
        code_sha256={s.name: sha(s) for s in (Path(__file__), Path(core.__file__),
                                               Path(__file__).with_name("frequency_fixture.py"),
                                               *(args.src / path for path in paths))},
    )
    write(args.out / "plan.json", {**version, "fixture": [
        dict(base=r["base"], cond=r["cond"], raw_sha256=raw_sha(r["x"]), labels=r["labels"]) for r in records]})
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    encoder = core.Encoder(args.weights, device="cuda", bs=64)
    light = core.pl.ViT4TSScorer(args.src, args.weights, device="cpu", nthreads=4)
    scores, cache = {}, {}
    for r in records:
        base, cond = r["base"], r["cond"]
        token_path = args.out / "tokens" / f"{base}_{cond}.npy"
        images = np.stack(core.pl.render_series(r["x"], core.pl.Own()))
        with (args.out / "attempts.jsonl").open("a") as f:
            f.write(json.dumps(dict(base=base, condition=cond, images=len(images))) + "\n")
        patches = encoder.tokens(images)[12]
        assert tuple(patches.shape) == (21, 15, 15, 896) and patches.isfinite().all()
        np.save(token_path, patches.cpu().numpy())
        current = scores.setdefault(base, {})
        current[f"BASE_LMP|{cond}"] = light.arms(patches.reshape(21, 225, -1).cpu(), None, which=("OEWK",))["OEWK"]
        current[f"BASE_P|{cond}"] = core.score_grid(patches, core.coarse_centres(), core.STARTS60)
        cache[f"{base}/{cond}"] = dict(tokens=token_path.name, token_sha256=sha(token_path), raw_sha256=raw_sha(r["x"]),
                                        renderer_sha256=hashlib.sha256(images.view(np.uint8)).hexdigest())
        print(base, cond, encoder.n_images, flush=True)
    assert encoder.n_images == IMAGE_BUDGET
    per_base = {}
    for base, s in scores.items():
        path = args.out / "scores" / f"{base}.npz"
        np.savez_compressed(path, **s)
        per_base[base] = sha(path)
    write(args.out / "manifest.json", dict(
        **version, versions=encoder.versions, encode_images=encoder.n_images, encoder_seconds=encoder.t_encode,
        wall_seconds=time.monotonic() - t0, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), score_hashes=per_base, cache=cache,
        peak_cpu_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    ))


if __name__ == "__main__":
    main()
