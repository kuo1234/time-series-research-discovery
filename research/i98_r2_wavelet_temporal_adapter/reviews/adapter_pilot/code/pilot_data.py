"""Build + encode the 190 synthetic-supervised event series (PILOT_PROTOCOL §2.3).  Run on kuo (GPU).
usage: python pilot_data.py <weights> <out_dir>
1. regenerate the teacher base series, check that pl.Own(series) windows equal the cached teacher z windows (abort otherwise)
2. inject the events (pilot_events), OWN canvas, render, encode with the frozen CLIP (i96_core.Encoder), store fp16 tokens
Budget: 190*21 = 3,990 images (<= 4,000).  Ledger: images, encoder wall (cuda-synchronised), process wall."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import pilot_events as pe
import i96_core as core
from i96_core import pl

TEACHER = Path.home() / "i96_r1" / "teacher"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    weights, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    sel = pe.choose_event_bases()
    metas = {sp: json.loads((TEACHER / f"{sp}_meta.json").read_text())["series"] for sp in ("train", "val")}
    zc = {sp: np.load(TEACHER / f"{sp}_z.npy", mmap_mode="r") for sp in ("train", "val")}
    items, repro = [], []
    for s in sel:
        m = metas[s["split"]][s["base_index"]]
        assert (m["gen"], m["seed"]) == (s["gen"], s["seed"]), (m, s)
        x0 = pe.td.series(s["gen"], s["seed"], s["split"])
        z0 = pl.Own()(x0)
        r0, r1 = m["rows"]
        cached = np.asarray(zc[s["split"]][r0:r1], np.float64)
        win = np.stack([z0[a:a + core.WIN] for a in core.STARTS60])
        d = float(np.abs(win - cached).max())
        repro.append(dict(split=s["split"], gen=s["gen"], seed=s["seed"], max_abs_z_diff=d))
        assert d < 1e-5, ("teacher z not reproduced", s, d)
        ev = pe.build_event_series(x0, s["event_id"])
        z = pl.Own()(ev["x"])
        items.append((s, ev, z))
    (out / "z_repro.json").write_text(json.dumps(dict(n=len(repro), max=max(r["max_abs_z_diff"] for r in repro), rows=repro)))
    n_img = len(items) * 21
    assert n_img <= 4000, n_img
    enc = core.Encoder(weights, device="cuda", bs=64)
    tok = np.lib.format.open_memmap(out / "events_tokens.npy", "w+", np.float16, (len(items), 21, 15, 15, 896))
    zs = np.zeros((len(items), pe.T))
    meta = []
    gpu_s = 0.0
    for i, (s, ev, z) in enumerate(items):
        imgs = np.stack([pl.draw(z[a:a + core.WIN], a) for a in core.STARTS60])
        torch.cuda.synchronize(); t0 = time.time()
        t = enc.tokens(imgs)[12]
        torch.cuda.synchronize(); gpu_s += time.time() - t0
        assert tuple(t.shape) == (21, 15, 15, 896) and t.isfinite().all()
        tok[i] = t.cpu().numpy().astype(np.float16)
        zs[i] = z
        meta.append(dict(index=i, **s, family=ev["family"], spec=ev["spec"], labels=ev["labels"],
                         raw_sha256=sha(np.ascontiguousarray(ev["x"], "<f8").view(np.uint8)),
                         z_sha256=sha(np.ascontiguousarray(z, "<f8").view(np.uint8)),
                         img_sha256=sha(imgs.tobytes())))
        if i % 20 == 0:
            print(i, s["split"], s["gen"], ev["family"], round(gpu_s, 1), flush=True)
    tok.flush()
    np.save(out / "events_z.npy", zs)
    (out / "events_meta.json").write_text(json.dumps(meta))
    led = dict(images_encoded=enc.n_images, encode_gpu_seconds=gpu_s, process_wall_seconds=time.time() - t_all,
               versions=enc.versions, device=torch.cuda.get_device_name(), weights_sha256=pl.WEIGHTS_SHA,
               tokens_sha256=hashlib.sha256((out / "events_tokens.npy").read_bytes()).hexdigest(),
               z_sha256=hashlib.sha256((out / "events_z.npy").read_bytes()).hexdigest())
    assert enc.n_images == n_img
    (out / "encode_ledger.json").write_text(json.dumps(led, indent=1))
    print(led)


if __name__ == "__main__":
    main()
