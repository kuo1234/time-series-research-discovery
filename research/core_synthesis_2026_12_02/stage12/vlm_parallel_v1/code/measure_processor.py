#!/usr/bin/env python3
"""Measure the pinned local image processor on rendered panels (offline, CPU only, no model weights, no generation).

Meant to run with the serving image's own transformers, e.g. (stdin script, all paths are arguments):
  docker run --rm -i --network none --entrypoint python3 --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= \
    -v "$PNG_DIR:/in:ro" -v "$HF_HUB:/hub:ro" -v "$OUT_DIR:/out" "$IMAGE" -B - \
    --images /in --model /hub/<repo dir>/snapshots/<revision> --out /out --expect-count 18 --expect-size 1344x1008 \
    < measure_processor.py
Per PNG: processor class and config, smart_resize dims, image_grid_thw, patch/merge arithmetic, visual tokens
(t*h*w/merge^2 = number of image pad tokens), exact undo of the patch packing on the actual pixel_values (preview PNG
of what the vision tower receives), duplicated temporal frames, agreement with an independent resize.
A /tokenize or usage difference (prompt with image minus without) also counts the vision start/end markers; it is
reported separately (--answers) and never mixed into the measured visual tokens. Writes OUT/report.json and stdout.
Exit 0 iff every check passes. Reads inputs only; refuses a non-empty OUT.
"""
import argparse
import hashlib
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""                # CPU only (before any torch import)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402


def smart_resize(h, w, factor, min_px, max_px):
    """Independent copy of the Qwen2-VL rule: (height, width) multiples of factor within [min_px, max_px]."""
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_px:
        b = math.sqrt(h * w / max_px)
        hb, wb = max(factor, math.floor(h / b / factor) * factor), max(factor, math.floor(w / b / factor) * factor)
    elif hb * wb < min_px:
        b = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * b / factor) * factor, math.ceil(w * b / factor) * factor
    return hb, wb


def pack(img, p, m, tps):
    """Mirror of the processor packing for one image [C,H,W] -> [gh*gw, C*tps*p*p] (rows: gh/m, gw/m, m, m)."""
    c, h, w = img.shape
    gh, gw = h // p, w // p
    x = img.reshape(c, gh // m, m, p, gw // m, m, p).transpose(1, 4, 2, 5, 0, 3, 6)
    x = np.repeat(x[:, :, :, :, :, None], tps, axis=5)
    return x.reshape(gh * gw, c * tps * p * p)


def unpack(pv, grid, p, m, tps):
    """Undo the packing: pixel_values [t*gh*gw, C*tps*p*p] -> frames [t*tps, C, gh*p, gw*p]."""
    t, gh, gw = (int(v) for v in grid)
    n, d = pv.shape
    c = d // (tps * p * p)
    if n != t * gh * gw or d != c * tps * p * p or gh % m or gw % m:
        raise ValueError(f"inconsistent pixel_values {pv.shape} for grid {grid}")
    x = pv.reshape(t, gh // m, gw // m, m, m, c, tps, p, p).transpose(0, 6, 5, 1, 3, 7, 2, 4, 8)
    return x.reshape(t * tps, c, gh * p, gw * p)


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def _size(proc, key):
    s = getattr(proc, "size", None)
    return s.get(key) if isinstance(s, dict) else getattr(s, key, None)


def load_processor(model, via):
    if via == "processor":                             # the vLLM path: AutoProcessor (snapshot remote code)
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(model, local_files_only=True, trust_remote_code=True).image_processor
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(model, local_files_only=True)


def check_config(proc, model):
    path = os.path.join(model, "preprocessor_config.json")
    raw = open(path, "rb").read()
    cfg = json.loads(raw)
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    typ, name = cfg.get("image_processor_type", ""), type(proc).__name__
    got = dict(patch_size=proc.patch_size, merge_size=proc.merge_size, temporal_patch_size=proc.temporal_patch_size,
               shortest_edge=_size(proc, "shortest_edge"), longest_edge=_size(proc, "longest_edge"),
               image_mean=[float(v) for v in proc.image_mean], image_std=[float(v) for v in proc.image_std])
    want = dict(patch_size=cfg["patch_size"], merge_size=cfg["merge_size"],
                temporal_patch_size=cfg["temporal_patch_size"], shortest_edge=cfg["size"]["shortest_edge"],
                longest_edge=cfg["size"]["longest_edge"], image_mean=cfg["image_mean"], image_std=cfg["image_std"])
    fails = [f"config_{k}" for k in want if got[k] != want[k]]
    if name not in (typ, typ[:-4] if typ.endswith("Fast") else typ) or "Pil" in name:
        fails.append("processor_class")
    if not getattr(proc, "do_resize", True) or abs(float(proc.rescale_factor) - 1 / 255) > 1e-12:
        fails.append("resize_or_rescale")
    link = os.readlink(path) if os.path.islink(path) else None
    link_ok = None if link is None else os.path.basename(link) == blob
    if link_ok is False:
        fails.append("config_blob")
    info = dict(config_type=typ, processor_class=name, processor_module=type(proc).__module__,
                config_sha256=sha256(raw), config_git_blob=blob, blob_link_match=link_ok,
                resample=str(getattr(proc, "resample", None)),
                do_resize=bool(getattr(proc, "do_resize", True)), rescale_factor=float(proc.rescale_factor), **got)
    return info, fails


def measure_one(proc, path, prev_dir):
    import torch
    from PIL import Image
    raw = open(path, "rb").read()
    with Image.open(path) as im:
        mode, (w, h) = im.mode, im.size
        img = im.convert("RGB")                        # vLLM loads image URLs as RGB
    p, m, tps = proc.patch_size, proc.merge_size, proc.temporal_patch_size
    out = proc(images=[img], return_tensors="pt")
    pv = out["pixel_values"].detach().cpu().to(torch.float64).numpy()
    grid = [int(v) for v in out["image_grid_thw"][0].tolist()]
    t, gh, gw = grid
    rh, rw = gh * p, gw * p
    eh, ew = smart_resize(h, w, p * m, _size(proc, "shortest_edge"), _size(proc, "longest_edge"))
    frames = unpack(pv, grid, p, m, tps)
    mean = np.asarray(proc.image_mean, dtype=np.float64)[:, None, None]
    std = np.asarray(proc.image_std, dtype=np.float64)[:, None, None]
    vals = (frames * std + mean) / float(proc.rescale_factor)
    qerr = float(np.abs(vals - np.round(vals)).max())
    u8 = np.clip(np.round(vals), 0, 255).astype(np.uint8)
    rec = dict(file=os.path.basename(path), sha256=sha256(raw), mode=mode, input_wh=[w, h],
               grid_thw=grid, resized_wh=[rw, rh], expected_wh=[ew, eh], patches=int(pv.shape[0]),
               feature_dim=int(pv.shape[1]), visual_tokens=t * gh * gw // (m * m),
               scale_xy=[rw / w, rh / h], aspect_change_pct=100 * ((rw / rh) / (w / h) - 1),
               pv_dtype=str(out["pixel_values"].dtype), pv_min=float(pv.min()), pv_max=float(pv.max()),
               quant_err=qerr, temporal_equal=bool(all(np.array_equal(u8[0], u8[i]) for i in range(len(u8)))))
    try:                                               # independent resize of the original (packing-order check)
        import torchvision.transforms.v2.functional as F
        from torchvision.transforms import InterpolationMode
        ref = F.resize(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1), [rh, rw],
                       interpolation=InterpolationMode.BICUBIC, antialias=True).numpy().astype(np.int16)
        diff = np.abs(ref - u8[0].astype(np.int16))
        rec.update(ref_mean_absdiff=float(diff.mean()), ref_max_absdiff=int(diff.max()),
                   ref_frac_diff=float((diff > 0).mean()))
    except ImportError:
        rec.update(ref_mean_absdiff=None, ref_max_absdiff=None, ref_frac_diff=None)
    name = os.path.splitext(rec["file"])[0] + f"__proc_{rw}x{rh}.png"
    Image.fromarray(u8[0].transpose(1, 2, 0), "RGB").save(os.path.join(prev_dir, name), optimize=False)
    rec.update(preview=name, preview_sha256=sha256(open(os.path.join(prev_dir, name), "rb").read()))
    f = []
    if [rw, rh] != [ew, eh]:
        f.append("smart_resize")
    if rh % (p * m) or rw % (p * m) or t != 1 or rec["feature_dim"] != 3 * tps * p * p:
        f.append("grid_arith")
    if rec["patches"] != t * gh * gw or rec["visual_tokens"] * m * m != rec["patches"]:
        f.append("token_arith")
    if qerr > 1e-3 or not rec["temporal_equal"]:
        f.append("unpack_quant_or_temporal")
    if rec["ref_mean_absdiff"] is not None and rec["ref_mean_absdiff"] > 1.0:
        f.append("unpack_vs_reference")
    rec["fails"] = f
    return rec


def read_answers(paths):
    """image_sha256 -> sorted set of image_tokens (usage prompt tokens minus text-only /tokenize count)."""
    got = {}
    for path in paths:
        for line in open(path, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                s, k = (r.get("request") or {}).get("image_sha256"), r.get("image_tokens")
                if s and k is not None:
                    got.setdefault(s, set()).add(int(k))
    return {s: sorted(v) for s, v in got.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", required=True, help="directory of PNGs (read only)")
    ap.add_argument("--model", required=True, help="model snapshot directory (preprocessor_config.json)")
    ap.add_argument("--out", required=True, help="private output dir (absent or empty)")
    ap.add_argument("--via", choices=["processor", "image"], default="processor",
                    help="processor = AutoProcessor(trust_remote_code).image_processor as vLLM; image = AutoImageProcessor")
    ap.add_argument("--glob-suffix", default=".png")
    ap.add_argument("--expect-count", type=int)
    ap.add_argument("--expect-size", help="WxH, e.g. 1344x1008")
    ap.add_argument("--layout", help="layout.json to compare (read only)")
    ap.add_argument("--answers", nargs="*", default=[], help="answer JSONL(s) with request.image_sha256 + image_tokens")
    a = ap.parse_args(argv)
    if os.path.isdir(a.out) and os.listdir(a.out):
        sys.exit("OUT_NOT_EMPTY")
    prev = os.path.join(a.out, "previews")
    os.makedirs(prev, mode=0o700, exist_ok=True)
    import torch
    import transformers
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    proc = load_processor(a.model, a.via)
    cfg, fails = check_config(proc, a.model)
    files = sorted(f for f in os.listdir(a.images) if f.lower().endswith(a.glob_suffix))
    recs = [measure_one(proc, os.path.join(a.images, f), prev) for f in files]
    for r in recs:
        fails += [f"{r['file']}:{x}" for x in r["fails"]]
    if a.expect_count is not None and len(recs) != a.expect_count:
        fails.append(f"count {len(recs)} != {a.expect_count}")
    if a.expect_size:
        ws = [int(v) for v in a.expect_size.lower().split("x")]
        fails += [f"{r['file']}:input_size" for r in recs if r["input_wh"] != ws or r["mode"] != "RGB"]
    uniq = lambda k: sorted({json.dumps(r[k]) for r in recs})  # noqa: E731
    summary = dict(n_images=len(recs), input_wh=uniq("input_wh"), resized_wh=uniq("resized_wh"),
                   grid_thw=uniq("grid_thw"), visual_tokens=uniq("visual_tokens"), patches=uniq("patches"),
                   feature_dim=uniq("feature_dim"), scale_xy=uniq("scale_xy"),
                   aspect_change_pct=uniq("aspect_change_pct"),
                   max_quant_err=max((r["quant_err"] for r in recs), default=None),
                   max_ref_mean_absdiff=max((r["ref_mean_absdiff"] or 0 for r in recs), default=None))
    tok = dict(note="image_tokens (usage minus text-only /tokenize) = visual_tokens + special markers "
                    "(<|vision_start|>, <|vision_end|> per the snapshot processor -> +2 expected); not a vision count")
    if a.answers:
        ans = read_answers(a.answers)
        per = {r["file"]: dict(visual_tokens=r["visual_tokens"], image_tokens=ans.get(r["sha256"]),
                               overhead=None if r["sha256"] not in ans else
                               sorted({k - r["visual_tokens"] for k in ans[r["sha256"]]})) for r in recs}
        tok.update(per_image=per, overhead_set=sorted({o for v in per.values() for o in (v["overhead"] or [])}),
                   matched=sum(v["image_tokens"] is not None for v in per.values()))
    rep = dict(ok=not fails, fails=fails, via=a.via, model_revision_dir=os.path.basename(os.path.normpath(a.model)),
               versions=dict(transformers=transformers.__version__, torch=torch.__version__,
                             numpy=np.__version__, python=sys.version.split()[0]),
               processor=cfg, summary=summary, tokenize=tok, images=recs)
    if a.layout:
        lp = json.load(open(a.layout, encoding="utf-8")).get("processor", {})
        one = lambda k: json.loads(summary[k][0]) if len(summary[k]) == 1 else None  # noqa: E731
        ov = tok.get("overhead_set") or []
        ov1 = ov[0] if len(ov) == 1 else None
        vt = one("visual_tokens")
        rep["layout"] = dict(
            expected_resized=lp.get("expected_resized"), expected_visual_tokens=lp.get("expected_visual_tokens"),
            resized_match=lp.get("expected_resized") == one("resized_wh"),
            tokens_match=lp.get("expected_visual_tokens") == one("visual_tokens"),
            suggested_processor_fields=dict(
                measured_resized=one("resized_wh"), measured_grid_thw=one("grid_thw"),
                measured_visual_tokens=vt,
                measured_image_tokens=None if ov1 is None or vt is None else vt + ov1,
                measured_special_overhead=ov1,
                measured_processor_class=cfg["processor_class"], measured_transformers=transformers.__version__))
    js = json.dumps(rep, indent=1, sort_keys=True)
    with open(os.path.join(a.out, "report.json"), "w", encoding="utf-8") as f:
        f.write(js + "\n")
    print(js)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
