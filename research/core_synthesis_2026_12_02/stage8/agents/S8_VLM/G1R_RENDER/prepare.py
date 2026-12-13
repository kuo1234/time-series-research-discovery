"""Build paired label-free inputs and profile them before any model inference."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from build_packet_manifest import _read_signal
from render_packet import render_chart_png, render_packet_images

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REV = "4d35041fcd017a5608bd83bb65388757919d029c"
PROMPT = (
    "You are a time-series anomaly detection analyst. Each candidate is a time interval "
    "[start,end). The whole-series chart shows global patterns and marked candidates. "
    "Each local chart highlights one interval with surrounding context. Compare shape "
    "and dynamics to normal patterns, not just amplitude. "
    "candidate_id links the interval and crop; evidence_id identifies its measurements. "
    "reference_n counts finite samples in the surrounding context (up to 240 points on "
    "each side, excluding the interval). reference_median is its typical level, "
    "reference_mad the median absolute deviation, reference_iqr the interquartile range. "
    "max_abs_robust_z is the largest absolute departure inside the interval from that "
    "median, scaled by 1.4826*MAD (IQR/1.349 if MAD is zero). Larger means more extreme, "
    "not necessarily anomalous. missing_fraction is the missing share inside the interval. "
    "Null means unavailable. Score every candidate from 0 (normal) to 10 (clearly "
    "anomalous). Return only a JSON object mapping each supplied candidate ID exactly "
    "once to its integer score."
)


def measurements(x, row):
    start, end = row["start"], row["end"]
    ref = np.r_[x[max(0, start-240):start], x[end:end+240]]
    ref = ref[np.isfinite(ref)]
    segment = x[start:end]
    median = mad = iqr = z = None
    if len(ref) >= 30:
        center = np.median(ref)
        dev = np.median(np.abs(ref - center))
        spread = np.subtract(*np.percentile(ref, [75, 25]))
        median, mad, iqr = (round(float(v), 3) for v in (center, dev, spread))
        scale = 1.4826 * dev if dev else spread / 1.349
        if scale > 0:
            z = round(float(np.max(np.abs(segment-center)/scale)), 3)
    return dict(candidate_id=row["candidate_id"], evidence_id="EV-"+row["candidate_id"],
                reference_n=len(ref), reference_median=median, reference_mad=mad,
                reference_iqr=iqr, max_abs_robust_z=z, missing_fraction=0.0)


def new_charts(x, rows):
    overview = render_chart_png(x, rows, width=1024, height=512, index_offset=0)
    bounds = (float(np.min(x)), float(np.max(x)))
    crops = {}
    for row in rows:
        start, end = row["start"], row["end"]
        left = max(0, start-960)
        local = dict(row, start=start-left, end=end-left)
        crops[row["candidate_id"]] = render_chart_png(
            x[left:end+960], [local], width=512, height=256, index_offset=left, y_range=bounds)
    return overview, crops


def build():
    manifest = json.loads(Path("PACKET_MANIFEST_S8_VLM_v2.json").read_text())["packetization"]
    directory = Path.home() / "core2612/S4_MAIN/lab_remote/sp/data/tsbadu/TSB-AD-U"
    plan = []
    for index, p in enumerate(manifest["packets"]):
        pid = p["packet_id"]
        x = _read_signal(directory, p["series_id"], p["source_sequence_length"], p["crop"])
        candidates = [{k: r[k] for k in ("candidate_id", "start", "end")} for r in p["candidates"]]
        old = render_packet_images(x, candidates, segment_start=0, segment_end=len(x))
        overview, crops = old["global_chart_png"], old["candidate_crop_pngs"]
        saved = p["image_artifacts"]
        if (hashlib.sha256(overview).hexdigest() != saved["global_chart_sha256"] or
                {k: hashlib.sha256(v).hexdigest() for k, v in crops.items()} != saved["candidate_crop_sha256"]):
            raise ValueError(f"OLD image mismatch: {pid}")
        rows = sorted(candidates, key=lambda r: r["start"])
        ids = [r["candidate_id"] for r in rows]
        schema = {"type": "object", "required": ids, "additionalProperties": False,
                  "properties": {k: {"type": "integer", "enum": list(range(11))} for k in ids}}
        text = json.dumps(dict(candidates=rows, measurements=[measurements(x, r) for r in rows]),
                          separators=(",", ":"), allow_nan=False)
        for arm, (chart, local) in [("OLD", (overview, crops)), ("NEW", new_charts(x, rows))]:
            content = [{"type": "text", "text": text}]
            for title, image in [("Whole sequence", chart)] + [(f"Crop {k}", local[k]) for k in ids]:
                content.append({"type": "text", "text": title})
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(image).decode()}})
            body = dict(model=MODEL, temperature=0, top_p=1, seed=20261211, max_tokens=768,
                        messages=[dict(role="system", content=PROMPT), dict(role="user", content=content)],
                        response_format=dict(type="json_schema", json_schema=dict(name="scores", schema=schema)))
            Path(f"inputs/{pid}_{arm}.json").write_text(json.dumps(body))
        for arm in (("OLD", "NEW") if index % 2 == 0 else ("NEW", "OLD")):
            plan.append(dict(pid=pid, arm=arm, repeat=False))
    plan += [dict(r, repeat=True) for r in plan if r["pid"] in manifest["repeat_packet_ids"]]
    assert len(plan) == 144 and len({r["pid"] for r in plan}) == 64
    Path("inputs/plan.json").write_text(json.dumps(plan))
    print("OLD: all global and local PNGs match; built 128 unique requests")


def profile():
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained("/model-cache/snapshots/"+REV, trust_remote_code=True,
                                              local_files_only=True)
    counts = {}
    for row in json.loads(Path("inputs/plan.json").read_text()):
        key = row["pid"] + "_" + row["arm"]
        if key in counts:
            continue
        body = json.loads(Path("inputs", key+".json").read_text())
        messages = body["messages"]
        messages[0]["content"] = [dict(type="text", text=PROMPT)]
        images = []
        for i, part in enumerate(messages[1]["content"]):
            if part["type"] == "image_url":
                image = Image.open(BytesIO(base64.b64decode(part["image_url"]["url"].split(",")[1]))).convert("RGB")
                images.append(image)
                messages[1]["content"][i] = dict(type="image", image=image)
        data = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             return_dict=True, return_tensors="pt", enable_thinking=False)
        assert len(data["image_grid_thw"]) == len(images) and not torch.cuda.is_initialized()
        counts[key] = int(data["input_ids"].shape[-1]) + body["max_tokens"]
        for image in images:
            image.close()
    assert len(counts) == 128 and max(counts.values()) <= 32768
    print(json.dumps(counts))


if __name__ == "__main__":
    {"build": build, "profile": profile}[sys.argv[1]]()
