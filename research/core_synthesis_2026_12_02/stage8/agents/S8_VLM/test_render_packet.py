from __future__ import annotations

import hashlib
import struct

import numpy as np
from PIL import Image
from io import BytesIO

from render_packet import render_chart_png, render_packet_images


def test_renderer_is_deterministic_and_has_frozen_dimensions() -> None:
    values = np.sin(np.linspace(0, 30, 2_000))
    candidates = [{"candidate_id": "C0001", "start": 700, "end": 940}]
    first = render_chart_png(values, candidates, width=1024, height=512)
    second = render_chart_png(values, candidates, width=1024, height=512)

    assert first == second
    assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    assert struct.unpack(">II", first[16:24]) == (1024, 512)
    with Image.open(BytesIO(first)) as image:
        assert image.mode == "RGB"


def test_packet_renderer_respects_crop_context_and_candidate_scope() -> None:
    values = np.arange(1_000, dtype=np.float64)
    candidates = [{"candidate_id": "C0001", "start": 300, "end": 540}]
    rendered = render_packet_images(
        values, candidates, segment_start=0, segment_end=len(values)
    )

    assert set(rendered) == {"global_chart_png", "candidate_crop_pngs"}
    assert set(rendered["candidate_crop_pngs"]) == {"C0001"}
    assert struct.unpack(">II", rendered["global_chart_png"][16:24]) == (1024, 512)
    crop = rendered["candidate_crop_pngs"]["C0001"]
    assert struct.unpack(">II", crop[16:24]) == (512, 256)
