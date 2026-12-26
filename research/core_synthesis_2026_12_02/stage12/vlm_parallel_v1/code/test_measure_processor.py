"""CPU tests for measure_processor.py on fabricated fixtures only (no snapshot, no renders, no network).

    CUDA_VISIBLE_DEVICES='' python -B test_measure_processor.py
The processor part needs transformers + torch + PIL (skipped with a message otherwise). The fabricated
preprocessor_config.json carries the same processor values as the pinned snapshot.
"""
import contextlib
import io
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_processor as M  # noqa: E402

CFG = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
       "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
       "image_processor_type": "Qwen2VLImageProcessorFast"}


def test_roundtrip():
    rng = np.random.default_rng(0)
    for c, h, w, p, m, tps in [(3, 64, 96, 16, 2, 2), (3, 32, 32, 16, 2, 2), (1, 56, 84, 14, 2, 2), (3, 128, 64, 16, 2, 1)]:
        img = rng.standard_normal((c, h, w))
        fr = M.unpack(M.pack(img, p, m, tps), [1, h // p, w // p], p, m, tps)
        assert fr.shape == (tps, c, h, w) and all(np.array_equal(f, img) for f in fr)
    img = rng.standard_normal((3, 64, 64))
    pv = M.pack(img, 16, 2, 2)
    swapped = pv.reshape(16, 3, 2, 16, 16).transpose(0, 1, 2, 4, 3).reshape(pv.shape)    # wrong inner order
    assert not np.array_equal(M.unpack(swapped, [1, 4, 4], 16, 2, 2)[0], img)
    try:
        M.unpack(pv, [1, 4, 5], 16, 2, 2)
        raise AssertionError("bad grid accepted")
    except ValueError:
        pass


def test_smart_resize():
    assert M.smart_resize(1008, 1344, 32, 65536, 16777216) == (1024, 1344)
    assert M.smart_resize(256, 320, 32, 65536, 16777216) == (256, 320)
    h, w = M.smart_resize(80, 100, 32, 65536, 16777216)
    assert h * w >= 65536 and h % 32 == 0 and w % 32 == 0
    h, w = M.smart_resize(8000, 8000, 32, 65536, 4096 * 4096 // 4)
    assert h * w <= 4096 * 4096 // 4 and h % 32 == 0


def _run(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = M.main(args)
    return rc, json.loads(buf.getvalue())


def test_processor():
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from PIL import Image
    except ImportError as e:
        print("SKIP processor tests:", e)
        return
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as td:
        model, imgs, out = (os.path.join(td, d) for d in ("model", "imgs", "out"))
        os.makedirs(model)
        os.makedirs(imgs)
        json.dump(CFG, open(os.path.join(model, "preprocessor_config.json"), "w"))
        noise = rng.integers(0, 256, (256, 320, 3), dtype=np.uint8)                 # no resize: exact recovery
        Image.fromarray(noise, "RGB").save(os.path.join(imgs, "a_noise.png"))
        chart = np.full((1008, 1344, 3), 255, np.uint8)                               # panel-sized line drawing
        xs = np.arange(60, 1300)
        chart[(500 + 200 * np.sin(xs / 37.0)).astype(int)[:, None] + np.arange(2), xs[:, None]] = 0
        chart[100:102, 40:1304] = 64
        Image.fromarray(chart, "RGB").save(os.path.join(imgs, "b_chart.png"))
        open(os.path.join(imgs, "notes.txt"), "w").write("ignored")
        layout = os.path.join(td, "layout.json")
        json.dump({"processor": {"expected_resized": [1344, 1024], "expected_visual_tokens": 1344}}, open(layout, "w"))
        proc = M.load_processor(model, "image")
        sha = {f: M.sha256(open(os.path.join(imgs, f), "rb").read()) for f in ("a_noise.png", "b_chart.png")}
        ans = os.path.join(td, "ans.jsonl")
        with open(ans, "w") as f:
            f.write(json.dumps({"request": {"image_sha256": sha["b_chart.png"]}, "image_tokens": 1346}) + "\n")
            f.write(json.dumps({"request": {"image_sha256": "0" * 64}, "image_tokens": 7}) + "\n")
        # packing mirror == real processor output on the no-resize fixture
        o = proc(images=[Image.fromarray(noise, "RGB")], return_tensors="pt")
        norm = (noise.transpose(2, 0, 1).astype(np.float64) / 255 - 0.5) / 0.5
        assert [int(v) for v in o["image_grid_thw"][0]] == [1, 16, 20]
        assert np.abs(o["pixel_values"].double().numpy() - M.pack(norm, 16, 2, 2)).max() < 1e-6

        rc, rep = _run(["--images", imgs, "--model", model, "--out", out, "--via", "image", "--layout", layout,
                        "--answers", ans, "--expect-count", "2"])
        assert rc == 0 and rep["ok"], rep["fails"]
        a, b = rep["images"]
        assert a["file"] == "a_noise.png" and a["resized_wh"] == [320, 256] and a["visual_tokens"] == 80
        rec = np.asarray(Image.open(os.path.join(out, "previews", a["preview"])))
        assert np.array_equal(rec, noise), "no-resize reconstruction must be exact"
        assert b["grid_thw"] == [1, 64, 84] and b["resized_wh"] == [1344, 1024] and b["visual_tokens"] == 1344
        assert b["patches"] == 5376 and b["feature_dim"] == 1536 and b["temporal_equal"]
        assert b["ref_mean_absdiff"] is not None and b["ref_mean_absdiff"] <= 1.0
        assert Image.open(os.path.join(out, "previews", b["preview"])).size == (1344, 1024)
        assert rep["tokenize"]["per_image"]["b_chart.png"]["overhead"] == [2]
        assert rep["tokenize"]["per_image"]["a_noise.png"]["image_tokens"] is None
        lay = rep["layout"]
        assert not lay["resized_match"]                                          # two different sizes in fixture
        assert json.load(open(os.path.join(out, "report.json")))["ok"]
        assert td not in json.dumps(rep), "report must not carry absolute paths"
        # refusals / failures
        try:
            M.main(["--images", imgs, "--model", model, "--out", out, "--via", "image"])
            raise AssertionError("non-empty out accepted")
        except SystemExit as e:
            assert str(e) == "OUT_NOT_EMPTY"
        rc, rep = _run(["--images", imgs, "--model", model, "--out", os.path.join(td, "o2"), "--via", "image",
                        "--expect-count", "18", "--expect-size", "1344x1008"])
        assert rc == 1 and "count 2 != 18" in rep["fails"] and "a_noise.png:input_size" in rep["fails"]
        os.remove(os.path.join(imgs, "a_noise.png"))
        rc, rep = _run(["--images", imgs, "--model", model, "--out", os.path.join(td, "o3"), "--via", "image",
                        "--layout", layout, "--answers", ans])
        assert rc == 0 and rep["layout"]["resized_match"] and rep["layout"]["tokens_match"]
        assert rep["layout"]["suggested_processor_fields"]["measured_image_tokens"] == 1346
        bad = dict(CFG, merge_size=1)
        os.makedirs(os.path.join(td, "m2"))
        json.dump(bad, open(os.path.join(td, "m2", "preprocessor_config.json"), "w"))
        p2 = M.load_processor(os.path.join(td, "m2"), "image")
        _, f = M.check_config(p2, model)
        assert "config_merge_size" in f


if __name__ == "__main__":
    for t in (test_roundtrip, test_smart_resize, test_processor):
        t()
        print("PASS", t.__name__)
