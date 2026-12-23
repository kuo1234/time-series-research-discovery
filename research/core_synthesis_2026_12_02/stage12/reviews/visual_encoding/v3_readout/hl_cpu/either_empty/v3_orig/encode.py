"""FP32 vision-only replay of ViT-B-16-plus-240. No memory scoring here."""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.signal import detrend

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[6] / "stage4" / "harness")]
import cohort
import s4_vit4ts as s4

WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def normalize(x):
    z = detrend(np.array(x, dtype=float))
    return (z - z.min()) / np.ptp(z) if np.ptp(z) else np.zeros_like(z)


def v3(z):
    # Same 5 x 48px strip renderer as pin/operators.py.
    fig = Figure(figsize=(2.4, 0.48), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    (line,) = ax.plot(
        [], [], linestyle="-", linewidth=1, marker="*", markersize=0.1, color="black"
    )
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    ax.set_axis_off()
    for start in range(0, len(z) - 239, 60):
        im = np.empty((240, 240, 3), np.uint8)
        for k, offset in enumerate([0, 0, 60, 120, 180]):
            a = start + offset
            b = a + (60 if k else 240)
            line.set_data(np.arange(a, b, dtype=float), z[a:b])
            ax.set_xlim(a, b - 1)
            canvas.draw()
            im[48 * k : 48 * (k + 1)] = np.asarray(canvas.buffer_rgba())[:, :, :3]
        yield im.transpose(2, 0, 1).astype("f") / 255


def load(model, device):
    assert cohort.digest(model) == WEIGHTS
    d = torch.load(model, map_location="cpu", weights_only=True)
    return {k[7:]: v.to(device) for k, v in d.items() if k.startswith("visual.")}


def tokens(x, d):
    """OpenCLIP native patch tokens after ln_post, without CLS or projection."""

    def norm(x, p):
        return F.layer_norm(x, (896,), d[p + ".weight"], d[p + ".bias"])

    def linear(x, p):
        return F.linear(x, d[p + ".weight"], d[p + ".bias"])

    x = F.conv2d(x, d["conv1.weight"], stride=16).flatten(2).transpose(1, 2)
    b = len(x)
    cls = d["class_embedding"].expand(b, 1, -1)
    x = norm(torch.cat([cls, x], 1) + d["positional_embedding"], "ln_pre")
    for i in range(12):
        base = f"transformer.resblocks.{i}."
        qkv = F.linear(
            norm(x, base + "ln_1"),
            d[base + "attn.in_proj_weight"],
            d[base + "attn.in_proj_bias"],
        )
        q, k, v = qkv.view(b, 226, 3, 14, 64).permute(2, 0, 3, 1, 4).unbind()
        at = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, 226, 896)
        )
        x = x + linear(at, base + "attn.out_proj")
        x = x + linear(
            F.gelu(linear(norm(x, base + "ln_2"), base + "mlp.c_fc")),
            base + "mlp.c_proj",
        )
    return norm(x[:, 1:], "ln_post")


def encode(m, x, view, weights, cache, batch):
    f = cache / (m["key"] + "_" + view + ".npy")
    if f.exists():
        assert cohort.digest(f) == f.with_suffix(".sha256").read_text().strip()
        return
    t = time.monotonic()
    tmp = f.with_suffix(".part.npy")
    out = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="f", shape=(m["windows"], 225, 896)
    )
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        if view == "full":
            _, img = s4.render_views(x, normalize, None, 0.1, Path(folder))
        else:
            img = v3(normalize(x))
        for i in range(0, len(out), batch):
            n = min(batch, len(out) - i)
            images = (
                img[i : i + n]
                if view == "full"
                else np.stack([next(img) for _ in range(n)])
            )
            out[i : i + n] = (
                tokens(
                    torch.from_numpy(np.ascontiguousarray(images)).to(
                        weights["conv1.weight"].device
                    ),
                    weights,
                )
                .cpu()
                .numpy()
            )
    out.flush()
    del out
    tmp.replace(f)
    f.with_suffix(".sha256").write_text(cohort.digest(f))
    print(
        view,
        m["source"],
        m["key"],
        m["windows"],
        round(time.monotonic() - t, 2),
        flush=True,
    )


def jobs(folder, sets):
    for m, x, _ in cohort.real(folder):
        if m["source"] in sets:
            yield m, x
    if "stress" in sets:
        for m, x, _ in cohort.stress():
            yield m, x


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument(
        "--sets", nargs="+", choices=[*cohort.SOURCES, "stress"], required=True
    )
    parser.add_argument("--view", choices=["full", "v3"], default="v3")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    d = load(args.model, args.device)
    for i, (m, x) in enumerate(jobs(args.data, args.sets)):
        if args.limit is not None and i >= args.limit:
            break
        encode(m, x, args.view, d, args.cache, args.batch)


if __name__ == "__main__":
    main()
