"""Recompute original distances and project the same patch grids in several ways."""

import numpy as np
import torch
import torch.nn.functional as F
from encode import cohort


def mask(k):
    return F.unfold(torch.arange(225.0).view(1, 1, 15, 15), kernel_size=k)[0].T.long()


def pool(raw, ids):
    t = torch.empty(len(raw), len(ids), 896)
    for i in range(0, len(raw), 16):
        b = raw[i : i + 16]
        selected = b.index_select(1, ids.flatten()).view(len(b), *ids.shape, 896)
        t[i : i + len(b)] = selected.mean(2)
    return t


def memory(t):
    mid = (len(t) - 1) // 2
    return torch.from_numpy(
        np.stack(
            [
                np.partition(col.numpy(), mid, axis=0)[mid].copy()
                for col in t.transpose(0, 1)
            ]
        )
    )


def match(t, mem):
    """Each query competes against every spatial position in its scale."""
    m = F.normalize(mem, dim=-1).T
    out = []
    for b in t.split(25):
        sim = torch.bmm(F.normalize(b, dim=-1), m.expand(len(b), -1, -1))
        out.append(0.5 * (1 - sim).amin(-1))
    return torch.cat(out)


def harmonic(dis, ids, shift):
    # Published code tests membership at idx+1 on a zero-based board.
    member = (torch.arange(225)[:, None, None] + shift == ids[None]).any(-1)
    inv = 1 / dis.double()
    return torch.stack([row.sum() / inv[:, row].sum(1) for row in member], 1)


def grids(raw, v3):
    p = match(raw, memory(raw))
    yield "P", p.double().view(-1, 15, 15)
    # Match the bottom-right hole in the published multi-scale map.
    clipped = p.double().clone()
    clipped[:, -1] = 0
    yield "Pcorner", clipped.view(-1, 15, 15)
    components = {"MS": [p], "zero": [p]}
    if v3:
        components["within"] = [p]
    for k in (3, 2):
        ids = mask(k)
        t = pool(raw, ids)
        mem = memory(t)
        d = match(t, mem)
        for name, shift in (("MS", 1), ("zero", 0)):
            components[name].append(harmonic(d, ids, shift))
        single = torch.nan_to_num(components["MS"][-1], nan=0.0, posinf=0.0, neginf=0.0)
        yield ("L" if k == 3 else "M"), single.view(-1, 15, 15)
        if v3:
            # Remove cross-strip neighborhoods from queries AND memory.
            keep = ids[:, 0] // 45 == ids[:, -1] // 45
            d = match(t[:, keep], mem[keep])
            components["within"].append(harmonic(d, ids[keep], 0))
        if k == 2:
            yield "Mzero", components["zero"][-1].view(-1, 15, 15)
            if v3:
                yield "Mwithin", components["within"][-1].view(-1, 15, 15)
        del t
    for name, (small, large, medium) in components.items():
        g = torch.nan_to_num(
            (large + medium + small) / 3, nan=0.0, posinf=0.0, neginf=0.0
        )
        yield name, g.view(-1, 15, 15)


def columns(grid):
    h = grid.shape[1] * 16
    m = F.interpolate(grid[:, None], (h, 240), mode="bilinear", align_corners=False)[
        :, 0
    ]
    return torch.topk(m, h // 4, dim=1).values.mean(1)


def project(g, split=False):
    if not split:
        return torch.cat([columns(b) for b in g.split(32)]).numpy()
    v = torch.cat([columns(b) for b in g.reshape(-1, 3, 15).split(160)]).reshape(
        -1, 5, 240
    )
    overview = v[:, 0].numpy()
    local = v[:, 1:].reshape(-1, 240, 4).mean(2).numpy()
    return overview, local


def stitch(v, t, eu):
    a = np.zeros(len(v) * 60 + 180)
    n = np.zeros_like(a)
    for i, row in enumerate(v):
        a[i * 60 : i * 60 + 240] += row
        n[i * 60 : i * 60 + 240] += 1
    return eu.align_anomaly_vector(a / n, t, 240, 60, len(v))


@torch.inference_mode()
def run(path, m, view, eu):
    assert cohort.digest(path) == path.with_suffix(".sha256").read_text().strip()
    raw = torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False))
    assert raw.shape == (m["windows"], 225, 896) and raw.dtype == torch.float32
    scores = {}
    for name, g in grids(raw, view == "v3"):
        if name not in ("within", "Mwithin"):
            scores[view + "_" + name] = stitch(project(g), m["T"], eu)
        if view == "v3":
            overview, local = project(g, True)
            scores["align_" + name] = stitch((overview + local) / 2, m["T"], eu)
            if name in ("Mzero", "Mwithin"):
                scores["overview_" + name] = stitch(overview, m["T"], eu)
            if name in ("MS", "P", "M"):
                scores["overview_" + name] = stitch(overview, m["T"], eu)
                scores["local_" + name] = stitch(local, m["T"], eu)
                # Negative control: move local scores one to three strips in time.
                for step in (1, 2, 3):
                    wrong = np.roll(local, step * 60, axis=1)
                    scores[f"rotate{step}_" + name] = stitch(
                        (overview + wrong) / 2, m["T"], eu
                    )
    return scores
