"""kuo only, memory fraction .15. Fixed-reference scoring for S12-X fixture v2.

Per (P, noise): encode R/C/RJ/CJ and evaluation series once (240/60 windows,
S4 render_views, layer-6 block output and layer-12 P tokens, FP32), fit PCW
on the reference bank only, score every query against that fixed bank (no
self-reference), and save point scores. Token-level control: render each
oracle stage A/B/C/D as its own 240x240 image, encode once, then permute the
fixed stage tokens. Tokens stay in memory (disk on kuo is ~99% full); SHA-256
of every token array is written to the manifest so a re-encode can be checked.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))  # v1 copies of the S4/S7 helpers
import encode_s7_tokens as enc  # noqa: E402
import s4_vit4ts as s4  # noqa: E402
import s7_p1 as b0  # noqa: E402
from design import NOISES, PERIODS, cycles, series  # noqa: E402

H = Path(s4.__file__).parent
OUT, SCR = HERE/"out", HERE/"scratch"
LAYERS = (6, 12)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def render_spans(z, spans):
    """render_views' exact Matplotlib settings for arbitrary [a,b) spans."""
    import matplotlib.pyplot as plt
    images = np.empty((len(spans), 3, 240, 240), np.float32)
    fig = plt.figure(figsize=(2.4, 2.4), dpi=100)
    ax = plt.gca()
    try:
        for i, (a, b) in enumerate(spans):
            ax.clear()
            ax.plot(np.arange(a, b, dtype=np.float64), z[a:b], linestyle="-", linewidth=1,
                    marker="*", markersize=.1, color="black")
            ax.set_ylim((0, 1))
            ax.set_xticks([])
            ax.set_yticks([])
            fig.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
            ax.margins(0, 0)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
            images[i] = np.moveaxis(rgba[..., :3], -1, 0).astype(np.float32)/255
    finally:
        plt.close(fig)
    return images


class Encoder:
    def __init__(self):
        enc.assert_kuo_host()
        enc.MEMORY_FRACTION = .15
        home = Path.home()
        args = SimpleNamespace(
            harness_dir=H, expected_commit="0be0fc5",
            upstream_src=home/"core2612/S4_BENCH/code/upstream/src",
            weights=home/".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
        _, _, _, self.model, self.pre, self.draw, self.commit, self.weights, _ = enc.load_encoder(args)
        self.mid = []
        self.model.model.visual.transformer.resblocks[5].register_forward_hook(
            lambda m, i, y: self.mid.append(y.detach()))
        self.dtypes = None

    def __call__(self, images):
        out = np.empty((2, len(images), 225, 896), np.float32)
        for j in range(0, len(images), 16):
            batch = torch.from_numpy(np.ascontiguousarray(images[j:j+16])).cuda()
            y = self.model.encode_image(batch, 16, use_mask=False)[2].squeeze(2)
            mid = self.mid.pop()
            assert not self.mid
            if mid.shape[0] == 226:
                mid = mid.transpose(0, 1)
            assert mid.shape[1:] == (226, 896) and y.shape[1:] == (225, 896)
            self.dtypes = [str(mid.dtype), str(y.dtype)]
            out[:, j:j+16] = torch.stack([mid[:, 1:].float(), y.float()]).cpu().numpy()
        return out


class PCW:
    """S4 center_positions + fit_zca (lambda .1), fitted on the reference bank only."""

    def __init__(self, t):
        n, p, d = t.shape
        sums = np.zeros((p, d), np.float64)
        for i in range(0, n, 16):
            sums += np.asarray(t[i:i+16], np.float64).sum(0)
        self.pos = (sums/n).astype(np.float32)
        total = torch.zeros(d, dtype=torch.float64, device="cuda")
        for i in range(0, n, 16):
            total += self._c(t[i:i+16]).sum(0)
        self.mean = total/(n*p)
        cov = torch.zeros((d, d), dtype=torch.float64, device="cuda")
        for i in range(0, n, 16):
            c = self._c(t[i:i+16])-self.mean
            cov.addmm_(c.T, c)
        cov /= n*p
        shrunk = (1-b0.PCW_SHRINKAGE)*cov
        shrunk.diagonal().add_(b0.PCW_SHRINKAGE*torch.trace(cov)/d)
        vals, vecs = torch.linalg.eigh(shrunk)
        floor = max(1e-12, float(vals[-1])*1e-8)
        self.inv = (vecs*vals.clamp_min(floor).rsqrt().unsqueeze(0)) @ vecs.T

    def _c(self, block):
        c = np.asarray(block, np.float32)-self.pos
        return torch.from_numpy(c).cuda().double().reshape(-1, c.shape[-1])

    def __call__(self, t):
        out = np.empty(t.shape, np.float32)
        for i in range(0, len(t), 16):
            z = (self._c(t[i:i+16])-self.mean) @ self.inv
            out[i:i+16] = z.float().reshape(-1, *t.shape[1:]).cpu().numpy()
        return out


def b0_grid(ref, query):
    """Exact S7 B0 (patch NN, x30) with an external bank; every ref is legal."""
    x = np.concatenate([ref, query])
    starts = np.r_[np.arange(len(ref))*10**6, 10**12+np.arange(len(query))*60]
    return b0.score_patch_grid_variants(
        x, starts, np.arange(len(ref)), schemes=["B0"], device="cuda",
        query_batch=8, ref_batch=64, query_start=len(ref))["B0"]


def columns(f):
    z = torch.from_numpy(np.ascontiguousarray(f)).cuda().reshape(len(f), 15, 15, -1).mean(1)
    return F.normalize(z, dim=-1)


def reduce30(v):
    """v (nq, nr, c): keep the ceil(.3 nr) refs with lowest mean cost, average."""
    k = math.ceil(.3*v.shape[1])
    keep = v.mean(2).argsort(1)[:, :k]
    return torch.gather(v, 1, keep[..., None].expand(-1, -1, v.shape[2])).mean(1)


def ordered(rz, qz, which=("NN", "fixed", "roll", "perm")):
    """One reference window explains all query columns (v1 readouts)."""
    d = 1-torch.einsum("qid,rjd->qrij", qz, rz)
    n = d.shape[-1]
    idx = torch.arange(n, device=d.device)
    shifts = torch.stack([d[:, :, idx, (idx+h) % n] for h in range(n)], 2)
    out = {}
    if "NN" in which:
        out["NN"] = d.min(3).values
    out["fixed"] = shifts[:, :, 0]
    if "roll" in which:
        best = shifts.mean(3).argmin(2)
        out["roll"] = torch.gather(shifts, 2, best[..., None, None].expand(-1, -1, 1, n)).squeeze(2)
    if "perm" in which:
        dc = d.cpu().numpy()
        perm = np.empty(dc.shape[:3], np.float32)
        for q in range(dc.shape[0]):
            for r in range(dc.shape[1]):
                rows, cols = linear_sum_assignment(dc[q, r])
                perm[q, r, rows] = dc[q, r, rows, cols]
        out["perm"] = torch.from_numpy(perm).cuda()
    return {k: reduce30(v) for k, v in out.items()}


def window_scores(bank, tokens, starts, length):
    """All readouts for one query series against one fixed bank."""
    points = {}
    for li, layer in enumerate(LAYERS):
        for tag in ("r", "p", "q"):
            ref, pcw = bank[layer, tag]
            q = tokens[li]
            if tag == "q":
                q = q.astype(np.float16).astype(np.float32)
            if pcw is not None:
                q = pcw(q)
            grids = {"patch": b0_grid(ref, q)}
            grids.update({k: np.tile(v.cpu().numpy(), (1, 15)) for k, v in ordered(
                columns(ref), columns(q), ("fixed",) if tag == "q" else
                ("NN", "fixed", "roll", "perm")).items()})
            for k, g in grids.items():
                points[f"L{layer}{tag}_{k}"] = b0.patch_grids_to_official_points(
                    g, starts, length, H, device="cuda")
    return points


def make_bank(token_list):
    bank = {}
    for li, layer in enumerate(LAYERS):
        t = np.concatenate([x[li] for x in token_list])
        tq = t.astype(np.float16).astype(np.float32)
        pcw, pcwq = PCW(t), PCW(tq)
        bank[layer, "r"] = (t, None)
        bank[layer, "p"] = (pcw(t), pcw)
        bank[layer, "q"] = (pcwq(tq), pcwq)
    return bank


def segment_scores(ref, q):
    """ref (nR,4,225,d), q (nQ,4,225,d) torch. Cycle score = mean over stages."""
    out = {}
    rm, qm = F.normalize(ref.mean(2), dim=-1), F.normalize(q.mean(2), dim=-1)
    for k, v in ordered(rm, qm).items():
        out["mean_"+k] = v.mean(1)
    k = math.ceil(.3*len(ref))
    rp = F.normalize(ref, dim=-1).reshape(-1, ref.shape[-1])
    qp = F.normalize(q, dim=-1)
    unordered, fixed = [], []
    for c in range(len(q)):
        d = (1-qp[c].reshape(-1, q.shape[-1]) @ rp.T).reshape(4, 225, len(ref), 4, 225)
        best = d.min(4).values  # (4 query stages, 225, nR, 4 ref stages)
        same = torch.stack([best[i, :, :, i] for i in range(4)])
        for store, v in ((unordered, best.min(3).values), (fixed, same)):
            store.append(v.sort(2).values[..., :k].mean(2).mean())
    out["patch_any"], out["patch_same"] = torch.stack(unordered), torch.stack(fixed)
    return {m: v.cpu().numpy().tolist() for m, v in out.items()}


def segment_tokens(encode, pre, s):
    z = np.asarray(pre(np.asarray(s.x, float)), np.float64)
    cyc = cycles(s)
    images = render_spans(z, [span for _, spans in cyc for span in spans])
    t = encode(images).reshape(2, len(cyc), 4, 225, 896)
    return [c for c, _ in cyc], t, sha(images)


@torch.no_grad()
def run_config(encode, p, noise, manifest):
    rows = series(p, noise)
    name = f"P{p}_n{noise:.2f}"
    begin = time.monotonic()
    tokens, meta = {}, {}

    def window_tokens(n, s):
        t0 = time.monotonic()
        z, images = s4.render_views(s.x, encode.pre, encode.draw, .1, SCR)
        starts = np.arange(0, len(s.x)-239, 60)
        assert len(images) == len(starts) and starts[-1]+240 == len(s.x)
        t = encode(images)
        meta[n] = dict(x=sha(s.x), images=sha(images), tokens=[sha(t[0]), sha(t[1])],
                       W=240, S=60, starts=starts.tolist(), release=(starts+240).tolist(),
                       encode_s=time.monotonic()-t0)
        return t, starts, z, images

    for n, role, kind, cfg, s in rows:
        if role in ("R", "RJ"):
            tokens[n] = window_tokens(n, s)[0]
    first = [n for n, role, *_ in rows if role == "R"][0]
    s0 = [r[4] for r in rows if r[0] == first][0]
    z0, img0 = s4.render_views(s0.x, encode.pre, encode.draw, .1, SCR)
    parity = dict(render_spans_vs_render_views=float(np.abs(
        render_spans(z0, [(a, a+240) for a in range(0, len(z0)-239, 60)])-img0).max()))
    banks = {"S": make_bank([tokens[n] for n, role, *_ in rows if role == "R"]),
             "J": make_bank([tokens[n] for n, role, *_ in rows if role == "RJ"])}
    ref12 = np.concatenate([tokens[n][1] for n, role, *_ in rows if role == "R"])
    parity["pcw_vs_fit_pcw_official_L12_maxabs"] = float(np.abs(
        banks["S"][12, "p"][0]-b0.fit_pcw_official(ref12, harness_dir=H, scratch_dir=SCR)).max())
    del ref12, tokens
    points = {}
    for n, role, kind, cfg, s in rows:
        if role in ("R", "RJ"):
            continue
        t, starts, *_ = window_tokens(n, s)
        t0 = time.monotonic()
        for regime in ("S", "J"):
            if (role == "C" and regime == "J") or (role == "CJ" and regime == "S"):
                continue
            for k, v in window_scores(banks[regime], t, starts, len(s.x)).items():
                points[f"{n}|{regime}|{k}"] = v.astype(np.float32)
        meta[n]["score_s"] = time.monotonic()-t0
        print(name, n, round(time.monotonic()-begin), flush=True)
    del banks
    # Token-level permutation control (regime S only).
    t0 = time.monotonic()
    seg, segref = [], {}
    ref_rows = [(n, s) for n, role, kind, cfg, s in rows if role == "R"]
    ref_tok = [segment_tokens(encode, encode.pre, s)[1] for _, s in ref_rows]
    seg_bank = {}
    for li, layer in enumerate(LAYERS):
        t = np.concatenate([x[li] for x in ref_tok])  # (nR,4,225,d)
        pcw = PCW(t.reshape(-1, 225, 896))
        seg_bank[layer, "r"] = (torch.from_numpy(t).cuda(), None)
        seg_bank[layer, "p"] = (torch.from_numpy(pcw(t.reshape(-1, 225, 896)).reshape(t.shape)).cuda(), pcw)
    segref["n_ref_cycles"] = int(sum(len(x[0]) for x in ref_tok))
    del ref_tok
    events = {}
    for n, role, kind, cfg, s in rows:
        if role == "E" and kind in ("swap", "rotation"):
            events.setdefault((cfg["seed"], cfg["phase"]), []).append((cfg["event_cycle"], kind, n))
    for n, role, kind, cfg, s in rows:
        if not (role == "C" or (role == "E" and kind in ("normal", "jitter"))):
            continue
        starts, t, image_sha = segment_tokens(encode, encode.pre, s)
        meta[n]["segment_images"] = image_sha
        meta[n]["segment_tokens"] = [sha(t[0]), sha(t[1])]
        variants = [("orig", i, None, None) for i in range(len(starts))]
        if role == "E" and kind == "normal":
            for e, ekind, en in events.get((cfg["seed"], cfg["phase"]), []):
                c = starts.index(e*p-cfg["phase"])
                order = [0, 2, 1, 3] if ekind == "swap" else [1, 2, 3, 0]
                variants.append(("swapBC" if ekind == "swap" else "rotBCDA", c, order, en))
        for li, layer in enumerate(LAYERS):
            for tag in ("r", "p"):
                ref, pcw = seg_bank[layer, tag]
                q = t[li]
                if pcw is not None:
                    q = pcw(q.reshape(-1, 225, 896)).reshape(q.shape)
                q = torch.from_numpy(q).cuda()
                stack = torch.stack([q[i] if o is None else q[i][o] for _, i, o, _ in variants])
                for m, vals in segment_scores(ref, stack).items():
                    for (var, i, _, en), v in zip(variants, vals):
                        seg.append(dict(series=n, role=role, kind=kind, variant=var, cycle=i,
                                        cycle_start=starts[i], window_series=en,
                                        method=f"L{layer}{tag}_{m}", score=float(v)))
    segref["seconds"] = time.monotonic()-t0
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/f"{name}.npz", **points)
    (OUT/f"{name}_segments.json").write_text(json.dumps(seg))
    manifest[name] = dict(series=meta, parity=parity, segments=segref,
                          seconds=time.monotonic()-begin, dtypes=encode.dtypes,
                          peak_bytes=torch.cuda.max_memory_allocated(),
                          weights=encode.weights, commit=encode.commit)
    (OUT/f"{name}_manifest.json").write_text(json.dumps(manifest[name]))


def main():
    SCR.mkdir(exist_ok=True)
    encode = Encoder()
    manifest = {}
    for p in PERIODS:
        for noise in NOISES:
            if (OUT/f"P{p}_n{noise:.2f}_manifest.json").exists():
                continue
            run_config(encode, p, noise, manifest)
    (HERE/"DONE").write_text(time.strftime("%FT%T"))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        (HERE/"FAILED").write_text(traceback.format_exc())
        raise
