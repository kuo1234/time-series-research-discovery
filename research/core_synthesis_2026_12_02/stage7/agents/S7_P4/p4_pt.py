"""P4-A2 fixed point expert. Time is axis zero; no labels are loaded."""
import hashlib

import numpy as np

ARM = "P4-ROUTE+PT"
COLUMN = "PT-column-only"
LEGACY = "PT-A2-tail"
SEED = 202712132345


def point_expert(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty T x C series")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        d = np.diff(x, axis=0, prepend=x[:1])
        jump = np.abs(d - np.median(d, axis=0))
        scale = 1.4826 * np.median(jump, axis=0)
        zero = scale == 0
        if zero.any():
            lo, hi = np.percentile(d[:, zero], [25, 75], axis=0)
            scale[zero] = (hi - lo) / 1.349
        jump[:-1] = np.maximum(jump[:-1], jump[1:])
        z = np.divide(jump, scale, where=scale > 0, out=np.zeros_like(jump))
        return z.max(axis=1)


def augment(item, scores):
    from scipy.stats import rankdata
    from p4_route import data, require, FIXED
    require(item.expert_names == FIXED and scores.shape == (item.length,)
            and np.isfinite(scores).all() and (scores >= 0).all(), "invalid PT inputs")
    grid = data.point_scores_to_grid_max(scores, item.starts)
    stats = data.grid_context_stats([grid, grid])[:3]
    logits = data.point_scores_to_column_rank_logits(scores, item.starts)
    item.expert_logits = np.concatenate((item.expert_logits, logits[..., None]), axis=-1)
    item.sequence_stats = np.concatenate((item.sequence_stats, stats))
    item.expert_names = (*FIXED, "PT")
    item.pt_rank = (rankdata(scores, method="average") - .5) / item.length


def predict(model, item, ctx, device, *, controls=None, sid=None):
    """Center ranks in each original window column before P2 overlap stitching."""
    import torch
    from p4_route import p2
    windows, bases, gates = [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(item.starts), 64):
            batch = slice(start, start + 64)
            starts = item.starts[batch]
            def tensor(x):
                return torch.as_tensor(x, dtype=torch.float32, device=device)
            cols, weights, _ = model(tensor(item.tokens[batch]), tensor(item.expert_logits[batch]),
                tensor(ctx).expand(len(starts), -1), tensor(item.hidden_mean).expand(len(starts), -1),
                return_gate=True)
            gate = weights.cpu().numpy()
            base = torch.sigmoid(cols.repeat_interleave(16, dim=1)).cpu().numpy()
            bases.append(base)
            ranks = item.pt_rank[starts[:, None] + np.arange(240)].reshape(-1, 15, 16)
            correction = gate[:, :, 6:7] * (ranks - ranks.mean(axis=-1, keepdims=True))
            windows.append(base + correction.reshape(-1, 240))
            gates.append(gate)
    covered = int(item.starts[-1]) + 240
    column = p2.stitch_window_probabilities(np.concatenate(bases), item.starts, item.length)
    corrected = np.concatenate(windows)
    score = column.copy()
    score[:covered] = p2.stitch_window_probabilities(corrected, item.starts, covered)
    if controls is not None:
        controls.setdefault(COLUMN, {})[sid] = column
        controls.setdefault(LEGACY, {})[sid] = p2.stitch_window_probabilities(
            corrected, item.starts, item.length)
    return score, np.concatenate(gates).mean(axis=(0, 1), dtype=np.float64).astype(np.float32)


def tail_flips(before, after):
    """Point alarms: top ceil(1% T), earlier index first on ties (not window NMS)."""
    rows = {}
    for sid, old in before.items():
        n = len(old)
        covered = 240 + ((n - 240) // 60) * 60
        k = (n + 99) // 100
        def alarms(x):
            return {int(i) for i in np.argsort(-x, kind="stable")[:k] if i >= covered}
        a, b = alarms(old), alarms(after[sid])
        rows[sid] = dict(tail=n-covered, before=len(a), after=len(b), entered=len(b-a),
                         exited=len(a-b), flipped=len(a ^ b))
    return dict(rule="top ceil(T/100) points, earlier ties first", per_id=rows,
                totals={k: sum(row[k] for row in rows.values()) for k in next(iter(rows.values()))})


def build():
    from run_p4_unattended import CORE, ROOT, POOL, data, read, require, s7, save, resources
    out = ROOT / "PT"
    out.mkdir(exist_ok=True)
    source = POOL / "s7_data_receipt_source_repair_20261212_retry3.json"
    receipt = read(source)
    folder = CORE / "S7/inputs"
    pool, _ = s7.build_cohort_metadata(folder / "dev_series_v1.csv", folder / "groups_v1.csv",
                                      folder / "p5_training_lineage_exclusion_v1.csv")
    ids = sorted(r["id"] for r in pool)
    require(len(set(ids)) == len(ids) == 589 and
            data.id_list_sha256(ids) == receipt["cohort_ids_sha256"], "wrong PT pool")
    path = out / "PT.npz"
    require(not path.exists(), "PT archive already present")
    scores, hashes = {}, {}
    for i, sid in enumerate(ids):
        if i % 20 == 0:
            resources.wait_for_launch_memory()
        entry = receipt["entries"][sid]
        src = CORE / "S4_BENCH/data/series" / entry["npz_file"]
        require(entry["id"] == sid and data.file_sha256(src) == entry["npz_sha256"], sid)
        with np.load(src, allow_pickle=False) as archive:
            x = np.ascontiguousarray(archive["x"], dtype=np.float64)
        require(list(x.shape) == entry["x_shape"] and
                hashlib.sha256(x.tobytes()).hexdigest() == entry["x_float64_sha256"], sid)
        scores[sid] = point_expert(x)
        hashes[sid] = hashlib.sha256(scores[sid].tobytes()).hexdigest()
    tmp = out / "PT.tmp.npz"
    np.savez(tmp, **scores)
    with np.load(tmp, allow_pickle=False) as check:
        require(sorted(check.files) == ids and all(np.array_equal(check[s], scores[s]) for s in ids),
                "PT archive round trip failed")
    tmp.replace(path)
    digest = data.file_sha256(path)
    save(out / "scores.json", dict(sha256=digest, n_ids=len(ids), per_id_sha256=hashes,
         ids_sha256=data.id_list_sha256(ids), source_sha256=data.file_sha256(source)))
    print(len(ids), path, digest)


if __name__ == "__main__":
    build()
