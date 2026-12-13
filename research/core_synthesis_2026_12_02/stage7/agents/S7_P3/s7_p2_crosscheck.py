"""P4-A6 fail-early: before any GPU fit, recompute official VUS-PR for 20 fixed
IDs from the P2 OOF (and B0) point scores this chain will use, and require it to
match P2's own per-series evaluation within 1e-9. CPU only; no P3/P4 numbers."""
import json
from pathlib import Path

import numpy as np

import p2_eval

N_CHECK = 20
TOLERANCE = 1e-9
SEED = 202712140058


def sample_ids(ids, n=N_CHECK):
    ids = sorted(map(str, ids))
    pick = np.random.default_rng(SEED).choice(len(ids), size=min(n, len(ids)), replace=False)
    return [ids[i] for i in sorted(pick)]


def check(*, records, scores_by_method, labels_by_id, raw_x_by_id, s4_metrics,
          evaluation_path):
    """Return a JSON-safe receipt, or raise ValueError on any mismatch."""
    upstream = json.loads(Path(evaluation_path).read_bytes())["per_id_metrics"]
    by_id = {str(r["id"]): r for r in records}
    ids = sample_ids(by_id)
    metrics = p2_eval.official_metrics_by_id(
        records=[by_id[s] for s in ids],
        scores_by_method={m: {s: v[s] for s in ids} for m, v in scores_by_method.items()},
        labels_by_id={s: labels_by_id[s] for s in ids},
        raw_x_by_id={s: raw_x_by_id[s] for s in ids}, s4_metrics=s4_metrics)
    worst, bad = 0.0, []
    for method in scores_by_method:
        for sid in ids:
            diff = abs(float(metrics[method][sid]["VUS-PR"])
                       - float(upstream[method][sid]["VUS-PR"]))
            if not np.isfinite(diff) or diff > TOLERANCE:
                bad.append(f"{method}/{sid}: |diff|={diff!r}")
            worst = max(worst, diff) if np.isfinite(diff) else float("inf")
    if bad:
        raise ValueError("P2 OOF cross-check failed before training: " + "; ".join(bad[:5]))
    return dict(passed=True, n_ids=len(ids), ids=ids, methods=list(scores_by_method),
                tolerance=TOLERANCE, max_abs_diff=worst, evaluation=str(evaluation_path))


def synthetic_reference(path, **kwargs):
    """Dry runs only: write a serial reference shaped like P2's evaluation JSON."""
    metrics = p2_eval.official_metrics_by_id.__dict__.get(
        "serial", p2_eval.official_metrics_by_id)(**kwargs)
    Path(path).write_text(json.dumps(dict(per_id_metrics=metrics)))
    return str(path)
