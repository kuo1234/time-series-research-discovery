"""E1 (revised v2): VLM4TS evaluator vs Orion PUBLIC contextual entry on legal predictions.

Supersedes the v1 check, whose 'fragment' toy used mutually overlapping predictions
that ViT4TS Stage 1 cannot emit (Reviewer comment on #20, 2026-10-24).

CPU only; no model, no data. Nothing from upstream is copied into this repo.
  - VLM4TS evaluator: <vlm4ts_root>/src/evaluation/evaluate.py at 8ab8c16 (paper-era
    0be0fc5 evaluation_utils.window_wise_metrics has the same TP rule).
  - Orion: <orion_root>/orion/evaluation/{common,contextual}.py at
    10b76ac4830af1750c67c85e002a0f36f4395807, called through contextual_f1_score(),
    which _pad()s inclusive [s, e] to [s, e+1) before overlap tests.
Legal Stage-1 predictions are produced the way compute_detection_intervals() does with
anomaly_padding=0: contiguous runs of a boolean mask, so they never overlap or touch.

Usage:
    python e1_evaluator_toys.py <vlm4ts_root> <orion_root> [out.csv]
"""
import importlib.util
import pathlib
import sys

T = 100  # toy series length; start=0, end=T-1 for Orion weighted mode


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runs_from_mask(mask):
    """Contiguous True runs as inclusive (start, end); mirrors Stage-1 interval extraction."""
    out, start = [], None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def legal_preds(intervals):
    mask = [False] * T
    for s, e in intervals:
        for i in range(s, e + 1):
            mask[i] = True
    preds = runs_from_mask(mask)
    assert preds == sorted(intervals), f"not producible by Stage 1: {intervals} -> {preds}"
    return preds


CASES = [
    # id, description, truths, predictions, legal_stage1
    ("T1", "point truth inside prediction", [(10, 10)], [(9, 11)], True),
    ("T2", "point truth at prediction start (v1 claimed Orion miss)", [(5, 5)], [(5, 8)], True),
    ("T3", "prediction adjacent after point truth", [(10, 10)], [(11, 13)], True),
    ("T4", "prediction adjacent before point truth", [(10, 10)], [(7, 9)], True),
    ("T5", "one prediction covers two point truths", [(10, 10), (12, 12)], [(9, 13)], True),
    ("T6", "A3-like: 3 point truths, 2 hits + 1 false alarm", [(10, 10), (40, 40), (70, 70)], [(9, 11), (39, 41), (90, 92)], True),
    ("T7", "long truth, 3 disjoint fragments, no miss", [(10, 30)], [(10, 12), (15, 17), (20, 22)], True),
    ("T8", "long truth, 3 disjoint fragments + 1 missed point truth", [(10, 30), (50, 50)], [(10, 12), (15, 17), (20, 22)], True),
    ("T9", "long truth, 3 disjoint fragments + 1 false alarm", [(10, 30)], [(10, 12), (15, 17), (20, 22), (60, 62)], True),
    ("S1", "OVERLAPPING predictions (Stage-2-like only; not Stage 1)", [(10, 10), (50, 50)], [(8, 10), (10, 10), (10, 12)], False),
]


def main():
    vroot = pathlib.Path(sys.argv[1])
    oroot = pathlib.Path(sys.argv[2])
    out_csv = sys.argv[3] if len(sys.argv) > 3 else None
    ev = load_module(vroot / "src" / "evaluation" / "evaluate.py", "vlm4ts_evaluate")
    sys.path.insert(0, str(oroot))
    from orion.evaluation import contextual as oc  # noqa: E402

    rows = []
    for cid, desc, truth, pred, legal in CASES:
        if legal:
            pred = legal_preds(pred)
        repo = ev.evaluate_intervals(truth, pred)["F1"]
        try:
            o_u = oc.contextual_f1_score(truth, pred, start=0, end=T - 1, weighted=False)
        except ZeroDivisionError:
            o_u = 0.0
        o_w = oc.contextual_f1_score(truth, pred, start=0, end=T - 1, weighted=True)
        o_u = 0.0 if o_u != o_u else o_u  # Orion returns NaN when P=R=0
        o_w = 0.0 if o_w != o_w else o_w
        rows.append((cid, desc, legal, round(repo, 3), round(o_u, 3), round(o_w, 3)))
    header = "case,description,legal_stage1,vlm4ts_repo_F1,orion_unweighted_F1,orion_weighted_F1"
    lines = [header] + [",".join([c, f'"{d}"', str(l), str(a), str(b), str(w)]) for c, d, l, a, b, w in rows]
    print("\n".join(lines))
    if out_csv:
        pathlib.Path(out_csv).write_text("\n".join(lines) + "\n", encoding="utf-8")
    # self-checks that the revised E1 statements rest on
    r = {c: (a, b) for c, _, _, a, b, _ in rows}
    assert r["T2"] == (1.0, 1.0), "endpoint case must be a hit in both"
    assert r["T6"][0] == r["T6"][1], "point truths: no inflation with legal predictions"
    assert r["T8"][0] > r["T8"][1] and r["T9"][0] > r["T9"][1], "long truth fragments inflate repo F1"
    print("self-checks passed")


if __name__ == "__main__":
    main()
