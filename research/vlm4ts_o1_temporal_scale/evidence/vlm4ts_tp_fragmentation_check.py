"""E1 check: does the official VLM4TS evaluator reward fragmented detections?

CPU only, no model, no data download. Loads the official evaluator from a local
checkout of ZLHe0/VLM4TS (pinned SHA 8ab8c16414eb2c1a861dfc3e76f458180035a879;
the paper-era 0be0fc5 uses the same TP rule) and compares it with a
per-true-interval count (each true interval counted at most once, as in Orion's
unweighted contextual overlap F1). The upstream code is NOT copied into this repo.

Usage:
    git clone https://github.com/ZLHe0/VLM4TS.git /tmp/VLM4TS
    git -C /tmp/VLM4TS checkout 8ab8c16414eb2c1a861dfc3e76f458180035a879
    python vlm4ts_tp_fragmentation_check.py /tmp/VLM4TS

Expected output (2026-10-24):
    1 detection : repo F1=0.667  per-truth F1=0.667
    3 fragments : repo F1=0.857  per-truth F1=0.667
"""
import importlib.util
import pathlib
import sys


def load_official(root):
    path = pathlib.Path(root) / "src" / "evaluation" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("vlm4ts_evaluate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def overlap(a, b):
    return not (a[1] < b[0] or b[1] < a[0])


def per_truth_f1(truth, det):
    tp = sum(1 for g in truth if any(overlap(g, d) for d in det))
    fn = len(truth) - tp
    fp = sum(1 for d in det if not any(overlap(d, g) for g in truth))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    ev = load_official(sys.argv[1] if len(sys.argv) > 1 else ".")
    truth = [(10, 10), (50, 50)]
    cases = {
        "1 detection": [(9, 11)],
        "3 fragments": [(8, 10), (10, 10), (10, 12)],
    }
    for name, det in cases.items():
        repo = ev.evaluate_intervals(truth, det)["F1"]
        print(f"{name:12s}: repo F1={repo:.3f}  per-truth F1={per_truth_f1(truth, det):.3f}")


if __name__ == "__main__":
    main()
