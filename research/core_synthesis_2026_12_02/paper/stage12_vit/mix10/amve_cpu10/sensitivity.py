"""Exploration only. Resample the normal bank while keeping every test file fixed."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import pr, sel, np, OUT, prev, world, rules


def stress(work):
    cal = pr.load_panel(work, "cal")
    cuts = sel.thresholds(cal)
    rec, intervals = [], []
    for panel in ("new", "shift"):
        data = pr.load_panel(work, panel)
        y = ev.labels(data)
        _, seen, missing = ev.baseline(data, y, 0)
        for tag in (ev.REF, ev.WIN, "BANK.ALL.10"):
            method, group, alpha = tag.split(".")
            j = pr.METHODS.index(method)
            evidence = data[2][:, 1, j]
            metrics = ev.metrics(y, seen, missing, data[1][:, 1, j])
            cats = [np.array([0 if group == "ALL" else x[3] for x in subset[0]])
                    for subset in (cal, data)]
            rng = np.random.default_rng(10190105)
            boot = {k: np.zeros(1000) for k in ("sent", "normal", "normal5", "clean_active", "long", "repeat")}
            for g in np.unique(cats[0]):
                null = cal[2][cats[0] == g, 1, j]
                size = len(null)
                idx = min(size, ((size+1)*(1000-int(alpha))+999)//1000)-1
                thresholds = np.partition(rng.choice(null, (1000, size)), idx, axis=1)[:, idx]
                cut, _, limit = cuts[group, int(g), int(alpha)]
                val = cut[1, j]
                test = cats[1] == g
                chosen = test & (evidence > val)
                ordered = np.argsort(evidence[test])
                boundary = np.searchsorted(evidence[test][ordered], thresholds, side="right")
                stats = ev.totals(metrics, chosen)
                rec.append(dict(panel=panel, method=tag, noise_bin=int(g), fit_count=size,
                                order=idx+1, ceiling=limit, cut=val, low=np.quantile(thresholds,.025),
                                high=np.quantile(thresholds,.975), files=test.sum(), clean=y[2][test].sum(), **stats))
                for key in boot:
                    cum = np.r_[0, np.cumsum(metrics[key][test][ordered])]
                    boot[key] += cum[-1]-cum[boundary]
            for k, vals in boot.items():
                intervals.append(dict(panel=panel, method=tag, metric=k, low=np.quantile(vals,.025),
                                      median=np.median(vals), high=np.quantile(vals,.975)))
    ev.save("tail", rec)
    ev.save("resampled", intervals)


if __name__ == "__main__":
    stress(Path(sys.argv[1]))
