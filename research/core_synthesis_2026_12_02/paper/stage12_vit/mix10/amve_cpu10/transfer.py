"""Independent nuisance controls, fixed after dev and before held-out scoring."""
import sys
import gzip
import io
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import pr, sel, np, OUT, prev, atomic, pack, digest, world

TAGS = [ev.REF, "BANK.ALL.10", "FILE.NOISE.5", ev.WIN, "BANK.NOISE.1"]


def extra(work):
    """Match the shift nuisance model, never the test maps themselves."""
    t = time.monotonic()
    code = digest(pack([pr.validate(), digest(Path(__file__).read_bytes())]))
    ref = pr.fit()
    folder = work/"null"
    folder.mkdir(exist_ok=True)
    rows, all_scores = [], []
    pins = {}
    for first in range(8192, 10240, 256):
        out = folder/f"{first}.gz"
        if not out.exists():
            part = []
            for r in range(first, first+256):
                b = (r//8+3*r) % 16
                x = next(pr.views("shift", r, b))
                locks = pr.frozen(x)
                _, z, noise = pr.long_maps(x[4:], ref, locks[:1])
                part.append([r, 4*b, x.shape[1], noise, z[1].tolist()])
            blob = gzip.compress(pack([code, part]), mtime=0)
            atomic(out, digest(blob).encode()+b"\n"+blob)
        payload = out.read_bytes()
        assert payload[:65] == digest(payload[65:]).encode()+b"\n"
        tag, part = prev.load(gzip.decompress(payload[65:]))
        assert code == tag and [r[0] for r in part] == list(range(first, first+256))
        pins[out.name] = digest(payload)
        rows.extend([r[:4] for r in part])
        all_scores.extend([r[4] for r in part])
    assert set(pins) == {x.name for x in folder.glob("*.gz")}
    atomic(OUT/"null.json", pack(pins)+b"\n")
    print("extra normal calibration", len(rows), time.monotonic()-t, flush=True)
    # Only support 61 of the first baseline is queried.
    return rows, np.repeat(np.array(all_scores)[:, None, :], 2, axis=1)


def compute(work):
    if not (OUT/"null.json").exists():
        raise ValueError("run null stage first")
    shifted, z = extra(work)
    rows, _, cal = pr.load_panel(work, "cal")
    original = sel.thresholds((rows, None, cal[:, :2]))
    adapted = sel.thresholds((shifted, None, z))
    blend = sel.thresholds((rows+shifted, None, np.concatenate((cal[:, :2], z))))
    results = []
    for panel in ("dev", "new", "shift", "old"):
        data = pr.load_panel(work, panel)
        truth = ev.labels(data)
        _, seen, remaining = ev.baseline(data, truth, 0)
        for name in TAGS:
            j = pr.METHODS.index(name.split(".")[0])
            m = ev.metrics(truth, seen, remaining, data[1][:, 1, j])
            a, b, c = [sel.getcut(k, data[0], 1, name) for k in (original, adapted, blend)]
            before = data[2][:, 1, j] > a
            for threshold, cut in (("initial", a), ("shifted", b), ("mixture", c), ("max", np.maximum(a, b))):
                after = data[2][:, 1, j] > cut
                results.append(dict(panel=panel, method=name, threshold=threshold,
                                    **ev.pair(m, after, m, before)))
    ev.save("transfer", results)


if __name__ == "__main__":
    pr.validate()
    (extra if sys.argv[2] == "null" else compute)(Path(sys.argv[1]))
