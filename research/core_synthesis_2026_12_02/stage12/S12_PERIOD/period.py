"""Freeze eligibility and decisions without opening any label array."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import correlate, detrend, find_peaks

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "S7_SRC_RERUN"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load(sid, field="x"):
    with np.load(SRC / f"core/S4_BENCH/data/series/{sha(sid)[:24]}.npz") as a:
        assert str(a["id"].item()) == sid
        return a[field].reshape(-1)


def peak(x, lo, hi):
    if hi < lo or not np.ptp(x):
        return None, None
    z = detrend(np.asarray(x, float))
    ac = correlate(z, z, method="fft")[len(z)-1:len(z)+hi+1]
    peaks = find_peaks(ac)[0]
    peaks = peaks[(peaks >= lo) & (peaks <= hi)]
    if not len(peaks) or ac[0] <= 0:
        return None, None
    p = int(peaks[np.argmax(ac[peaks])])
    return p, float(ac[p]/ac[0])


def windows(p, a):
    if p is None or a < .3:
        return False, None, None
    w = p * max(1, round(240/p))
    return True, p if 60 <= p <= 960 else None, w if 120 <= w <= 960 else None


def switches(x, cut, p):
    length = max(4*p, 960)
    current, pending, out = p, [], []
    for end in range(cut+60, len(x)+1, 60):
        if end < length:
            continue
        q, _ = peak(x[end-length:end], (p+1)//2, 2*p)
        if q is None or abs(q-current)*20 <= current:
            pending.clear()
            continue
        pending.append(q)
        pending = pending[-3:]
        if len(pending) == 3 and (max(pending)-min(pending))*20 <= min(pending):
            out.append([end-1, current, q])
            current, pending = q, []
    return out


def freeze(name, data):
    path = ROOT / name
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    (ROOT / (name+".sha256")).write_text(f"{digest}  {name}\n")
    print(name, digest, flush=True)


def frozen(name):
    data = (ROOT/name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == (ROOT/(name+".sha256")).read_text().split()[0]
    return data


if __name__ == "__main__":
    import io
    from test_period import synthetic
    synthetic()
    groups = {r["retained_id"]: r["group_id"] for r in csv.DictReader(
        (ROOT/"groups_v2.csv").open()) if r["retained_id"]}
    ordered = sorted(set(groups.values()), key=sha)
    assert len(groups) == 559 and len(ordered) == 226
    dev = {r["id"]: int(r["train_end"]) for r in csv.DictReader(
        (SRC/"core/S7/inputs/dev_series_v1.csv").open()) if r["id"] in groups}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow("id group_id half T train_end P0 acf reliable PER1 PERk".split())
    eligible = {}
    for sid, gid in sorted(groups.items()):
        x, cut = load(sid), dev[sid]
        p, a = peak(x[:cut], 10, min(1000, cut//3))
        ok, one, k = windows(p, a)
        writer.writerow([sid, gid, "dev" if gid in ordered[:113] else "validation",
                         len(x), cut, p, a, int(ok), one, k])
        if ok:
            eligible[sid] = (cut, p)
    freeze("periods.csv", buf.getvalue().encode())
    decisions = {sid: switches(load(sid), *args) for sid, args in eligible.items()}
    freeze("switches.json", json.dumps(decisions, sort_keys=True).encode())
