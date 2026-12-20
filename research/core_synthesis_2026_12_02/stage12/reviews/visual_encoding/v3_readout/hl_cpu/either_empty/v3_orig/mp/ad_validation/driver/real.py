"""Previously exposed real cohorts. Label parsing is confined to truth()."""
import ast
import importlib.util
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import cohorts
import cohort

ROOT = Path.home() / "vlm4ts_phase_r"
ARCHIVE = Path.home() / "explore_2612"
INVENTORY = ARCHIVE / "S12_PAPER11/inventory.csv"
DATA = ARCHIVE / "S12_EITHER_EMPTY_1220b/data"
EXTERNAL = cohort.ROOT / "external.csv"
SHAPE = cohort.ROOT / "review/tables/shape.csv"
GP = ROOT / "e_expand_scripts/g1_pilot_metrics.py"


def _paper():
    assert cohort.digest(INVENTORY) == "c9cbfce4481ae77c1614cf75ed9f4e41c42460cb7e27ba08080ed2964dfac11c"
    fields = "dataset series T windows raw file_sha input_sha dev".split()
    d = pd.read_csv(INVENTORY, usecols=fields, keep_default_na=False)
    assert len(d) == d.series.nunique() == 492 and d.dataset.nunique() == 11
    assert d.dev.ne("").sum() == 69
    repeated = d[d.input_sha.duplicated(False)].groupby("input_sha")
    assert {tuple(g.series) for _, g in repeated} == {
        ("YAHOOA1_real_12", "YAHOOA1_real_33"),
        ("YAHOOA1_real_18", "YAHOOA1_real_49"),
        ("YAHOOA1_real_24", "YAHOOA1_real_53"),
        ("A3Benchmark-TS4", "A4Benchmark-TS4"),
    }
    for r in d.itertuples():
        path = ROOT / r.raw
        assert cohort.digest(path) == r.file_sha
        x = pd.read_csv(path).value.to_numpy(float)
        yield r.dataset, r.series, x, r, bool(r.dev)


def _external_names():
    # cohort.real exposes only the old key. Recover and verify its archive member.
    with zipfile.ZipFile(DATA / "public.zip") as bundle:
        names = [name for name in bundle.namelist() if name.endswith(".out")]
    names.extend(entry[0] for entry in cohort.V2.values())
    return {cohorts._id(name): Path(name).name for name in names}


def _external():
    assert cohort.digest(EXTERNAL) == "521ac318f62261c97f646e386ddf38acd4f5b19fb687dedeb139ebbde967c62f"
    names = _external_names()
    d = pd.read_csv(EXTERNAL)
    assert len(d) == d.key.nunique() == 42 and d.source.nunique() == 6
    for r, (old, x, y) in zip(d.itertuples(index=False), cohort.real(DATA, labels=False), strict=True):
        assert old == r._asdict() and y is None
        yield r.source, names[r.key], x, r, False


def rows(batch):
    """Yield value-only model metadata, values and separate registration fields."""
    if batch not in cohorts.REAL:
        raise ValueError("Unregistered batch")
    data = _paper() if batch == "R_P11" else _external()
    for source, name, x, r, dev in data:
        x = np.ascontiguousarray(x, dtype="<f8")
        assert x.ndim == 1 and len(x) >= 660 and np.isfinite(x).all() and x.min() < x.max()
        assert len(x) == r.T and 1 + (len(x)-240)//60 == r.windows
        assert cohort.sha(x.tobytes()) == r.input_sha
        key = cohorts._id(f"ad-v1/{batch}/{source}/{name}")
        meta = dict(cohort=batch, seed=None, source=source, group=source, key=key, pair=key,
                    T=r.T, windows=r.windows, input_sha256=r.input_sha)
        yield meta, x, dict(name=name, raw_file_sha256=r.file_sha, dev_overlap=int(dev))


def _paper_truth():
    # This copy of gp is byte-identical to the first one on PAPER11's import path.
    assert cohort.digest(GP) == "8ba0d15b7859f47e012c3e070a82b82ea74ac4e4a0cde51b51738e89870c70a8"
    spec = importlib.util.spec_from_file_location("g1_pilot_metrics", GP)
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)
    labels = {}
    counts = pd.read_csv(INVENTORY, usecols=["series", "events", "positive"]).set_index("series")
    for source, name, x, r, _ in _paper():
        folder = (ROOT / r.raw).parent
        if folder not in labels:
            a = pd.read_csv(folder / "anomalies.csv")
            labels[folder] = dict(zip(a.signal, a.events.apply(ast.literal_eval), strict=True))
        T, intervals, y = gp.labels(folder, name, labels[folder])
        assert T == len(x) == r.T
        assert (len(intervals), y.sum()) == tuple(counts.loc[name])
        yield source, name, T, y, len(intervals)


def _external_truth():
    assert cohort.digest(SHAPE) == "99d5da44b3788f9b8693e7d7739ced74385575736ab519465619344e2b78990d"
    shape = pd.read_csv(SHAPE, usecols=["source", "key", "T", "events"]).drop_duplicates()
    assert len(shape) == shape.key.nunique() == 42
    counts = shape.set_index("key")
    names = _external_names()
    expected = pd.read_csv(EXTERNAL).to_dict("records")
    for r, (old, _, y) in zip(expected, cohort.real(DATA, labels=True), strict=True):
        assert r == old
        ref = counts.loc[r["key"]]
        assert (ref.source, ref["T"]) == (r["source"], r["T"])
        yield r["source"], names[r["key"]], r["T"], y, int(ref.events)


def truth(batch):
    data = {"R_P11": _paper_truth, "R_EXT6": _external_truth}[batch]()
    out = {}
    for i, (source, name, T, y, events) in enumerate(data):
        key = cohorts._id(f"ad-v1/{batch}/{source}/{name}")
        assert key not in out and y.dtype == bool and y.shape == (T,)
        assert np.count_nonzero(np.diff(np.r_[False, y, False])) == 2 * events
        out[key] = dict(y=y, side="real", pair=key, T=T, family=source, group=source,
                        dataset=source, name=name, events=events, start=None, end=None,
                        width=None, sign=None, strength=None, i=i)
    return out
