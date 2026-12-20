"""CPU preflight; optional --regress runs only four OLD examples on CUDA."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts


def short(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]


def test_inputs(old=None):
    expected = cohorts.manifest("OLD")
    if old:
        if old.suffix == ".zip":
            with zipfile.ZipFile(old) as z:
                raw = z.read("seal.json")
        else:
            raw = old.read_bytes()
        # Pinned from the released mp_full.zip.
        assert hashlib.sha256(raw).hexdigest() == "5a4db05f95b05b7b1213358ebc9b0028936518ef7ad651883467a5347336e50f"
        for m, r in zip(expected.to_dict("records"), json.loads(raw)["receipts"], strict=True):
            assert m["input_sha256"] == r["input_sha"]
            assert all(m[k] == r[k] for k in ("key", "pair", "source", "windows", "T"))
    keys, values = set(expected.key), set(expected.input_sha256)
    assert len(keys) == len(values) == 576
    smoke = list(cohorts.inputs("SMOKE"))
    first = cohorts.manifest("S1")
    assert len(smoke) == 9 and smoke[-1][0]["windows"] == 20
    np.testing.assert_array_equal(smoke[-1][1], smoke[0][1][:-7])
    assert cohorts.truth("SMOKE")[smoke[-1][0]["key"]]["side"] == "tail"
    for batch, n in (("SMOKE", 9), ("S1", 576), ("S2", 576), ("S3", 576), ("Q", 544)):
        d = cohorts.manifest(batch)
        assert list(d) == "cohort seed source group key pair T windows input_sha256 status".split()
        assert len(d) == d.key.nunique() == d.input_sha256.nunique() == n
        assert keys.isdisjoint(d.key) and values.isdisjoint(d.input_sha256)
        keys.update(d.key)
        values.update(d.input_sha256)
        if batch == "SMOKE":
            continue
        assert d.pair.value_counts().eq(2).all()
        t = cohorts.truth(batch)
        if batch == "Q":
            assert d.group.nunique() == 96 and set(d.source) == {"square_q"}
            assert Counter(v["condition"] for v in t.values()) == dict(outside=192, inside=192, cross=160)
        else:
            assert len(d.groupby("source")) == 4 and d.groupby("source").pair.nunique().eq(72).all()
            assert Counter(v["width"] for v in t.values()) == dict.fromkeys((1, 2, 8, 24, 60, 120), 96)
        it = cohorts.inputs(batch)
        for (m, x), (p, z) in zip(it, it, strict=True):
            assert set(m) == set(d) - {"status"} and x.dtype.str == "<f8"
            v, u = t[m["key"]], t[p["key"]]
            a, b = v["start"], v["end"]
            assert a >= 240 and b <= len(x) - 240
            assert not v["y"].any() and u["y"].dtype == bool
            assert m["pair"] == p["pair"] == v["pair"] == u["pair"]
            np.testing.assert_array_equal(np.flatnonzero(u["y"]), np.arange(a, b))
            np.testing.assert_array_equal(x != z, u["y"])
            np.testing.assert_allclose(z[a:b] - x[a:b], v["sign"] * v["strength"] * x.std())
            if batch != "Q":
                prefix = f"ad-v1/{batch}/{m['seed']}/{m['source']}/{len(x)}/{v['i']}"
                assert m["pair"] == short(prefix)
                assert [m["key"], p["key"]] == [short(prefix + s) for s in ("/0", "/1")]
                continue
            w, h, s, r = (v[k] for k in ("width", "h", "s", "r"))
            rng = np.random.default_rng([2026122104, w, h, int(s > 0), r])
            assert a == rng.integers(720, 2160)
            plateau = np.rint(x - rng.normal(0, 0.16, 2880)).astype(int)
            edges = np.flatnonzero(np.diff(plateau)) + 1
            assert np.all(np.diff(edges) == 144) and set(plateau) == {-1, 1}
            if v["condition"] == "cross":
                assert w > 1 and a + w // 2 in edges and plateau[a + w // 2] == s * (-1)**r
            else:
                assert np.all(plateau[a:b] == (s if v["condition"] == "outside" else -s))
    assert expected.equals(cohorts.manifest("OLD"))
    assert first.equals(cohorts.manifest("S1"))
    print("PASS inputs, geometry, isolation, uniqueness", len(keys), "released seal checked:", bool(old))


def _stub_detect(points, T):
    assert len(points) == 29 and points["A"].shape == (T,)
    return [dict(start=0, end=1)], [dict(peak=0, score=1/3)]


def test_storage():
    import export
    import scores
    import seal
    from unittest.mock import patch

    stub = SimpleNamespace(predict=_stub_detect, ALARM_COLUMNS=["start", "end"],
                           MARKER_COLUMNS=["peak", "score"])
    with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, detect=stub):
        work = Path(temp) / "SMOKE"
        work.mkdir()
        d = cohorts.manifest("SMOKE")
        d["status"] = "ok"
        d.to_csv(work / "manifest.csv", index=False)
        spec = dict(batch="SMOKE", seed=cohorts.SEEDS["SMOKE"], code=scores.code_hashes(),
                    packages={}, python="test", cuda="test", device_name="test",
                    manifest_sha256=scores.manifest_hash(d), impl_sha="test", plan_sha=scores.PLAN_SHA)
        (work / "predict_config.json").write_bytes(scores.dump(spec))
        for m in d.to_dict("records"):
            scores.store(work, m, {name: np.arange(m["T"], dtype="<f8") for name in scores.NAMES})
            assert len(scores.read(work, m)) == 29
        receipt = work / "local" / (m["key"] + ".json")
        data = receipt.read_bytes()
        obj = json.loads(data)
        obj["scores"]["A"] = "0"*64
        receipt.write_bytes(scores.dump(obj))
        with np.testing.assert_raises(ValueError):
            scores.read(work, m)
        receipt.write_bytes(data)
        seal.run(work)
        with np.testing.assert_raises(FileExistsError):
            seal.run(work)
        assert len(json.loads((work / "seal.json").read_bytes())["receipts"]) == 9
        # Integration fixture uses only synthetic dummy vectors in a temporary SMOKE.
        (work / "predict.log").write_text("test\n")
        (work / "checks.json").write_text("{}\n")
        for folder, names in [
            (work / "tables", "per_series thresholds by_source events markers overlap index lag fp_controls pairs"),
            (work.parent / "summary", "decisions contrasts coverage"),
        ]:
            folder.mkdir()
            for name in names.split():
                (folder / (name + ".csv")).write_text("key,count\nexample,1\n")
        with patch.object(cohorts, "FORMAL", ("SMOKE",)):
            export.run(work.parent, "test", "test")
        assert len(list(work.parent.glob("upload.*/ad_v1_*.zip"))) == 2
        assert len(list(work.parent.glob("export/SMOKE_points/local/*.npz"))) == 9
    print("PASS roundtrip, tampering, stub seal, overwrite refusal")


def test_export():
    import export
    import gzip
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "results"
        src.mkdir()
        f = src / "table.csv.gz"
        for unsafe in ("192." + "0.2.1", "/" + "home/test", "sk-" + "x"*40, "2001:db8:" + ":1"):
            f.write_bytes(gzip.compress(unsafe.encode()))
            with np.testing.assert_raises(ValueError):
                export.scan(f)
        export._private("a[1:" + ":2]", python=True)
        with np.testing.assert_raises(ValueError):
            export._private("address = '2001:" + "db8:" + ":1'", python=True)
        f.write_bytes(gzip.compress(b"alpha,arm\n0.1,A\n"))
        link = src / "alias"
        link.symlink_to(f)
        with np.testing.assert_raises(ValueError):
            export.pack(src, root)
        link.unlink()
        archive = export.pack(src, root)
        export.verify(archive)
        with archive.open("ab") as stream:
            stream.write(b"x")
        with np.testing.assert_raises(ValueError):
            export.verify(archive)
    print("PASS privacy, symlink refusal, archive verification, tampering")


def regress(args):
    import predict
    import scores
    import torch

    predict.cuda_setup()
    from signals import ms, trial
    import encode
    eu = trial.load_eu(args.eu)
    weights = encode.load(args.model, "cuda")
    seen, diffs = set(), {}
    with torch.inference_mode():
        for m, x in cohorts.inputs("OLD"):
            if m["source"] in seen or m["T"] != 1440:
                continue
            with tempfile.TemporaryDirectory(dir=args.regress) as folder:
                scratch = Path(folder)
                out = predict.compute(m["key"], x, weights, eu, scratch, 16)
                ref = ms.run(scratch / (m["key"] + "_full.npy"), m, "full", eu)
                with np.load(args.old.parent / "local" / (m["key"] + ".npz"), allow_pickle=False) as old:
                    assert set(old.files) == set(scores.NAMES) - {"A00", "A01", "A10", "A11"}
                    refs = {name: old[name] for name in old.files}
                refs.update(A00=ref["full_zero"], A11=ref["full_MS"])
                for k, arr in refs.items():
                    diffs[k] = max(diffs.get(k, 0.0), float(np.max(np.abs(arr-out[k]))))
                scores.validate(out, m["T"])
                print("OLD", m["source"], m["key"])
            seen.add(m["source"])
            if len(seen) == 4:
                break
    print("MAX_ABS", json.dumps(diffs, sort_keys=True))
    assert len(seen) == 4 and len(diffs) == 27 and max(diffs.values()) == 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path)
    parser.add_argument("--regress", type=Path, help="scratch parent for CUDA regression")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--eu", type=Path)
    args = parser.parse_args()
    if args.regress:
        regress(args)
    else:
        test_inputs(args.old)
        test_storage()
        test_export()
