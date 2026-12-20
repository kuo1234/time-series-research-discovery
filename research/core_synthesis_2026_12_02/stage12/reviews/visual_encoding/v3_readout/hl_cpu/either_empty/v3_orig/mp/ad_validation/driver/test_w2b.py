"""CPU-only checks for the exposed real batches. No encoding."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect as d
import evaluate as ev
import scores
import stats


def test_groups():
    ix = stats.enumeration(6)
    assert ix.shape == (6**6, 6) and len(np.unique(ix, axis=0)) == 6**6
    rng = np.random.Generator(np.random.PCG64(4217302))
    expected = rng.integers(11, size=(10000, 11))
    np.testing.assert_array_equal(stats.enumeration(11), expected)
    z = stats.stability(np.arange(11.), list("abcdefghijk"))
    assert z["draws"] == 10000 and z["drop_min"] == 4.5
    assert z["low"] == np.quantile(expected.mean(axis=1), .025)


def test_real():
    import cohorts
    import export
    import paper
    import seal
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)/"R_EXT6"
        root.mkdir()
        records, truth = [], {}
        rng = np.random.default_rng(29)
        for i, source in enumerate(("x", "x", "y")):
            key = f"{i:024x}"
            m = dict(key=key, cohort="R_EXT6", source=source, group=source, T=720, windows=9,
                     pair=key, seed=None, input_sha256=scores.sha(key.encode()), status="ok")
            y = np.zeros(720, bool)
            if not i:
                y[0] = y[100:118] = y[-1] = True
            truth[key] = dict(y=y, side="real", family=source, dataset=source, name="unused",
                              T=len(y), pair=key, group=source, start=None, end=None, i=i,
                              events=len(d.intervals(y)), width=None, sign=None, strength=None)
            v = {k: rng.normal(size=len(y)) for k in d.POINTS}
            v.update(A11=v["A"], B11=v["B"], D111=v["D"])
            scores.store(root, m, v)
            records.append(m)
        manifest = pd.DataFrame(records)
        manifest.to_csv(root/"manifest.csv",index=False)
        spec = dict(batch="R_EXT6", seed=None, code=scores.code_hashes(), packages={},
                    python="test", cuda="test", device_name="test", impl_sha="test",
                    manifest_sha256=scores.manifest_hash(manifest), plan_sha=scores.PLAN_SHA)
        (root/"predict_config.json").write_bytes(scores.dump(spec))
        with (patch.dict(ev.REAL_COUNTS, R_EXT6=3), patch.object(cohorts,"manifest",return_value=manifest),
              patch.object(cohorts,"truth",return_value=truth), patch.object(paper,"compare",return_value={})):
            seal.run(root)
            for workers in (1, 2):
                ev.run(root, "R_EXT6", ev.digest(root/"seal.json"),workers)
                checks = json.loads((root/"checks.json").read_bytes())
                if workers == 1:
                    expected = checks["tables"]
                    (root/"tables").rename(root/"serial")
                    (root/"checks.json").rename(root/"serial.json")
                else:
                    assert checks["tables"] == expected
        assert checks["pairs"] == 0 and not {"pairs.csv.gz","square.csv.gz"}.intersection(expected)
        for name in expected:
            cols = pd.read_csv(root/"tables"/name, nrows=0).columns
            assert not {"start","end","y","projected_peak","projected_cover","name"}.intersection(cols)
        def read(name):
            return pd.read_csv(root/"tables"/(name+".csv.gz"), dtype={"key":str})
        s, e, m = map(read, ("per_series","events","markers"))
        assert set(e.event) == {0,1,2} and set(e.width) == {1,18}
        assert s.side.eq("real").all() and set(s.events) == {0,3}
        normal = s[s.events==0]
        assert normal.normal_n.eq(1).all() and normal.normal_fp.equals(normal.FP)
        assert (normal.normal_alerted == (normal.FP>0)).all()
        assert m.loc[m.source=="y","coverage_status"].eq("INSUFFICIENT").all()
        fp = read("fp_controls")
        assert (fp.one_peak+fp.two60_peak+fp.long_peak == fp.peak).all()
        comp, decisions = stats.real_summary(s,m,ev.thresholds(s))
        assert set(comp.population) == {"all","event_groups"}
        assert set(comp[comp.population=="event_groups"].groups) == {1}
        assert decisions[decisions.test=="stable_F1max"].status.eq("INSUFFICIENT").all()
        assert decisions.exposure.eq("exposed; A+D selection data; circular").all()
        missing = m.copy()
        missing.loc[missing.length=="two60",["events","covered","peak"]] = 0
        dec = stats.decisions(comp,s,missing,"R_EXT6")
        assert dec[dec.test.isin(["retain_short","localization"])].status.eq("INSUFFICIENT").all()
        short = s[s.events>0]
        _, dec = stats.real_summary(short,m[m.source=="x"],ev.thresholds(short))
        assert dec[dec.test.isin(["fp","strict_risk"])].status.eq("INSUFFICIENT").all()
        (root/"predict.log").write_text("test\n")
        summary = root.parent/"summary"
        summary.mkdir()
        comp.to_csv(summary/"contrasts.csv",index=False)
        decisions.to_csv(summary/"decisions.csv",index=False)
        pd.DataFrame([dict(batch="R_EXT6",status="PASS")]).to_csv(summary/"coverage.csv",index=False)
        with patch.object(cohorts,"manifest",return_value=manifest):
            with np.testing.assert_raises_regex(ValueError,"Missing real_manifest"):
                export.run(root.parent,"test","test",["R_EXT6"])
            manifest.assign(batch="R_EXT6",exposure="test",share_scope="test").to_csv(
                root/"real_manifest.csv",index=False)
            export.run(root.parent,"test","test",["R_EXT6"])
        results = root.parent/"export/results"
        assert "not establish independent" in (results/"README.md").read_text()
        assert (results/"R_EXT6/real_manifest.csv").is_file()
        assert len(list(root.parent.glob("upload.*/ad_v1_*.zip"))) == 2


def test_cache():
    import cohorts
    import paper
    truth = cohorts.truth("R_P11")
    manifest = cohorts.manifest("R_P11").to_dict("records")
    data = paper.cache_check(manifest, truth)
    print(json.dumps({k:v for k,v in data.items() if k!="differences"}))
    assert data["matched"] == 492 and data["mismatched"] == 0
    m = cohorts.manifest("R_EXT6")
    rows = m.to_dict("records")
    ref = paper.reference("R_EXT6",rows,{}).merge(m[["key","source"]],on="key")
    ref = ref.assign(arm="A",direction="F")
    data = paper.compare("R_EXT6",rows,{},ref)
    assert data["matched"]==42 and round(data["ORIG_F1max"]*100,2)==44.42
    ref.loc[0,"FP"] += 1
    data = paper.compare("R_EXT6",rows,{},ref)
    assert data["mismatched"]==1 and data["differences"][ref.loc[0,"key"]][0]["FP"]==1
    print("EXT6 historical joins and mismatch diagnostic PASS")


if __name__ == "__main__":
    if "--cache" in sys.argv:
        test_cache()
    else:
        test_groups()
        test_real()
    print("W2b PASS")
