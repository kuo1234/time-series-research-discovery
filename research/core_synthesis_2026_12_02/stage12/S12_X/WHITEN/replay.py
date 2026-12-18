"""Run in a private lab directory with S12_PREFIX/env.sh and online on PYTHONPATH."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run_online as o
import encode_s7_tokens as enc
import period
import visual

V3 = o.HERE / "out/full_e1_synthetic_v3"
HERE = Path(__file__).resolve().parent
ROOT = HERE / "cache"
rows = o.read_cohort(json.loads(o.CONFIG.read_text()))
aliases = {r["id"]: r for r in csv.DictReader(open("pr123_review6_aliases.csv"))}
assert len(aliases) == 109 and set(aliases) == {r["id"] for r in rows}
manifest = json.loads(Path("v3_manifest.json").read_text())["completed"]
entries = {m["id"]: m for m in manifest.values()}
names = {"S": "self", "C": "cross"}


def arm(c, r):
    return f"F1_C{names[c]}_R{names[r]}_K16"


def source(i):
    m = entries[i]
    rec, scores = [V3 / m[k + "_path"] for k in ("record", "scores")]
    assert o.file_sha(rec) == m["record_sha256"] and o.file_sha(scores) == m["scores_sha256"]
    return json.loads(rec.read_text()), np.load(scores)


def replay(row, model, preprocess):
    i = row["id"]
    rec, z = source(i)
    d = ROOT / entries[i]["record_sha256"]
    d.mkdir(exist_ok=True)
    done = d / "gate.json"
    if done.exists():
        out = json.loads(done.read_text())
        assert out["code"] == o.file_sha(Path(__file__))
        return out
    x = period.load(i, field="x").reshape(-1)
    starts, p, _, t = o.window_layout(len(x), row["train_end"])
    np.testing.assert_array_equal(starts[t], z["test_query_start"])
    path = ROOT / (rec["target_token_sha256"] + ".npy")
    tokens = (np.load(path, mmap_mode="r") if path.exists() else
              o.encode_f1(x, starts, model, preprocess, path))
    assert o.array_sha(tokens) == rec["target_token_sha256"]
    # Preserve the original encoder minibatches: union of donor starts across K.
    choices, cache = o.donor_selections(rows, row, o.k_levels(len(p)), period, o.group_capacities(rows))
    o.prepare_donor_tokens(cache, period, model, preprocess, ROOT)
    cross, shifted, bank = o.donor_bank(choices[16], cache, len(x))
    assert bank == rec["donors_by_requested_K"]["16"]
    np.save(d / "cross.npy", cross)
    banks = {}
    if len(p) >= 16:
        ids = np.sort(np.random.default_rng(20271217).choice(p, 16, replace=False))
        banks["S"] = tokens[ids], starts[ids]
    banks["C"] = cross, shifted
    out = dict(id=i, code=o.file_sha(Path(__file__)), cross=o.array_sha(cross), tests={})
    for c, fit in banks.items():
        segments = [fit, *banks.values(), (tokens, starts)]
        joint = np.concatenate([s for _, s in segments])
        offset = len(joint) - len(starts)
        f = visual.prefix_pcw(np.concatenate([v for v, _ in segments]), 16, ROOT / "pcw.npy", "cuda")
        for j, r in enumerate(banks, 1):
            key = arm(c, r)
            ledger = rec["arms"][key]["source_ledger"]
            lo, hi = ledger["ref_" + names[r] + "_index_range"]
            assert (lo, hi) == (16*j, 16*j+16)
            assert ledger["query_index_range"] == [offset, len(joint)]
            assert [o.array_sha(s) for _, s in segments] == [s["starts_sha256"] for s in ledger["segments"]]
            y = o.score_query_range(f, joint, np.arange(lo, hi), offset+t[0], len(joint))
            ref = z[key + "_test"]
            err = float(np.nanmax(abs(y-ref)))
            np.testing.assert_array_equal(np.isfinite(y), z[key + "_test_valid"])
            np.testing.assert_array_equal(y, ref, err_msg=f"{i} {key} max={err}")
            out["tests"][c+r] = [len(y), err]
        del f
    assert {arm(*a)+"_test" for a in out["tests"]} == {k for k in z if k.endswith("_K16_test")}
    done.write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    args = SimpleNamespace(harness_dir=visual.HARNESS, upstream_src=visual.ROOT/"src",
                           expected_commit="0be0fc5", weights=visual.ROOT/"model.pt")
    _, _, _, model, preprocess, _, _, sha, _ = enc.load_encoder(args)
    assert sha == "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
    results = []
    for j, row in enumerate(rows):
        results.append(replay(row, model, preprocess))
        print(j+1, row["id"], results[-1]["tests"])
    (HERE / "gate.json").write_text(json.dumps(results, indent=1))
