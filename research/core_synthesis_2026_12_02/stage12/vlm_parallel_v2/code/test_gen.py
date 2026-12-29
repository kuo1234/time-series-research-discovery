"""Generator tests with a fake root in a temporary directory; the real splits are not touched."""
import csv, json, tempfile, collections, subprocess, sys
from pathlib import Path
import numpy as np
import gen_synth as g

FAKE = 990001
for split in ("dev", "confirm"):
    D = g.build(split, FAKE, g.BASES[split]); n = 4 * g.BASES[split]
    cell = collections.Counter((p["family"], p["gap"], p["polarity"], p["late"]) for p in D["pairs"])
    assert len(cell) == 64 and set(cell.values()) == {g.BASES[split] // 4}, cell
    assert len({p["group_id"] for p in D["pairs"]}) == 4 * n
    assert len({t["key"] for k in ("T", "FR", "FG", "FL") for t in D[k]}) == n * 41
    modes = collections.Counter(u["full"]["params"]["mode"] for u in D["bases"]); assert set(modes) == {0, 1, 2, 3}
    for u in D["bases"]:
        q = u["fixed"]["FR"]
        for h in (1, 0): assert len({x["q"].tobytes() for x in q if x["has_peak"] == h}) == 1
        y = {k: u["full"]["variants"][k]["x"] for k in g.VARIANTS}
        assert np.array_equal(y["T0"], u["full"]["mother"]) and not u["full"]["variants"]["T0"]["events"]
    for grp in {r["group"] for r in D["FG"]}:
        rows = {r["kind"]: r for r in D["FG"] if r["group"] == grp}
        if "ordinary" in rows: assert len(rows) == 1; continue
        a, b = rows["returned"], rows["sustained"]; i = np.flatnonzero(a["x"] != b["x"])
        assert i.tolist() == list(range(253, 253 + a["gap"])) and a["cands"] == b["cands"]
        assert {r["group"] for r in D["FL"] if r["family"] == a["family"] and r["base"] == a["base"] and r["gap"] == a["gap"]} == {grp}
    E = g.build(split, FAKE, g.BASES[split]); assert g.digests(D) == g.digests(E) and D["order"] == E["order"]
    F = g.build(split, FAKE + 1, g.BASES[split]); assert not set(g.digests(D)["rounded"]) & set(g.digests(F)["rounded"])
    if split == "dev":
        with tempfile.TemporaryDirectory() as t:
            m = g.write(D, t); assert m["counts"] == dict(T=128, FR=128, FG=208, FL=192, pairs=64) and m["r1_files"] == 128
            z = np.load(next((Path(t) / "inputs/synth/dev/FG").glob("*.npz"))); assert set(z.files) == {"x", "seg", "anchor", "cands", "group"}
            rows = list(csv.DictReader(open(Path(t) / "private/synth/dev/events_T.csv"))); assert len(rows) == 16 * 27
            try: g.write(D, t); raise SystemExit("overwrote")
            except RuntimeError: pass
            r = subprocess.run([sys.executable, "-B", "gen_synth.py", "--split", "confirm", "--out", t, "--after-freeze"], capture_output=True, text=True); assert r.returncode and "freeze" in r.stderr
print("generator tests PASS")
