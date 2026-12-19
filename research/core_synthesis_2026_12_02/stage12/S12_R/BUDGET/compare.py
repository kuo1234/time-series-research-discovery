"""Compare independent E0 outputs with the external ledger and its supplemental probes."""
import sys
from pathlib import Path

from replay import HERE, S12, read, sha

sys.path.insert(0, str(S12/"reviews"))
import pr123_review8 as ref
import pr123_review8_stress as stress


def compare(pack, ledger):
    ids = {r["id"]: r for r in read(HERE/"ids.csv") if r["pool"] == "E0"}
    ours = {(r["id"], r["arm"]): r for r in read(HERE/"decisions.csv")
            if r["id"] in ids and r["mode"] == "early"}
    checked = set()
    for r in read(ledger):
        key = (r["id"], r["method"])
        if key not in ours:
            continue
        entry = ids[key[0]] | ours[key]
        for col in ("group", "events", "K", "hits", "normal_windows", "repeat_credits", "union"):
            assert r[col] == entry[col], (key, col, r[col], entry[col])
        checked.add(key)
    assert len(checked) == 450*12
    # --ledger excludes floor and run. Compare stress.replay and reconstruct
    # all five floor truncations from the reviewer's full ranked lists.
    for r in read(pack/"series_index.csv"):
        if r["pool"] != "E0":
            continue
        sid = r["id"]
        _, _, rows = stress.replay(pack, r)
        for (mode, name), counts in rows.items():
            if mode != "early":
                continue
            arm = name.replace("floor.", "floor.gap")
            if name[0].isdigit():
                arm = "r50.OM" if name == "120.OM" else "gap"+name
            d = ours[sid, arm]
            assert [int(d[c]) for c in ("hits", "normal_windows", "normal_points", "runs")] == counts[:4]
            checked.add((sid, arm))
    for info, _ in ref.load(pack):
        sid = info["id"]
        for arm in ("gap240", "gap480", "gap960", "gap480.OM", "gap480.W6"):
            key = (sid, "floor."+arm)
            assert int(ours[key]["hits"]) == info[key[1]]
            assert int(ours[key]["normal_windows"]) == info[key[1]+".fp"]
            checked.add(key)
        for (s, name), d in ours.items():
            if s == sid and "p99."+name in info:
                for col, prefix in (("normal_points", "normal"), ("p99", "p99"),
                                    ("p99_runs", "segments"), ("runs", "runs")):
                    assert int(d[col]) == info[prefix+"."+name], (sid, name, col)
    assert checked == set(ours)
    print("E0 OK", len(checked), "ledger SHA256", sha(ledger.read_bytes()))


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
