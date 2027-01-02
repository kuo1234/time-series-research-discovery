"""Build a public pin from validated blind receipts only, on the private CPU host."""
import sys
import time
from pathlib import Path
from controls15 import io, HERE, BANK, CACHE


def commit(bank, rank, boxes, shards):
    keys = io.blind(CACHE)
    inputs = io.read(BANK/"index.json", bank)
    assert set(keys) == set(inputs["files"])
    assert sum(x is not None for x in inputs["files"].values()) == 380
    ts = {}
    for name,pin in (("rank",rank), ("boxes",boxes)):
        path = HERE/name
        items = io.verify(path, pin, name, keys)
        rec = io.read(path/"sealed.json", pin)
        cfg = io.read(path/"freeze.json", rec["freeze"])
        assert cfg["input"] == (bank if name == "boxes" else io.N14)
        ts[name] = dict(freeze=rec["freeze"], start=cfg["at"], end=rec["at"])
    files = {}
    for i,pin in enumerate(shards):
        path = HERE/f"controls{i}"
        rec = io.read(path/"sealed.json", pin)
        cfg = io.read(path/"freeze.json", rec["freeze"])
        assert cfg["bank"] == bank and cfg["code"] == io.sha(HERE/"controls15.py")
        assert cfg["plan"] == io.code() and cfg["cache"] == io.N11 and not cfg["smoke"]
        assert cfg["parts"] == len(shards) and cfg["shard"] == i
        ts[f"controls{i}"] = dict(freeze=rec["freeze"], start=cfg["at"], end=rec["at"])
        assert len(rec["files"]) == rec["replayed"]
        for k,h in rec["files"].items():
            assert k not in files and io.read(path/f"{k}.json",h)["primary"] == items[k]["meta"]
            files[k] = (i,h)
    assert set(files) == set(keys)
    extra = io.save(HERE/"extra.json",files)
    code = {p.name:io.sha(p) for p in [HERE/n for n in
            ("bank15.py","controls15.py","commitment15.py","native15.py","BLIND.md")]}
    assert all(r["start"] < r["end"] < time.time() for r in ts.values())
    print("PUBLIC", io.save(HERE/"freeze_public.json", dict(code=code, plan=io.code(),
          cache=io.N11, cpu=io.N14, at=time.time(), union=inputs["maps"], bank=bank,
          rank=rank, boxes=boxes, shards=shards, extra=extra, times=ts, replayed=len(keys),
          original_plan="80ea28c6c5ab28426962ff76dcba590cfa84b590",
          bundle="2615f1d1fe906148739d5f61a4c46ef17fce02e0",
          zip_sha256="26b7cb78ba7eaaf2260ad1bec206cdf707e95dc109fce4a80deb1b8d0419ec57")))


if __name__ == "__main__":
    assert __debug__
    commit(*sys.argv[1:4],sys.argv[4:])
