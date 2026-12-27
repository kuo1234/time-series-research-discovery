"""Trusted identity-side registry. Export opaque visual inputs without opening labels."""
import csv
import io
import os
from pathlib import Path as P
import secrets
import sys
import time
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
import gcache as g

LISTS = {
    "":"447fcaf946b1283064aa501e9ce1c14eeb64e4c1aa977cde7399c7367140e66b",
    "-Eva":"6f4e1d4ddbde195f9687f2c5a951b51faff54dda4b658d85f0c07e3e2879615a",
    "-Eva-Full":"5938f8d73f3c5d9ce1a01b619a7683f553b90446402c13e72dbeed85fd481606",
    "-Tuning":"7bf24d2ef834bb39ddd1c8c2b02c177339921dce694354e258ed2b77d8d5cd1c"}
MAPS = dict(NEW="3f96038573884f46630567d6f6d63e6a9049f37b5ba32cc95f8a2302c3b5044a",
            TUNE="b29edfe5833d6bf87503dca00c6a5bf13667fc64513ac42227d13e79e80ee294",
            EXTRA="86f2ac06dc90f6e5667f32bce6409f6b872d4ac5f9419ddd317c041419f0f3fe",
            OLD="59c25eb00067a3d84ed29a05e369c6dce6adb98547967f45b461c650ff9d4145",
            OVER="f32821b3f6bd25a930aa94a242c9776360ac04717c0a2242bfcd3617d58a882d",
            REST="22d68183e666162ff9f0d1e50482dd55c2bfbcbf91beeda86d022e7c5693b581")
VP = P("../vit_parallel2")


def rows(path,pin):
    assert g.sha(path)==pin
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))))


def main():
    assert __debug__
    os.umask(0o077)
    groups = []
    for (suffix,h),n in zip(LISTS.items(),(870,350,822,48),strict=True):
        data = rows(P("../tsb-ad-data/File_List")/f"TSB-AD-U{suffix}.csv",h)
        group = {r["file_name"] for r in data}
        assert len(data)==len(group)==n
        groups.append(group)
    allfiles,eva,full,tune = groups
    assert eva<full and not full&tune and full|tune==allfiles
    names = rows(P("../vec870/private/list.csv"),"438ecd9882273a2f7ea1946d029cd2f546dbe59bd05b26958f588384e8084cbe")
    assert len(names)==len({r["key"] for r in names})==870 and {r["file"] for r in names}==allfiles
    reg = {}
    for r in names:
        scope = "old" if r["file"] in eva else "tune" if r["file"] in tune else "extra"
        assert scope==r["scope"]
        reg[r["key"]] = dict(source=r["source"],scope=scope,n=int(r["T"]))
    archives = {}
    for stage,h in MAPS.items():
        batch = g.read(VP/f"out/{stage}_maps.json",h)
        cfg = g.read(VP/f"out/{stage}_input.json",batch["input"])
        src = VP/"private"/stage
        files = g.read(src/"input.json",cfg["input"])
        assert files.keys()==batch["files"].keys() and cfg["normalized"] is True
        for key,digest in files.items():
            assert key not in archives
            archives[key] = dict(stage=stage,x=digest,maps=batch["files"][key]["sha"])
    assert archives.keys()==reg.keys()
    hist = g.read("../night10u/links.json","d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81")
    original = {r["key"]:k for k,r in hist.items()}
    assert set(original)=={k for k,r in reg.items() if r["scope"]=="old"}
    tasks,links = {},{}
    P("normalized").mkdir()
    for key,r in reg.items():
        spec = archives[key]
        token = secrets.token_hex(16)
        links[token] = dict(r,key=key,**spec,prior=original.get(key))
        if key in original:
            continue
        path = VP/"private"/spec["stage"]/"x"/(key+".npy")
        payload = path.read_bytes()
        assert g.digest(payload)==spec["x"]
        z = np.load(io.BytesIO(payload),allow_pickle=False)
        assert z.shape==(r["n"],) and z.dtype==np.float64 and np.isfinite(z).all()
        (P("normalized")/(token+".npy")).open("xb").write(payload)
        tasks[token] = dict(n=len(z),hash=spec["x"])
    assert len(tasks)==520 and len(links)==870
    hp = g.seal(P("registry.json"),links)
    smoke = [min(tasks,key=lambda k:abs(tasks[k]["n"]-n)) for n in (1100,4000,30000)]
    assert len(set(smoke))==3
    print("REGISTRY",hp,"NEW",len(tasks),g.totals(tasks))
    print("INPUT",g.seal(P("jobs.json"),dict(jobs=tasks,smoke=smoke,registry=hp,at=time.time())))


if __name__=="__main__":
    main()
