"""Commit a compact independent anchor digest derived from both original CPU09 seals."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import world, prev, replicate, pack, digest, OUT, atomic


def anchors(work):
    code = prev.lock()
    seal = prev.load(prev.SEAL.read_bytes())
    other = prev.load(replicate.FILE.read_bytes())
    assert other["code"] == replicate.code_hash()
    ch = digest(pack(seal["calibration"]))
    answer = {}
    for i in range(0, 512, 16):
        file = work/"work"/prev.name(3, i)
        rows, h = prev.read(file, 3, i, code, ch)
        assert seal["shards"][file.name] == h
        f = work/"replica"
        h, sets = replicate.read(f, i, other["code"])
        assert other["pins"][replicate.path(f, i).name] == h
        def outside(j):
            return all(j+2 <= a-1 or j-2 >= b for a, b in world.BOX)
        q = []
        for r, (ll, _, _, ss) in zip(rows, sets, strict=True):
            q.append([r["picks"][arm] for arm in ("G_HARD", "E2", "ALT")]+
                     [[j for j in ll+ss if outside(j)]])
        answer[str(i)] = digest(pack(q))
    atomic(OUT/"prior.json", pack(answer)+b"\n")
    print("anchor digests", len(answer), "original shards")


if __name__ == "__main__":
    anchors(Path(sys.argv[1]))
