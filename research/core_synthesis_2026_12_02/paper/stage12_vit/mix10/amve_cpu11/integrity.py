"""Small repeat, mutation and corruption tests without changing staged predictions."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate import np, lock, images, panel_data, paths, shard, candidate, SETS
import policy as pol
import decide as dc


def main(work):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        tmp=Path(tmp)
        stage=tmp/"dev"
        stage.mkdir()
        source=paths(work,"dev")
        first=min(source)
        partial=stage/source[first].name
        for i,k in source.items():
            if i!=first:
                (stage/k.name).symlink_to(k.resolve())
        def reject():
            try:
                panel_data(tmp,"dev")
            except AssertionError:
                return
            raise RuntimeError("invalid shard accepted")
        reject()
        shard(partial,"dev",first,lock())
        assert partial.read_bytes()==source[first].read_bytes()
        h,z=panel_data(tmp,"dev")
        data=partial.read_bytes()
        (stage/"extra.gz").write_bytes(data)
        reject()
        (stage/"extra.gz").unlink()
        partial.write_bytes(data[:-1]+bytes([data[-1]^1]))
        reject()
        partial.write_bytes(source[first+16].read_bytes())
        reject()
    for panel in ("dev","fresh","gain","reverse","twins"):
        _,r,_,_=SETS[panel]
        for b in range(3):
            for x in images(panel,r,b):
                original=x.copy()
                header,table=candidate(x,True)
                assert np.array_equal(x,original)
                # No event or peer inputs in the single-view function.
                other,again=candidate(original.copy())
                assert other==header and np.array_equal(again,table)
    print("OK: exact shard recovery, missing, extra, corrupt and swapped rejection, 60 immutable single views")


if __name__=="__main__":
    main(Path(sys.argv[1]))
