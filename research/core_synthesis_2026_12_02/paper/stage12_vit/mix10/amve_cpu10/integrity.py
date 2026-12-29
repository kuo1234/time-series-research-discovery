"""Check rejection paths and regenerate a single missing prediction shard."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as pr


def test(work):
    with tempfile.TemporaryDirectory(dir=work) as folder:
        folder = Path(folder)
        stage = folder/"dev"
        stage.mkdir()
        raw = work/"dev"
        filename = "dev-4096.gz"
        for f in raw.glob("*.gz"):
            if f.name != filename:
                (stage/f.name).symlink_to(f.resolve())
        try:
            pr.load_panel(folder, "dev")
        except AssertionError:
            pass
        else:
            raise RuntimeError("missing shard accepted")
        pr.run(folder, ["dev"], 1)
        dest = stage/filename
        x = dest.read_bytes()
        assert x == (raw/filename).read_bytes()
        assert list(pr.prev.load((stage/"cpu.json").read_bytes())) == [filename]
        for action in ["extra", "corrupt", "swapped"]:
            if action == "extra":
                (stage/"extra.gz").write_bytes(x)
            elif action == "corrupt":
                dest.write_bytes(x[:-1]+bytes([x[-1]^1]))
            else:
                dest.write_bytes((raw/"dev-4112.gz").read_bytes())
            try:
                pr.load_panel(folder, "dev")
            except AssertionError:
                pass
            else:
                raise RuntimeError(action+" accepted")
            (stage/"extra.gz").unlink(missing_ok=True)
        print("OK: single shard exact recovery and missing, extra, corrupt, swapped rejection")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
