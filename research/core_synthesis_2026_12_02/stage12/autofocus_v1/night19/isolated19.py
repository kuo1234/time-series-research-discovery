"""Linux read allowlist for the entire prediction/replay process tree."""
import ctypes as c
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blind19 as b


def output(path,record):
    # Landlock cannot pre-authorize a file that does not yet exist. Seal inside
    # the output directory, then atomically export the verified bytes.
    assert path==b.H/"blind.json"
    dest=b.H/"curves"/path.name
    pin=b.g.seal(dest,record)
    assert not path.exists()
    b.g.atomic(path,dest.read_bytes())
    return pin


def isolate():
    # Landlock v1 READ_FILE | READ_DIR. Allow exact source files, never their parents.
    lib=c.CDLL(None,use_errno=True)
    def checked(rc):
        if rc<0:
            raise OSError(c.get_errno(),os.strerror(c.get_errno()))
        return rc
    assert checked(lib.syscall(444,0,0,1))>=1
    mask=c.c_uint64(12)
    fd=checked(lib.syscall(444,c.byref(mask),8,0))
    class Rule(c.Structure):
        _pack_=1
        _fields_=[("access",c.c_uint64),("parent",c.c_int)]
    for path in [b.P/name for name in b.signature()]+[b.H/k for k in
            ("input","receipts","frames","curves","gpu.json","freeze.json")]+[
            Path("/usr"),Path("/dev/null"),Path("/dev/urandom"),Path("/dev/shm"),
            Path(sys.prefix)/"lib",Path.home()/".local/lib/python3.12/site-packages"]:
        if path==b.H/"gpu.json" and not path.exists():
            continue
        child=os.open(path,os.O_PATH|os.O_CLOEXEC)
        rule=Rule(12 if path.is_dir() else 4,child)
        checked(lib.syscall(445,fd,1,c.byref(rule),0))
        os.close(child)
    checked(lib.prctl(38,1,0,0,0))
    checked(lib.syscall(446,fd,0))
    os.close(fd)
    for path in (b.P/"vit_parallel4/private/REAL/labels",b.P/"night16_all870/registry.json",
                 b.H/"roster.json",b.P/"night18/public1_ledger.json"):
        try:
            os.close(os.open(path,os.O_RDONLY))
        except PermissionError:
            continue
        raise AssertionError("isolation ineffective")
    print("DENIED truth, registry, sample, ledger")


if __name__=="__main__":
    assert __debug__
    os.umask(0o077)
    (b.H/"curves").mkdir(exist_ok=True)
    isolate()
    b.seal=output
    b.run(*sys.argv[1:])
