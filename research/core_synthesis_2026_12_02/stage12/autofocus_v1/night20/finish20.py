"""Wait for atomic receipts on Linux, then enter the shared CPU budget for each stage."""
import ctypes,sys,json,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from launch20 import H,pin,stage


def received(folder,names):
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_CLOEXEC)
    assert fd>=0 and lib.inotify_add_watch(fd,os.fsencode(folder),0x100|0x80)>0
    names.difference_update(os.listdir(folder))
    while names:
        data=os.read(fd,65536)
        pos=0
        while pos<len(data):
            n=int.from_bytes(data[pos+12:pos+16],sys.byteorder)
            names.discard(os.fsdecode(data[pos+16:pos+16+n].rstrip(b"\0")))
            pos+=16+n
    os.close(fd)


if __name__=="__main__":
    op,work=sys.argv[1:]
    assert __debug__ and op==pin("opened") and work==pin("work")
    jobs=json.loads((H/"work.json").read_bytes())["jobs"]
    received(H,{"alarm.json","d_old.json","d_new.json"})
    received(H/"scores",{k+"-"+a+".json" for k,a,*_ in jobs})
    stage("ledger1",12,"ledger20",op,work,12)
    stage("report1",1,"report20",pin("ledger"),"public1")
    print("COMPLETE",pin("ledger"),pin("public1/audit"))
