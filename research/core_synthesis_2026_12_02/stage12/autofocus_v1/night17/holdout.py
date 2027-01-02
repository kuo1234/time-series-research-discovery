"""Run the separate synthetic holdout stages only under a pinned development lock."""
import subprocess,sys
from read_gpu import WORK,PLAN,load,g,P

here=P(__file__).resolve().parent
pin,engine,weights=sys.argv[1:]
assert __debug__
lock=load(WORK/"dev_lock.json",pin)
assert lock["reader"]==g.digest(here/"read_gpu.py") and lock["plan"]==PLAN
dev=load(WORK/"dev/read.json",lock["dev"])
assert dev["seal"]=="c4d438144553f989921fa4054cae55965898009910c47783dfbb86f811eb7089"
load(WORK/"dev/sealed.json",dev["seal"])
assert len(lock["threshold"])==30


def run(script,*args):
    subprocess.run([sys.executable,"-Bu",str(here/script),*args],check=True)


run("gpu17.py","holdout",PLAN,engine,weights)
run("read_gpu.py","blind","holdout",g.digest(WORK/"holdout/sealed.json"),pin)
run("score_gpu.py",pin,g.digest(WORK/"holdout/read.json"))
