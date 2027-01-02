from core import *
from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
assert sha(O/'checks.json')=='5ffd53c03e6bd6b168f1020a79b9ccd628450fd600f1e0085cc3026220a21140' and sha(O/'shards.json')=='d2c6637d28dfcbdae058db14393eafef091019ede2dfa28c2d5058b7c358cbb3'
code={n:sha(Path('code')/n) for n in ['pipeline.py','methods.py','legacy.py']};save(O/'real_lock.json',dict(code=code,plan={p.name:sha(p) for p in Path('plan').iterdir()},v0=sha(O/'checks.json'),input=sha(O/'input_870.json'),time=stamp()))
def run(i):
 h=os.environ['VP_HOSTS'].split()[i];q=P/f'shard{i}';save(q/'launch.json',dict(code=code,manifest=sha(q/'manifest.json'),lock=sha(O/'real_lock.json')));call=lambda *a:sp.run(a,check=True,stdin=sp.DEVNULL)
 call('rsync','-a',*[str(Path('code')/p) for p in code],h+':vit_parallel1/code/');call('rsync','-a',str(q/'launch.json'),h+':vit_parallel1/')
 call('ssh','-oBatchMode=yes',h,'cd vit_parallel1 && test ! -e logs/predict && tmux new-session -d -s vp1pred \'umask 077;export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 NCPU='+str([10,8][i])+';nice -n 12 ~/s12-tsb-env/venv/bin/python -u code/pipeline.py >logs/predict 2>&1\'');print('START',i,stamp())
with ThreadPoolExecutor(2) as pool:list(pool.map(run,range(2)))
