"""Independent Windows replay of the pinned synthetic gate; takes no real data."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys


def idle():
    def query(spec):
        return subprocess.check_output(['nvidia-smi', '-i', '0', '--query-'+spec,
                                        '--format=csv,noheader,nounits'], text=True).strip()
    desktop = {'dwm.exe','explorer.exe','logonui.exe','shellexperiencehost.exe','textinputhost.exe'}
    own = False
    for line in query('compute-apps=pid,process_name').splitlines():
        pid, exe = line.split(', ', 1)
        if int(pid) == os.getpid():
            own = True
        elif Path(exe).name.lower() not in desktop:
            return False
    return own or int(query('gpu=utilization.gpu')) == 0


def portable(root, engine, weights):
    gate = root/'d13_gate.py'
    raw = gate.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'a40ac6fcec8a872194691b36157edc405cf81f6a6b4863aa88d0b7a230639199'
    assert hashlib.sha256((root/'cf13.py').read_bytes()).hexdigest() == 'ff28b518ad172f779d9ceb2b1bf200d2e082e9da8e76f415c6151347fd9f9fc2'
    src = raw.decode()
    # Only adapt host setup, resource accounting and reporting. The decision,
    # signals, renderer, restore, replay and thresholds are taken verbatim.
    src = src.replace('import resource\n','')
    src = src[:src.index('def gpu_idle():')] + src[src.index('def setup(device):'):]
    src = src[:src.index('    root, = Path.home()')] + src[src.index('    for f in [Path(cf13.__file__)'):]
    src = src.replace('memory_fraction(.05)', 'memory_fraction(.50)')
    src = src[:src.index('    # Linux PR_SET')] + src[src.index('    out = Path(sys.argv[1])'):]
    src = src.replace('thp=False, max_rss_mib=3072', "cuda_fraction=.50, host='Windows'")
    src = src.replace("'test_gate.py', 'run.sh'", "'cf13.py', 'replay_cuda.py'")
    src = src.replace('NOT_RUN_AWAITING_AUTHORIZATION','NOT_RUN_SYNTHETIC_REPLAY_ONLY')
    src = '\n'.join(line for line in src.splitlines() if not any(
        s in line for s in ('signal.setitimer(', 'signal.signal(', 'resource.getrusage(')))
    env = dict(__name__='cuda_replay',gpu_idle=idle,engine=engine,weights=weights)
    sys.path.insert(0,str(root))
    exec(compile(src, str(gate), 'exec'),env)
    return env


if __name__=='__main__':
    if not __debug__ or sys.platform!='win32' or len(sys.argv)!=4:
        raise SystemExit('replay_cuda.py NEW_DIR ENGINE WEIGHTS')
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1',NX_DEV='cuda',CUDA_VISIBLE_DEVICES='0',
                      HF_HUB_OFFLINE='1',CUDA_CACHE_DISABLE='1')
    root = Path.cwd()
    code = portable(root,Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
    del sys.argv[2:]
    code['main']()
