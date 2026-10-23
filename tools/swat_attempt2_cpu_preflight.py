"""Exactly one CPU strict-load validation, never call encode/forward."""
import json
import resource
import sys
import time
from pathlib import Path
from tools.swat_openai_jit_loader import load_verified_openai

root=Path(sys.argv[1]);checkpoint=Path(sys.argv[2]);started=time.perf_counter()
with (root/'cpu_load_started.json').open('x') as f:json.dump({'started_unix':time.time(),'forward_calls':0},f)
try:
    model,evidence=load_verified_openai(checkpoint)
    evidence.update(status='CPU_STRICT_LOAD_VERIFIED_NO_FORWARD',wall_seconds=time.perf_counter()-started,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    (root/'cpu_load_evidence.json').write_text(json.dumps(evidence,indent=2,sort_keys=True)+'\n')
    print('CPU_STRICT_LOAD_VERIFIED_NO_FORWARD',flush=True)
except BaseException as exc:
    (root/'cpu_load_failure.json').write_text(json.dumps({'status':'P2_RECOVERY_BLOCKED','type':type(exc).__name__,'error':str(exc),'forward_calls':0},indent=2)+'\n')
    raise
