"""Kuo: reserve only slot 9. Leave capacity for both downstream jobs."""
import os
import socket
import sys
import time
import json
from contextlib import contextmanager
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'stage6/agents/S6_W2R'))
import w2r_resources as res

LEDGER = Path.home()/'core2612/S4_LEDGER/stage4_ledger.jsonl'
CAP = .05


@contextmanager
def reserve():
    res.W2R_AGENT = 'S7_P4_MSAD'
    lock = LEDGER.parent/'gpu_slot9.lock'
    run = f'MSAD_{os.getpid()}'
    while True:
        res.wait_for_launch_memory()
        with res.gpu_fraction_guard(LEDGER):
            snap = res.gpu_resource_snapshot(LEDGER)
            if snap['total_fraction'] + CAP <= .85 and len(snap['active_pids']) < 8:
                try:
                    lock.mkdir()
                except FileExistsError:
                    pass
                else:
                    (lock/'owner.json').write_text(json.dumps(dict(agent=res.W2R_AGENT, slot=9,
                        pid=os.getpid(), host=socket.gethostname(), run_id=run, memory_fraction=CAP)))
                    break
        time.sleep(15)
    try:
        torch.cuda.set_per_process_memory_fraction(CAP, 0)
        def check():
            while True:
                res.wait_for_launch_memory()
                snap = res.gpu_resource_snapshot(LEDGER)
                if json.loads((lock/'owner.json').read_bytes())['run_id'] != run:
                    raise RuntimeError('lost GPU slot')
                if snap['total_fraction'] <= .9500000001 and len(snap['active_pids']) <= 10:
                    return
                time.sleep(15)
        check()
        yield check
    finally:
        res.release_shared_gpu_slot(lock, run_id=run)
