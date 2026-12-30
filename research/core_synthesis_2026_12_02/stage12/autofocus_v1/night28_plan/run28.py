"""Private one-series NPZ adapter. See START.md for provenance and the host-side duties."""
import argparse
import json
from pathlib import Path
import numpy as np
from vision28 import infer, visual_map, WIDTHS
from exchange28 import exchange

CPU = {'W_RX','WIDE_RX','S','RX','RMS','MORPH','q60','q240','q960'}
PURE = CPU-{'W_RX','WIDE_RX','S'}
SWAP = {'base','priority','fixed','parents','offers'}


def execute(task,data):
    allowed = {'MAP':PURE,'SOR':CPU,'D':SWAP}[task]
    if set(data)!=allowed:
        raise ValueError('unexpected fields')
    if task=='MAP':
        ranking,_ = visual_map({w:data['q'+str(w)] for w in WIDTHS},
                               *(data[k] for k in ('RX','RMS','MORPH')))
        return {'R28_MAP':ranking},{}
    if task=='SOR':
        return infer({w:data['q'+str(w)] for w in WIDTHS},
                     *(data[k] for k in ('W_RX','S','WIDE_RX','RX','RMS','MORPH')))
    out,log = {},{}
    for m in ('free','single','pair'):
        out[m],log[m] = exchange(**data,mode=m)
    return out,log


def run(task,src,dst):
    with np.load(src,allow_pickle=False) as z:
        if len(z.files)!=len(set(z.files)):
            raise ValueError('duplicate fields')
        result,report = execute(task,{k:z[k] for k in z.files})
    log = json.dumps(report,allow_nan=False,sort_keys=True).encode()
    with Path(dst).open('xb') as f:
        np.savez(f,**result,private_log=np.frombuffer(log,dtype=np.uint8))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['MAP','SOR','D'])
    parser.add_argument('source')
    parser.add_argument('target')
    a = parser.parse_args()
    run(a.task,a.source,a.target)
