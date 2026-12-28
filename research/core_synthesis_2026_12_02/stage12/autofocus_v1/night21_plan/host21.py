"""Local CPU entry points. No raw series, model or labels. Keep all outputs private."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import os
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import space21 as core


def estimate(lengths):
    counts = Counter()
    check = core.check
    for n in lengths:
        check(type(n)==int and n>=120,'record length')
        counts['files'] += 1
        for w in core.GLOBAL:
            if w>n:
                counts[f'missing{w}'] += 1
                continue
            q = len(core.starts(n,w))
            counts[f'rows{w}'] += q
            counts['global_frames'] += q
            counts['global_batches'] += (q+31)//32
    check(counts['files']>0,'empty roster')
    # 5 original plus <=4 new windows per pool, before deduplication and controls.
    local = sum(len(core.starts(120,w)) for w in core.ZOOM)
    counts['frames_per_zoom'] = local
    counts['global_descriptor_bytes'] = counts['global_frames']*3*15*30*4
    counts['zoom_frames_one_pool_bound'] = counts['files']*9*local
    counts['global_slots_with_blank_and_pad'] = 32*(counts['global_batches']+counts['files'])
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='task',required=True)
    q = cmd.add_parser('estimate')
    q.add_argument('lengths',type=Path,help='private JSON list of integers')
    q = cmd.add_parser('read')
    q.add_argument('bank',type=Path)
    q.add_argument('n',type=int)
    q.add_argument('output',type=Path)
    q.add_argument('--zoom',action='store_true')
    args = parser.parse_args()
    if args.task=='estimate':
        print(json.dumps(estimate(json.loads(args.lengths.read_text())),sort_keys=True))
        return
    bank = core.load(args.bank,args.n,args.zoom)
    curves,support = core.read(args.n,bank,args.zoom)
    with args.output.open('xb') as f:
        np.savez(f,**curves,**{f'dual{w}':v for w,v in support.items()})


if __name__=='__main__':
    os.umask(0o077)
    main()
