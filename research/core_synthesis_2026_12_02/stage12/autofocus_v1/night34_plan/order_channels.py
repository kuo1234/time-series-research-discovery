"""NIGHT33 review. Offline diagnosis of ORDER's two paths, never a model selector."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PINS = {
    'experts33.py':'bae73748be816f5bb6e141323ea74e2d60f44e481b794a2f10ffff8e25606382',
    'multiscale.py':'e29ff445b6064dedeeb61f7c7318466780ad11f1047e48c1d9a8fc4ca4f5f22b',
    'io33.py':'0c20460a1c151209f3537b6ce4e31b6bbb6bab550564f34305cf4e96010d358e',
    'nest33.py':'fa2e5e9ffa5ce88963bfeb2a5b66dca18443b9c26408b87ed4189b6da98c2a57'
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_plan(path):
    for f, pin in PINS.items():
        require(hashlib.sha256((path/f).read_bytes()).hexdigest() == pin, 'wrong plan '+f)
    sys.path.insert(0,str(path.resolve()))


def effects(f00, f01, f10, f11):
    """Use per-file native metrics as inputs, not the point scores."""
    pressure = ((f10-f00)+(f11-f01))/2
    readout = ((f01-f00)+(f11-f10))/2
    return dict(pressure=pressure,readout=readout,interaction=f11-f10-f01+f00,total=f11-f00)


def phase(m, edges, prove=False):
    from experts33 import decode
    from nest33 import windows
    p, = [np.exp(w) for k,d,w in edges if k == 0 and d == 1]
    o, = [np.exp(w) for k,d,w in edges if k == 2 and d == 1]
    bases = [1+p, 1+p+o]
    loc = [1-1/b for b in bases]
    scores = {}
    for a, arm in enumerate(('NO_ORDER','JOINT')):
        occ = decode(m,edges,arm)
        s = occ[1]
        if prove:
            collapsed = [(1,d,w-windows(np.log(bases[a]), d)) for k,d,w in edges if k==1]
            np.testing.assert_allclose(decode(m,collapsed)[1],s,atol=1e-10,rtol=0)
        for b in (0,1):
            v = s + (1-s)*loc[b]
            if a == b:
                # Preserve original exact ties for native evaluator opt250.
                original = np.clip(occ.sum(0),0.,1.)
                require(np.max(np.abs(original-v)) < 1e-8,'inconsistent occupancy')
                v = original
            scores[f'F{a}{b}'] = v
    return scores


def project(data, prove=False):
    from experts33 import columns, proposals
    from multiscale import mixture
    n = data['n']
    require(n.dtype.kind in 'iu' and n.shape==() and int(n)>0, 'length')
    n = int(n)
    out = {k:np.zeros(n) for k in ('F00','F01','F10','F11')}
    count = np.zeros(n,dtype=np.int8)
    for j in (0,1):
        start = 120*j
        g = max(0,(n-start)//240)
        frames = columns(data[f'phase{j}'],(3,g,15,30))
        if g == 0:
            continue
        edges = mixture([proposals(layer) for layer in frames])
        sl = slice(start,start+240*g)
        count[sl] += 1
        for name,v in phase(15*g,edges,prove).items():
            out[name][sl] += np.repeat(v,16)
    return {k:v/np.maximum(1,count) for k,v in out.items()}


def check_receipts(data, result, mix, no_order):
    from io33 import digest
    key = digest(data)
    for ref,name,which in [(mix,'MIX','F11'),(no_order,'NO_ORDER','F00')]:
        require(ref['arm'].item()==name and ref['parent'].item()==key, 'wrong parent or arm')
        x,y = ref['score'],result[which]
        require(x.dtype==y.dtype and x.shape==y.shape and x.tobytes()==y.tobytes(),
                name+' not byte identical. Inspect input and environment, do not interpret.')


def test():
    from experts33 import decode
    from nest33 import nested
    from multiscale import scan
    rng = np.random.default_rng(2033)
    errors = []
    for n in (120,239,240,359,360,481,999,2048,5100,10001):
        for constant in (True,False):
            data = {'n':np.int64(n)}
            for j in (0,1):
                shape = (3,max(0,(n-120*j)//240),15,30)
                data[f'phase{j}'] = np.ones(shape) if constant else rng.random(shape,dtype=np.float32)
            out = project(data,True)
            mix = scan(data,'MIX')
            no = scan(data,'NO_ORDER')
            check_receipts(data,out,mix,no)
            assert all((v>=0).all() and (v<=1).all() for v in out.values())
    for _ in range(50):
        m = int(rng.integers(16,120))
        edges = [(k,d,rng.normal(size=m+1-d)) for k,d in ((0,1),(2,1),(1,2),(1,4),(1,8))]
        phase(m,edges,True)
        out = effects(*rng.random(4))
        errors.append(abs(out['total']-out['pressure']-out['readout']))
    print('20 registration cases and 50 edge sets passed. Arithmetic error',max(errors))
    print('one isolated 64-column state of weight 9, with constant interior P, no ORDER')
    for x in (0.,.1,.25):
        p = np.full(64,-np.inf)
        if x: p[1:-1] = np.log(x)
        e = [(0,1,p),(1,64,np.array([np.log(9.)]))]
        q = decode(64,e)[1,0]
        v = nested(64,e)[0][1,0]
        np.testing.assert_allclose([q,v],[9/(9+(1+x)**62),9/(9+(1+x)**61)])
        print('P',x,'MIX',q,'NEST',v)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--plan',required=True,type=Path)
    sub=a.add_subparsers(dest='cmd',required=True)
    sub.add_parser('selftest')
    q=sub.add_parser('file')
    for field in ('input','mix','no_order','output'):
        q.add_argument(field,type=Path)
    args=a.parse_args()
    load_plan(args.plan)
    if args.cmd=='selftest':
        return test()
    from io33 import read, write, digest
    from multiscale import GRAPH
    data=read(args.input,'n phase0 phase1')
    mix=read(args.mix,GRAPH)
    no=read(args.no_order,'parent score arm')
    r=project(data)
    check_receipts(data,r,mix,no)
    # Only two additional diagnostic curves. Sealed originals are F00 and F11.
    extra = dict(F01=r['F01'],F10=r['F10'],parent=np.array(digest(data)))
    write(args.output,extra)
    print(json.dumps(dict(key=digest(extra), endpoints='bitwise identical')))


if __name__=='__main__':
    main()
