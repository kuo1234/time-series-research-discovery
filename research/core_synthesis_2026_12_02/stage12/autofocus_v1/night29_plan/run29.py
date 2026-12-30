"""Single-file blind CLI for the NIGHT29 public CPU cores. See RUN.md."""
import argparse
from pathlib import Path
import numpy as np
import field29 as f
import boundary29 as b
import points29 as s

PRIMARY={'F29_DIRECT':'W_RX','R29_FIELD':'WIDE_RX','R29_EDGE':'W_RX','R29_MICRO':'S'}
GRID={f'{part}{w}_{p}' for part in ('starts','cols') for w in f.WIDTHS for p in range(2)}
INPUTS={'F':GRID|{'n'},'R':{'WIDE_RX','field','count'},
        'B':GRID|{'W_RX','anchors'},'S':{'q60','key60','u','S'}}


def load_bank(data,n):
    return {(w,p):f.Grid(n,w,data[f'starts{w}_{p}'],data[f'cols{w}_{p}'])
            for w in f.WIDTHS for p in range(2)}


def execute(task,data):
    if task not in INPUTS or set(data)!=INPUTS[task]:
        raise ValueError('unexpected or missing blind inputs')
    if task=='F':
        n=np.asarray(data['n'])
        if n.shape!=() or n.dtype.kind not in 'iu' or int(n)<1:
            raise ValueError('n must be integer scalar')
        views,count=f.field(load_bank(data,int(n)))
        return dict(views,count=count,F29_DIRECT=views['field'])
    if task=='R':
        x=f.vec(data['WIDE_RX'])
        k=np.asarray(data['count'])
        z=f.vec(data['field'],len(x))
        if (k.shape!=x.shape or k.dtype.kind not in 'iu' or np.any((k<0)|(k>6))
                or np.any((z<0)|(z>1)) or np.any(z[k==0]!=.5)):
            raise ValueError('support')
        return dict(R29_FIELD=f.soft_order(x,z,k>0))
    if task=='S':
        out={}
        for mode in ('either','both','u'):
            cells=s.cells(data['q60'],data['key60'],data['u'],mode)
            score,swaps=s.micro(f.vec(data['S'],len(data['u'])),cells)
            out['cells_'+mode]=np.asarray(cells,float).reshape(-1,4)
            out['swaps_'+mode]=np.asarray(swaps,np.int64).reshape(-1,2)
            out[{'either':'R29_MICRO','both':'MICRO_BOTH','u':'MICRO_U'}[mode]]=score
        return out
    x=f.vec(data['W_RX'])
    a=np.asarray(data['anchors'])
    if a.dtype.kind not in 'iu' or a.ndim!=1:
        raise ValueError('integer anchor vector')
    bank=load_bank(data,len(x))
    boxes=b.proposals(bank,a)
    out={'boxes':np.asarray([(z.anchor,z.left,z.right,z.width,z.quality)
                             for z in boxes],float).reshape(-1,5)}
    for mode in ('edge','center','mirror'):
        score,spans=b.local(x,b.variant(boxes,len(x),mode))
        out[{'edge':'R29_EDGE','center':'EDGE_CENTER','mirror':'EDGE_MIRROR'}[mode]]=score
        out['applied_'+mode]=np.asarray(spans,np.int64).reshape(-1,4)
    out['EDGE_NO_RETURN']=b.local(x,b.proposals(bank,a,False))[0]
    return out


def run(task,src,dst):
    with np.load(src,allow_pickle=False) as store:
        if len(set(store.files))!=len(store.files):
            raise ValueError('duplicate keys')
        result=execute(task,{k:store[k] for k in store.files})
    with Path(dst).open('xb') as stream:
        np.savez(stream,**result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=sorted(INPUTS))
    parser.add_argument('src')
    parser.add_argument('dst')
    args=parser.parse_args()
    run(args.task,args.src,args.dst)
