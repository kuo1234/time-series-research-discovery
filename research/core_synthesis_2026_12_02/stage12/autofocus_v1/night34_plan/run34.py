"""One file per work item. No label path or site credentials."""
import argparse
import json
import numpy as np
from common34 import check, check_views, digest, read, write
from context34 import dwell, requests, refine, token_confirmation
from diag34 import geometry, trace
from pulse34 import nominate, separate, SHORT
from multiscale import scan

VIEWS='n phase0 phase1'
BASE='res j14 pulse'
NOM='parent raw matched controls'
SEATS='parent views n pool natural '+' '.join(SHORT)
MARKS='parent views W90 MIRROR CENTER'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='op',required=True)
    for op,inputs in [('geo','res'),('trace','views'),('pulse','views'),('nominate','base'),
                      ('separate','base views'),('dwell','segments'),('confirm','segments tokens'),('ask','seats'),
                      ('zoom','seats crops')]:
        p=sub.add_parser(op)
        for name in inputs.split():
            p.add_argument(name)
        p.add_argument('output')
    a=parser.parse_args()
    if a.op=='geo':
        out=geometry(read(a.res,'res')['res'])
    elif a.op=='trace':
        out=trace(read(a.views,VIEWS))
    elif a.op=='pulse':
        data=read(a.views,VIEWS)
        check_views(data)
        out=scan(data,'PULSE')
    elif a.op=='nominate':
        out=nominate(read(a.base,BASE))
    elif a.op=='separate':
        out=separate(read(a.base,BASE),read(a.views,VIEWS))
    elif a.op=='confirm':
        out=token_confirmation(read(a.segments,'cuts mean'),read(a.tokens,'cuts mean'))
    elif a.op=='dwell':
        out=dwell(read(a.segments,'cuts mean'))
    else:
        s=read(a.seats,SEATS)
        if a.op=='ask':
            out=dict(parent=np.array(digest(s)),starts=requests(s))
        else:
            out=refine(s,read(a.crops,'parent starts views'))
    write(a.output,out)
    print(json.dumps(dict(op=a.op,key=digest(out))))


if __name__=='__main__':
    main()
