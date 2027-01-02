"""Parallel display contract. The original system remains read-only."""
import argparse
import numpy as np
from common34 import check, digest, read, write
from guard34 import same, KEYS
from run34 import SEATS
from pulse34 import SHORT
from eval34 import summary


def overlay(trunk,seats):
    parent=same(trunk,trunk)
    mask=trunk['m2'].astype(bool)
    check(seats['n'].item()==len(mask),'trunk length')
    # -1 = wholly outside, 0 = straddles a boundary, 1 = wholly inside one frame.
    frames=np.cumsum(mask & ~np.r_[False,mask[:-1]])-1
    columns=[]
    k=len(seats['DOT'])
    for key in SHORT:
        a=seats[key]
        check(a.shape==(k,) and (a>=0).all() and (a+8<=len(mask)).all()
              and (a%8==0).all() and (np.diff(np.sort(a))>=64).all(), 'bad hints')
        ix=a[:,None]+np.arange(8)
        count=mask[ix].sum(axis=1)
        zone=np.where(count==0,-1,np.where(count==8,1,0))
        box=np.where(zone==1,frames[a],-1)
        columns.append(np.column_stack((a,a+8,zone,box)))
    return dict(trunk=np.array(parent),seats=np.array(digest(seats)),hints=np.stack(columns))


def zones(data,trunk,seats,y,old):
    """Isolated evaluator. No low-priority alert is silently added to the main mask."""
    check(data['trunk'].item()==digest(trunk) and data['seats'].item()==digest(seats)
          and np.array_equal(data['hints'],overlay(trunk,seats)['hints']),'overlay lineage')
    scores={}
    for arm,table in zip(SHORT,data['hints']):
        scores[arm]={}
        for name,code in (('inside',1),('edge',0),('outside',-1)):
            mask=np.zeros(len(y),bool)
            for left,right,zone,_ in table:
                if zone==code:
                    mask[left:right]=True
            scores[arm][name]=summary(mask,y,old,trunk['m2'].astype(bool))
    return scores


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trunk')
    p.add_argument('seats')
    p.add_argument('output')
    a=p.parse_args()
    write(a.output,overlay(read(a.trunk,KEYS),read(a.seats,SEATS)))
