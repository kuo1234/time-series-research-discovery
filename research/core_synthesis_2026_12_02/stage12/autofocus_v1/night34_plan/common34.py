"""Only public CPU routines from the frozen NIGHT33 plan are imported."""
from pathlib import Path
import numpy as np
from order_channels import load_plan

HERE = Path(__file__).resolve().parent
load_plan(HERE/'baseline')
from experts33 import check, columns
from io33 import digest, read, write


def check_views(data):
    n = data['n']
    check(n.shape == () and n.dtype.kind in 'iu' and int(n) > 0, 'integer length')
    n = int(n)
    for phase in (0,1):
        x = data[f'phase{phase}']
        check(x.dtype == np.float32, 'use original G21 FP32')
        columns(x,(3,max(0,(n-120*phase)//240),15,30))
    return n


def vector(x,n):
    check(x.shape==(n,) and x.dtype.kind=='f' and np.isfinite(x).all(),'finite score vector')
    return x


def top(x):
    take = len(x)//100
    mask = np.zeros(len(x), bool)
    mask[np.argsort(-x,kind='stable')[:take]] = True
    return mask


def runs(mask):
    d = np.diff(np.r_[0,mask.astype(np.int8),0])
    return np.column_stack((np.flatnonzero(d==1),np.flatnonzero(d==-1)))


def masks(base):
    check(set(base)=={'res','j14','pulse'}, 'blind input keys')
    n = base['res'].size
    check(n>0,'empty file')
    a,b,c = (top(vector(base[k],n)) for k in ('res','j14','pulse'))
    return a,b,c
