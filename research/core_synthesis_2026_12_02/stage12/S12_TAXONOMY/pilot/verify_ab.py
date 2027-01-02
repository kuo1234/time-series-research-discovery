"""Independent STUMPY AB joins, all event windows, both metrics."""
import csv
from multiprocessing import Pool
from profile_cpu import load, np, stumpy
from freeze import LEVELS, write


def verify(task):
    r,k=task
    x,y=load(r['id'])
    m=int(r[k+'_m'])
    a,b=int(r['start']),int(r['end'])
    queries=x[max(0,a-m+1):b+m-1].copy()
    x[y.astype(bool)]=np.nan
    row=dict(id=r['id'],m=m)
    for name in ('z','raw'):
        result=stumpy.stump(queries,m,T_B=x,ignore_trivial=False,normalize=name=='z')
        peak=float(result.P_.max())
        row[name]=peak
        row[name+'_error']=abs(peak-float(r[k+'_'+name+'_max']))
    return row


if __name__=='__main__':
    rows=list(csv.DictReader(open('pilot_classes.csv')))
    tasks=[(r,k) for r in rows for k in LEVELS]
    with Pool(5) as pool:
        write('stumpy_ab.csv',pool.map(verify,tasks,chunksize=1))
