import csv, time
from multiprocessing import Pool
from profile_cpu import load, events, windows, measure
from freeze import classify, LEVELS, write, digest
from pathlib import Path


def run(task):
    sid,cut,m=task
    x,y=load(sid)
    t=time.monotonic()
    ev=events(y,cut)
    out=measure(x,y,m,ev,cut,False)
    return dict(m=m,n=out['n'],seconds=time.monotonic()-t,
                **{k:v[0] for k,v in out.items() if k!='n'})


if __name__=='__main__':
    rows=list(csv.DictReader(open('selected.csv')))
    assert len(rows)==11
    tasks=[(r['id'],int(r['train_end']),m) for r in rows for m in windows(r)]
    with Pool(9) as pool:
        results=pool.map(run,tasks,chunksize=1)
    table=[]
    for i,r in enumerate(rows):
        x,y=load(r['id'])
        a,b=events(y,int(r['train_end']))[0]
        row=dict(id=r['id'],start=a,end=b)
        for j,k in enumerate(LEVELS):
            row.update({k+'_'+name:v for name,v in results[3*i+j].items()})
        row['class']=classify(row)
        table.append(row)
    write('pilot_classes.csv',table)
    Path('pilot_classes.sha256').write_text(digest('pilot_classes.csv')+'  pilot_classes.csv\n')
