"""Only additive source totals and coordinate-free null statistics leave the private side."""
from bridge import *
import csv

BRIDGE_PIN='b266153d0c1ea65210496d77a22cc61524b8db6286e8a7437fc12d60552e07b7'


def collect(history):
    src,items=inputs()
    root=Path(os.environ['HIST' if history else 'BRIDGE'])
    name='eval' if history else 'bridge'
    pin=os.environ['EVAL'] if history else BRIDGE_PIN
    book=h.read(P/(name+'.json'),pin)
    totals=defaultdict(Counter)
    counts=Counter()
    fields=defaultdict(set)
    if history:
        from ask_h import REG
        registry=h.read(P/'registry.json',REG)
        assert len({r['x'] for r in registry['files'].values()})==len(book['files'])==72
        with (root/'null_input.csv').open('x') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['method','group','n','hits'])
            for tag,r in sorted(book['null'].items()):
                if '_' in tag:
                    method,group=tag.split('_',1)
                    w.writerow([method,group,r['n'],r.get('hits',0)])
    for k,pin in sorted(book['files'].items()):
        d=items[k]
        rows=h.read(P/name/(k+'.json'),pin)['rows']
        if history:
            panels=[registry['files'][k]['panel']]
        else:
            panels=d['panels']
        for panel in panels:
            key=panel,d['anon']
            counts[key]+=1
            for g,arms in rows.items():
                for a,r in arms.items():
                    totals[key,g,a].update(r)
                    fields[g,a].update(r)
    with (root/'source.csv').open('x') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','source','n','table','arm','measure','total'])
        for key,n in sorted(counts.items()):
            for (g,a),cols in sorted(fields.items()):
                for col in sorted(cols):
                    w.writerow([*key,n,g,a,col,totals[key,g,a][col]])
    print('source',h.sha(root/'source.csv'))


if __name__=='__main__':
    collect(sys.argv[1]=='H')
