import json,collections,numpy as np,sys
rows=json.load(open(sys.argv[1]))
d=collections.defaultdict(list)
for r in rows: d[(r['bank'],r['subset'],r['mode'])].append(r)
ids=sorted({r['id'] for r in rows}); print('ids',len(ids))
for sub in ('all','nosingle','single'):
  for mode in ('L2','pos','PCW'):
    line=[]
    for b in ('v3','A','B','C'):
      v=[r['auc'] for r in d[(b,sub,mode)]]
      line.append(f"{np.mean(v):.4f}({sum(x<.5 for x in v)})")
    print(sub,mode,' '.join(line))
