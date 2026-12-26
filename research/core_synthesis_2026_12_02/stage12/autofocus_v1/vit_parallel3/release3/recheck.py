from base import *
import struct
raw=P(sys.argv[1]);done=load('surge/stats1/done.json');assert done['program']==sha('surge/stats.py')
paired={};matched={};draws={}
for p,(n,m,hh) in done['panels'].items():
 f=P('surge/stats1')/(p+'.json');assert sha(f)==hh;d=load(f);assert len(d['paired'])==n and len(d['matched'])==m;draws[p]=d['draw']
 for a,b,sm,metric,*v in d['paired']:paired[p,a,b,sm,metric]=v
 for a,sm,c,j,lim,den,base,choice,v,sc,role in d['matched']:matched[p,a,sm,c,j]=(lim,den,base,choice,v,sc,role)
assert len(paired)==11700 and len(matched)==3492;worst=0
for u in csv.DictReader(gzip.open(raw/'paired.csv.gz','rt')):
 p=u['panel']
 if p not in draws or u['family']!='alarm':continue
 target=paired.pop((p,u['arm'],u['ref'],u['mode'],u['metric']));delta=max(abs(a-float(u[b])) for a,b in zip(target,'estimate reference delta lower upper leave_min leave_max'.split()));worst=max(delta,worst);assert delta<1e-9
assert not paired
for p,a,sm,c,j,*v in list(csv.reader(open(raw/'matched_risk.csv')))[1:]:
 if p in draws:assert tuple(str(z) if z!=None else '' for z in matched.pop((p,a,sm,int(c),int(j))))==tuple(v[:-1])
assert not matched
blocks=collections.defaultdict(list)
for p,i,g,n,h in list(csv.reader(open(raw/'bootstrap_order.csv')))[1:]:assert int(i)==len(blocks[p]);blocks[p].append((g,h))
with gzip.open(raw/'weights.bin.gz','xb') as out:
 for p,v in blocks.items():
  g=np.asarray([t[0] for t in v]);n=len(v);rng=np.random.Generator(np.random.PCG64(4218402));counts=np.zeros((10000,n),np.uint8)
  for b in ([np.flatnonzero(g==x) for x in sorted(set(g))] if p.startswith(('DEV3','SHIFT3','CHECK3','STRESS3')) else [np.arange(n)]):
   for ix,draw in enumerate(rng.choice(b,(10000,len(b)))):counts[ix,b]=np.bincount(draw,minlength=n)[b]
  digest=hashlib.sha256(counts.astype('<i4').tobytes()).hexdigest();assert all(h==digest for _,h in v) and draws.get(p,digest)==digest;out.write(counts.tobytes())
dump(raw/'recheck.json',dict(status='PASS',panel_count=len(blocks),compared_alarm=11700,compared_risk=3492,max_difference=worst,original_stats=done['program'],prior_order=draws));print('PASS',worst)
