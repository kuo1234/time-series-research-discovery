"""Compute C/P event IDs for the three recut pathways by width; no timestamp export."""
from base import *
from collections import Counter
out=root/'extra_details';out.mkdir();w=Writer(out)
for s in stages:
 a,b=sealed(s);synthetic=None if s=='REAL' else load(B/s/'truth.json')
 for k in sorted(b['files'],key=lambda z:key(s,z)):
  kk=key(s,k);y,_=truth(s,k,a);ev=intervals(y);sz=[int(np.searchsorted([1,5,60],r-l)) for l,r in ev];eids=[anon(kk,'event',e)[:14] for e in range(len(ev))];p=B/s/'pred'/k;assert sha(p/'seal.json')==b['files'][k] and sha(p/'views.pkl.gz')==load(p/'seal.json')['files']['views.pkl.gz'];v=pickle.loads(gzip.decompress((p/'views.pkl.gz').read_bytes()))
  def codes(ix):return ';'.join(sorted(eids[x] for x in ix))
  for (curve,sm,bd),detail in v['detail'].items():
   if bd!='K':continue
   grid=detail['grid'];L,R,H=np.array([(l,r,t) for l,r,t,n in grid],int).reshape(-1,3).T
   c={i for i,(l,r) in enumerate(ev) if np.searchsorted(L,r)>np.searchsorted(R,l,side='right')};peaks=set(hit(H,ev));assert peaks<=c
   w.add('alarm/recut_events','curve sm C1 C2_5 C6_60 Cl P1 P2_5 P6_60 Pl C_eids P_eids',s,kk,curve,sm,*(sum(sz[i]==j for i in ix) for ix in (c,peaks) for j in range(4)),codes(c),codes(peaks))
   if sm!='Bi':continue
   for arm in ['A','C','B','D','L1_SAFE']+(['L2_GUARD_LOCK2','B_LAST','GUARD_SAFE'] if curve=='M2' else []):
    slots=detail['slots'][arm];pts=[r[2] for j,z in slots for r in z];hits=set(hit(pts,ev));four=set(hit([r[2] for j,z in slots if len(z)==4 for r in z],ev));same=Counter();both=Counter()
    for j,((l,r),(u,z)) in enumerate(zip(ev,ev[1:])):
     if sz[j]==3 or sz[j+1]==3 or u-r>=240:continue
     x=int(np.searchsorted(L,r))-1
     if x>=0 and R[x]>u:
      gap=int(np.searchsorted([4,12,32,59,119,239],u-r));same[gap]+=1;both[gap]+=int(j in hits and j+1 in hits)
    w.add('local/recut','curve arm slots4 unique4 short4 long4 same_box_gaps same_box_both',s,kk,curve,arm,sum(len(z) for _,z in slots if len(z)==4),len(four),sum(sz[j]<3 for j in four),sum(sz[j]==3 for j in four),';'.join(str(same[i]) for i in range(6)),';'.join(str(both[i]) for i in range(6)))
    if synthetic and synthetic[k]['variant']=='D3':
     for j,(l,r) in enumerate(ev):
      group=next(i for i,ps in enumerate(synthetic[k]['physical']) if any(l<=x<r for x in ps));w.add('local/d3','curve arm eid subtype covered primary adopted',s,kk,curve,arm,eids[j],['weak_point','missing','shift','weak_pulse'][group],int(j in c),int(j in peaks),int(j in hits))
 print('OK',s)
w.close();print(merge([out]))
