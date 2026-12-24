from pipeline import *
from mother import digest,runs
from alarms import matches
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse import csr_matrix
import csv

def verify(stage):
 root=P('private')/stage;cert=load('out/'+stage+'_input.json');assert sha(root/'truth.json')==cert['truth'] and sha(root/'input.json')==cert['input'];jobs=load(root/'input.json');truth=load(root/'truth.json');assert set(jobs)==set(truth);base=defaultdict(dict);seen=set();na=0
 for k,r in truth.items():
  x=root/'x'/(k+'.npy');q=root/'truth'/(k+'.npz');assert sha(x)==jobs[k] and sha(q)==r['sha'];x=np.load(x);y=np.load(q)['y'].astype(bool);assert np.isfinite(x).all() and len(x)==len(y) and len(runs(y))==r['events'];pair={digest(x),digest(x,6)};assert not seen&pair;seen.update(pair);base[r['family'],r['base']][r['variant']]=(x,y,r)
 hist=0
 for p in P.home().glob('vlm-par-v1.*/inputs/synth/*/T/*.npy'):
  a=np.load(p,allow_pickle=False);assert not seen&{digest(a),digest(a,6)};hist+=1
 assert hist>0
 for (i,b),v in base.items():
  assert len(v)==14;bg=v['T0'][0]
  for name,(x,y,r) in v.items():
   assert r['mother']==digest(bg);assert np.array_equal(y,x!=(v['D2'][0] if name in ('D2','D3') else bg))
  pairs=v['D0'][2]['physical'];na+=sum(v['D0'][2]['na']);assert [q-r for a,r,q,t in pairs]==[1,4,12,32,60,120] and all(0<=a<r<q<t<=len(bg) for a,r,q,t in pairs) and all(y[0]-x[-1]>=240 for x,y in zip(pairs,pairs[1:]));assert np.array_equal(v['D0'][0]!=v['D1'][0],v['D0'][1]^v['D1'][1]);assert np.array_equal(v['D4'][0]!=v['D5'][0],v['D4'][1]^v['D5'][1]);assert int(v['D4'][1].sum())==[300,600,900,1200][(i+b)%4] and int(v['D4'][1].sum()-v['D5'][1].sum())==[60,120,240][b%3]
  assert len(v['D3'][2]['physical'])==4 and 4<=len(runs(v['D3'][1]))<=5
 assert len(base)=={'DEV':16,'CHECK':64,'SHIFT':32}[stage];d=dict(files=len(jobs),bases=len(base),v1=hist,na=na,input=sha('out/'+stage+'_input.json'),code=sha(__file__),time=time.time());save('out/'+stage+'_validation.json',d);print('VALID',stage,d)
def smoke():
 rs=np.random.default_rng(4218402)
 for _ in range(1200):
  m,n=[bounds(rs.integers(0,2,64)) for _ in range(2)];matrix=csr_matrix([[int(a<v and b>u) for u,v in n] for a,b in m]);assert matches(m,n)==int((maximum_bipartite_matching(matrix,perm_type='column')!=-1).sum())
 for k,r in load('out/DEV_maps.json')['files'].items():
  p=P('private/DEV/maps')/(k+'.npz');assert sha(p)==r['sha']
  with np.load(p) as g:z=dict(g)
  scores,data=simulate(k,z);assert all(np.isfinite(v).all() for v in scores.values());assert np.array_equal(scores['M2'],z['d']);assert np.array_equal(hcurve(z['d'],'Bi'),hcurve(z['d'],'CAP240'))
  for (name,s,a),arms in data['boxes'].items():
   base=arms['P0'];assert [len(x[4]) for x in arms['SPREAD']]==[len(x[4]) for x in arms['HEIGHT']]
   for i,l,r,p,ps,old in arms['FINAL_FULL']:
    b=base[i];assert b[1]<=l<=p<r<=b[2] and p in ps and p==l+scores[name][l:r].argmax() and len(ps)==len(old)
 print('PASS DEV smoke',224,1200);save('out/dev_smoke.json',dict(files=224,matching=1200,code=codeid(),test=sha(__file__),time=time.time()))
if __name__=='__main__':
 verify(sys.argv[1]);
 if sys.argv[1]=='DEV':smoke()
