"""Original-host post-open validation: substitution, ledger and independent P replay."""
import json,gzip,sys,io,time,csv,statistics,math
from pathlib import Path as P
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from seal import digest,load,put,sha
from export_blind import checked,check
from collections import Counter
if not __debug__:raise RuntimeError('assertions required')

def verify(f,s,o,n):
    assert f['time']<=s['start']<s['end']<s['time']<o['time']
    assert s['freeze']==digest('run2/freeze.json') and o['seal']==digest('run2/pred_seal.json')
    assert f['code']=={k:digest(k) for k in f['code']} and s['files'].keys()==n.keys() and f['files']==350==len(n)

def independent(z,r):
    _,j,b,d,i,col,lo,hi=r
    if not j or hi-lo==1:return d
    st=z['s60'];idx=col*4;c=int(st[i])+idx;dual=z['dual']
    def prop(a,t):
        v=[max(float(x),0.) for x in dual[a,idx:idx+4]];return v[t-c]/(sum(v)+1e-12)
    e={};v=0.
    for t in range(lo,hi):
        scores=[]
        for layer in ['ref4','ref12']:
            refs=z[layer][i,col].tolist();assert len(set(refs))==8 and all(0<=a<len(st) and abs(int(st[a])-int(st[i]))>=60 for a in refs)
            for g in [refs[::2],refs[1::2]]:
                y=[prop(a,t) for a in g];m=statistics.median(y);mad=statistics.median(abs(x-m) for x in y)
                scores.append((prop(i,t)-m)/max(.025,1.4826*mad))
        e[t]=max(0.,min(scores),-max(scores))
        if t==d:v=max(map(abs,scores))
    a=max((q for q in e if q!=d),key=lambda q:(e[q],q==b,-abs(q-d),-abs(q-b),-q))
    return a if v<1.5 and e[a]>=2.5 and all(e[a]-e[q]>=1 for q in e if q!=a) else d

def run():
    f=load('run2/freeze.json');s=load('run2/pred_seal.json');o=load('opened.json');n=load('data/inputs.json');verify(f,s,o,n)
    t0=time.time();neg=0
    for trial in [(f,s,{**o,'time':s['end']},n),({**f,'code':{'config.json':'x'}},s,o,n),(f,{**s,'files':dict(list(s['files'].items())[1:])},o,n),(f,s,{**o,'seal':'0'*64},n)]:
        try:verify(*trial)
        except AssertionError:neg+=1
    assert neg==4
    a,b=(load(k+'/receipt.json') for k in ['score1','score2']);assert a['seal']==b['seal']==o['seal'] and a['opened']==b['opened']==digest('opened.json')
    files=a['files'];assert files.keys()==b['files'].keys()
    for name in files:
        def rows(i,h):return list(csv.DictReader(io.StringIO(check(P(i)/'tables'/name,h).decode())))
        X=rows('score1',files[name]);Y=rows('score2',b['files'][name]);assert len(X)==len(Y)
        assert all(x.items()<=y.items() for x,y in zip(X,Y))
    old=checked(P('run1/pred_seal.json'),'65cd4eb4941ed91db965752d4e56b00c2b02709d49f91c145b99462fcfebf710')
    assert not P('run1/opened.json').exists() and old['time']<f['time'] and s['files'].keys()==old['files'].keys()
    count=Counter();sz=0
    for k,h in n.items():
        def read(root,seal):return json.loads(gzip.decompress(check(P(root)/'pred'/(k+'.json.gz'),seal['files'][k])))
        left=read('run1',old);right=read('run2',s)
        assert all(left[a]==right[a] for a in ('points','info','random','half_groups'))
        with np.load(io.BytesIO(check(P('data/blind')/(k+'.npz'),h)),allow_pickle=False) as z:q=dict(z)
        assert [independent(q,r) for r in q['slots'].tolist()]==right['points']['P']
        sz+=len(q['slots']);count[right['stats']['abi']]+=1
    assert sz==5551
    put(sys.argv[1],dict(draft_equal_files=len(n),independent_slots=sz,adversarial=neg,abi=dict(count),shared_columns_equal=len(files),wall=time.time()-t0))
    print('PASS',sz,neg,digest(sys.argv[1]))
if __name__=='__main__':run()
