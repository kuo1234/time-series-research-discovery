"""REVIEW8: SC AUC with singleton-source donors removed / kept only. Read-only use of WHITEN modules."""
import json, sys, numpy as np, torch
sys.argv=['x']
import analyze as a, replay as v
gate=json.load(open('gate.json'))
a.records={g['id']: v.source(g['id'])[0] for g in gate}
single={i for i in v.aliases if i.split('::')[1][:3] in ('780','797','806')}
def measure(features, nref, k):
    b0=v.visual.b0; out=[]
    ref=np.arange(16,16+nref)
    for lo in range(16+nref, len(features), 64):
        q=np.arange(lo, min(lo+64,len(features)))
        d=b0.patch_distance_matrix(features, ref, query_ids=q, query_batch=16, ref_batch=128, device="cuda")
        near,_=torch.as_tensor(d,device="cuda").topk(k,largest=False)
        out.append((near.cumsum(-1)[:,:,-1]/k).cpu().numpy().mean(1,dtype=np.float64))
    return np.concatenate(out)
rows=[]
for n,g in enumerate(gate):
    if len(g['tests'])!=4: continue
    i=g['id']; rec,z=v.source(i)
    A_,B_=[int(v.aliases[i][k]) for k in ('a','b')]
    s=z['test_query_start']; over=(s<B_)&(s+239>=A_)
    p=a.prefix(i); own=np.sort(np.random.default_rng(20271217).choice(p,16,replace=False))
    tok=a.load(i); selfb=np.asarray(tok[own//60]); qs=np.asarray(tok[s[0]//60:])
    d=v.ROOT/v.entries[i]['record_sha256']
    for variant,bank in enumerate(('v3','A','B','C')):
        ids,starts,cross=a.donors(i, rec['donors_by_requested_K']['16'], variant)
        if not variant: cross=np.load(d/'cross.npy')
        m=np.array([x in single for x in ids])
        for subset,sel,k in (('all',np.arange(16),5),('nosingle',np.where(~m)[0],3),('single',np.where(m)[0],2)):
            raw=np.concatenate([selfb, cross[sel], qs])
            for mode in ('L2','pos','PCW'):
                if mode=='L2': f=raw
                elif mode=='pos': f=raw-selfb.mean(0,dtype=np.float64).astype('f4')
                else: f=v.visual.prefix_pcw(np.concatenate([selfb,raw]),16,v.ROOT/'transform.npy','cuda')[16:]
                y=measure(f,len(sel),k)
                rows.append(dict(id=i,bank=bank,subset=subset,mode=mode,**a.paired(y,over)))
    print(n,i,flush=True)
    json.dump(rows,open('/tmp/review8/subset.json','w'))
