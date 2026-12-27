from base import *
from itertools import combinations,islice
pin='cc669c49dd1e71d95282d0c5e707bfde2491f4bfb9c4f9772133ff96bc0557b3';s=get('seal.json',pin);z=get('pred.json',s['data']);features=get('neural.json',s['features'])['files'];keys=z['plans']['REAL:2'][0][0];rows=sorted([(k,i) for k in keys for i in (2,3)],key=lambda t:(-z['records'][t[0]][t[1]]['RAW'],t[1],t[0]));fileid=np.array([keys.index(k) for k,i in rows]);assert len(rows)==40
fr=put('splits_freeze.json',dict(parent=pin,time=time.time(),code={p:file(p) for p in ('SPLITS.md','splits.py','inspect_splits.py','base.py')}))
vals={'RAW':np.array([z['records'][k][i]['RAW'] for k,i in rows])}
for key,method,f in [('NN','NN','residual'),('PIX','PIX','residual'),('MID','MID','residual'),('INK','NN','target'),('A_PIX','PIX','target'),('A_MID','MID','target')]:
    vals[key]=np.array([np.mean([features[k][i-2][w]['stats'][method][f] for w in ('small','wide')]) for k,i in rows])
mat={k:((v[:,None]<v[None,:]).astype(float)+.5*(v[:,None]==v[None,:])) for k,v in vals.items()}
def choose(mask):
    valid=mask[:,fileid];r={k:valid@v/20. for k,v in mat.items() if k in ('RAW','NN','PIX','MID')}
    weights=dict(RAW=vals['RAW'],NN=vals['NN'],INK=vals['INK'],A_PIX=vals['A_PIX'],A_MID=vals['A_MID'],FUSE=r['RAW']+r['NN'],F_PIX=r['RAW']+r['PIX'],F_MID=r['RAW']+r['MID'])
    return {k:np.argsort(np.where(valid,-v,np.inf),axis=1,kind='stable')[:,:4].astype('uint8') for k,v in weights.items()}
checks=sum((z['plans']['R'+str(i)+':2'] for i in range(1,101)),[]);sel=choose(np.array([[k in batch for k in keys] for batch,_ in checks]))
for j,(_,p) in enumerate(checks):
    for mode in set(sel)&set(p):assert [list(rows[x]) for x in sel[mode][j]]==p[mode]
parts=combinations(range(1,20),9);out={m:[] for m in sel}
while chunk:=list(islice(parts,1024)):
    mask=np.zeros((len(chunk),20),bool);mask[:,0]=True;mask[np.arange(len(chunk))[:,None],np.asarray(chunk)]=True
    left,right=choose(mask),choose(~mask)
    for m in sel:out[m].append(np.hstack((left[m],right[m])))
with open('split_ids.npz','xb') as fp:np.savez_compressed(fp,**{k:np.vstack(v) for k,v in out.items()})
print(put('split_seal.json',dict(data=file('split_ids.npz'),freeze=fr,time=time.time())))
