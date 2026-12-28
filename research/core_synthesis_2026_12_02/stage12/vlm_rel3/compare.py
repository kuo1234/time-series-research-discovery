"""Compute the NIGHT18 common H18 hash without reading their score or candidate files."""
from blind import H,B,W,s,read,bridge,digest,rank13,np,sys

record=read(W/'candidates.json',sys.argv[1])
parts=[]
for k,d in sorted(s.roster(B).items()):
    v=read(W/'slates'/(k+'.json'),record['files'][k])
    with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
        m,j,t=(z[a] for a in ('M2','J14','R_TAPER'))
    with np.load(s.check(B/'visual'/(k+'.npz'),d['visual'])) as z:
        local=z['local']
    tracks=dict(raw=m,smooth=rank13.bi(m,max(1,len(m)//100)),j14=j,taper=t,local=local)
    case=v['strict']['case']
    assert v['tracks']=={a:digest(x.astype('<f8').tobytes()) for a,x in tracks.items()}
    peaks={a:[int(l+x[l:r].argmax()) for l,r in case['boxes']] for a,x in tracks.items()}
    assert v['peaks']==[sorted(set(z)) for z in zip(*peaks.values())]
    h=dict(case=case,seal=bridge.seal(case),tracks=v['tracks'],peaks=peaks)
    parts.append(digest(s.encode(h)))
print('H18',len(parts),digest(s.encode(parts)))
if len(sys.argv)>2:
    # Compare only the committed hash list from the other process.
    files=read(H/'night18/batch2/sealed.json',sys.argv[2])['files']
    assert files.keys()==record['files'].keys()
    assert parts==[files[k]['h'] for k in sorted(files)]
    print('differences',0)
