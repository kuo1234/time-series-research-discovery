"""Pack raw-coordinate artifacts and per-arm denominators; CPU only."""
import csv,json,sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import xlib as L
from evalx import event
from a_eval import resolve

line=sys.argv[1]
root=L.X/line
views={}; diag=[]; pts={}
fig,axs=plt.subplots(4,3,figsize=(15,10),layout='constrained')
for ax,r in zip(axs.flat,L.rows()):
    sid=r['id']; k=L.key(sid); tag=sid.split('::')[1][:3]
    cut=int(r['train_end']); x,y=L.load(sid); a,b=event(y,cut)
    folder=root/('out_v2' if line=='B' else 'out')/k
    base=L.X/'A/out'/k
    plan=json.loads((base/'plan.json').read_text())
    for path in sorted(folder.glob('*.npz')):
        with np.load(path) as f:
            m=json.loads(str(f['stats'])); st=f['starts']; w=m['W']; refs=f['refs']
            name=path.stem; key=tag+'_'+name
            ok=st+w>cut
            legal=(np.abs(st[ok,None]-st[refs])>=w).sum(1)
            prefix=(st[refs]+w<=cut)
            pre=((np.abs(st[ok,None]-st[refs])>=w)&prefix).sum(1)
            views[key]=dict(starts=st.tolist(),release=(st+w).tolist(),W=w,S=m['S'],refs=refs.tolist(),
                coverage=[0,int(st[-1]+w)],prefix_lt3=int((pre<3).sum()),nquery=len(pre),
                legal=legal.tolist(),legal_bank_ratio=float(legal.mean()/len(refs)))
            if line=='A':
                views[key].update(hist15=int(15*legal.sum()),empty=float((legal==0).mean()),fallback=0,alias=m['alias'])
                if m['legal_test']['lt3']==0:
                    scores=f['points']; scores[st[-1]+w:]=np.nan
                    pts[key]=scores
            else:
                for field in f.files:
                    if field.startswith(('pts_','ord_')):
                        arr=f[field]
                        if field.startswith('pts_'): arr[st[-1]+w:]=np.nan
                        pts[key+'_'+field]=arr
    lo=max(cut,a-480); hi=min(len(y),b+480)
    for label,j in ([('B0','A0'),('C15',resolve(plan,'C15_Srel')),('W240 rel','W240_Srel')] if line=='A' else [('B0','W240_pts_B0'),('PH10','W240_pts_PH10'),('C15 L6 FIX','C15-L6_pts_OM-FIX')]):
        z=pts[tag+'_'+j]; ax.plot(np.arange(lo,hi),z[lo:hi]/np.nanmax(z[cut:]),lw=1,label=label)
    ax.axvspan(a,b,color='orange',alpha=.4); ax.set_title('#'+tag+'  P='+r['P0'])
axs.flat[0].legend(fontsize=7)
fig.savefig(root/'traces.png',dpi=120)
(root/'views.json').write_text(json.dumps(views,separators=(',',':')))
for i in range(4):
    np.savez_compressed(root/f'points{i}.npz',**{k:v for j,(k,v) in enumerate(pts.items()) if j%4==i})
print('exported',line,len(views),len(pts))
