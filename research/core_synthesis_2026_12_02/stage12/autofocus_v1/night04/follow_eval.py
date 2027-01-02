from base import *
import accounting,itertools,matched,veto_oracle
from collections import Counter,defaultdict
pin='0f547f8c9c7018bd39f1db0e3a49323de88593f07b881bbf7cbf95a3faf7bfee';fs=get('follow_seal.json',pin);fr=get('follow_freeze.json',fs['freeze']);assert fr['code']==file('follow.py') and fr['plan']==file('FOLLOW.md') and fr['start']<=fs['time']<=time.time()
seal=get('seal.json',fr['original']);cfg=get('freeze.json',seal['config']);m=get('manifest.json',cfg['manifest']);links=get('links.json',cfg['links']);assert links.keys()==m.keys()==fs['files'].keys()==seal['files'].keys() and len(m)==52
z={k:get(P('follow')/(k+'.json'),h) for k,h in fs['files'].items()};orig={k:get(P('pred')/(k+'.json'),h) for k,h in seal['files'].items()};opened=put('follow_open.json',dict(seal=pin,at=time.time(),script=file(__file__)))
receipt=get('receipt.json','1bb57a39ab0e8c7b100f4b32c0283a9d696913acd9953e962bd597da638ebc13');prev_rows=get('rows.json',receipt['rows']);root=P('../vit_parallel4');r=P('../night03');idx=get(r/'inputs.json','839474ac5d04da7b6eb44e28bf04d60e5eb1c1da00fa396adca77e740040689b');roster=get(r/'private.json',idx['roster']);truth={stage:get(root/'out'/(stage+'_opened.json'),h)['truth'] for stage,h in [('REAL','a85fa51a8ecf68db08580ee58bcee8fdc5d1b0c9a5c7bd73b47d0033b28ffc11'),('NORMAL4','7f405978467e340d276cf2a2e11fde5a6d29c0ef1a2a40fac4d57479bfb47269')]}
back={v:k for k,v in get(r/'side_links.json','a8a7d9f316ac70e9b9d514578dc38c8ab97988883bc561ce7cffdb8f1585ee0a').items()};prior=get(r/'side_seal.json','4b38e6138efdcddb00047b0d825f9e30ea82c330699c443ff4c31f1d4f103f44');seen=set();unique=set();replay=0;paired=defaultdict(list);out={};private={};base_counts=Counter();modes=['EDGE/ALL/2','EDGE/SUPPORT/2','EDGE/STROKE/2','EDGE/BOTH/2','EDGE/ALL/1']
for group in ['MIX10-C','SINGLE10-B','CLEAN','PULSE']:
    agg=defaultdict(Counter);sub=[];veto=defaultdict(list);match=defaultdict(list);real=group in ['MIX10-C','SINGLE10-B'];g=Counter()
    for k,(p,j,pair) in links.items():
        if p!=group:continue
        x=array(P('in')/(k+'.npz'),m[k]);n=len(x['d']);stage='REAL' if real else 'NORMAL4';label=roster[j][1] if real else j;assert (stage,label) not in seen;seen.add((stage,label));y=array(root/'private'/stage/'labels'/(label+'.npz'),truth[stage][label])['y'];boxes=x['boxes']
        if real:
            v=roster[j][3];assert v not in unique;unique.add(v);q=back[j];gold=get(r/'side_pred'/(q+'.json'),prior['files'][q]);assert orig[k]['EDGE/ALL/2']==[row[:2] for row in gold['EDGE/EDGE']];replay+=1
        else:paired[tuple(pair)].append(p)
        st=x['starts'];assert len(st)>=4 and np.array_equal(st,np.unique(np.r_[np.arange(0,n-59,60),n-60]));g['files']+=1
        t=np.arange(n);ok=(t>=2)&(t<n-2)&(t%60>=2)&(t%60<=57)
        for lo,hi in boxes:ok[max(0,lo-2):hi+2]=False
        assert len(set(t[ok]//60))>=2
        if p=='PULSE':
            q=int(np.flatnonzero(y)[0]);g['seed_legal']+=int(ok[q]);g['any_legal_window']+=int(ok[q-2:q+3].any());g['bi_hit']+=int(any(lo<=q<hi for lo,hi in boxes))
        pred=orig[k];w,c=pred['EDGE/ALL/2'];options=[]
        for mask in itertools.product((False,True),repeat=2):
            options.append(accounting.score(y,boxes,*[[i for i,b in zip(row,mask) if b] for row in [w,c]]))
        sub.append(options);private[k]={}
        for method,ans in {**pred,**z[k]}.items():
            seeds,loc=ans;row=accounting.score(y,boxes,seeds,loc);assert all(ok[u] for u in seeds)
            if method in pred:
                assert row==prev_rows[k][method]
                if method.endswith('/ALL/2'):assert row['sent']==2;g['two_controls']+=1
            else:
                agg[method].update(row);private[k][method]=row
                if method.endswith('/FIVE'):assert seeds==pred[method.split('/')[0]+'/ALL/2'][0]
            if method in modes or (method in z[k] and not method.endswith('/FIVE')):
                assert set(zip(seeds,loc))<=set(zip(w,c));veto[method].append(row)
                if real:match[method].append(([a for a in options if a['sent']==row['sent']],row))
    out[group]=dict(arms=agg,checks=g,bounds={a:veto_oracle.audit(sub,b) for a,b in veto.items()},matched={a:{k:v for k,v in matched.summarize(b).items() if k!='distribution'} for a,b in match.items()})
assert len(seen)==52 and len(unique)==replay==20 and len(paired)==16 and all(sorted(x)==['CLEAN','PULSE'] for x in paired.values());assert cfg['control']=='EDGE/ALL/2'
report=put('follow_report.json',dict(panels=out,replayed=replay,paired=len(paired),real_distinct=len(unique)));print('REPORT',report);print('DONE',put('follow_receipt.json',dict(report=report,rows=put('follow_rows.json',private),opened=opened,at=time.time())))
