"""Offline aggregate verification. python3 -IB check.py DIRECTORY_WITH_THREE_ZIPS
Requires NumPy. Does not execute code from archives or use raw observations.
"""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from math import comb, isclose
import csv, io, json, sys
import numpy as np

assert __debug__, "Do not use -O"
root=Path(sys.argv[1])
N='night21_results_v1'
F='vlm_format_marker_review_v1'
L='vlm_rel5_visual_review_v1'
pins={N:'2b9fe4e48bb1a7b70c188cef5d061a8bf29c443fcd20ce2662e336e4fd164cf9',
      F:'d8b5477646bb6d5f0582389b65f89a864441accc34a9d0fd44835bca6695a19e',
      L:'83f6dc52692f508d09e8b5ca3df32479615e31619af3d3929c71eea28ece1769'}
books={}
for k,h in pins.items():
    path=root/(k+'.zip')
    assert sha256(path.read_bytes()).hexdigest()==h
    z=books[k]=ZipFile(path)
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    inventory=z.read(k+'/SHA256SUMS').decode().splitlines()
    assert len(inventory)==len(z.namelist())-1
    for row in inventory:
        digest,n=row.split(None,1)
        assert sha256(z.read(k+'/'+n.removeprefix('./'))).hexdigest()==digest
    print(k,h,len(inventory),'hashes OK')
def tab(k,f):
    return list(csv.DictReader(io.StringIO(books[k].read(k+'/'+f+'.csv').decode('utf-8-sig'))))
def js(k,f):
    return json.loads(books[k].read(k+'/'+f+'.json'))
def where(t,**kw):
    return [r for r in t if all(r[k]==v for k,v in kw.items())]
def one(t,**kw):
    a,=where(t,**kw)
    return a
def total(t,k):
    return sum(int(x[k]) for x in t)
def test(g,l):
    return min(1,2*sum(comb(g+l,j) for j in range(min(g,l)+1))/2**(g+l))
def close(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-11),(a,b)
print('\nVLM: fixed field and answer transitions')
t=tab(F,'format')
links=tab(F,'format_pairs')
prompts=js(F,'protocol_prompts')
ns=0
for a in ('old','plain','json'):
    for k in prompts[a]:
        b=prompts[a+'S'][k]
        assert b['prompt']==prompts[a][k]['prompt']
        s=b['schema']
        assert s['additionalProperties'] is False and set(s['required'])==set(s['properties'])
        for p in s['properties'].values():
            assert 'UNSURE' in (p.get('items') or p)['enum']
    x=one(t,arm=a,group='all')
    y=one(t,arm=a+'S',group='all')
    assert int(y['direct'])==124 and int(y['both_format'])==62
    ns+=int(y['direct'])
    link=one(links,before=a,after=a+'S',metric='exact')
    g,l=[int(link[v]) for v in ('gain','loss')]
    assert int(x['both_right'])+g-l==int(y['both_right'])
    fail=62-int(x['both_format'])
    print(a,'orig valid, exact, new exact',x['both_format'],x['both_right'],y['both_right'],
          'g/l',g,l,'exact two-sided',test(g,l),'minimum prior-valid status changes',max(0,g-fail)+l)
for r in links:
    k={'valid':'both_format','exact':'both_right'}[r['metric']]
    assert int(one(t,arm=r['after'],group='all')[k])-int(one(t,arm=r['before'],group='all')[k])==int(r['gain'])-int(r['loss'])
    assert sum(int(r[q]) for q in ('gain','loss','tie'))==62
views=tab(F,'views')
assert ns+total(views,'direct')==2532 and total(views,'n')==2160
p=tab(F,'pairs')
dice=[]
for a in ['A','C']:
    u=where(p,task=a)
    g,l=total(u,'second'),total(u,'first')
    dice.append((test(g,l),a))
    print(a,'both small,large',total(u,'both')+l,total(u,'both')+g,'g/l',g,l)
s=sorted(dice)
print('Holm',s[0][1],2*s[0][0],s[1][1],max(s[0][0]*2,s[1][0]))
patterns=where(tab(F,'row_patterns'),style='large')
for kind in ('one','same','different'):
    v=where(patterns,pattern=kind)
    print(kind,'bases',total(v,'both'),total(v,'bases'),'symbols',total(v,'right'),total(v,'symbols'),'output_same/reversed',total(v,'output_same'),total(v,'reversed_only'))
for n in ('1','2'):
    v=where(tab(F,'controls'),style='large',compare='L_R',rows=n)
    print(n,'row L/R error',total(v,'second')+total(v,'neither'),total(v,'first')+total(v,'neither'),'of',sum(total(v,k) for k in ('both','first','second','neither')))
print('\nREL5 technical/capacity, no model outcomes on real data')
tech=tab(L,'technical')
for r in tech:
    print(r['arm'],'valid/correct, ceiling if only invalid repaired',r['valid'],r['correct'],120-int(r['valid'])+int(r['correct']))
assert total(tech,'unique')==924 and total(tech,'wrong_length_views')==496
src=where(tab(L,'source'),panel='H33')
for a in ['O','K','KE','slot','slotZ','freeD','full','Hplus']:
    rs=where(src,table='capacity',arm=a,metric='S')
    gains=[int(one(rs,stratum='two',source=j)['numerator'])-b for j,b in zip(['S17','S18','S19'],[257,38,115])]
    print(a,'gain by source',gains,'one two no61',*[total(where(rs,stratum=k),'numerator') for k in ('one','two','no61')])
for a in ['O','Vslot','V5','INKslot','LATE','HASH']:
    r=where(src,table='paid',arm=a)
    v=lambda k:total(where(r,metric=k),'numerator')
    assert v('single')==410+v('gain_single')-v('loss_single')
    assert sum(v(k) for k in ('single','short2','long','normal','repeat'))==825
    print(a,'edits, single, +,-, unsafe',v('edits'),v('single'),v('gain_single'),v('loss_single'),total(where(src,table='guard',arm=a,metric='unsafe'),'numerator'))
print('\nNIGHT21 from source totals')
c=where(tab(N,'cluster'),metric='VUS-PR',reference='absolute')
ranks=tab(N,'ranking')
paired=tab(N,'paired')
for panel in ['U350','New472','Full822']:
    def source(a):
        rows=sorted(where(c,panel=panel,arm=a),key=lambda x:int(x['group']))
        n=np.array([int(x['units']) for x in rows])
        t=np.array([float(x['total']) for x in rows])
        close(t.sum()/n.sum(),one(ranks,panel=panel,arm=a)['VUS-PR'])
        return n,t
    n,j=source('J14')
    count=len(n)
    w=np.random.Generator(np.random.PCG64(16)).multinomial(count,[1/count]*count,size=10000)
    print(panel,'n, sources, J14, gap to .70',n.sum(),count,j.sum()/n.sum(),.70*n.sum()-j.sum())
    for a in ['P21','T21']:
        nn,x=source(a)
        assert np.array_equal(nn,n)
        d=x-j
        boot=w@d/(w@n)
        lo,hi=np.quantile(boot,[.025,.975])
        r=one(paired,panel=panel,arm=a,reference='J14',metric='VUS-PR')
        for y,key in [(lo,'lo'),(hi,'hi'),(d.sum()/n.sum(),'mean')]:close(y,r[key])
        print(a,x.sum()/n.sum(),'vs J',d.sum()/n.sum(),lo,hi,'sources +/-',int((d>0).sum()),int((d<0).sum()))
    if panel=='Full822':
        best=sorted([(source(a)[1].sum()/n.sum(),a) for a in set(r['arm'] for r in c if r['panel']==panel and r['arm'].startswith(('P21','T21')))],reverse=True)
        print('new scores',[(a,round(float(x),6)) for x,a in best])
        gaps=.70*n-j
        print('J14 two largest deficits (anonymous group,n,gap)',[(int(i),int(n[i]),float(gaps[i])) for i in np.argsort(-gaps)[:2]])
print('\nLeave-source-out accounting (do not use source for routing)')
full=one(ranks,arm='J14',panel='Full822')
for excluded in ('NoUCR','NoYAHOO'):
    hold=one(ranks,arm='J14',panel=excluded)
    n=822-int(hold['n'])
    score=822*float(full['VUS-PR'])-int(hold['n'])*float(hold['VUS-PR'])
    matching=[r for r in where(c,panel='Full822',arm='J14') if int(r['units'])==n and abs(float(r['total'])-score)<1e-9]
    assert len(matching)==1
    g=matching[0]['group']
    # Both 23-source panels use sorted source labels in report21.py
    u=one(c,panel='U350',arm='J14',group=g)
    un,ut=int(u['units']),float(u['total'])
    print(excluded,'excluded group n/avg/gap',n,score/n,.7*n-score,'U350',un,ut/un,.7*un-ut,'rest',(score-ut)/(n-un))
for row in where(tab(N,'strata'),panel='Full822',policy='length'):
    print(row['stratum'],row['n'],float(row['total'])/int(row['n']),row['gap70'],'#target files',row['targets'])
print('\nAlarm macro by source, independent arithmetic')
fs=where(tab(N,'f1_source'),panel='Full822')
alarm=where(tab(N,'alarm'),panel='Full822')
for mode in ('Bi','CAP240'):
    for pol in ('0.1','points','boxes_points'):
        for arm in ('M2','J14','P21','T21'):
            keys=dict(mode=mode,arm=arm,policy=pol)
            r=where(fs,**keys)
            assert len(r)==23
            a=one(alarm,**keys)
            for k in ('normal','empty'):
                assert total(r,k)==int(a[k])
            def fscore(x):
                twice=2*int(x['edges'])
                return twice/(twice+int(x['empty'])+int(x['missed']))
            val=sum(map(fscore,r))/len(r)
            close(val,a['author'])
            print(mode,pol,arm,round(val,6),a['points'],a['normal'],a['empty'])
print('\nSupport and exact leftmost peak geometry')
sup=where(tab(N,'support'),panel='Full822')
for a in ('J14','P21','T21'):
    r=one(sup,arm=a,policy='peaks')
    h=one(sup,arm=a,policy='long_inner')
    print(a,'flat-point fraction',int(r['flat_points'])/int(r['samples']),'budget,selected,exact,within1',r['budget'],r['selected'],r['exact'],r['within1'],'long paid/kept',h['paid'],h['kept'])
    assert sum(int(one(sup,arm=a,policy=pol)['paid']) for pol in ('single','short2','normal','long_boundary','long_inner'))==314730
for width in (60,240,960):
    # A change in a piecewise constant curve is possible only at an index where its input column tuple changes.
    pairs=[(i,tuple((min(239,240*i//(width-1))+d)//16 for d in (-8,0,8))) for i in range(width)]
    pairs=[(i,q) for i,q in pairs if min(q)>=2 and max(q)<=12]
    def starts(keys):
        last=None
        for i,q in pairs:
            here=tuple(q[j] for j in keys)
            if here!=last:yield i
            last=here
    base=set(starts([1]))
    shifted=set(starts([0,2]))
    assert base&shifted=={pairs[0][0]}
    print(width,'possible first maxima:',sorted(base),sorted(shifted),'overlap',sorted(base&shifted))
for a in ('P21','T21'):
    for v in ('base','aligned','wrong'):
        r=one(tab(N,'phase'),arm=a,policy=v,layer='4',width='60')
        print(a,v,'same argmax,base-column transitions,exact,single frames',r['same'],r['transition'],r['exact'],r['single_frames'])
print('\nLocation and oracle')
loc=where(tab(N,'location_source'),panel='Full822')
for mode,arms in [('Z0',('Z21','Z15','Z30','Z60')),('Z1',('P21',))]:
    for a in arms:
        rows=where(loc,mode=mode,arm=a,policy='paid')
        assert len(rows)==23
        print(mode,a,'single, gain, loss, lost2-60, lost61+, normal,repeat_global',*[total(rows,k) for k in ('single','gain_single','lost_single','lost_short2','lost_long','normal','repeat_global')])
        assert total(rows,'single')==671+total(rows,'gain_single')-total(rows,'lost_single')
        assert total(rows,'new')+total(rows,'normal')+total(rows,'repeat_global')==20550
        if a=='Z21':
            z=sorted([int(r['gain_single'])-int(r['lost_single']) for r in rows])
            print('net by anonymous source, sorted',z)
            print('offered,feasible,paid_exact,donated',*[total(where(loc,mode=mode,arm=a,policy='proposals'),k) for k in ('offered','feasible','paid_exact','donated')])
o=where(tab(N,'oracle_source'),panel='Full822',mode='rank')
for arm in ('old46','add_main','add_MIS'):
    for pol in ('free','long','all','cost'):
        r=where(o,arm=arm,policy=pol)
        assert total(r,'units')==822
        print(arm,pol,'source vs file ceiling',sum(float(x['total']) for x in r)/822,sum(float(x['file_sum']) for x in r)/822)
print('\nPair inversion fractions, not VUS-PR. Near a positive of any type, not necessarily the paired positive.')
top=where(tab(N,'top'),panel='Full822')
for a in ('P21','T21'):
    r=one(top,arm=a,mode='top1',policy='early')
    print(a,'top1 exits below/tied',r['below'],r['tied'],'total split slots upper bound',r['slots'])
    for k in where(top,mode='inversion',arm=a):
        pairs=int(k['pairs'])
        old,new,tie,strict=[int(k[v]) for v in ('old_cost2','new_cost2','tie_delta2','strict_delta2')]
        assert new-old==tie+strict
        print(a,k['policy'],k['size'],pairs,round(old/(2*pairs),6),round(new/(2*pairs),6),tie,strict)
for n in (60,240,960):
    checks=[r for r in tab(N,'phase') if r['width']==str(n) and r['policy']=='aligned']
    assert len(checks)==6
print('\nNew cross-check: legal opportunities by source and joint attainable maxima')
base=where(loc,mode='Z0',arm='O',policy='paid')
oracle=where(tab(N,'oracle_source'),panel='Full822',policy='cost')
assert len(base)==23 and total(base,'targets')==20254 and total(base,'visible_single')==977
assert total(base,'single')==671 and total(base,'target_file')==125
print('group, O, visible miss, offered, feasible, gained, donated, guarded max for offers/score/geometry/ten/expanded/four')
deltas=[]
for row in base:
    g=row['group']
    z=one(loc,group=g,mode='Z0',arm='Z21',policy='proposals')
    act=one(loc,group=g,mode='Z0',arm='Z21',policy='paid')
    before=int(row['single'])
    assert int(row['visible_single'])-before==int(z['visible_miss'])
    assert int(act['single'])==before+int(z['paid_exact'])-int(z['donated'])
    def attainable(arm):
        r=one(oracle,arm=arm,group=g,mode='Z0' if arm in ('offers','score','geometry') else 'Z1')
        assert int(r['unresolved'])==int(r['infeasible'])==int(r['gap'])==0
        assert int(r['joint'])==int(r['upper'])
        return int(r['joint'])
    values=[attainable(a) for a in ('offers','score','geometry','ten','expanded','four')]
    gain=[v-before for v in values]
    assert 0<=gain[0]<=int(z['feasible']) and gain[0]<=gain[1]<=gain[2]
    deltas.append(gain)
    if int(row['targets']):
        print(g,before,*[z[k] for k in ('visible_miss','offered','feasible','paid_exact','donated')],values)
    if g in ('17','18','19'):
        # Aggregate alignment only, never assume the same per-file keys.
        v=where(src,source='S'+g,table='paid',arm='O')
        keys=['units','paid','single','short2','long','normal','repeat_global']
        identity=[int(row[k]) for k in keys]
        assert identity==[int(one(v,metric=k)['numerator']) for k in ('files','k','single','short2','long','normal','repeat')]
        print('REL5 matching O aggregate, files/k/single/short2/long/normal/repeat',identity)
a=np.array(deltas)
print('guarded totals',(671+a.sum(0)).tolist(),'sources with potential gains',(a>0).sum(0).tolist())
assert (671+a.sum(0)).tolist()==[690,706,711,838,844,714]
assert (a>0).sum(0).tolist()[:3]==[2,3,4]
for method in ('Z21','Z15'):
    d=where(loc,arm=method,mode='Z0',policy='proposals')
    e=one(tab(N,'proposals'),panel='Full822',arm=method)
    print(method,'sources with feasible true proposals',[r['group'] for r in d if int(r['feasible'])>0])
    for key in ('donors_expected','donors_best','reselect_best','edits','feasible','paid_exact','donated'):
        close(sum(float(r[key]) for r in d),e[key])
    print(method,'donor random expectation/best, reselect best',*[e[k] for k in ('donors_expected','donors_best','reselect_best')])
# 61 scores, strict above q95 with higher interpolation, before peak and spacing filters.
assert np.quantile(np.arange(61),.95,method='higher')==57
print('Maximum positions strictly above q95 in 61 points',60-57)
print('\nDoes schema change valid answers? base counts: n, valid before/after, correct before/after')
for a in ('old','plain','json'):
    for task in 'ABCZ':
        u,v=[one(t,arm=k,group=task) for k in (a,a+'S')]
        print(a,task,u['bases'],u['both_format'],v['both_format'],u['both_right'],v['both_right'])
        if a=='plain' and task=='C':
            assert u['both_format']==v['both_format']==u['bases']=='12'
            assert int(u['both_right'])>int(v['both_right'])
for typ in ('X_Y','keep_flip'):
    r=where(tab(F,'controls'),style='large',compare=typ)
    print(typ,'errors one/two, total',total(r,'second')+total(r,'neither'),total(r,'first')+total(r,'neither'),sum(total(r,k) for k in ['both','first','second','neither']))
print('\nAbsolute J14 and paired difference vs M2 (same panel and source resamples)')
for panel in ('U350','Full822','New472'):
    base=sorted(where(c,panel=panel,arm='J14'),key=lambda r:int(r['group']))
    cmp=sorted(where(c,panel=panel,arm='M2'),key=lambda r:int(r['group']))
    assert [(r['group'],r['units']) for r in base]==[(r['group'],r['units']) for r in cmp]
    n=np.array([int(r['units']) for r in base])
    count=len(base)
    w=np.random.Generator(np.random.PCG64(16)).multinomial(count,[1/count]*count,size=10000)
    j=np.array([float(r['total']) for r in base])
    m=np.array([float(r['total']) for r in cmp])
    lo,hi=np.quantile(w@j/(w@n),[.025,.975])
    row=one(paired,panel=panel,arm='J14',reference='absolute',metric='VUS-PR')
    close(lo,row['lo'])
    close(hi,row['hi'])
    print(panel,lo,hi,'delta vs M2',(j-m).sum()/n.sum(),np.quantile(w@(j-m)/(w@n),[.025,.975]).tolist())
fd=where(tab(N,'f1_paired'),panel='Full822',reference='M2')
def macro_vec(mode,policy,arm,metric):
    keys={'author':('edges','empty','missed'),'point':('tp_points','normal','fn_points'),'one':('tp11','fp11','fn11')}[metric]
    arr=sorted(where(fs,mode=mode,policy=policy,arm=arm),key=lambda r:int(r['group']))
    tp,fp,fn=np.array([[int(r[k]) for k in keys] for r in arr]).T
    return np.divide(2*tp,2*tp+fp+fn,out=np.zeros(len(tp)),where=(2*tp+fp+fn)>0)
w=np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,size=10000)
checked=0
for mode in ('Bi','CAP240'):
    for policy in ('0.1','points','boxes_points'):
        for arm in ('P21','T21','J14'):
            for metric in ('author','one','point'):
                x=macro_vec(mode,policy,arm,metric)-macro_vec(mode,policy,'M2',metric)
                d=one(fd,mode=mode,policy=policy,arm=arm,metric=metric)
                close(x.mean(),d['mean'])
                lo,hi=np.quantile(w@x/23,[.025,.975])
                close(lo,d['lo'])
                close(hi,d['hi'])
                if policy!='boxes_points' and arm!='J14':
                    assert x.mean()<0
                    if metric=='author':assert hi<0
                checked+=1
print('F1 macro paired differences and intervals verified',checked)
print('PASS (public aggregates and algebra only)')
