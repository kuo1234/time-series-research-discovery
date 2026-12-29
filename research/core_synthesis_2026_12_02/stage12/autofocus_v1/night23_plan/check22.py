"""Independent checks on the pinned NIGHT22 public release. No project imports."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

SHA = "30ebb5e283b8b1462510cbf78eb00d9d4b2c6bd67b93a452f4efd7c9a5360662"
HEAD = "64ef780462ba3b2c5a52eca2dee503ec68502b50"
PREFIX = "night22_results_v1/"
def check(b):
    if not b:
        raise ValueError("NIGHT22 evidence mismatch")

def sha(b):
    return hashlib.sha256(b).hexdigest()

def eq(a,b):
    check(np.isclose(float(a),float(b),rtol=0,atol=1e-11))

def load(path,code):
    check(sha(path.read_bytes()) == SHA)
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and len(z.namelist()) == len(set(z.namelist())) == 31)
        check(all(f.startswith(PREFIX) for f in z.namelist()))
        files = {p[len(PREFIX):]:z.read(p) for p in z.namelist()}
    listing = files.pop("SHA256SUMS").decode()
    check(listing=="".join(sha(files[f])+"  "+f+"\n" for f in sorted(files)))
    m=json.loads(files.pop("manifest.json"))
    check(m['revision']==HEAD and m['status']=='COMPLETE' and not m['omissions'])
    check(m['files']=={p:sha(b) for p,b in files.items()})
    if code:
        check(len(m['code'])==67)
        for f,d in m['code'].items():
            check(sha((code/f).read_bytes())==d)
        check((code/'verify_public.py').read_bytes()==files['verify_public.py'])
    data={k[:-4]:list(csv.DictReader(io.StringIO(b.decode()))) for k,b in files.items() if k.endswith('.csv')}
    check(len(data)==22 and m['rows']=={k:len(v) for k,v in data.items()})
    print("ZIP OK 31 members 22 tables",sum(m['rows'].values()),"rows", "67 code files match" if code else "code not provided")
    return data

def main(path,code):
    t=load(path,code)
    def find(table,**kw):
        return [r for r in t[table] if all(r[k]==v for k,v in kw.items())]
    def one(table,**kw):
        r,=find(table,**kw)
        return r
    def counts(rows,k):
        return sum(int(r[k]) for r in rows)
    def vector(rows,k):
        return np.array([float(r[k]) for r in sorted(rows,key=lambda r:int(r['group']))])
    def bootstrap(s,n):
        w=weights[len(n)]
        draw=w@s/(w@n)
        m=s.sum()/n.sum()
        p=(1+np.sum(np.abs(draw-m)>=abs(m)))/10001
        return m,*np.quantile(draw,[.025,.975]),p
    weights={k:np.random.default_rng(16).multinomial(k,[1/k]*k,10000) for k in range(1,24)}
    full="Full822"
    panels={'All870':870,'Full822':822,'Tuning48':48,'U350':350,'New472':472}
    native=find('cache',panel='All870',scope='native')
    work=[counts(native,k) for k in ('fresh','shared','legacy','repeats')]
    check(sum(work[:3])==26*870 and work[3]==924)
    print("fresh/shared/legacy/rechecked",work)
    parts={}
    results={}
    for panel,size in panels.items():
        arms=find('ranking',panel=panel)
        check(len(arms)==27)
        for r in arms:
            arm=r['arm']
            if arm=='ViT4TS':
                check(r['status']=='NOT_RUN')
                continue
            rows=find('clusters',panel=panel,reference='absolute',metric='VUS-PR',arm=arm)
            check(counts(rows,'units')==size and len(set(a['group'] for a in rows))==len(rows))
            n=vector(rows,'units')
            val=vector(rows,'total')
            if panel in parts:
                check(np.array_equal(parts[panel],n))
            parts[panel]=n
            results[panel,arm]=val
            eq(r['VUS-PR'],val.sum()/size)
        for a in ['R22','S22','R22_TAIL']:
            d=results[panel,a]-results[panel,'J14']
            m,lo,hi,p=bootstrap(d,parts[panel])
            r=one('paired',panel=panel,arm=a,reference='J14',metric='VUS-PR')
            for key,num in zip(('mean','lo','hi','p'),(m,lo,hi,p)):
                eq(r[key],num)
            print(panel,a,'%.9f diff %+.9f [%.9f,%.9f] p %.7f'%(results[panel,a].sum()/size,m,lo,hi,p))
    for p,a in results:
        if p!=full: continue
        for x,y,z in [('Full822','U350','New472'),('All870',full,'Tuning48')]:
            eq(results[x,a].sum(),results[y,a].sum()+results[z,a].sum())
    for arm in ['R22','S22']:
        print(arm,'total score contribution full/tune',*(round(float(sum(results[p,arm]-results[p,'J14'])),8) for p in [full,'Tuning48']))
    for a,b in [('R22_TAIL','R22'),('R22_TAIL','R_FLOOR'),('S22','R22')]:
        print('explore',a,'minus',b,'mean/lower/upper/p',*np.round(bootstrap(results[full,a]-results[full,b],parts[full]),9))
    for arm in ['R22','S22']:
        ref=one('reference',panel=full,arm=arm,scope='optimistic')
        zero=one('reference',panel=full,arm=arm,scope='cap64/960')
        check(int(ref['unchanged'])==int(zero['zero_files']))
        for suffix in ['', '_CLEAN_DIAGNOSTIC']:
            z=[r for r in find('reference',panel=full,arm=arm) if r['scope'].startswith(arm+suffix+'/')]
            check(len(z)==5 and counts(z,'before')==counts(z,'after')==314730)
            check(counts(z,'points')==31505338)
            normal,=[r for r in z if r['scope'].endswith('/normal')]
            print(arm+suffix,'changed/top/exit/net-normal',counts(z,'changed'),counts(z,'changed_top'),counts(z,'exits'),int(normal['after'])-int(normal['before']))
            if not suffix:
                top=one('top',arm=arm,scope='top1/early')
                for k in ('normal_entry','normal_exit','exits'):
                    eq(top[k],counts(z,'exits') if k=='exits' else normal['entries' if k=='normal_entry' else 'exits'])
    for scope in ['Bi/0.1','Bi/points','CAP240/0.1','CAP240/points']:
        for arm in ['M2','J14','R22','S22','R22_TAIL']:
            q=dict(panel=full,scope=scope,arm=arm)
            r=one('alarm',**q,reference='absolute')
            rows=find('f1',**q,reference='absolute')
            check(len(rows)==23 and np.array_equal(vector(rows,'units'),parts[full]))
            for k in ('normal','points','empty','edges','missed','tp_points','fp11','fn11'):
                check(counts(rows,k)==int(r[k]))
            for m,cols in [('author','edges empty missed'),('one','tp11 fp11 fn11'),('point','tp_points normal fn_points')]:
                t0,fp,fn=(vector(rows,k) for k in cols.split())
                den=2*t0+fp+fn
                s=np.divide(2*t0,den,out=np.zeros_like(t0),where=den>0)
                eq(r[m],s.mean())
                if arm=='M2' and m=='author':base=s
                if m=='author' and arm in ['R22','S22','R22_TAIL']:
                    d=bootstrap(s-base,np.ones(23))
                    pair=one('f1',**q,reference='M2',metric='author')
                    for field,value in zip(('mean','lo','hi'),d):eq(pair[field],value)
            if arm=='M2':old=r
            if arm in ['R22','S22']:
                edges=one('alarm',**q,reference='M2',kind='parent_edges')
                print(scope,arm,'F1/normal diff/lost long edges',round(float(r['author']),7),int(r['normal'])-int(old['normal']),edges['lost_long'])
    for panel in ('All870',full):
        org=one('paid',panel=panel,arm='O')
        for arm in ('LC1','L1','equal_ink','equal_random'):
            r=one('paid',panel=panel,arm=arm)
            g=one('guard',panel=panel,arm=arm)
            check(int(r['paid'])==25*panels[panel]==sum(int(r[k]) for k in ['normal','new','repeat_global']))
            check(int(r['single'])-int(org['single'])==int(g['exact_gain'])-int(g['exact_loss'])==int(r['net']))
            check(int(g['lost'])==sum(int(r['lost_'+k]) for k in ('single','short2','long')))
            check(max(int(g[k]) for k in ['normal_increase','repeat_global_increase','windows_more'])<=int(g['unsafe']))
            rows=find('source',panel=panel,arm=arm,scope='paid')
            check(counts(rows,'net')==int(r['net']))
            print(panel,arm,'edits/hit/gain/loss/net/leave/unsafe',r['edits'],r['single'],g['exact_gain'],g['exact_loss'],r['net'],r['leave_min'],g['unsafe'])
    for r in find('capacity',scope='strict'):
        rows=find('source',panel=full,arm=r['arm'],scope='bound/strict')
        delta=vector(rows,'net')
        eq(r['joint'],671+delta.sum())
        eq(r['forced'],counts(rows,'forced'))
        eq(r['leave_min'],delta.sum()-max(delta))
        eq(r['sources_positive'],sum(delta>0))
        print('strict',r['arm'],r['joint'],r['forced'],'gains',[(a['group'],int(a['net'])) for a in rows if int(a['net'])])
    for s in ['clean','single','pair']:
        for a in ['energy_15','energy_both','signed_both']:
            z=[r for r in find('dense',panel='Synthetic',arm=a) if r['scope'].startswith('main/') and r['scope'].endswith('/'+s+'/crop600/offer')]
            check(counts(z,'cases')==1800)
            print(s,a,'reject/singles/exact/double/paid/normal',*[counts(z,k) for k in ['rejected','singles','exact','double','paid','normal']])
    print('PASS public aggregates only')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('--code',type=Path)
    opt=ap.parse_args()
    main(opt.archive,opt.code)
