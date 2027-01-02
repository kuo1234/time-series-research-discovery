"""Public ZIP contract and selected ledgers only. Never run code from a result ZIP."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
from io import StringIO
import argparse
import csv
import json
import math

MAIN = {k: 'WIDE_RX' for k in ('R_D', 'R_L', 'R_DL')}
JOBS = set('BASE30 P30 D30 L30 R30 Z30 E30'.split())
TEXT=set('README.md decision.md dictionary.md commands.md environment.txt tests.txt manifest.json locks.json verify_public.py'.split())
KEY='job panel arm scope cell protocol'.split()
BASE=KEY+'version expected units missing status reason'.split()
TABLE={
    'jobs':'phase',
    'cache':'history shared fresh repeat max_error',
    'overlap':'band code count',
    'supply':'band slots proposed rejected delivered gain lost normal',
    'segments':'band eligible supported touch inner_before inner_after declined normal',
    'payment':'domain opportunity entered exited true_in true_out normal_delta run_delta',
    'zoom':'centers options exact near2 gained lost ties',
    'actions':'eligible altered advanced delayed same ties',
    'gpu':'scheduled completed reused fresh pad retries',
    'ranking':'base vus ap std_f1 lo hi',
    'paired':'base base_vus delta lo hi equal_lo equal_hi exceed p holm3',
    'groups':'group files vus_sum ap_sum f1_sum',
    'density':'thresholds vus first_jump top_true',
    'events':'base band total old kept gain lost hit decline',
    'budget':'k distinct duplicate normal runs dense_lost',
    'alarm':'base author one point normal empty boxes points harm',
    'guard':'checks mismatch',
    'frontier':'goal comparator status_detail evidence',
    'checks':'test result',
    'cost':'calls seconds peak_bytes'}
NAMES=TEXT|{t+'.csv' for t in TABLE}
BLOCK=set('id file file_id filename source_name series_id path coordinate coordinates scores labels truth_vector raw image secret'.split())
PROTOCOL=set('META BLIND NATIVE FAST_ONLY SYNTHETIC SHADOW LABEL_DIAGNOSTIC'.split())
STATES=set('OK NA STOP NOT_RUN INCOMPLETE INVALID WITHHELD'.split())


def need(test,msg):
    if not test:
        raise ValueError(msg)


def uints(r,names):
    values=[int(r[k]) for k in names.split()]
    need(min(values)>=0,names)
    return values


def check(data,kind):
    need(set(data)==NAMES,'whitelist')
    jobs=set()
    family={}
    tests={}
    for name in sorted(data):
        text=data[name].decode('utf-8')
        need(text.strip() and '\0' not in text,name)
        if name.endswith('.json'):
            obj=json.loads(text)
            need(isinstance(obj,dict) and obj,name)
            if name=='manifest.json':
                need(obj.get('kind')==kind and obj.get('line')=='night30' and obj.get('exposed') is True
                     and obj.get('deployment') is False and obj.get('privacy_reviewed') is True
                     and obj.get('zero_shot') is True and obj.get('family')==MAIN,name)
            if name=='locks.json':
                for lock in ('plan_zip','host','inputs','s0','s1','s2','s3','witness'):
                    v=obj.get(lock,'')
                    need(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v),lock)
                if kind=='gpu':
                    parent=obj.get('cpu_zip','')
                    need(len(parent)==64 and all(c in '0123456789abcdef' for c in parent),'cpu_zip')
        if not name.endswith('.csv'):
            continue
        t=name[:-4]
        rows=csv.DictReader(StringIO(text))
        h=rows.fieldnames or []
        need(len(set(h))==len(h) and set(BASE+TABLE[t].split())<=set(h),name)
        need(not {k.strip().lower() for k in h}&BLOCK,name)
        seen=set()
        for r in rows:
            need(None not in r and None not in r.values(),name)
            key=tuple(r[k] for k in KEY)
            need(key not in seen and all(v.strip() for v in key),key)
            seen.add(key)
            job,panel,arm,scope,cell,proto=key
            need(job in JOBS and proto in PROTOCOL and r['version']=='30.1',key)
            a,b,c=uints(r,'expected units missing')
            ok=r['status']=='OK'
            need(a==b+c and r['status'] in STATES and
                 ((ok and c==0) or (not ok and r['reason'].strip())),key)
            for val in r.values():
                try:
                    x=float(val)
                except ValueError:
                    continue
                need(math.isfinite(x),key)
            if t=='jobs':
                jobs.add(job)
            if t=='overlap':
                need(proto=='LABEL_DIAGNOSTIC',key)
            if t in ('ranking','paired'):
                need(proto in ('NATIVE','FAST_ONLY') and job in ('BASE30','E30','R30')
                     and not arm.startswith(('DIAG','P30')),key)
                if scope=='primary' and panel=='All870':
                    book=family if t=='ranking' else tests
                    need(arm in MAIN and arm not in book and r['base']==MAIN[arm]
                         and a==870 and proto=='NATIVE',key)
                    book[arm]=r
            if not ok:
                continue
            if t=='overlap':
                code,count=uints(r,'code count')
                need(code<1024,key)
            if t=='supply':
                k,i,j,n=uints(r,'slots proposed rejected delivered')
                need(i==j+n and i<=k,key)
                if job=='D30' and scope=='four_slots' and panel=='All870':
                    need(k==3480,key)
            if t=='payment':
                u,v,i,j=uints(r,'entered exited true_in true_out')
                need(i<=u==v>=j and int(r['normal_delta'])==j-i,key)
            if t=='zoom':
                n,x,y=uints(r,'centers exact near2')
                need(x<=y<=n,key)
            if t=='events':
                n,o,h,g,l,y=uints(r,'total old kept gain lost hit')
                need(o==h+l and y==h+g and y+l<=n,key)
            if t=='gpu':
                n,k,i,j,_,_=uints(r,TABLE[t])
                need(k==i+j==n,key)
                if 'limit' in r and r['limit']:
                    need(n<=int(r['limit']),key)
            if t=='budget':
                k,i,j,n=uints(r,'k distinct duplicate normal')
                need(k==i+j+n,key)
            if t=='ranking':
                need(all(0<=float(r[k])<=1 for k in ('vus','ap','std_f1'))
                     and (panel!='All870' or b==870),key)
            if t=='guard':
                need(int(r['mismatch'])==0,key)
        need(seen,name)
    need(jobs==JOBS and set(family)==set(tests)==set(MAIN),'jobs/family')
    p={}
    for arm,r in tests.items():
        need(r['status']==family[arm]['status'],arm)
        if r['status']=='OK':
            need(abs(float(r['delta'])-float(family[arm]['vus'])+float(r['base_vus']))<1e-9,arm)
            n=int(r['exceed'])
            need(0<=n<=10000 and abs(float(r['p'])-(n+1)/10001)<1e-9,arm)
            p[arm]=float(r['p'])
        else:
            need(float(r['p'])==1.,arm)
            p[arm]=1.
    level=0.
    for j,arm in enumerate(sorted(p,key=p.get)):
        level=min(1.,max(level,(3-j)*p[arm]))
        need(abs(level-float(tests[arm]['holm3']))<1e-9,arm)


def sums(data):
    return ''.join(f'{sha256(data[k]).hexdigest()}  {k}\n' for k in sorted(data)).encode()


def root(kind):
    need(kind in ('cpu','gpu'),'kind')
    return 'night30_'+kind+'_v1'


def verify(path):
    need(path.name in ('night30_cpu_v1.zip','night30_gpu_v1.zip'),'result filename')
    kind=path.name.split('_')[1]
    prefix=root(kind)
    digest=sha256(path.read_bytes()).hexdigest()
    need(path.name==prefix+'.zip' and path.with_suffix('.zip.sha256').read_text().split()
         ==[digest,path.name],'sidecar')
    with ZipFile(path) as z:
        names={prefix+'/'+k for k in NAMES|{'SHA256SUMS'}}
        need(len(z.namelist())==len(names) and set(z.namelist())==names and z.testzip() is None,'members')
        data={k:z.read(prefix+'/'+k) for k in NAMES}
        need(z.read(prefix+'/SHA256SUMS')==sums(data),'hashes')
    check(data,kind)


def build(src,out,kind="cpu"):
    prefix=root(kind)
    need(src.is_dir() and not src.is_symlink(),'staging')
    files=list(src.iterdir())
    need({f.name for f in files}==NAMES and all(f.is_file() and not f.is_symlink() for f in files),'files')
    data={p.name:p.read_bytes() for p in files}
    check(data,kind)
    data['SHA256SUMS']=sums(data)
    out.mkdir(exist_ok=True,parents=True)
    path=out/(prefix+'.zip')
    side=path.with_suffix('.zip.sha256')
    need(not path.exists() and not side.exists(),'fresh output')
    with ZipFile(path,'x',ZIP_DEFLATED) as z:
        for k in sorted(data):
            z.writestr(prefix+'/'+k,data[k])
    with side.open('x') as f:
        f.write(f'{sha256(path.read_bytes()).hexdigest()}  {path.name}\n')
    verify(path)
    return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--kind',choices=('cpu','gpu'),default='cpu')
    a=p.parse_args()
    if a.out:
        print(build(a.source,a.out,a.kind))
    else:
        verify(a.source)
    print('Transport and selected ledgers only. Run the trusted scientific verifier separately.')
