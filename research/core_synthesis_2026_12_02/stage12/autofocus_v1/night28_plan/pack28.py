"""Public NIGHT28 transport and selected ledger checks. Does not execute result code."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = 'night28_results_v1'
BASE = 'version job panel arm scope cell protocol expected units missing status reason'.split()
JOBS = set('BASE28 P28_H S28 O28 P28_Q R28 C28_T C28_S C28_F D28 E28 Z28'.split())
MAIN = {'R28_MAP','R28_LIFT','R28_LOCAL'}
TABLES = {
    'jobs':'phase',
    'cache':'historical shared new_calls fresh42 error',
    'corrected_pairs':'base comparable wins ties losses unchanged_mismatch',
    'ceilings':'choices infeasible vus',
    'quota':'budget selected target hit missed',
    'span':'band anchors usable reliable censored unresolved',
    'size_error':'band total matched unmatched log_error iou',
    'objects':'band proposals accepted rejected merged',
    'allocation':'possible selected touched paid',
    'counter':'eligible tried valid effects',
    'gpu':'scheduled completed reused new_images pad retries',
    'exchange':'k final entered removed lock_changes runs_delta normal_delta decline dense_lost',
    'ranking':'vus ap std_f1 lo hi',
    'paired':'base delta lo hi equal_lo equal_hi p holm3 drop1 drop2',
    'clusters':'group members vus_sum ap_sum f1_sum',
    'density':'thresholds vus first_jump top_count',
    'events':'band total old kept gain lost hit',
    'alarm':'base author point one normal empty points boxes harm',
    'guard':'windows points singles lock_points mismatch',
    'cost':'seconds peak_bytes',
    'checks':'test',
}
TEXT = set('README.md decision.md commands.md environment.txt tests.txt dictionary.md manifest.json locks.json verify_public.py'.split())
NAMES = TEXT | {t+'.csv' for t in TABLES}
STATES = set('OK STOP NA NOT_RUN INCOMPLETE INVALID WITHHELD'.split())
PROTOCOL = set('META BLIND SHADOW SYNTHETIC NATIVE FAST_ONLY LABEL_DIAGNOSTIC'.split())
FORBID = set('id name file filename file_id series_id source_name path coordinate coordinates labels label truth scores token_ids image raw secret'.split())


def need(ok,why):
    if not ok:
        raise ValueError(why)


def counts(r,fields):
    v = [int(r[k]) for k in fields.split()]
    need(min(v)>=0,fields)
    return v


def check(data):
    need(set(data)==NAMES,'whitelist')
    jobs,main = set(),set()
    for name in sorted(data):
        text = data[name].decode('utf8')
        need(text.strip() and '\0' not in text,name)
        if name.endswith('.json'):
            obj = json.loads(text)
            need(isinstance(obj,dict) and obj,name)
            if name=='manifest.json':
                need(obj.get('line')=='night28' and obj.get('exposed') is True and
                     obj.get('deployment') is False and obj.get('privacy_reviewed') is True
                     and obj.get('threshold')==.71 and obj.get('zero_shot') is True,name)
        if not name.endswith('.csv'):
            continue
        t = name[:-4]
        rows = csv.DictReader(StringIO(text))
        h = rows.fieldnames or []
        need(len(h)==len(set(h)) and set(BASE+TABLES[t].split())<=set(h),name)
        need(not {x.strip().lower() for x in h}&FORBID,'private field')
        seen = set()
        for r in rows:
            need(None not in r and None not in r.values(),name)
            key = tuple(r[k] for k in BASE[1:7])
            need(all(s.strip() for s in key) and key not in seen,(name,key))
            seen.add(key)
            job,panel,arm,scope,cell,protocol = key
            need(r['version']=='28.1' and job in JOBS and protocol in PROTOCOL,key)
            a,b,c = counts(r,'expected units missing')
            need(a==b+c and r['status'] in STATES,key)
            for val in r.values():
                try:
                    x = float(val)
                except ValueError:
                    continue
                need(math.isfinite(x),key)
            if t=='jobs':
                jobs.add(job)
            if t=='ranking':
                need(protocol in ('NATIVE','FAST_ONLY') and job in ('BASE28','R28','E28'),key)
                if panel=='All870' and scope=='primary':
                    need(arm in MAIN and arm not in main and protocol=='NATIVE' and a==870,key)
                    main.add(arm)
            if t in ('quota','ceilings'):
                need(protocol=='LABEL_DIAGNOSTIC',key)
            if t=='exchange':
                need(protocol=='SHADOW',key)
            if r['status']!='OK':
                need(r['reason'].strip(),key)
                continue
            need(c==0,key)
            if t=='ranking':
                need(all(0<=float(r[k])<=1 for k in ['vus','ap','std_f1']),key)
                need(panel!='All870' or b==870,key)
            if t=='corrected_pairs':
                m,w,e,l,u = counts(r,'comparable wins ties losses unchanged_mismatch')
                need(w+e+l==b and w+l<=m<=b and u==0,key)
            if t=='quota':
                k,n,z,y,m = counts(r,TABLES[t])
                need(n==k and z==y+m,key)
            if t=='size_error':
                n,i,j = counts(r,'total matched unmatched')
                need(i+j==n,key)
            if t=='objects':
                n,i,j,m = counts(r,TABLES[t])
                need(i+j+m==n,key)
            if t=='counter':
                n,i,j = counts(r,'eligible tried valid')
                need(n>=i>=j,key)
            if t=='gpu':
                n,k,i,j,_,_ = counts(r,TABLES[t])
                need(k==i+j==n,key)
            if t=='exchange':
                k,n,i,j,l = counts(r,'k final entered removed lock_changes')
                need(k==n and i==j<=k and not l,key)
                if arm in ('single','pair'):
                    need(int(r['runs_delta'])<=0,key)
            if t=='events':
                n,o,h,g,l,y = counts(r,'total old kept gain lost hit')
                need(o==h+l and y==h+g and y+l<=n,key)
            if t=='guard' and panel=='All870' and arm=='O':
                need(counts(r,TABLES[t])==[4350,21750,735,637448,0],key)
        need(seen,name)
    need(jobs==JOBS and main==MAIN,'required jobs or ranking family')


def sums(data):
    return ''.join(f'{sha256(data[k]).hexdigest()}  {k}\n' for k in sorted(data)).encode()


def verify(path):
    digest = sha256(path.read_bytes()).hexdigest()
    need(path.name==ROOT+'.zip' and path.with_suffix('.zip.sha256').read_text().split()==[digest,path.name],
         'sidecar')
    with ZipFile(path) as z:
        expected = {ROOT+'/'+k for k in NAMES|{'SHA256SUMS'}}
        need(len(z.namelist())==len(expected) and set(z.namelist())==expected,'members')
        need(z.testzip() is None,'CRC')
        data = {k:z.read(ROOT+'/'+k) for k in NAMES}
        need(sums(data)==z.read(ROOT+'/SHA256SUMS'),'internal hashes')
    check(data)


def build(stage,out):
    need(stage.is_dir() and not stage.is_symlink(),'stage')
    files = list(stage.iterdir())
    need({p.name for p in files}==NAMES and all(p.is_file() and not p.is_symlink()
                                                for p in files),'fresh flat staging')
    data = {p.name:p.read_bytes() for p in files}
    check(data)
    data['SHA256SUMS'] = sums(data)
    out.mkdir(exist_ok=True,parents=True)
    path = out/(ROOT+'.zip')
    side = path.with_suffix('.zip.sha256')
    need(not side.exists() and not path.exists(),'new output required')
    with ZipFile(path,'x',ZIP_DEFLATED) as z:
        for k in sorted(data):
            z.writestr(ROOT+'/'+k,data[k])
    with side.open('x') as f:
        f.write(f'{sha256(path.read_bytes()).hexdigest()}  {path.name}\n')
    verify(path)
    return path


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    if args.out:
        print(build(args.src,args.out))
    else:
        verify(args.src)
    print('Transport and selected ledgers passed. Scientific validation still required.')
