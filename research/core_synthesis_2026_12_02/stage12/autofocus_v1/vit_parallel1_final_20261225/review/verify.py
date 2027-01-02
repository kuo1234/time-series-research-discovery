"""Independent stdlib-only public ZIP verifier. Never extract or execute archive members."""
import csv,datetime as dt,hashlib,io,gzip,json,math,re,stat,sys,zipfile
from collections import defaultdict,Counter
from pathlib import Path as P
from statistics import mean

def sha(f):
 with open(f,'rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()

def check(p):
 assert sys.flags.optimize==0
 digest=sha(p);assert P(str(p)+'.sha256').read_text().split()==[digest,p.name]
 with zipfile.ZipFile(p) as z:
  members=z.infolist();names=set(z.namelist());assert len(names)==len(members)<170 and sum(i.file_size for i in members)<3_000_000_000
  for i in members:
   assert re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*',i.filename) and not {'..','.'}&set(i.filename.split('/')) and not stat.S_ISLNK(i.external_attr>>16) and not i.flag_bits&1
  manifest={}
  for line in z.read('SHA256SUMS').decode().splitlines():
   h,n=line.split('  ');assert n not in manifest and re.fullmatch('[a-f0-9]{64}',h);manifest[n]=h
  assert set(manifest)==names-{'SHA256SUMS'}
  for n,h in manifest.items():
   with z.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,n
  def obj(n):return json.loads(z.read(n))
  def rows(n):
   with z.open(n) as b:
    with io.TextIOWrapper(gzip.GzipFile(fileobj=b) if n.endswith('.gz') else b,encoding='utf-8',newline='') as f:yield from csv.DictReader(f)
  assert manifest['freeze.json']=='f1ab9f565f79a863a66f958fc09113a45b5b548e0998166fae394576809f20d9';f=obj('freeze.json');pin=f['artifacts_to_fill_before_freeze'];assert f['status']=='FROZEN' and pin['environment_sha256']==manifest['env.txt']
  for sub,group in [('code/','code_hashes'),('plan/','plan_hashes')]:assert all(manifest[sub+k]==h for k,h in pin[group].items())
  assert hashlib.sha256(json.dumps(pin['code_hashes'],sort_keys=True).encode()).hexdigest()==pin['implementation_sha256']
  roster=list(rows('roster.csv'));assert len(roster)==2438 and [r['job'] for r in rows('jobs.csv')]==f['jobs'];inp=obj('input_seal.json');pred=obj('pred_seal.json');score=obj('score_seal.json');checks=obj('checks.json');base=checks['baseline']['panels'];assert checks['baseline_alarm_rows']==4200 and checks['baseline']['f1rows']==1056 and checks['rank']['counts']['priority_checks']==5220 and checks['rank']['priority_max_error']<=1e-9
  for stage,n in [('REAL',870),('DEV',224),('CHECK',896),('SHIFT',448)]:
   keys={r['key'] for r in roster if r['split']==stage};assert len(keys)==inp[stage]['files']==n and keys==set(pred[stage]['files']);parse=dt.datetime.fromisoformat
   if stage in ('CHECK','SHIFT'):assert parse(pin['utc'])<parse(inp[stage]['time'])<parse(pred[stage]['utc']) and obj(stage+'_safety.json')['necessary']=='STOP_UNSAFE'
   for k in ['rank','alarm']:
    q=score[k][stage];assert set(q['files'])==keys and parse(pred[stage]['utc'])<=min(map(parse,q['open_utc']))
  assert obj('decision.json')['gate']=='STOP_UNSAFE' and obj('handoff_checks.json')['count']==870
  assert len(score['V7']['files'])==129 and score['V7_open']['time']>=score['V7_pred']['time']
  assert set('events.csv.gz transitions.csv.gz cuts.csv.gz pairs.csv.gz peak_slots.csv.gz suppression.csv.gz rank_changes.csv.gz outside.csv.gz errors.csv cost.csv source.csv f1_by_source.csv paired.csv leave_one.csv summary.csv alarms.csv.gz README.md reproduce.sh'.split())<=names
  for kind in ['rank','alarm']:
   for name,n in checks[kind]['rows'].items():
    with z.open(name+'.csv.gz') as b,gzip.GzipFile(fileobj=b) as g:
     head=g.readline().decode().strip().split(',');assert len(head)==len(set(head)) and not {'filename','path','start','end','position','peak','timestamp','label','x','y'}&set(head);assert sum(chunk.count(b'\n') for chunk in iter(lambda:g.read(2**20),b''))==n,name
  # Independently reconstruct source-pooled maxima and rates instead of trusting summary.csv.
  u={r['key']:r for r in roster if r['panel']=='U350'};assert len(u)==350;arms=['M2_P0','N0_P0','V6_FULL'];counts=defaultdict(Counter);totals=defaultdict(Counter);seen=set();alphas=['0.1','0.01','0.001']
  for r in rows('alarms.csv.gz'):
   if r['split']!='REAL':break
   k=r['key'];arm=r['arm'];sm=r['smooth'];a=r['alpha']
   if k not in u or arm not in arms or a not in alphas:continue
   tag=k,arm,sm,a;assert tag not in seen;seen.add(tag);cc={s:int(r[s]) for s in ['tp','fp','fn','tp11','fp11','fn11','short_C','short_P','short_N','one_P','normal','fp_points','T','boxes']}
   for panel in (['U350','U279'] if u[k]['overlap']=='0' else ['U350']):
    counts[panel,arm,sm,a,u[k]['source']].update(cc)
    if a=='0.1':totals[panel,arm,sm].update(cc)
  assert len(seen)==350*3*2*3
  def f1(v,suf):
   a=2*v['tp'+suf];return a/max(1,a+v['fp'+suf]+v['fn'+suf])
  summary={(r['panel'],r['arm'],r['smooth']):r for r in rows('summary.csv') if r['panel'] in base and r['alpha']=='0.1' and r['arm'] in arms}
  for ix,c in totals.items():
   panel,arm,sm=ix;src={s for p,n,t,a,s in counts if (p,n,t)==ix};assert len(src)=={'U350':23,'U279':21}[panel];r=summary[ix];assert all(int(float(r[k]))==v for k,v in c.items())
   for label,suf in [('author',''),('match','11')]:
    val=mean(max(f1(counts[panel,arm,sm,a,s],suf) for a in alphas) for s in src);assert abs(val-float(r[label+'_max']))<=1e-9
    if arm!='V6_FULL':assert abs(val-base[panel][arm[:2]+'_'+sm+'_'+label])<=1e-9
  ranks=defaultdict(list);nrank=Counter()
  for r in rows('files.csv.gz'):
   nrank[r['status']]+=1
   if r['status']=='NO_CLASS':continue
   assert float(r['check'])<=1e-9
   if r['panel']=='U350' and r['arm'] in ['M2','N0','V4_BOTH'] and r['smooth']!='F':
    for panel in (['U350','U279'] if u[r['key']]['overlap']=='0' else ['U350']):ranks[panel,r['arm'],r['smooth']].append(float(r['VUS-PR']))
  assert sum(nrank.values())==checks['rank']['rows']['files'];assert all(checks['rank']['counts'][k]==v for k,v in nrank.items())
  for (panel,arm,sm),v in ranks.items():
   assert len(v)==int(panel[1:]);
   if arm!='V4_BOTH':assert abs(mean(v)-base[panel][arm+'_'+sm])<=1e-9
  assert manifest['f1_errata/paired_corrected.csv']=='edf4b48d314b72fbffbbfa64e8631c6eb160a4cc68d89d4dd4dc00246a87536d'
  old=list(rows('f1_errata/paired_original.csv'));current=list(rows('paired.csv'))
  assert current[:512]==list(rows('f1_errata/paired_corrected.csv')) and current[512:]==old[512:]
  assert len(list(rows('f1_errata/f1_changes.csv')))==96 and sum(a!=b for a,b in zip(old,current))==88
  for r in current:
   if r['panel'] in base and r['metric']=='VUS-PR' and r['right'] in ['N0','M2']:
    for side in ['left','right']:assert abs(float(r[side+'_value'])-mean(ranks[r['panel'],r[side],r['smooth']]))<=1e-9
  print('PASS',len(members),'entries;',sum(nrank.values()),'rank rows;',len(seen),'alarm checks;',digest)
if __name__=='__main__':check(P(sys.argv[1]))
