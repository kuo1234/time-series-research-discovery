from common import *
import hmac,csv,collections
prev=P('../vit_parallel2'); pub=prev/'export2/public';transfer=pub.parent/'transfer.json';assert sha(transfer)=='0dc8492709cea76f29b2776d5a87102d36cf288259e70549cf772e2e578658e9';assert all(sha(pub/k)==v for k,v in load(transfer).items());fr=load(pub/'freeze.json')['required_before_freeze'];assert all(sha(prev/'code'/n)==d for n,d in fr['code_hashes'].items());m=prev/'out/REAL_pred.json';a=prev/'out/REAL_opened.json';assert sha(m)=='a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519' and sha(a)=='15cdf548382ecf008968ac162689c44120fff9e3d5fb89be1ab0debad59b0887';truth=load(a)['truth'];seals=load(m)['files'];rows={}
for i in (0,1):
 j=load(B/f'replay{i}.json');assert j['code']==sha('post/replay.py') and not set(j['files'])&rows.keys();rows.update(j['files'])
assert len(rows)==870 and rows.keys()==truth.keys()==seals.keys();salt=(pub.parent/'private.key').read_bytes();anon={hmac.digest(salt,('REAL:'+k).encode(),'sha256').hex()[:20]:k for k in rows};assert len(anon)==870
meta={anon[t['key']]:t for t in csv.DictReader(open(pub/'roster.csv')) if t['split']=='REAL'};u=[k for k in rows if 'U350' in meta[k]['panel'].split('|')];assert len(u)==350
for k,t in rows.items():assert t['truth']==truth[k] and t['seal']==seals[k]
for tab in ['rank/rank','local/windows']:
 seen=set()
 with gzip.open(pub/(tab+'.csv.gz'),'rt') as f:
  for r in csv.DictReader(f):
   if r['split']!='REAL':continue
   k=anon[r['key']];t=rows[k];arm=r['arm']
   if arm not in t['values']:continue
   if tab.startswith('rank'):
    if r['smooth']!='NONE':continue
    assert int(r['w'])==t['w'] and int(r['T'])==t['T'] and abs(float(r['VUS-PR'])-t['values'][arm])<1e-12
   else:
    if (r['smooth'],r['alpha'],r['budget'])!=('Bi','0.1','K'):continue
    assert (int(r['slots']),int(r['short']))==(t['slots'],t['values'][arm])
   assert (k,arm) not in seen;seen.add((k,arm))
 print(tab,len(seen),stamp());assert len(seen)==(2090 if tab.startswith('rank') else 3480)
vals={};fs={}
for arm,expected in zip(['M2','N0','W2_L4'],[(.6775200208320329,.5826128577048082),(.5191277370895929,.5128205930941943),(.6821044428380216,.5823669774092952)]):
 vals[arm]=np.mean([rows[k]['values'][arm] for k in u]);g=collections.defaultdict(lambda:np.zeros(3));
 for k in u:
  for n,h,*v in rows[k]['alarms']:
   if n==arm:g[meta[k]['source'],h]+=v
 names={s for s,h in g};assert len(names)==23 and len(g)==69
 def f1(t,p,n):return 2*t/(2*t+p+n) if t else 0
 fs[arm]=np.mean([max(f1(*g[s,h]) for h in ALPHAS) for s in names]);assert np.max(abs(np.array([vals[arm],fs[arm]])-expected))<1e-9
peaks=[sum(rows[k]['values'][n] for k in u) for n in ['DONLY_RAW','L4_RAW','DONLY_LOCK2','L4_LOCK2']];assert peaks==[380,396,416,449] and sum(rows[k]['slots'] for k in u)==5551
result=dict(status='PASS',native=vals,author=fs,short=peaks,K=5551,files=len(rows),time=stamp(),shards=[sha(B/f'replay{i}.json') for i in (0,1)],prior=sha(transfer));dump(O/'B0.json',result);print(result)
