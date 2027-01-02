import json,csv,gzip,time,hashlib,statistics,sys
from pathlib import Path as P
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
root=P('private/priority1');m=root/'manifest.json';assert sha(m)=='9f542a82461de4ec62825b377d60c5242d7143d6a106c32eb862f0fa0f83263a';parts=json.loads(m.read_bytes())['parts'];base=P('out/replay.csv.gz');new=P('../vec870/out/files.csv');assert sha(base)=='5b7753e3c96b03f5e9e852614a56a207c6367537aee594ffb99c7d44d3b11ac6' and sha(new)=='b77ed1bdfda7e9048756f1dcfcd287465048dcabcf4da70e9c470fe5bb20362e'
with gzip.open(base,'rt') as f:refs={(r['key'],r['smooth']):float(r['vus']) for r in csv.DictReader(f) if r['method']=='M2' and r['alpha']=='0.1'}
with new.open() as f:prior={t['key']:t for t in csv.DictReader(f)}
for tag in ['eva','rest']:
 path=root/(tag+'.json');limit=time.monotonic()+14400
 while True:
  try:obj=json.loads(path.read_bytes());break
  except (FileNotFoundError,json.JSONDecodeError):
   if time.monotonic()>=limit:raise TimeoutError(tag)
   time.sleep(15)
 assert obj['manifest']==sha(m) and obj['code']=='31cb2ef987bcadb5e24c0b9219c939cb3e95b37b15aca4ee6d374b6d59dea679';rows=obj['files'];assert set(rows)==set(parts[tag]['items']);errors=[];summary={}
 for k,r in rows.items():
  for sm in ['NONE','Bi','CAP240'] if tag=='eva' else ['NONE']:
   x=refs[k,sm] if tag=='eva' else float(prior[k]['M2']);errors.append(abs(r['M2_'+sm]['score']-x))
 assert all(e<=1e-9 for e in errors);print('PASS',tag,len(errors),max(errors))
 for panel in (['U350','U279'] if tag=='eva' else ['New472','New248']):
  keys=[k for k in rows if prior[k]['scope']!='tune' and (panel in ['U350','New472'] or prior[k]['overlap']=='0')];assert len(keys)==int(''.join(c for c in panel if c.isdigit()));summary[panel]={}
  for sm in ['NONE','Bi','CAP240']:
   a,b=[statistics.mean(rows[k][n+'_'+sm]['score'] for k in keys) for n in ['M2','V4_BOTH']];summary[panel][sm]=[a,b,b-a];print(panel,sm,a,b,b-a)
 with (root/(tag+'_verified.json')).open('x') as f:json.dump(dict(method='fastvus250 diagnostic only',source=sha(path),maxerr=max(errors),checks=len(errors),summary=summary,code=sha(__file__)),f,allow_nan=False)
