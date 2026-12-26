import sys,pathlib,runpy,hashlib,json
p=pathlib.Path(__file__).resolve().parent;f=(p/'freeze.json').read_bytes();assert hashlib.sha256(f).hexdigest()==sys.argv[1]
for k,h in json.loads(f)['code'].items():assert hashlib.sha256((p/k).read_bytes()).hexdigest()==h
sys.path.insert(0,str(p));name=sys.argv.pop(2);runpy.run_path(str(p/(name+'.py')),run_name='__main__')
