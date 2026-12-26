"""Fail closed even after a new checksum list is supplied."""
from pathlib import Path
import sys,io,zipfile,warnings
root=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(root))
import verify_public as v
original={p:(root/p).read_bytes() for p in v.ALLOW};v.check(original)
def reject(fn,*args):
    try:fn(*args)
    except (AssertionError,ValueError,KeyError):return
    raise ValueError('accepted mutation')
for name,a,b in [('readout_loo.csv',b'+1.470',b'+1.434'),('readout_loo.csv',b'VERIFIED',b'REPORTED'),('capacity.csv',b'350,350',b'350,349'),('actual.csv',b',449,',b',450,'),('checks.csv',b'verified',b'skipped'),('tests.json',b'"toy_rejects": 4',b'"toy_rejects": 0')]:
    assert a in original[name];d=original.copy();d[name]=d[name].replace(a,b,1);d['SHA256SUMS']=v.sums(d);reject(v.check,d)
r=original['actual.csv'].splitlines()
for bad in [r[:-1],r+r[1:2],[line+b',hidden' for line in r],[r[0][6:]]+r[1:]]:
    d=original.copy();d['actual.csv']=b'\n'.join(bad)+b'\n';d['SHA256SUMS']=v.sums(d);reject(v.check,d)
d=original.copy();d['actual.csv']=b'\n'.join([r[0]]+r[:0:-1])+b'\n';d['SHA256SUMS']=v.sums(d);v.check(d)
reject(v.check,dict(original,SHA256SUMS=b''))
for name in ['extra','../bad','manifest.json']:
    b=io.BytesIO()
    with warnings.catch_warnings(),zipfile.ZipFile(b,'w') as z:
        warnings.simplefilter('ignore',UserWarning)
        for k,s in original.items():z.writestr(k,s)
        z.writestr(name,'x')
    reject(v.read_zip,b.getvalue())
print('PASS: 14 corruptions rejected, permuted rows accepted')
