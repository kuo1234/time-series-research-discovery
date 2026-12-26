import hashlib,json,math,pathlib
if not __debug__:raise RuntimeError('assertions required')
root=pathlib.Path(__file__).resolve().parent
def read(f,h):
    b=(root/f).read_bytes();assert hashlib.sha256(b).hexdigest()==h;return b
h='869e1151d791673328be349e57365144f323045a168ee2ac6d88aa7c431b17e0'
s=json.loads(read('summary.json',h));a=json.loads(read('audit.json','5590256c6b9a8041d14dd21616070109f3b58295b2ca9dbfc5fa3a1b9226aeed'))
read('geometry.py','4654355d82848bc546ce82e5f3e97f5bc51b5c3fceb4a7d1b952f022400b583f')
assert a['result']==h and a['checks']==18 and a['max_delta_error']<1e-15 and s['max_error']==s['metric_error']==0
assert a['total']==s['exact']==320 and s['images']==49440 and s['no_class']==48 and s['valid']==a['valid']==272 and not s['replay_only']
names='W0 W1 W1c W2 W3 W4 W5'.split();m=s['means'];assert set(m)==set(names)
rows=[line.split('|') for line in (root/'README.md').read_text().splitlines() if line.startswith('|W')]
assert len(rows)==7
for r,n in zip(rows,names):assert r[1].split()[0]==n and r[2:4]==[format(v,'.6f') for v in m[n]]
assert set(s['comparisons'])=={n+'-W0' for n in names[1:]}|{'W3-W4','W3-W2','W1c-W1'}
for label,pair in s['comparisons'].items():
    x,y=label.split('-');assert set(pair)=={'VUS','AP'}
    for i,col in enumerate(['VUS','AP']):
        z=pair[col];lo,hi=z['ci95'];assert lo<=hi and abs(m[x][i]-m[y][i]-z['delta'])<1e-12
        assert len(z['omit'])==4 and all(map(math.isfinite,[lo,hi,*z['omit']]))
        if label=='W3-W4':assert max(hi,*z['omit'])<0
        if label=='W2-W0':assert lo<0<hi
print('PASS: seven means, 18 paired contrasts, W0 aggregate receipt. Development only.')
