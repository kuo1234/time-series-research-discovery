import numpy as np
from probes import online, rebounds, designs, inject, KINDS, cpu_scores

cols = np.arange(60).reshape(4, 15)
for delay in (0, 60, 120, 180):
    z = online(cols, 425, delay)
    for t in range(420):
        vals = [cols[i, (t-60*i)//16] for i in range(4) if 0 <= t-60*i < 240]
        assert z[t] == np.mean(vals[:1+delay//60])
    assert np.all(z[420:] == 59)
assert rebounds([[59,100,150], [659,150,105], [1319,105,150]]) == 1
assert rebounds([]) == 0
seen = set()
for d in designs():
    a, p, n, c, m, h = (d[k] for k in ("a","p","n","c","length","target"))
    gap = 2*max(p,240)
    if a is None:
        assert n-c <= 2*gap
        continue
    kind = d["kind"]
    seen.add(kind)
    assert a-c >= gap and n-a >= gap
    if kind != "DRIFT":
        assert n-a-m >= gap
    sizes = [1,max(p,60),4*p,2*p,4*p,p,3*p,n-a]
    if not d["short"]:
        assert m == sizes[KINDS.index(kind)]
    assert h == max(1,round(m*{"PER×2":2,"PER×0.5":.5,"SCALE":1.5}.get(kind,1)))
    x = np.arange(n, dtype=float)
    y = inject(x,d,1.)
    assert len(y)==n+h-m and np.array_equal(y[:a],x[:a]) and np.array_equal(y[a+h:],x[a+m:])
assert seen == set(KINDS)
z = cpu_scores(np.random.default_rng(0).normal(size=3000),1800,60)
assert np.isfinite(z["LEFT_MP"][1800:]).all()
print("SMOKE_PASS")
