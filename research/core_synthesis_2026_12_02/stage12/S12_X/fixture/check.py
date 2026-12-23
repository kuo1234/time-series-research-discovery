"""CPU levels 1 and 2. Run here with MPLBACKEND=Agg python -B check.py."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.signal import detrend
from PIL import Image
from fixture import pair, KINDS
from design import cases

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"stage4/harness"))
import s4_vit4ts as s4


def ideal(k):
    r, q = "ABCD", {"swap":"ACBD", "seam":"ACBD", "rotation":"BCDA",
                    "missing":"ABD", "duplicate":"ABCCD"}.get(k, "ABCD")
    if k == "alternate":
        r, q = "ABA", "ABB"
    # Compare only identity, not amplitude or stage duration. Repeat to LCM.
    m = int(np.lcm(len(q), len(r)))
    a, b = [np.repeat(list(s), m//len(s)) for s in (q,r)]
    return dict(ref=r, query=q, nn=float((a[:,None]!=b).all(1).mean()),
                fixed=float((a!=b).mean()),
                roll=float(min((a!=np.roll(b,i)).mean() for i in range(m))))


def norm(x):
    z = detrend(x)
    return (z-z.min())/np.ptp(z)


def pixels(x, start):
    return s4.render_views(x[start:start+240], lambda z:z, None, .1, Path("."))[1][0,0]


def main():
    table = {k:ideal(k) for k in KINDS}
    assert list(table["swap"].values())[2:] == [0,.5,.5]
    rows, images = [], []
    for p in (120,240):
        for phase, noise in [(0,0),(17,.03),(31,.15)]:
            for k in KINDS:
                a,b = pair(k, period=p, phase=phase, noise=noise)
                assert not b.y.any() and (a.y.any() == (k!="jitter"))
                assert len(a.x)==len(b.x) and np.array_equal(a.x[:4*p],b.x[:4*p])
                if k not in ("swap","seam"):
                    continue
                lo,hi = a.event
                if not noise:
                    assert np.array_equal(np.sort(a.x), np.sort(b.x))
                seams = np.array([lo,(lo+hi)//2,hi])
                start = ((lo+hi)//2-120)//60*60
                left,right = [pixels(norm(s.x),start) for s in (b,a)]
                cols = np.rint((seams-start)*240/239).astype(int)
                ix = (cols[:,None]+[-1,0]).ravel()
                jump = np.max(np.abs((a.x-b.x)[seams]-(a.x-b.x)[seams-1]))
                diff = np.abs(left-right)
                if k=="swap":
                    assert jump == 0 and diff[:,ix].max()==0
                else:
                    assert jump > 1 and diff[:,ix].max()>.5
                rows.append(dict(kind=k,p=p,phase=phase,noise=noise,
                    seam_jump=float(jump), seam_pixel_max=float(diff[:,ix].max()),
                    changed_pixels=int(np.count_nonzero(diff))))
                if p==240 and not noise:
                    images.append(np.hstack([left,right,1-diff]))
    pulse = np.full(240,.5)
    for j in (12,119,225):
        pulse[j]=.9
        col = np.argmin(pixels(pulse,0)[30:80,3:-3].sum(0))+3
        assert abs(col-j*240/239)<2
        pulse[j]=.5
    Image.fromarray((255*np.vstack(images)).astype("uint8")).save("seams.png")
    actual = []
    for k,i,cfg,(a,b) in cases():
        if k!="swap":
            continue
        lo,hi = a.event
        seams = np.array([lo,(lo+hi)//2,hi])
        for start in range(0,len(a.x)-239,60):
            local = seams[(seams>start)&(seams<start+239)]-start
            if not len(local):
                continue
            ix = (np.rint(local*240/239).astype(int)[:,None]+[-1,0]).ravel()
            diff = np.abs(pixels(norm(a.x),start)-pixels(norm(b.x),start))
            actual.append(dict(i=i,start=start,cols=ix.tolist(),max_diff=float(diff[:,ix].max())))
    Path("checks.json").write_text(json.dumps(dict(ideal=table,pixels=rows,actual=actual),indent=2))


if __name__ == "__main__":
    main()
