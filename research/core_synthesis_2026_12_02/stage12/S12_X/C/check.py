import numpy as np
from encode import render
from score import distance

for period in (23.6,115.25,156,470.1):
    for k in (1,3,5):
        w=k*round(period)
        # Half-open time bins vs line coordinates at raster endpoints.
        for i in (round(w*.29),round(w*.63)):
            z=np.zeros(w)
            z[i]=1
            ink=1-next(render(z,np.array([0,w]),1))[0]
            col=ink[5:12,5:-5].sum(0).argmax()+5
            assert abs(col+.5-240*i/(w-1))<=2
            j=col//16
            assert abs(i-(j+.5)*w/15)<=w/30+1+w/120

states=np.eye(2)[[0,1,0,1,0,1,1]]
d=distance(states,4)
assert d[-1].min()==0
assert (d[-2,:-1]+d[-1,1:]).min()>0
assert sorted(states[-3:].argmax(1))==sorted(states[1:4].argmax(1))
assert np.array_equal(states[-2:],states[-2:][::-1])
print('pulse and ABB checks passed')
