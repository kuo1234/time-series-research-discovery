"""Negative integration tests using sealed metadata and actual private records."""
from seal_h import *
from copy import deepcopy
from unittest.mock import patch


def reject(fn):
    try:
        fn()
    except (AssertionError,ValueError,FileNotFoundError,KeyError):
        return
    raise RuntimeError('invalid input admitted')


def test():
    pin=sha(P/'freeze.json')
    freeze,queue=verify(pin)
    reg=read(P/'registry.json',REG)
    reject(lambda:verify('0'*64))
    reject(lambda:read(P/'missing-input.json'))
    for key in ('revision','template','model'):
        with patch('ask_h.identity',return_value={**freeze['model'],key:None}):
            reject(lambda:verify(pin))
    data=read(P/'processor.json')['views']
    pairs={}
    for q,task,k,j,rev,dot in reg['schedule']:
        assert data[q]['marker']==(60-dot if rev and dot is not None else dot)
        assert data[q]['png']==queue['tasks'][q]['png']
        pairs.setdefault((task,k,j),{})[rev]=q
    for z in pairs.values():
        a,b=[np.load(P/'input'/(z[r]+'.npy')) for r in (False,True)]
        assert np.array_equal(a,b[::-1],equal_nan=True)
        for j in range(61):
            assert a[244+j]==b[244+60-j]
    starts={k:r['starts'] for k,r in reg['files'].items()}
    rows=reg['schedule']
    blank=[(r[0],'missing','') for r in rows]
    reject(lambda:pilot.replay(rows,blank[:-1],starts))
    reject(lambda:pilot.replay(rows,blank[:-1]+blank[:1],starts))
    wrong=deepcopy(rows)
    wrong[0][4]=not wrong[0][4]
    reject(lambda:pilot.replay(wrong,blank,starts))
    for val in ('NaN','true','1.0','61','-1','1,1'):
        assert pilot.ctl.decode(0,False,'stop','{"kind":"points","ids":['+val+']}')[0]=='invalid'
    assert pilot.ctl.decode(0,False,'length','{"kind":"none","ids":[]}')[0]=='technical'
    assert pilot.ctl.decode(0,False,'stop','{"kind":"none","ids":[],"ids":[]}')[0]=='invalid'
    def pair(x,y):
        return pilot.combine(0,*[('stop',json.dumps(dict(kind='points',ids=p))) for p in [x,y]])
    assert pair([30],[30])['common']==(30,)
    assert not pair([30],[29])['common']
    assert pair([1,4],[56,59])['common']==(1,4)
    assert pair([2,56],[4,58])['common']==(2,56)
    assert not pair([29],[29])['common']
    assert pair([5,45],[15,55])['common']==(5,45)
    assert all(not r['common'] for r in pilot.replay(rows,blank,starts).values())
    cal=[r for r in rows if r[1]=='read'][:1]
    cal+=[r for r in rows if r[1]=='read' and r[2:4]==cal[0][2:4] and r[4]!=cal[0][4]]
    answers=[]
    for q,tag,k,w,rev,dot in cal:
        j=60-dot if rev else dot
        answers.append((q,'stop',json.dumps(dict(kind='points',ids=[j,(j+1)%61]))))
    assert not pilot.replay(cal,answers,starts)[tag,k,w]['correct']
    # Geometry only: first quota is zero, an offer cannot borrow from the next window.
    a=list(range(0,305,61))
    old=list(range(61,135,3))
    assert pilot.ctl.shadow(a,old,[[3],[],[],[],[]],(),305,dict.fromkeys(old,0))[0]==tuple(old)
    reject(lambda:pilot.ctl.shadow(a,old,[[61],[],[],[],[]],(),305,dict.fromkeys(old,0)))
    print('PASS metadata, negative controls, 480 paired views, 29280 round trips')


def sealed():
    from evaluate_h import check_order
    doc=read(P/'answers.json')
    pin=sha(P/'answers.json')
    bad=dict(created_at='2000-01-01T00:00:00+00:00',issue_url='/issues/129',
             body=' '.join((pin,doc['raw'],digest(doc['decisions']))))
    reject(lambda:check_order(doc,pin,bad))
    config,queue=verify(doc['freeze'])
    a,b=queue['order'][:2]
    reject(lambda:receipt(a,queue['tasks'][b],doc['freeze'],config['model']))
    original=receipt(a,queue['tasks'][a],doc['freeze'],config['model'])
    with patch('seal_h.receipt',return_value=original):
        reject(lambda:seal(doc['freeze'],True))
    print('PASS early opening, wrong binding and reused receipt rejected')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        sealed()
