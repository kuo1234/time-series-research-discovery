"""Validate raw receipts, then seal all label-free proposal and adoption decisions."""
from ask_h import *


def receipt(q,meta,pin,model):
    path=P/'receipts'/q
    rec=read(path.with_suffix('.json'))
    start=read(path.with_suffix('.attempt'))
    assert start['meta']==dict(q=q,freeze=pin,**meta) and start['start']==rec['start']<=rec['end']
    assert all(rec[k]==v for k,v in start['meta'].items())
    raw=path.with_suffix('.raw').read_bytes() if path.with_suffix('.raw').exists() else b''
    assert sha(raw)==rec['raw']
    text,finish,usage,rid='','technical',{},None
    if rec['status']==200:
        response=json.loads(raw)
        assert response['model']==model['model']
        choice,=response['choices']
        text=choice['message']['content'] or ''
        finish=choice['finish_reason']
        usage=response['usage']
        assert usage['completion_tokens']<=96
        rid=response['id']
    return dict(finish=finish,text=text,usage=usage,rid=rid,record=rec)


def seal(pin,check=False):
    config,queue=verify(pin)
    reg=read(P/'registry.json',REG)
    rows=reg['schedule']
    assert [r[0] for r in rows]==queue['order']
    assert len(list((P/'receipts').glob('*.attempt')))==len(rows)==960
    ans={}
    ids=set()
    for q in queue['order']:
        r=receipt(q,queue['tasks'][q],pin,config['model'])
        assert config['utc']<r['record']['start'] and q not in ans
        if r['rid'] is not None:
            assert r['rid'] not in ids
            ids.add(r['rid'])
        ans[q]=r
    assert max(ans[q]['record']['end'] for q,*_ in rows[:720])<=min(ans[q]['record']['start'] for q,*_ in rows[720:])
    result=pilot.replay(rows,[(q,r['finish'],r['text']) for q,r in ans.items()],
                        {k:r['starts'] for k,r in reg['files'].items()})
    frozen={}
    for k,row in reg['files'].items():
        b=read(POS/'private/blind'/(k+'.json'),row['blind'])
        prev=read(NEXT/'private/blind'/(k+'.json'),row['previous'])
        slate=read(Path(os.environ['REL3'])/'private/slates'/(k+'.json'),prev['parents'][1])
        p0=slate['d0']['p0']
        starts=row['starts']
        o=b['original']['O']
        ink={p:t for w in b['windows'] for p,t in zip(w['positions'],w['values']['ri'])}
        offers=dict(prev['offers'])
        find=[result['find',k,i] for i in range(5)]
        cal=[result['read',k,i] for i in range(5)] if k in reg['cal'] else []
        for a,ranked in list(offers.items()):
            offers['same_'+a]=[r[:len(v['common'])] for r,v in zip(ranked,find)]
        offers['model']=[r['common'] for r in find]
        paid={'O':o}
        attempts={}
        for arm,ps in offers.items():
            for far,mode in ((True,'far_'),(False,'any_')):
                tag=mode+arm
                selected,swaps,state=pilot.ctl.shadow(starts,o,ps,p0,b['n'],ink,far)
                if arm in prev['offers']:
                    assert list(selected)==prev['paid'][tag+'2']
                paid[tag]=selected
                attempts[tag]=dict(swaps=swaps,state=state)
        data=dict(find=find,cal=cal,offers=offers,paid=paid,attempts=attempts)
        path=P/'decisions'/(k+'.json')
        frozen[k]=digest(data)
        if not check:
            save(path,data)
        assert sha(path)==frozen[k]
    doc=dict(freeze=pin,raw=digest(ans),decisions=frozen,requests=len(rows),success=len(ids),
             generated=sum(v['usage'].get('completion_tokens',0) for v in ans.values()))
    assert doc['generated']<=92160
    if check:
        saved=read(P/'answers.json')
        assert saved.pop('utc')<time.time() and saved==doc
        print('byte replay passed',len(frozen))
    else:
        print('answers',save(P/'answers.json',dict(**doc,utc=time.time())))
    print('raw',doc['raw'],'decisions',digest(frozen),'requests',len(rows),'OK',len(ids))


if __name__=='__main__':
    seal(sys.argv[1],len(sys.argv)>2)
