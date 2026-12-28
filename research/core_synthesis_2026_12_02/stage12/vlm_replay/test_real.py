"""Negative receipt tests over real sealed material; do not alter any files."""
from collections import Counter
from unittest.mock import patch
from lock_replay import OLD, P, replay, verify_runs


def reject(fn):
    try:
        fn()
    except (AssertionError, ValueError, FileNotFoundError):
        return
    raise AssertionError('bad input accepted')


def test_receipts():
    doc=verify_runs()
    original=replay.read
    keys=original(OLD/'queue.json')['order']
    for problem in ('missing','tamper','duplicate','id','direction'):
        def altered(path,pin=None):
            obj=original(path,pin)
            if path.name=='registry.json':
                if problem=='duplicate':
                    obj['schedule'][1][0]=keys[0]
                if problem=='direction':
                    obj['schedule'][0][4]=not obj['schedule'][0][4]
            if path.stem==keys[1] and path.suffix=='.raw':
                if problem=='missing':
                    raise FileNotFoundError
                if problem=='tamper':
                    return original(path,'0'*64)
                if problem=='id':
                    obj['id']=original(path.with_name(keys[0]+'.raw'))['id']
            return obj
        with patch.object(replay,'read',altered):
            def bad():
                reg,_,raw=replay.ledgers(OLD)
                replay.decode_all(reg,raw,False)
            reject(bad)
    reject(lambda:original(P/'first/blind.json','0'*64))
    assert len(doc['decisions'])==72
    print('PASS real ledger: missing, digest, duplicate qid, duplicate reply, direction, blind pin')


def test_accounting():
    from score_replay import combine_counts
    z=Counter(proposed=2,paid=1,eligible=2,selected=1,rejected=1,paid_first=1,paid_second=0)
    combine_counts(z,Counter(rejected=1,legal=3))
    assert z['rejected']==z['rejected_products']==1
    reject(lambda:combine_counts(Counter(z,paid=2),Counter(rejected=0)))
    print('PASS separate rejected proposals and rejected products')


if __name__=='__main__':
    test_receipts()
    test_accounting()
