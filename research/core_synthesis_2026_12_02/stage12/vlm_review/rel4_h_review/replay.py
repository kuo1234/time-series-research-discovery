"""H v1.1 post-hoc blind replay. Local receipts only. No scorer, network or GPU.

Input is the original H private directory plus the original POS, NEXT, REL3
project roots. Outputs contain private IDs and coordinates. Do NOT publish.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent/'rel4_proposal_followup'/'pilot.py'
PILOT_SHA = '42f34d5b8fbb7dd10ebf1e0b10583214b7f068f72aa7927c9b8617da6064042e'
PINS = {
    'freeze':'2b34f28995f5aa418345304315c112f8c9ca365605c7d6a21b9c9b945c443e50',
    'registry':'5f3298c62f98dbb387b6c07a96bf7788ee741947004e253e6c73e8e8dc1aedb7',
    'answers':'47782115e3d3391866b9978cd2563311f468c43a368dc0d443f2c1769f302238',
    'raw':'2c059b59d96fae227c4f074df98814922de469480dcb974696c5d42c38ca1317',
    'decisions':'82d830397b31ebba2e5d847ce36a751c1635e7a670118fd0063dadfdec2da29b',
}
ARMS = {'V','ink','local','L','radius','uniform','separated'}
RULE = 'outer-json-lf-only-v1.1'
FENCE = '```'


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(b):
    return sha256(b).hexdigest()


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def read(path, pin=None):
    data = path.read_bytes()
    require(pin is None or sha(data)==pin, 'input digest')
    return json.loads(data)


require(sha(PILOT.read_bytes())==PILOT_SHA, 'pilot digest')
spec = spec_from_file_location('original_pilot', PILOT)
pilot = module_from_spec(spec)
spec.loader.exec_module(pilot)  # also checks the original controls.py digest


def unwrap(finish, text):
    """The only eligible change removes ONE complete lowercase json fence."""
    if finish == 'stop' and type(text) is str and text.startswith(FENCE+'json\n') and (
            text.endswith('\n'+FENCE) and text.count(FENCE)==2):
        inner = text[len(FENCE)+5:-len(FENCE)-1]
        if pilot.ctl.decode(0,False,finish,inner)[0] in pilot.VALID:
            return inner
    return text


def ledgers(private):
    config = read(private/'freeze.json',PINS['freeze'])
    reg = read(private/'registry.json',PINS['registry'])
    answers = read(private/'answers.json',PINS['answers'])
    require(answers['freeze']==PINS['freeze'] and answers['raw']==PINS['raw']
            and sha(encode(answers['decisions']))==PINS['decisions'], 'frozen answer ledger')
    require(config['registry']==PINS['registry'] and config['model']==reg['model'], 'model or registry')
    queue = read(private/'queue.json',config['queue'])
    keys = [r[0] for r in reg['schedule']]
    require(len(set(keys))==len(keys)==960 and keys==queue['order']
            and set(keys)==set(queue['tasks']), 'schedule')
    require(set(reg['files'])==set(answers['decisions']) and len(reg['files'])==72, 'cohort')
    records = {}
    ids = set()
    for q in keys:
        file = private/'receipts'/q
        rec = read(file.with_suffix('.json'))
        att = read(file.with_suffix('.attempt'))
        meta = dict(q=q,freeze=PINS['freeze'],**queue['tasks'][q])
        require(att['meta']==meta and all(rec[k]==v for k,v in meta.items()),'attempt mismatch')
        require(config['utc']<att['start']==rec['start']<=rec['end']<answers['utc'],'timestamps')
        obj = read(file.with_suffix('.raw'),rec['raw'])
        require(rec['status']==200 and obj['model']==config['model']['model'], 'model receipt')
        choice, = obj['choices']
        rid = obj['id']
        require(rid and rid not in ids and obj['usage']['completion_tokens']<=96, 'duplicate or overrun')
        ids.add(rid)
        records[q] = dict(finish=choice['finish_reason'],text=choice['message']['content'] or '',
                          usage=obj['usage'],rid=rid,record=rec)
    require(sha(encode(records))==PINS['raw'], 'receipt ledger')
    return reg,answers,records


def decode_all(reg, records, recovery):
    receipts = []
    counts = Counter()
    for q,part,k,j,rev,dot in reg['schedule']:
        r = records[q]
        finish, raw = r['finish'],r['text']
        text = unwrap(finish,raw) if recovery else raw
        kind,_ = pilot.ctl.decode(0,rev,finish,text)
        group = '/'.join([reg['files'][k]['panel'],part,'rev' if rev else 'fwd'])
        counts[group+'/'+kind] += 1
        if text != raw:
            counts[group+'/unwrapped'] += 1
        receipts.append((q,finish,text))
    require(len(receipts)==len(records), 'receipt count')
    starts = {k:v['starts'] for k,v in reg['files'].items()}
    return pilot.replay(reg['schedule'],receipts,starts),dict(counts)


def decide(k, reg, pairs, b, prev, p0):
    starts = reg['files'][k]['starts']
    require([w['start'] for w in b['windows']]==starts and set(prev['offers'])==ARMS,'parent geometry')
    ink = {p:t for w in b['windows'] for p,t in zip(w['positions'],w['values']['ri'])}
    find = [pairs['find',k,j] for j in range(5)]
    cal = [pairs['read',k,j] for j in range(5)] if k in reg['cal'] else []
    offers = dict(prev['offers'])
    for arm, ranked in prev['offers'].items():
        require(len(ranked)==5 and all(len(ps)==2 for ps in ranked), 'peer quota')
        offers['same_'+arm] = [ps[:len(f['common'])] for ps,f in zip(ranked,find)]
    offers['model'] = [f['common'] for f in find]
    o = b['original']['O']
    paid,attempts = {'O':o},{}
    for arm,ps in offers.items():
        for far,mode in ((True,'far_'),(False,'any_')):
            tag = mode+arm
            points,swaps,state = pilot.ctl.shadow(starts,o,ps,p0,b['n'],ink,far)
            if arm in ARMS:
                require(list(points)==prev['paid'][tag+'2'], 'peer drift')
            paid[tag] = points
            attempts[tag] = dict(swaps=swaps,state=state)
    return dict(find=find,cal=cal,offers=offers,paid=paid,attempts=attempts)


def run(private,pos,nxt,rel3,out):
    require(not out.exists() and not out.resolve().is_relative_to(private.resolve()),'new separate output only')
    reg,answers,records = ledgers(private)
    pairs,strict = decode_all(reg,records,False)
    require(sum(v for key,v in strict.items() if key.endswith('/invalid'))==960,'strict baseline')
    parents = {}
    for k,row in sorted(reg['files'].items()):
        filename = k+'.json'
        b = read(pos/'private/blind'/filename,row['blind'])
        prev = read(nxt/'private/blind'/filename,row['previous'])
        slate = read(rel3/'private/slates'/filename,prev['parents'][1])
        parents[k] = b,prev,slate['d0']['p0']
        old = decide(k,reg,pairs,*parents[k])
        pin = answers['decisions'][k]
        read(private/'decisions'/filename,pin)
        require(sha(encode(old))==pin, 'strict decision drift')
    # No v1.1 proposal is made before ALL 72 old decisions are byte-matched.
    pairs,recovered = decode_all(reg,records,True)
    data = {k:encode(decide(k,reg,pairs,*p)) for k,p in parents.items()}
    summary = dict(rule=RULE,script=sha(Path(__file__).read_bytes()),pilot=PILOT_SHA,prior=PINS,
                   requests=0,strict=strict,replay=recovered,decisions={k:sha(v) for k,v in data.items()})
    out.mkdir(mode=0o700)
    (out/'decisions').mkdir(mode=0o700)
    for k,blob in data.items():
        with (out/'decisions'/(k+'.json')).open('xb') as f:
            f.write(blob)
    with (out/'blind.json').open('xb') as f:
        f.write(encode(summary))
    print('POSTHOC blind seal',sha(encode(summary)),'files',len(data),'new requests 0')


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('private','pos','next','rel3','out'):
        parser.add_argument(name,type=Path)
    run(*vars(parser.parse_args()).values())
