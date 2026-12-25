"""Read only data. Run from the checked-out review commit, never from the archive."""
import csv
import gzip
import hashlib
import io
import json
import math
import re
import stat
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

if not __debug__:
    raise RuntimeError('Assertions required; disable -O')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(raw):
    return csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))


def check_payload(read):
    def obj(name):
        return json.loads(read(name))

    # Pin the independently transferred anonymous data, not a mutable ZIP manifest.
    manifest = read('transfer.json')
    assert sha(manifest) == '0dc8492709cea76f29b2776d5a87102d36cf288259e70549cf772e2e578658e9'
    files = json.loads(manifest)
    assert len(files) == 74
    for name, digest in files.items():
        assert sha(read(name)) == digest, name
    c = obj('checks.json')
    assert c['terminal'] == obj('receipts/audit_terminal.json')
    assert c['terminal']['pending'] == c['terminal']['failed'] == []
    assert c['terminal']['release'] == 'REVIEW_REQUIRED'
    assert obj('outside/handoff_checks.json')['join'] == 'NOT_RUN'
    freeze = obj('freeze.json')['required_before_freeze']
    registry = {r['record']: r for r in rows(read('receipts/registry.csv'))}
    assert all(registry[n]['sha256'] == d for n, d in freeze['input_roster_sha256'].items())
    assert obj('qrule.json')['time'] < freeze['utc'] < min(registry[s+'_input.json']['time'] for s in ('CHECK2','SHIFT2'))
    for n, field in [('qrule.json','calibration_receipt_or_exclusion'), ('env.json','environment_sha256'),
                     ('arm_registry.csv','arm_registry_sha256')]:
        assert files[n] == freeze[field]
    expected = dict(REAL=870, DEV2=320, CHECK2=1280, SHIFT2=640)
    ids = {r['key']: r for r in rows(read('roster.csv'))}
    assert len(ids) == c['roster'] == 4390
    assert Counter(r['split'] for r in ids.values()) == dict(expected, CAL2=1280)
    assert all(re.fullmatch('[0-9a-f]{20}', k) for k in ids)
    panels = {p: {k for k, v in ids.items() if p in v['panel'].split('|')} for p in ('U350', 'U279')}
    assert list(map(len, panels.values())) == [350,279]
    for s, n in expected.items():
        times = [registry[s+'_'+a+'.json']['time'] for a in ('pred','opened','send','rank')]
        assert times == sorted(times) and times[0] < times[1]
        for kind in ('rank','event'):
            audit = obj(f'receipts/{s}_{kind}_audit.json')
            assert audit['n'] == n and not audit['failures'] and audit['status'] == 'COLLECTED'
    counts, scores, baselines = defaultdict(Counter), defaultdict(dict), defaultdict(Counter)
    peaks = defaultdict(Counter)
    arms = ('DONLY_RAW','L4_RAW','DONLY_LOCK2','L4_LOCK2')
    maxerr = 0
    for table, size in c['tables'].items():
        with gzip.GzipFile(fileobj=io.BytesIO(read(table+'.csv.gz'))) as stream:
            reader = csv.reader(io.TextIOWrapper(stream, encoding='utf8', newline=''))
            header = next(reader)
            assert len(header) == len(set(header)) and header[:2] == ['split','key']
            i = 0
            for i, r in enumerate(reader, 1):
                assert len(r) == len(header) and r[1] in ids, (table,i)
                s,k = r[:2]
                if table == 'rank/rank':
                    assert ids[k]['split'] == s
                    counts[s][r[8]] += 1
                    if r[8] == 'OK':
                        assert all(math.isfinite(float(v)) for v in r[10:])
                        maxerr = max(maxerr, abs(float(r[-1])))
                        if k in panels['U350']:
                            group = scores[r[2],r[3]]
                            assert k not in group
                            group[k] = float(r[12])
                elif table == 'alarm/alarms' and r[2] in ('M2','N0','W2_L4') and r[3] in ('Bi','CAP240') and r[4] in ('0.1','0.01','0.001'):
                    for p, members in panels.items():
                        if k in members:
                            j = (p,r[2],r[3],ids[k]['source'],r[4])
                            for col in range(5,11):
                                baselines[j][col] += int(r[col])
                elif table == 'local/windows' and r[2:5] == ['Bi','0.1','K'] and r[5] in arms:
                    p = 'U350' if k in panels['U350'] else s
                    peaks[p][r[5]] += int(r[8])
                    peaks[p][r[5]+'_long'] += int(r[10])
                elif table == 'stats/timing':
                    assert r[3] == 'NA_MASK_TIMER'
            assert i == size, (table,i,size)
    # The original pandas summary and stdlib CSV reader differ by one ULP.
    assert max(maxerr,c['max_fast_error']) <= 1e-9
    assert abs(maxerr-c['max_fast_error']) <= math.ulp(maxerr)
    assert sum(counts.values(), Counter()) == c['native'] == {'OK':337054, 'NO_CLASS':40656}
    for s in expected:
        assert counts[s] == obj(f'receipts/{s}_rank_audit.json')['counts']
    ref = obj('receipts/W0.json')['baseline']['panels']
    def vus(p, arm, sm):
        return mean(scores[arm,sm][k] for k in panels[p])

    def f1(p, arm, sm, col):
        def at(src, alpha):
            t = baselines[p,arm,sm,src,alpha]
            den = 2*t[col]+t[col+1]+t[col+2]
            return 2*t[col]/den if den else 0
        return mean(max(at(src,a) for a in ('0.1','0.01','0.001')) for src in {ids[k]['source'] for k in panels[p]})

    errors = []
    for p in panels:
        for a in ('M2','N0'):
            for sm in ('NONE','Bi','CAP240'):
                errors.append(abs(vus(p,a,sm)-ref[p][a+'_'+sm]))
                if sm != 'NONE':
                    for suffix,col in [('author',5),('match',8)]:
                        errors.append(abs(f1(p,a,sm,col)-ref[p][a+'_'+sm+'_'+suffix]))
    assert len(errors) == 28 and max(errors) < 1e-9, errors
    assert abs(vus('U350','W2_L4','NONE')-.6821044428380216) < 1e-12
    assert abs(vus('U350','R','NONE')-.678252981505894) < 1e-12
    assert abs(f1('U350','W2_L4','Bi',5)-.5823669774092952) < 1e-12
    for s, short, long in [('U350',[380,396,416,449],[571,572]), ('CHECK2',[1522,1545,1552,1588],[531,530]), ('SHIFT2',[708,724,732,753],[266,264])]:
        assert [peaks[s][a] for a in arms] == short
        assert [peaks[s][a+'_long'] for a in arms[::2]] == long
    paired = {(r['panel'],r['endpoint'],r['left'],r['right']):r for r in rows(read('stats/paired.csv'))}
    assert len(paired) == 3436
    for panel in ('U350','CHECK2','SHIFT2'):
        r = paired[panel,'NONE_VUS-PR','M2','W2_L4']
        assert int(r['valid']) == 10000 and (float(r['lower']) < 0) == (panel=='U350')
    print('PASS: 74 payload digests,', sum(c['tables'].values()),'table rows, 28 baselines, W1/W2, U350 L4',vus('U350','W2_L4','NONE'))


def verify(path):
    digest = sha(path.read_bytes())
    assert Path(str(path)+'.sha256').read_text().split() == [digest,path.name]
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        assert len(set(names)) == len(names) < 200
        assert sum(i.file_size for i in z.infolist()) < 200_000_000
        for i in z.infolist():
            assert stat.S_ISREG(i.external_attr >> 16)
            assert all(re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]*',part) for part in i.filename.split('/'))
        manifest = z.read('SHA256SUMS').decode().splitlines()
        assert manifest == [sha(z.read(n))+'  '+n for n in sorted(set(names)-{'SHA256SUMS'})]
        meta = json.loads(z.read('freeze.json'))['required_before_freeze']
        for folder in ('code','plan'):
            for name,d in meta[folder+'_hashes'].items():
                assert sha(z.read(folder+'/'+name)) == d
        assert z.read('jobs.csv') == z.read('plan/jobs.csv')
        assert list(rows(z.read('jobs.csv'))) == meta['job_dependencies_and_exclusions']
        dec = json.loads(z.read('decision.json'))
        assert dec['run'] == meta['run_id'] and set(dec['jobs']) == {r['job'] for r in rows(z.read('jobs.csv'))}
        assert dec['baseline'] == 'M2-P0' and not dec['broad_gain']
        check_payload(z.read)
        print('PASS:',len(names),'entries;',digest)


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
