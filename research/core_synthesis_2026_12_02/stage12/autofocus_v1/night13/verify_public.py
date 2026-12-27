"""Offline public checks. No private evaluator, model or network access required."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('assertions required')


def safe(v):
    if (re.search(r'(?i)\b[a-f0-9]{32}\b',v) or re.search(r'[/\\\[\]\r\n]',v)
            or v.startswith(('=','@')) or v.lower() in ('nan','inf','-inf','+inf')):
        raise ValueError('unsafe or invalid cell')


def check_rows(rows):
    for row in rows:
        if int(row['n'])!=350 or row['status']!='OK':
            raise ValueError('partial or failed rank')
        if row['policy']=='native250':
            assert 0<=float(row['max_error'])<=1e-9
        else:
            assert row['policy']=='fast250' and row['max_error']=='NA'
        assert 0<=float(row['vus'])<=1
        for k in ('69','70'):
            assert abs(float(row['vus'])-int(k)/100-float(row['delta'+k]))<1e-12


def read(path):
    op = gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows
    for row in rows:
        for k,v in row.items():
            safe(k)
            safe(v)
    return rows


def verify_rank(d):
    rank = read(d/'ranking.csv')
    check_rows(rank)
    curves = {r['arm']:float(r['vus']) for r in rank}
    assert len(curves)==len(rank)==22
    for a,expected in [('M2',.677520021),('W2',.682104443),('R7',.682608186),
                       ('N2',.681695581177),('U2',.679575636172)]:
        assert abs(curves[a]-expected)<1e-9
    groups = read(d/'rank_groups.csv')
    for a in curves:
        for b in ('W2','R7'):
            panel = {r['panel']:r for r in groups if r['arm']==a and r['reference']==b}
            for parts in [('long1_5','long6','mixed','short'),('U279','OTHER71'),
                          ('active','inactive'),('zero','below_1pct','at_least_1pct')]:
                assert sum(int(panel[p]['n']) for p in parts)==350
                assert abs(math.fsum(float(panel[p]['contribution']) for p in parts)
                           -curves[a]+curves[b])<1e-10
            assert int(panel['OMIT30']['n'])==320
    for r in read(d/'official_metrics.csv'):
        assert int(r['n'])==350 and float(r['max_check'])<=1e-9
        if r['arm']!='N0':
            assert abs(float(r['VUS-PR'])-curves[r['arm']])<=1e-9
    for r in read(d/'source_ci.csv'):
        if r['reference'] in curves:
            assert abs(float(r['mean'])-curves[r['arm']]+curves[r['reference']])<=1e-9
    print('Rank: 22 curves, paired contributions and historical controls verified')


def main():
    hashes = ROOT/'SHA256SUMS'
    if hashes.exists():
        names = set()
        for line in hashes.read_text().splitlines():
            h,n = line.split('  ',1)
            p = ROOT/n
            assert p.resolve().is_relative_to(ROOT) and not p.is_symlink()
            assert p not in names and hashlib.sha256(p.read_bytes()).hexdigest()==h
            names.add(p)
        assert names=={p for p in ROOT.rglob('*') if p.is_file() and p!=hashes}
    f = json.loads((ROOT/'freeze_public.json').read_bytes())
    s = json.loads((ROOT/'seal_public.json').read_bytes())
    assert f['sha256']==s['freeze'] and not f['smoke'] and f['at']<=s['at']
    assert f['count']==s['replay']==396 and len(set(s['arms']))==22
    assert s['targets']['short']<=396*25 and s['targets']['long']<=396*5
    assert s['targets']['outside']<=396*5
    if (ROOT/'code').is_dir():
        for name,h in f['code'].items():
            assert hashlib.sha256((ROOT/'code/night13_plan'/name).read_bytes()).hexdigest()==h
        assert hashlib.sha256((ROOT/'code/night13/rankwork.py').read_bytes()).hexdigest()==s['score_driver']
    verify_rank(ROOT)
    print('NIGHT13: public commitments verified')


if __name__=='__main__':
    main()
