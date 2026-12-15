"""A8-B: build once with --freeze; default recomputes and checks the frozen bytes."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
D = BASE/'stage4/data_manifests'
sys.path[:0] = [str(HERE.parent/x) for x in ('S7_P1', 'S7_P4_MSAD')]
import s7_p1 as s7


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build(proxy):
    with (D/'groups_v1.csv').open() as f:
        rows = list(csv.DictReader(f))
    pool, _ = s7.build_cohort_metadata(D/'dev_series_v1.csv', D/'groups_v1.csv',
                                        BASE/'stage5/p5_training_lineage_exclusion_v1.csv')
    phase = json.loads((HERE.parent/'S7_RUN/phase1_formal/s7_a4_result.json').read_bytes())
    old = {r['id']: r['group_id'] for r in phase['outer']['oof']}
    assert len(pool) == 589 and len(old) == 586
    assert set(old) == {r['id'] for r in pool} - set(phase['cohort']['zero_event_removed_ids'])
    with (D/'dev_series_v1.csv').open() as f:
        keys = {r['id']: ('UCR2021' if r['dataset']=='UCR-Archive-2021' else r['dataset'],
                          Path(r['source_file']).name) for r in csv.DictReader(f)}
    cohort = {r['id']: r for r in pool if r['id'] in old and
              (proxy or r['family'] != 'OPPORTUNITY')}
    selected = {keys[s]: s for s in cohort}
    assert len(selected) == len(cohort) == (586 if proxy else 559)
    audit = HERE.parent/'S7_SOURCE_AUDIT'
    labels = json.loads((audit/'label_metadata.json').read_bytes())['DEV']
    links = {}
    for a in json.loads((audit/'SOURCE_AUDIT.json').read_bytes())['records']:
        s = a['id']
        if s not in cohort:
            continue
        assert old[s] == a['group_id'] and a['fold']
        if a['family'] == 'SMD':
            # One partial window already shares a v1 group with an exact match.
            evidence = 'unique-window' if a['evidence']['exact_windows'] else 'partial-inferred'
            key = 'machine:'+a['recording_candidate']
        elif a['family'] == 'Exathlon':
            assert '高度吻合' in a['verdict']
            key, evidence = 'trace:'+a['recording_candidate'], 'inferred'
        else:
            assert proxy and a['family'] == 'OPPORTUNITY'
            length, events = labels[a['source_file']]
            assert length == cohort[s]['T'] and events == a['events']
            key, evidence = 'label:'+sha(json.dumps([length, events]).encode()), 'proxy'
        links[s] = key, evidence
    assert len(links) == (90 if proxy else 63)
    assert len({k for k, _ in links.values() if k.startswith('label:')}) == (8 if proxy else 0)
    parent = {r['group_id']: r['group_id'] for r in rows}

    def root(g):
        while g != parent[g]:
            g = parent[g]
        return g

    owner = {}
    for s, (key, _) in links.items():
        a, b = sorted((root(old[s]), root(owner.setdefault(key, old[s]))))
        parent[b] = a
    sources = {}
    for r in rows:
        s = selected.get((r['dataset'], Path(r['series_id']).name))
        g = r['group_id']
        key, evidence = links.get(s, ('', ''))
        r.update(group_v1=g, group_id=root(g), source_key=key, evidence_v2=evidence,
                 retained_id=s or '', outer_fold='')
        if s:
            assert g == old[s] == cohort[s]['group_id'] and s not in sources
            r['outer_fold'] = s7.fold_for_group(root(g))
            cohort[s].update(group_id=root(g), fold=r['outer_fold'])
            sources[s] = {g, 'v2:'+root(g)} | ({key} if key else set())
    assert set(sources) == set(cohort)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode(), list(cohort.values()), sources


def verify(proxy=False, freeze=False):
    content, rows, sources = build(proxy)
    path = D/('groups_v2_proxy.csv' if proxy else 'groups_v2.csv')
    digest = f'{sha(content)}  {path.name}\n'.encode()
    for f, data in [(path, content), (Path(str(path)+'.sha256'), digest)]:
        if freeze and not f.exists():
            with f.open('xb') as w:
                w.write(data)
        assert f.read_bytes() == data, f
    # Consume the frozen CSV itself; v1 above is only for provenance/reconstruction.
    with path.open() as f:
        frozen = {r['retained_id']: r for r in csv.DictReader(f) if r['retained_id']}
    assert set(frozen) == set(sources)
    for r in rows:
        entry = frozen[r['id']]
        r.update(group_id=entry['group_id'], fold=int(entry['outer_fold']))
        assert r['fold'] == s7.fold_for_group(r['group_id'])
        assert proxy or r['family'] != 'OPPORTUNITY'
    return rows, sources, sha(content)


def check(proxy):
    from msad_core import validation_split
    rows, sources, digest = verify(proxy)
    gids = {r['id']: r['group_id'] for r in rows}

    def counts(ids):
        return [len(ids), len({gids[i] for i in ids})]

    def disjoint(left, right):
        assert left and right
        common = set.union(*(sources[i] for i in left)) & set.union(*(sources[i] for i in right))
        assert not common, common
        return len(common)

    folds = s7.make_outer_folds(rows)
    report = []
    for k, test in folds.items():
        train = [r for r in rows if r['fold'] != k]
        ids = {r['id'] for r in train}
        assert set(test) == set(gids)-ids
        fit, val, _ = validation_split(train, k)
        assert set(fit) | set(val) == ids
        inner = []
        for j, held in folds.items():
            if j != k:
                inner.append(disjoint(ids-set(held), held))
        report.append(dict(fold=k, test=counts(test), train=counts(ids), fit=counts(fit),
                           validation=counts(val), outer_overlap=disjoint(ids, test),
                           msad_overlap=disjoint(fit, val), other_fold_overlaps=inner,
                           validation_ids=val, test_ids=sorted(test)))
    return dict(proxy=proxy, sha256=digest, total=counts(gids), folds=report)


if __name__ == '__main__':
    for proxy in (False, True):
        if '--freeze' in sys.argv:
            rows, _, digest = verify(proxy, True)
            print(digest, len(rows), len({r['group_id'] for r in rows}),
                  [len(x) for x in s7.make_outer_folds(rows).values()])
        else:
            print(json.dumps(check(proxy)))
