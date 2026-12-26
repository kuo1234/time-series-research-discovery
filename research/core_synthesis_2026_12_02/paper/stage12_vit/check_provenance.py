"""Check sealed selection, overlap and N0 metadata for the paper. Python 3.10+."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_appendices import CPU_DIGEST
from check_tables import require

DEV = '9741f672194eb63c1ae31fbf1a02f682a09e6412e5f93c217e775a06e8566b19'
U = '827686e2c8611a09f6181c614906a0f8733c034b5cd567415ff287b4e4ac4346'
T01 = 'b5736f43c64ab9a3968f7adfe46a711a5fdc3e883e580b998f455be4faaf4b51'


@contextmanager
def verified(path, expected):
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
        require(digest.hexdigest() == expected, f'Unexpected SHA-256: {path.name}')
        with ZipFile(f) as archive:
            yield archive


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8-sig'))))


def check_development(dev):
    # Bind the rendering, control paths and scoring entry point to the sealed run.
    manifest = dev.read('run350/SEAL.sha256')
    require(hashlib.sha256(manifest).hexdigest() ==
            'c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e',
            'E1 seal')
    hashes = {path: sha for sha, path in (line.split() for line in manifest.decode().splitlines())}
    for path in ('run.sh', 'code/eng.py', 'code/af350.py', 'code/official.py', 'code/readout.py'):
        require(hashlib.sha256(dev.read('run350/' + path)).hexdigest() == hashes[path], path)
    print('E1a: M2 entry point, rendering and control source digests OK')
    tuned = {r['file'] for r in rows(dev, 'dev2.csv') if r['part'] == 'tun'}
    checked = [r for r in rows(dev, 'dev2_audit.csv') if r['ds'] == 'tun']
    require(len(tuned) == 48 and {r['file'] for r in checked} ==
            {f for f in tuned if f.split('_')[1] in {'UCR', 'YAHOO', 'WSD'}},
            'Tuning roster or screened sources changed')
    # 0.05 was the extra-file exclusion rule. Tuning files were kept.
    high = [(r['file'].split('_')[1], int(r['file'].split('_id_')[1].split('_')[0]),
             r['share_eva']) for r in checked if float(r['share_eva']) >= .05]
    require(sorted(high) == [('UCR', 21, '0.9951'), ('UCR', 45, '0.9857'),
                             ('WSD', 17, '0.985')], 'Unexpected local fingerprint shares')
    require(all(r['ok'] == 'True' for r in checked), 'Tuning exclusion')
    appendix = (HERE / 'DATA_AND_SPLITS.md').read_text(encoding='utf-8')
    by_file = {(ds, key): float(ratio) for ds, key, ratio in high}
    ordered = (f"{by_file['WSD', 17]:.4f}、{by_file['UCR', 21]:.4f} "
               f"及 {by_file['UCR', 45]:.4f}")
    require('WSD 17、UCR 21 及 UCR 45 的共享比例依序為 ' + ordered in appendix,
            'Appendix A.2 shares or ordering differ')
    print('E1b: retained tuning list, screened subset and reported shares OK')


def check_overlap(u, cpu):
    flags = rows(u, 'overlap.csv')
    roster = rows(cpu, 'roster.csv')
    excluded = {(r['key'], r['source']) for r in roster if r['overlap'] == '1'}
    require(len(flags) == len(excluded) == 71 and
            excluded == {(r['key'], r['dataset']) for r in flags}, 'U279 exclusions')
    require(Counter(r['class'] for r in flags) ==
            {'identical': 30, 'u_subsegment_of_p11': 39, 'partial': 2}, 'Overlap classes')
    require(all((float(r['rtol']), float(r['atol'])) == (1e-7, 1e-9) for r in flags),
            'Overlap tolerance')
    require({(r['key'], r['dataset']) for r in flags if r['status'] == 'PARTIAL_ONLY'} ==
            {('u0044', 'MSL'), ('u0047', 'MSL')}, 'Partial-only rows')
    require({r['source'] for r in roster if r['overlap'] == '0'} >= {'UCR', 'WSD', 'IOPS'}
            and not ({s for _, s in excluded} & {'UCR', 'WSD', 'IOPS'}), 'Screening scope')
    print('E2d: E2 and U flags, tolerances and 30/39/2 classes OK')


def check_n0(u, t01, cpu):
    base = 'autofocus_dev_v1/b0_rescore_v1/'
    frozen = json.loads(cpu.read('freeze.json'))
    spec = json.loads(cpu.read('protocol.json'))['input']
    for name, fingerprint in [('SEAL_pred.json', frozen['inputs']['SEAL_pred.json']),
                              ('code/prep.py', frozen['dependencies']['T01/code/prep.py'])]:
        require(hashlib.sha256(t01.read(base + name)).hexdigest() == fingerprint, name)
    seal = json.loads(t01.read(base + 'SEAL_pred.json'))
    require(set(seal['files']) == {r['key'] for r in rows(cpu, 'roster.csv')}, 'T01 coverage')
    require(seal['gate2'] == 'N0/N2 Bi curves and alarms bitwise equal', 'Historical Bi check')
    require(spec['t01_fields']['N0'] == frozen['seals']['t01_fields']['N0'] == 'H__N0__none',
            'Unexpected N0 field')
    enc = json.loads(u.read('checks.json'))['encode']
    doc = (HERE / 'BASELINE_PROVENANCE.md').read_text(encoding='utf-8')
    require((enc['batch_size'], enc['dtype'], enc['tf32']) == (16, 'float32', False),
            'U encoding settings')
    require(enc['weights'] in doc and enc['evaluator'] in doc, 'Weight or evaluator digest')
    rev = json.loads(u.read('freeze.json'))['code']['tri']
    for source in ('predict.py', 'scores.py', 'encode.py', 'signals.py', 'multiscale.py'):
        paths = [p for p in enc['tri_driver_code'] if Path(p).name == source]
        require(len(paths) == 1 and f'/blob/{rev}/{paths[0]}#L' in doc, source)
    print('E2c: U settings, source paths, T01 manifest and E2 N0 mapping OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('dev2', 'u', 't01', 'cpu'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with verified(args.dev2, DEV) as dev:
        check_development(dev)
    with (verified(args.u, U) as u, verified(args.t01, T01) as t01,
          verified(args.cpu, CPU_DIGEST) as cpu):
        check_overlap(u, cpu)
        check_n0(u, t01, cpu)
