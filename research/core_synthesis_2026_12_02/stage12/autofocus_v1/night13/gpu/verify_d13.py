"""Verify the synthetic gate's public bundle without reading any real inputs."""
import csv
import hashlib
import json
from pathlib import Path


def verify(root):
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    receipt = json.loads((root/'receipt.json').read_text())
    assert receipt['real_files'] == 0 and receipt['blind'].startswith('NOT_RUN')
    assert receipt['cpu_pin_checked'] == 'e7afa8197a6187bd1ac5c1260ebb569c9980d695907bf38732f26b36ce6fdb74'
    assert receipt['full_seal'] is False and receipt['cuda'] == 'NOT_RUN_GPU_BUSY'
    assert receipt['blind'] == {'FAIL_DISCRIMINATION': 'NOT_RUN_SYNTHETIC_FAILED',
                                'STOP_ERROR': 'NOT_RUN_SYNTHETIC_ERROR',
                                'PASS_SYNTHETIC': 'NOT_RUN_GPU_BUSY'}[receipt['status']]
    assert set(receipt['code']) == {'d13_gate.py', 'test_gate.py', 'run.sh', 'finalize.py'}
    assert set(receipt['tables']) == {'gpu_controls.csv', 'gpu_cost.csv', 'phase.csv'}
    for table, digest in receipt['tables'].items():
        assert sha(root/table) == digest
    for name, digest in receipt['code'].items():
        assert sha(Path(__file__).with_name(name)) == digest

    def rows(table):
        with (root/table).open(newline='', encoding='utf-8') as f:
            items = list(csv.DictReader(f))
        blind = [r for r in items if r['panel'] == 'blind']
        assert len(blind) == 1 and blind[0]['n'] == '0' and blind[0]['status'] == receipt['blind']
        assert all(r['panel'] in ('synthetic', 'blind') for r in items)
        return [r for r in items if r['panel'] == 'synthetic']

    phase, = rows('phase.csv')
    assert phase['n'] == '0' and phase['status'] == receipt['phase']
    cost, = rows('gpu_cost.csv')
    assert cost['status'] == receipt['status'] and cost['device'] == receipt['device']
    controls = rows('gpu_controls.csv')
    if receipt['status'] == 'STOP_ERROR':
        assert receipt['error']
        return receipt['status']
    assert receipt['reverse_equal'] and receipt['restore_equal']
    assert receipt['max_token_error'] == max(float(r['replay_max']) for r in controls)
    assert receipt['max_effect_error'] == max(float(r['effect_replay_max']) for r in controls)
    assert int(cost['images']) == 2*2*8*int(cost['n']) == 704
    assert int(cost['renders']) == 2*(7*20+2*17)
    assert float(cost['images_per_second']) > 0
    if cost['device'] == 'cpu':
        assert cost['peak_cuda_bytes'] == cost['clock_mhz'] == 'NA'
    names = set('single double mixed_short mixed_long step background regular seam no_event self same_patch'.split())
    assert len(controls) == 3*len(names)
    assert {(r['case'], int(r['layer'])) for r in controls} == {
        (case, layer) for case in names for layer in (4, 8, 12)}
    rates = {}
    for r in controls:
        n = int(r['n'])
        assert n == int(r['matched']) == 2 and int(r['donors']) == n*2
        assert r['status'] == cost['status'] and r['device'] == cost['device']
        assert int(r['accepted'])+int(r['vetoed']) == n
        assert 0 <= int(r['accepted']) <= n
        assert int(r['accepted'])/n == rates.setdefault(r['case'], int(r['accepted'])/n)
        assert int(r['used']) == ((r['width'] == '60') == (r['layer'] == '4'))
        for k in ('replay_max', 'effect_replay_max'):
            assert 0 <= float(r[k]) <= receipt['tolerance'] == 1e-6
        for k in r:
            if k.endswith('_median'):
                assert float(r[k[:-6]+'min']) <= float(r[k]) <= float(r[k[:-6]+'max'])
        if r['case'] in ('self', 'no_event', 'same_patch'):
            assert r['accepted'] == '0'
            assert max(float(r['real_'+key+'_max']) for key in ('u', 'v')) <= 1e-6
    assert receipt['rates'] == {k: rates[k] for k in ('single', 'double', 'regular', 'seam')}
    passed = min(rates['single'], rates['double']) > max(rates['regular'], rates['seam'])
    assert receipt['status'] == ('PASS_SYNTHETIC' if passed else 'FAIL_DISCRIMINATION')
    return receipt['status']


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    print('VERIFIED', verify(Path(__file__).resolve().parent))
