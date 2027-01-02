"""Create a fresh public copy after the CPU pin arrives. Leave the run receipt intact."""
import csv
import hashlib
import json
from pathlib import Path
import sys


CPU_PIN = 'e7afa8197a6187bd1ac5c1260ebb569c9980d695907bf38732f26b36ce6fdb74'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def finalize(src, dst):
    pin = sha(Path.home()/'night13/cpu/sealed.json')
    if pin != CPU_PIN:
        raise ValueError('CPU seal mismatch')
    receipt = json.loads((src/'receipt.json').read_text())
    reason = {'FAIL_DISCRIMINATION': 'NOT_RUN_SYNTHETIC_FAILED',
              'STOP_ERROR': 'NOT_RUN_SYNTHETIC_ERROR',
              'PASS_SYNTHETIC': 'NOT_RUN_GPU_BUSY'}[receipt['status']]
    dst.mkdir(mode=0o700)
    receipt.update(cpu_pin_checked=pin, blind=reason, cuda='NOT_RUN_GPU_BUSY',
                   run_receipt_sha256=sha(src/'receipt.json'), full_seal=False)
    receipt['code']['finalize.py'] = sha(Path(__file__))
    for table in ('gpu_controls.csv', 'gpu_cost.csv', 'phase.csv'):
        if sha(src/table) != receipt['tables'][table]:
            raise ValueError('run table mismatch')
        with (src/table).open(newline='') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if row['panel'] == 'blind':
                row['status'] = reason
        with (dst/table).open('x', newline='') as f:
            w = csv.DictWriter(f, rows[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        receipt['tables'][table] = sha(dst/table)
    (dst/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    print(receipt['status'], sha(dst/'receipt.json'))


if __name__ == '__main__':
    finalize(Path(sys.argv[1]), Path(sys.argv[2]))
