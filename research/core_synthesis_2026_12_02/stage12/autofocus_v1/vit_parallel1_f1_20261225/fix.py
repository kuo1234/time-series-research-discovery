"""Create corrected copies from the first-batch readers, never edit sealed files."""
import hashlib
import sys
from pathlib import Path

PINS = {'paired.py':'b5dd07d375a7079e8d65b89552adfd4cbca5d651398cb8506d1c57eacf62b76e',
        'paired_rank.py':'264bd9bf1a127f43e596fe4ceeb3aa5eb5d9868724929e539bfbc2817c133de8'}
OLD = '''   suf='11' if '11' in metric else '';Z=[];valid=[]'''
NEW = '''   suf='11' if '11' in metric else '';Z=[];valid=[]
   if not self.syn:
    # Compute one F1 per source first. Repeated sources must count repeatedly.
    values=[]
    assert self.blocks==self.names
    for alpha in (ALPHA if 'max' in metric else ALPHA[:1]):
     tp,fp,fn=(self.members @ a[alpha][['tp'+suf,'fp'+suf,'fn'+suf]].to_numpy()).T
     values.append(np.nan_to_num(div(2*tp,2*tp+fp+fn)))
    return div(self.weights @ np.maximum.reduce(values),self.weights.sum(1))'''


def patch(src, dst):
    for name, expected in PINS.items():
        data = (src/name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        assert data.count(OLD.encode()) == 1
        with (dst/name).open('xb') as f:
            f.write(data.replace(OLD.encode(), NEW.encode()))


if __name__ == '__main__':
    if not __debug__: raise SystemExit('assertions required')
    patch(Path(sys.argv[1]), Path(sys.argv[2]))
