import csv, hashlib
from pathlib import Path

LEVELS=('short','cycle','long')


def classify(r,threshold=99):
    for level in LEVELS:
        if float(r[level+'_z'])>=threshold:
            return level.upper()
    return 'AMP' if any(float(r[k+'_raw'])>=threshold for k in LEVELS) else 'NONE'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
