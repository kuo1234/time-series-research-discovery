"""Label-blind HAI preparation. Does not import a model or inspect test labels."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/routes_review'
PAIR = ('P1_FT03', 'P1_PIT01')


def read_source(path, *, check_normal=False):
    values, timestamps = [], []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            values.append([float(row[k]) for k in PAIR])
            timestamps.append(np.datetime64(row['timestamp'], 's'))
            if check_normal and float(row['Attack']) != 0:
                raise ValueError('fit source contains attack labels')
    values = np.asarray(values, dtype=np.float64)
    timestamps = np.asarray(timestamps)
    if not np.isfinite(values).all() or not np.all(np.diff(timestamps) == np.timedelta64(1, 's')):
        raise ValueError('nonfinite values or non-unit timestamp cadence')
    return values, timestamps


def prepare():
    if (OUT/'manifest.json').exists() or (OUT/'private/prepared.npz').exists():
        raise FileExistsError('prepared inputs and manifest are one-shot')
    acquisition = json.loads((OUT / 'acquisition.json').read_text(encoding='utf-8'))
    for name, spec in acquisition['files'].items():
        if hashlib.sha256((OUT/'private'/name).read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError('source hash mismatch')
    train, tt = read_source(OUT/'private/train1.csv', check_normal=True)
    test, ts = read_source(OUT/'private/test2.csv')
    if tt[-1] >= ts[0]:
        raise ValueError('chronology violated')
    fit = train[:64*224]
    center = np.median(fit, axis=0)
    width = np.quantile(fit, .95, axis=0)-np.quantile(fit, .05, axis=0)
    if np.any(width <= 0):
        raise ValueError('degenerate fit channel')
    manifest = {
        'pair': PAIR, 'window':224, 'stride':56,
        'train_rows':len(train), 'test_rows':len(test),
        'train_first':str(tt[0]), 'train_last':str(tt[-1]),
        'test_first':str(ts[0]), 'test_last':str(ts[-1]),
        'normal_starts':list(range(0, 396*224, 224)),
        'reference_indices':np.linspace(0,63,32,dtype=int).tolist(),
        'diagnostic_indices':list(range(64,96)), 'calibration_indices':list(range(96,396)),
        'test_starts':list(range(0,len(test)-224+1,56)),
        'scaler':{'center':center.tolist(),'half_width':width.tolist()},
        'data_sha256':{name:spec['sha256'] for name,spec in acquisition['files'].items()},
        'test_labels_read':False, 'normal_train_labels_all_zero':True,
        'normal_cadence_seconds':1,'test_cadence_seconds':1,
        'calibration_rank_1based':286,'nominal_window_tail':0.05,
        'image_equivalent_cap':12000, 'gpu_wall_cap_seconds':1200,
        'batch_size':20, 'warmups_per_arm':2,
    }
    manifest['planned_image_equivalents'] = 5*(32+32+300+len(manifest['test_starts']))+6
    if manifest['planned_image_equivalents'] > 12000:
        raise ValueError('encode cap exceeded')
    np.savez(OUT/'private/prepared.npz',train=train,test=test)
    manifest['prepared_sha256']=hashlib.sha256((OUT/'private/prepared.npz').read_bytes()).hexdigest()
    path=OUT/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if not k.endswith('indices') and not k.endswith('starts')},indent=2))


if __name__ == '__main__': prepare()
