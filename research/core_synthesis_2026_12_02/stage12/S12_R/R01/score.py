"""Run from lab's S12_R01, with Part V and A/B modules in src/."""
import csv
import os
import numpy as np
from pathlib import Path
from types import SimpleNamespace
import run_part_v as r

torch, enc, s4, b0, L, B, cost = r.load_runtime()
root = Path.home() / 'explore_2612'
L.DATA = root / 'S7_SRC_RERUN/core'
L.STORE = root / 'S12_R01/lab_fix'
p = root / 'S12_PERIOD'
torch.backends.cuda.matmul.allow_tf32 = False
args = SimpleNamespace(harness_dir=Path(s4.__file__).parent, expected_commit="0be0fc5",
                       upstream_src=p/'src', weights=p/'model.pt')
assert r.sha256(args.weights) == r.WEIGHTS_SHA
_, _, _, model, preprocess, *_ = enc.load_encoder(args)
os.chdir(root/'S12_R01')
model.eval()
identity = {m.__name__: r.sha256(m.__file__) for m in (r, enc, s4, b0, L, B, cost)}
identity.update(weights=r.WEIGHTS_SHA, driver=r.sha256(__file__))
rows = [i for i in csv.DictReader(open('src/cohort.csv')) if i['E'] == '1']
assert len(rows) == 109
original = L.knn_unrestricted


def with_s7_reference(features, starts, refs, width, module):
    # First call per score_one is L12. Stored S7 files on lab came from kuo.
    if not reference.exists():
        grids = b0.score_patch_grid_variants(features, starts, refs, schemes=["B0"],
                    query_batch=16, ref_batch=128, device="cuda", query_start=0)["B0"]
        points = cost.points_from_grids(grids, starts, len(x), args.harness_dir, b0, torch)
        reference.parent.mkdir(exist_ok=True, parents=True)
        np.save(reference.with_suffix('.tmp.npy'), points)
        reference.with_suffix('.tmp.npy').replace(reference)
    return original(features, starts, refs, width, module)


L.knn_unrestricted = with_s7_reference
for n, i in enumerate(sorted(rows, key=lambda a: int(a['T'])), 1):
    sid = i['id']
    row = dict(id=sid, T=int(i['T']), train_end=int(i['train_end']))
    x, sha = r.load_x_only(L, sid)
    path = Path('e1') / (L.key(sid)+'.npz')
    meta = path.with_suffix('.json')
    reference = L.STORE/L.key(sid)/'B0.npy'
    if not reference.exists() or not r.verified_score(path, meta, row, sha, r.sha256(reference), identity):
        outputs, timing = r.score_one(row, x, sha, model, preprocess, torch, b0, L, B, cost)
        r.save_score(path, meta, row, outputs, timing, identity)
        assert r.verified_score(path, meta, row, sha, r.sha256(reference), identity)
    print(n, sid, flush=True)
