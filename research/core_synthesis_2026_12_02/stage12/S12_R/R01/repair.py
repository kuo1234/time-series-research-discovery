"""Reproduce discordant E1 IDs only, on the original P0 GPU; never touch out/full."""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import run_part_v as r

here = Path(__file__).resolve().parent
torch, enc, s4, b0, L, B, cost = r.load_runtime()
enc.MEMORY_FRACTION = .15
torch.cuda.set_per_process_memory_fraction(.15, 0)
torch.backends.cuda.matmul.allow_tf32 = False
args = SimpleNamespace(harness_dir=Path(s4.__file__).parent, expected_commit="0be0fc5",
                       upstream_src=L.DATA/'S4_BENCH/code/upstream/src',
                       weights=Path.home()/'.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt')
assert r.sha256(args.weights) == r.WEIGHTS_SHA
_, _, _, model, preprocess, *_ = enc.load_encoder(args)
model.eval()
identity = {m.__name__: r.sha256(m.__file__) for m in (r, enc, s4, b0, L, B, cost)}
identity.update(weights=r.WEIGHTS_SHA, driver=r.sha256(__file__))
roster = {a['id']: a for a in csv.DictReader((here/'cohort.csv').open()) if a['E'] == '1'}
aliases = {a['id']: a for a in csv.DictReader((here/'pr123_review6_aliases.csv').open())}
for sid in sys.argv[1:]:
    a = roster[sid]
    row = dict(id=sid, T=int(a['T']), train_end=int(a['train_end']))
    x, sha = r.load_x_only(L, sid)
    key = L.key(sid)
    prior = Path.home()/'layer_cache_s12_layer'/(key+'.npz')
    assert sha == aliases[sid]['input_sha256'] and r.sha256(prior) == aliases[sid]['score_cache_sha256']
    path = here/'repair'/prior.name
    meta = path.with_suffix('.json')
    base = r.sha256(L.STORE/key/'B0.npy')
    if not r.verified_score(path, meta, row, sha, base, identity):
        outputs, timing = r.score_one(row, x, sha, model, preprocess, torch, b0, L, B, cost)
        with np.load(prior) as old:
            for k, arm in [('B0','L12_B0'), ('W6','L6_OM-PERM'), ('L6','L6_B0')]:
                print(sid, arm, np.max(np.abs(old[k]-outputs[arm])), flush=True)
                assert np.array_equal(old[k], outputs[arm])
        r.save_score(path, meta, row, outputs, timing, identity)
        assert r.verified_score(path, meta, row, sha, base, identity)
