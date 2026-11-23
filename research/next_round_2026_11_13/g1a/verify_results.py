"""Recompute persisted-score metrics and check complete immutable run manifests."""
import argparse,csv,hashlib,json,pathlib
import numpy as np
from evaluate import metrics,contrast

def verify(root):
    manifest=json.loads((root/'manifest.json').read_text())
    actual={p.name for p in root.iterdir() if p.is_file() and p.name!='manifest.json'}
    assert actual==set(manifest), 'manifest inventory mismatch'
    for name,want in manifest.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==want, name
    config=json.loads((root/'config.json').read_text())
    assert np.__version__==config['numpy'], 'recompute with recorded NumPy version; float32 quantile dtype differs across versions'
    rows=list(csv.DictReader((root/'metrics.csv').open()))
    expected={(s,str(seed),a) for s in config['scenarios'] for seed in config['seeds'] for a in config['arms']}
    indexed={(r['scenario'],r['seed'],r['arm']):r for r in rows}
    assert len(rows)==len(indexed) and set(indexed)==expected
    for scenario in config['scenarios']:
        for seed in config['seeds']:
            stem=f'{scenario}_{seed}'
            seal=json.loads((root/(stem+'_seal.json')).read_text())
            for kind in ('scores','fixture'):
                assert seal[kind+'_sha256']==manifest[stem+'_'+kind+'.npz']
            with np.load(root/(stem+'_fixture.npz')) as f, np.load(root/(stem+'_scores.npz')) as scores:
                for arm in config['arms']:
                    calc=metrics(scores[arm+'_cal'],scores[arm],f['labels'])
                    row=indexed[(scenario,str(seed),arm)]
                    for key,value in calc.items():
                        if isinstance(value,(bool,np.bool_)):
                            assert str(bool(value))==row[key],(stem,arm,key)
                        else:
                            assert np.isclose(value,float(row[key]),rtol=0,atol=1e-12),(stem,arm,key)
    summary=json.loads((root/'summary.json').read_text())
    for scenario in config['scenarios']:
        for arm in config['arms']:
            mean=np.mean([float(indexed[(scenario,str(s),arm)]['auroc']) for s in config['seeds']])
            assert abs(mean-summary['means_auroc'][scenario][arm])<1e-12
    for arm in ('joint_gaussian','joint_knn','mlp_predictor'):
        diffs=[float(indexed[('nonlinear_relation',str(s),'nce')]['auroc'])-float(indexed[('nonlinear_relation',str(s),arm)]['auroc']) for s in config['seeds']]
        assert contrast(diffs)==summary['contrasts'][arm]
    return dict(run=root.name,files=len(manifest),metric_rows=len(rows),verified=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('runs',type=pathlib.Path,nargs='+')
    print(json.dumps([verify(p) for p in ap.parse_args().runs],indent=2))
