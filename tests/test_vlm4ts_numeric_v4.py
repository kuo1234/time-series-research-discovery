import importlib.util
from pathlib import Path
import numpy as np

path=Path(__file__).parents[1]/'experiments/vlm4ts_g0/numeric_v4.py'
spec=importlib.util.spec_from_file_location('numeric_v4',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_train_only_lag_selects_sync_and_lag_four():
    rng=np.random.default_rng(8)
    source=rng.normal(size=2000)
    sync=np.column_stack([source,source+.01*rng.normal(size=len(source))])
    shifted=np.column_stack([source,np.roll(source,4)+.01*rng.normal(size=len(source))])
    assert module.choose_lag(sync)[0]==0
    assert module.choose_lag(shifted)[0]==4


def test_test_values_do_not_change_train_selected_lag_or_calibration():
    rng=np.random.default_rng(3)
    train=rng.normal(size=(800,3));cal=rng.normal(size=(400,3));test=rng.normal(size=(500,3))
    starts,a,meta=module.calibrated_numeric_scores(train,cal,test,64,16,3)
    changed=test.copy();changed[100:200,1]+=10
    starts2,b,meta2=module.calibrated_numeric_scores(train,cal,changed,64,16,3)
    assert np.array_equal(starts,starts2)
    assert meta==meta2
    assert set(a)=={'B1','B2','B4'}
    assert not np.array_equal(a['B2'],b['B2'])
