import importlib.util
from pathlib import Path
import numpy as np

P=Path(__file__).parents[1]/'experiments/vlm4ts_g0/run_official_g0.py'
s=importlib.util.spec_from_file_location('official_g0',P); g=importlib.util.module_from_spec(s); s.loader.exec_module(g)

def test_official_window_scores_shape_and_mean_aggregation():
    class Model:
        def predict_scores(self,data):
            x=data['value'].to_numpy(); return x, np.arange(len(x))
    starts=np.array([0,4,8]); values=np.arange(16,dtype=float)
    got=g.window_means(g.official_aligned_scores(Model(),values),starts,4)
    assert np.allclose(got,[1.5,5.5,9.5])

def test_calibration_scaling_uses_reference_only():
    ref=np.array([0.,1.,2.,3.,4.]); x=np.array([0.,4.])
    got=g.robust_scale(x,ref)
    assert got.shape==(2,) and got[1]>got[0]

def test_generated_event_bounds_follow_v3_protocol():
    cfg={'channels':3,'ar_phi':.6,'coupling':.8,'normal_lag_per_channel':4,'relation_roll':56,
         'test_points':8192,'event_length':448,'relation_event_starts':[512,2048,3584],
         'univariate_event_starts':[1280,5120],'boundary_sham_starts':[4352,6656]}
    x,events=g.make_test(cfg,11,'lagged','single_channel_roll')
    assert x.shape==(8192,3) and len(events)==7
    assert all(0<=e['start']<e['end']<=8192 for e in events)
