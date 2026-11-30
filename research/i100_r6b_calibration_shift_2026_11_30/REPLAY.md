# I100 R6-B｜重放步驟

0 encode、CPU only。本地 Mac（Python 3.11、numpy、scipy、pandas、scikit-learn、matplotlib）全程約 7 分鐘。

## 1. 準備輸入（在 kuo 上打包，唯讀來源）

```sh
cd ~ && mkdir -p r6b_stage && cd r6b_stage
source ~/vlm4ts_phase_r/venv/bin/activate
python3 - <<'EOF'
import numpy as np, glob, os, shutil
R = os.path.expanduser('~/i94_resume_547f3e9.vZVC7Q')
os.makedirs('numeric_sub/scores', exist_ok=True)
keep = ('num:knn_ens','num:knn3_ens','num:num_ens','num:knn1_m4','num:diff1','num:knn1_m64')
for f in sorted(glob.glob(R + '/numeric_core/scores/*.npz')):
    z = np.load(f); np.savez_compressed('numeric_sub/scores/' + os.path.basename(f), **{k: z[k] for k in z.files if k.split('|')[0] in keep})
shutil.copytree(R + '/numeric_core/meta', 'numeric_sub/meta', dirs_exist_ok=True)
EOF
COPYFILE_DISABLE=1 tar czf r6b_inputs.tgz -C ~/i96_r1 stageA/scores stageA/meta p1/scoring_final/scores p1/scoring_final/meta \
  -C ~/i94_resume_547f3e9.vZVC7Q vit_dev_baselines vit_dev_candidates -C ~/r6b_stage numeric_sub
sha256sum r6b_inputs.tgz   # 本輪：bc22e1fec74f1ebba4dc153bf50efe77ecf1d5accfe348c513c66dc1bb9f3771
cp ~/i96_r1/stageA/run_summary.json stageA_run_summary.json
```

解壓到 `<inputs>/`。程式會核對 fixture 與 evaluator 的 SHA-256；per-base NPZ 雜湊可用各 `run_summary.json` 核對（本輪 90/90 一致）。

真實半合成：解壓 PR #95 `7affc7d` 的 `research/i94_weak_anomaly_rescue_2026_11_27/phase1/real_applicability/i94_scores_meta.tar.gz` 到 `<real>/`。

## 2. 執行

在本研究目錄：

```sh
V=../i96_r1_temporal_refinement_2026_11_27/code/vendor_i94        # main 3d2465b
R6B_VENDOR=$V python -m pytest -q tests/test_r6b.py              # 9 passed
python code/r6b_analysis.py $V <inputs> <real> results
python code/r6b_figure.py results
```

`results/run_log.json` 應為：P1 對 E2 最大差 1.3e-16、SA 對 DV 最大差 8.4e-7、`phaseB_verdict_BASE_LMP_c1 = NOT_IDENTIFIED`。
