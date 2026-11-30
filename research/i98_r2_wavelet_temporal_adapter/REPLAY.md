# #98｜重放與保存

本輪資產在 `kuo:~/i98_r2/`；原檔在 `kuo:~/i96_r1/` 與 #95 封存目錄，保持唯讀。執行使用 `~/vlm4ts_phase_r/venv`、Python 3.12、NumPy 1.26.4、SciPy 1.16.3，以及 #97 fixed `code_v5` 的 evaluator/renderer。數值及評估只需 CPU。新頻率 fixture 的 global FP32 cache 已在 `out/frequency_clip`，正常重放不需 GPU。

## 固定來源

由 checkout 將兩個固定 commit 的檔案匯出至 `~/i98_r2/audit/pins`，不合併分支：

```sh
git fetch origin pull/97/head pull/95/head
I97=652cd67175e926cc6da7867aba9afd71e0940b5a
I95=7affc7d8f179b61f20b0818812f8fb4d30b0a83f
S97=research/i96_r1_temporal_refinement_2026_11_27
P95=research/i94_weak_anomaly_rescue_2026_11_27/phase2/results/numeric_integrity.json
R2=research/i98_r2_wavelet_temporal_adapter
ssh kuo 'mkdir -p ~/i98_r2/{code,audit/pins}'
git archive "$I97" "$S97" | ssh kuo 'tar -xf - -C ~/i98_r2/audit/pins'
git archive "$I95" "$P95" | ssh kuo 'tar -xf - -C ~/i98_r2/audit/pins'
scp "$R2"/code/*.py kuo:i98_r2/code/
```

在 `kuo` 執行。`audit_sources.py` 會讀 12.19 GB P1 原 tokens 並獨立打分一組既有 tokens；不編碼：

```sh
cd ~/i98_r2
source ~/vlm4ts_phase_r/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q code/test_*.py
python -B code/audit_sources.py audit/pins
```

## 分數與評估（0 encode）

以下以 `replay` 作新衍生目錄；先另複製或以唯讀路徑引用既有 `out/frequency_clip`。由原固定分數和 raw/fixture 重建，新結果可與 Git 內的 CSV、manifest 對照。

```sh
mkdir -p replay
ln -s "$PWD/out/frequency_clip" replay/frequency_clip
python code/probe.py dev replay/dev --workers 12
python code/probe.py real replay/real --workers 12
python code/probe.py real replay/real_prefix --prefix-local --workers 10
python code/probe.py frequency replay/frequency_numeric
python code/probe.py frequency replay/frequency_combined --frequency-clip replay/frequency_clip
for group in dev real real_prefix frequency_numeric frequency_combined; do
  python code/evaluate.py "replay/$group" "replay/$group/metrics" --workers 14
done
for group in frequency_numeric frequency_combined; do
  python code/frequency_pairs.py "replay/$group" "replay/$group/metrics"
done
for group in dev real frequency_combined; do
  python code/interaction.py "replay/$group" "replay/interaction_$group"
  python code/evaluate.py "replay/interaction_$group" "replay/interaction_$group/metrics" --workers 14
done
python code/scale_audit.py replay/scale_audit.csv
python code/audit_resolution.py replay/resolution_audit.json
python code/audit_replay.py replay audit/pins replay/replay_audit.json
```

`results/<組別>/manifest.json` 對應現存 `kuo:~/i98_r2/out/<組別>/{scores,meta}`。頻率 cache 缺少且另獲重編授權才重建：`python code/frequency_clip.py ~/vlm4ts_phase_r/VLM4TS/src ~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt /path/to/new_output`；上限 60×21、複用 LMP/P，禁止寫入既有目錄。

Git 內檔案使用 `shasum -a 256 -c MANIFEST.sha256`（從本研究目錄執行）；derived score/cache 個別 hash 掛在各 JSON。`audit_replay` 會核對 9,540 個 DEV anchor 評估列、1,464 個 REAL anchor 評估列（含修正映射）及 UPS 的原 annotation ID 切片。REAL AP/VUS 的 243 個未變序列逐值同封存；修正版 CSV 的 9 位有效數字捨入容許 `1e−9`。
