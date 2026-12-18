# R01 重現方式

在 stage12 下執行。只供已曝光資料上的探索。lab 目錄 `~/explore_2612/S12_R01/`，保留逐條快取與全部候選窗。若要另跑，先換目錄名稱（含 `job.sh`、`score.py` 內路徑），不要覆蓋現有執行。lab 依賴既有 S7_SRC_RERUN、S12_PERIOD 的 venv、權重、原始輸入、上游與套件；kuo 只讀 Part V scores。

```bash
ssh lab 'mkdir -p ~/explore_2612/S12_R01/{src,e1,work}'
scp S12_FUSE/V/{eval_part_v.py,run_part_v.py,cost_trial.py,evaluation_metadata.csv,results/series.csv,results/cost.csv} S12_X/A/{a_eval,evalx,xlib}.py S12_X/B/b_run.py S12_X/P0/{cohort.csv,out/arms.csv} reviews/pr123_review6_aliases.csv lab:explore_2612/S12_R01/src/
scp S12_X/pooling/series.csv lab:explore_2612/S12_R01/src/pooling.csv
scp S12_X/LAYER/pool.csv S12_R/R01/{job.sh,score.py,base.py,allocate.py} lab:explore_2612/S12_R01/
ssh kuo 'tar -C ~/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/out/full -cf - scores' | ssh lab 'tar -C ~/explore_2612/S12_R01 -xf -'
```

依序執行 score、base、allocate；每次確認上一個 `.status` 為 0。實跑時 base 可以先讀 E0，逐條等候 score 的 E1 sidecar；allocate 只在 base 成功後啟動。續跑先移走自己該次的舊 `.status`，保留快取，重跑同一步。若輸入檔改變，請用新目錄從頭重跑。

```bash
for job in score base allocate; do
  ssh lab "cd ~/explore_2612/S12_R01
    nohup setsid bash job.sh $job >$job.log 2>&1 </dev/null &"
  until ssh -o ConnectTimeout=15 lab "cd ~/explore_2612/S12_R01
    while test ! -s $job.status; do sleep 15; done
    cat $job.status" >"$job.status"; do sleep 8; done
  grep -qx 0 "$job.status" || break
done
```

`index.csv` 的 `path` 相對 lab 工作目錄，`windows_sha` 為檔案 SHA-256。NPZ 的 starts 是絕對起點，events 為絕對半開區間，各系統同名欄為 float64 窗分數、`_bad` 為無效窗。`point_sha` 對應同檔名的 `e1/` 或 `scores/`（E0）。`series.csv` 使用 Part V 欄位；`l2.csv` 記錄和 T-A2 的 K 或命中差異。`arms.csv` 的 starts 按入選順序排列，取早，其他同分規則只存命中數。從 lab 取回這四份 CSV 至 R01 後，在 R01 執行 `python3 tables.py` 產生 `folds.csv` 及 `tables.md`，`python3 tables.py --check` 只比對、不寫檔。
