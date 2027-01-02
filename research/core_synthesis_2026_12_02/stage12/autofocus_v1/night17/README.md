# NIGHT17｜離線重核

這是已曝光資料上的開發評估。主要面板 Full822 包含官方 U350 及 New472；All870 另含 Tuning48。三主差與保護條件見 `code/night17_plan/RETURN.md`。共窗可見與精確原位分開計算。

解壓後在結果目錄執行：

```sh
python3 -IB verify_public.py
```

驗證器只依賴標準庫。另用與原機一致的 NumPy 1.26.4 及單執行緒 BLAS 重算來源整群重抽：

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B code/stats17.py cluster.csv > ../rebuilt17.json
```

`cluster_check.json` 為原機的 `stats17.py` 結果；異平台可按數值比較。`paired.csv` 的差為候選減基準，方向 −1 表示愈少愈好，該表的 trim 依指標方向處理。`cluster_check.json` 一律按正向計算 trim。單來源無區間；`NA` 為不適用或分母為零。來源群序號只在同面板內對應。宏 F1 的樣本單位為來源，其他主差以檔為單位。不同面板、預算、方法不得相加。

## 原機執行順序

1. 按 `code/night17_plan/RUN.md` 的 T0 及兩路盲算執行，搭配 `code/night17/test_host.py`。`bind17.py` 的 `bind`、`open` 綁定舊批輸入和本輪收據。本輪採用的舊版流程含公告時間。
2. 由原機 `night14` 執行 `bash ../night17/run17.sh JOB OPEN_SHA WORKERS LOG_FOLDER`。先跑 `native`、`alarm`、`locate`、`capacity`；`overlap17.py` 可對已完成檔提前跑 `repeat`，共用排他鎖。`distribute17.py` 與 `peer17.py` 為既有兩台私有計分機的分流入口，主機別名只限原機環境。各機用自己的已驗證 VP4 依賴，跨機不合併資料庫。全部排名齊備才可跑 `oracle`。`after_native.py` 是原單機排程的輔助程式，多機須等全部分片完成。
3. 以 `bash ../night10/run.sh ../night17/report17.py OPEN_SHA NEW_DIR native repeat alarm location capacity oracle` 產生彙總。只回傳匿名表。`guard` 記錄混合權重及各項拒絕次數，`turnover` 記錄四格保護證明；同一試驗可有多項拒絕原因。`capacity` 的精確總數只涵蓋達最優的解；`oracle` 的 gap 排除只有一臂可選的檔。
4. 合成線按 `gpu17.py prepare`、`gpu17.py smoke/dev`、`read_gpu.py blind`、`read_gpu.py lock`、`holdout.py` 依序執行。`gpu_controls` 中 `fixed` 窗為固定 G16 首窗，`fixed` 策略為強制送出，`split` 為兩個互斥窗各一枚。`all` 已包含分距組。`gpu_seed` 按保留組 40 個種子重抽。

公開包提供結果、程式和總摘要。重跑正式評分需要原機既有受限資料、原生計分環境、凍結模型與上游私有收據；匿名表不包含這些輸入。

`cost.csv` 分機統計。`file_seconds_sum` 是檔案計時的總和，分片含傳輸時間；多工重疊，不能當作實際等待時間。`max_worker_or_wall_s` 取多工中最久一工或單次經過時間，未量測欄標 NA。全體 14,790 筆沿用、934 筆命中或共享、5,156 筆新計分。官方 opt-250 新核 5,240 組，加上舊 10,975 組，共 16,215 組相異檔案與曲線。剩餘 4,665 筆同檔同曲線共用獨立值。
