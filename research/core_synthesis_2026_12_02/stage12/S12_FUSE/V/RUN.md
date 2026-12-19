# S12-FUSE Part V 全量執行交接

## 啟動紀錄

- **主機**：kuo（hostname `spark-3994`）；執行開始前記錄在 `out/full/run.log`、`run.pid`。
- **固定 cohort**：`cost_metadata.csv` 的 450 筆 E0 `id,T,train_end`，只按 `T` 升冪、ID 字典序排列；不以 SHORT／LAYER 結果追加候選。資料指紋 SHA-256：`30899f3f53e79608176188ec1d7efc4fec43f2d2358cddaaff5f186a47c2563e`。
- **延後評估 metadata**：`evaluation_metadata.csv` 僅含這 450 條的 `id,group_id,T,train_end,stratum`，不含標籤或既有評分；SHA-256：`63d6aaca1fb4752844c8297a2befbfec74ca5e3cc383259f0da58b38e2a2fa77`。
- **比較**：唯一主要比較 B0 vs B0＋W6(L6 OM-PERM) 平均融合；只執行預登記 §3 的 W6 單支、B0 窗內 max、B0＋L12 OM-PERM 平均、B0＋L6 B0 平均、主要融合逐點取大。沒有 ADDENDUM，沒有追加候選。
- **資源／標籤**：單一 GPU 程序 fraction 0.25；序列逐條由短到長。每條啟動前等候 `MemAvailable >= 6 GiB + token/scratch/x 估算需求`、`/dev/shm` 空間充足及 GPU free >= 6 GiB。計分只取 x 與既有 S7 FIX240 parity，不讀標籤；全部 450 條分數、SHA、指紋及逐點 parity 驗完後，才一次進入帶標籤評估。
- **續跑**：每條輸出到 `out/full/scores/<sha24(id)>.npz`，sidecar JSON 帶資料、模型、release baseline、程式／預登記指紋及分數 SHA。續跑先核對全部指紋，完全相同才跳過；輸出不完整可重算，fingerprint 不符會停止拒絕混用。檔案鎖避免重複啟動。

## 重建／啟動命令

在 kuo 的同一個 checkout 執行；先同步包含本報告與 runner 的提交，再用唯一 run directory：

```bash
cd "$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X"
source env.sh
cd ../S12_FUSE/V
mkdir -p out/full
nohup setsid bash -c '
  cd "$HOME/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_X"
  source env.sh
  cd ../S12_FUSE/V
  "$py" -B -u run_part_v.py --run-dir out/full
  rc=$?
  printf "%s\n" "$rc" > out/full/run.status
  exit "$rc"
' > out/full/run.log 2>&1 < /dev/null &
echo $! > out/full/run.pid
```

若程序中斷，確認原 PID 已退出後，以同一命令及同一 `out/full` 目錄重啟；不能刪除／覆寫已有輸出。程式鎖會拒絕並行第二個 runner。

## 進度與驗收

```bash
cat out/full/run.pid
tail -20 out/full/run.log
cat out/full/run_manifest.json
find out/full/scores -name '*.npz' | wc -l
```

預期 log 逐條出現 `DONE i/450`；已完成且指紋一致的續跑項目顯示 `SKIP i/450`。任何一條 L12-B0 與 S7 release FIX240 的有限值／NaN mask 或逐點值不一致，程序立即失敗且不開始標籤評估。所有 450 條完整且核對後，manifest 先記 `scoring_status=complete`、`labels_loaded=false`，log 才出現 `ALL_450_SCORES_VERIFIED` 並開始一次延後標籤評估。最終成功條件：`run.status` 為 `0`、manifest `label_evaluation_status=complete`，且 `series_metrics.csv`、`event_outcomes.csv`、`summary.json` SHA 與 manifest 相符。

本機無 GPU 單元測試：

```bash
python3 -B -m unittest -v test_cost_trial.py test_run_part_v.py
```

## 預估完成時間

COST retry2 每筆最長序列 elapsed 中位數 3364.2 秒，且當時 SHORT／LAYER 同時佔用資源。以五筆已量測的 encode/PCW 隨視窗數線性項、B0／OM-PERM 讀出隨視窗平方項，套用 450 條 metadata 得約 14.5 GPU wall-clock 小時；共享 GPU 與記憶體等候可能拉長，交接區間估 **15–30 小時**。以 2026-12-17 約 13:00 CST 啟動計，預估 12-18 **04:00–19:00 CST** 完成；這是規劃區間而非保證，需依實際 progress 與 wait log 更新。帶標籤的官方指標計算時間不含在 15–30 小時內。

`cost_trial.py`、模型及 encoder 版本 SHA、程式指紋與當次逐序列 SHA 均寫在 `out/full/run_manifest.json` / score sidecar；成本 pilot 報告見 `COST.md`。PREREG §3 的 10:00 追加候選期限已過，SHORT／LAYER 未完成，故只按上述固定 arms 執行。
