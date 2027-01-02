# S12-PERIOD 逐點分數（GitHub release）

- Release：[`s12-period-scores-3c9007a`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period-scores-3c9007a)（pre-release，綁定 commit `3c9007a`）
- 檔案：`s12_period_point_scores.tar.zst`，287,492,429 bytes；解壓後 482 MB、2,322 個 `.npy`
- SHA-256：`497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8`（與 GitHub 記錄的 digest 相同）
- 解壓：`zstd -dc s12_period_point_scores.tar.zst | tar -xf -`

## 內容
- `scores/<key>/<arm>.npy`：key = sha256(序列 ID) 的前 24 字元（與 `period.py` 的 `sha()` 相同）。`MANIFEST.csv` 列出每個檔案對應的 ID、臂、dtype、長度、涵蓋範圍與 SHA-256。
- **FIX240** 是 Stage 7 B0 的整條序列分數，取 `[train_end:]` 就是測試段；**PERk、PER1、FIX240-PREF、PERk-PREF** 只涵蓋測試段 `[train_end, T)`。空陣列代表該臂前綴裡的合法參考不足 3 個（排除、未補值）。
- 另附 `periods.csv`、`switches.json`（含 SHA）、`series.csv`、`results.json`、`FIX240.json`，與本目錄的同名檔相同。

## 從點分數重算
1. 從公開的 UCR Anomaly Archive 2021 與 TSB-AD-U 取得原始序列與標籤；每個 ID 的原始檔 SHA-256 在 `stage4/data_manifests/dev_series_v1.csv`。
2. 用 `evaluate.py` 的評分流程（官方 `s4_metrics.evaluate_one`）在測試段計算 VUS-PR、AUC-PR 與 1% 事件召回；把 `evaluate.py` 中的 `STORE`、`ROOT/"scores"` 指向解壓後的 `scores/`。
3. 得到的逐序列值應與 `series.csv` 一致；再用 `reproduce_tables.py --check` 重算全部 72 格。
