# AD v1：輸入、點分、封存與交付

共同介面不變。計畫版本 `a30eaf6e07e5f5d626b5099444f13e5b93557fc7`。所有命令從 `driver` 執行，`PY`、`MODEL`、`EU`、`OLD`（舊 full 目錄）、`ROOT`（本輪全新輸出根目錄）和 `IMPL_SHA` 由操作人員設定。沿用 RUN.md 的單執行緒環境，禁用 `-O`。請在凍結後、正式預測前再做 SMOKE。

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" ../../check.py
"$PY" test_w1.py --old "$OLD/seal.json"
"$PY" test_w1.py --old "$OLD/seal.json" --regress "$ROOT" --model "$MODEL" --eu "$EU"
"$PY" predict.py SMOKE "$ROOT/SMOKE" --model "$MODEL" --eu "$EU" --device cuda --batch 16 --impl-sha "$IMPL_SHA"
"$PY" seal.py "$ROOT/SMOKE"
```

`--old` 亦可用前輪 `mp_full.zip`。驗證舊包內 `seal.json` 的 SHA-256 為 `5a4db05f95b05b7b1213358ebc9b0028936518ef7ad651883467a5347336e50f`，並比對全部 576 筆。`--regress` 需指定解出的舊 seal，讀取相鄰 `local`。取四背景各第一條 T=1440 的舊序列；共同 25 路逐路最大絕對差均 0，`multiscale.run`（`counterpart.py` 使用的全圖路徑）的 `full_zero` / `full_MS` 對 A00 / A11 亦均 0。三組別名由 `scores.validate` 逐條檢查。CPU 測試中的 stub、替代點分、表格和測試 ZIP 僅在暫存目錄存活。

## 固定解讀

- `cohort.stress` 取樣順序與 RUN.md 一致；複製該段並明傳種子。S 的 `group=source=family`，`sign` 是 ±1，`strength` 是正的標準差倍數。`OLD` 僅供測試。所有輸入均已檢查批內及跨批 key 和值摘要唯一，含 SMOKE 和 OLD 共 2,857 條。
- SMOKE 尾條在八條配對後，以第一對原字串加 `/tail` 和 `/tail/0` 分別產生獨立 pair/key。`side=tail`、空真值、無投影位置、寬度/強度/方向為 0。
- Q 使用 `ad-v1/Q/2026122104/square_q/2880/{w}/{h}/{s}/{r}` 雜湊為 block，依次追加 `/{condition}` 和 `/{0或1}` 得 pair 和 key。`s` 使用十進位 `-1` 或 `1`，`i=r`。96 個 block，272 對，544 條。推論只取得 key、值及固定設定，舊編碼器的 source 欄固定填 `series`。正式預測及封存不呼叫 `truth()`。
- `manifest()` 初始狀態 `pending`。設定內 `manifest_sha256` 是除 status 欄之外依序輸出的 CSV 摘要；seal 內同名欄是實際完成版 CSV 檔案摘要。預測狀態 `ok`、`resumed`、`failed:<例外類型>`；失敗即停，保留日誌，同設定同指令續跑時核對已有收據。拒絕封存不完整批次與重寫 seal。`predict_config.json` 的 `batch` 是批次名，`batch_size=16`。`--impl-sha` 接受完整 Git SHA 或 SHA-256，省略時自動雜湊程式清單。`code` 含實際載入的 repo 模組和整個 driver 的 Python 檔，相對 repo 根目錄，包含 `s4_nuisance.py`。修改程式後務必改用新目錄。
- `seal.py WORK` 只接收單批目錄；`seal.json` 包含 `config`、`manifest`、`receipts`、`predictions`（`alarms.csv.gz`、`markers.csv.gz` 對 SHA-256）、`success`、`resumed`、`failed`。收據另加 `arrays`，鍵為各路名，值含 `dtype`、`shape`。按 manifest 和 `detect.predict` 的回傳順序，浮點 `.17g`，gzip 無檔名、mtime 0。外部摘要 `seal.json.sha256`。正式執行沿用上述單批命令，換成各批名稱和對應目錄；全部封存並公布後才開標。

## 評估完成後

```sh
"$PY" export.py "$ROOT" --evaluation-utc "$EVALUATION_UTC" --deviation "$DEVIATION"
"$PY" export.py --verify "$ARCHIVE"
```

`ROOT` 下需要 `summary/{decisions,contrasts,coverage}.csv[.gz]` 和 `S1 S2 S3 Q` 四個目錄。各批需要原機預測與封存產物、`checks.json` 和 RETURN.md 的 `tables/*.csv[.gz]`（`square` 僅 Q 必備）。如另有 `run.log`，會接在 `predict.log` 後。R 未登記，填 `NOT_RUN`；發現 R 目錄即拒絕公開打包。本輪不實作 R 授權流程。`export` 目錄必須不存在；通過掃描與內外兩層校驗後產出 `export/` 和新 `upload.*` 目錄。解出點分後，重播若需收據，可從 seal 的 `receipts` 去掉 `arrays` 寫回 `local/<key>.json`；`config` 以 `scores.dump` 還原 `predict_config.json`。下載後用 `--verify` 核對 ZIP 與旁置摘要，再按已公布的 seal 和 manifest 檢查序列。實際上傳及下載由整合者負責。
