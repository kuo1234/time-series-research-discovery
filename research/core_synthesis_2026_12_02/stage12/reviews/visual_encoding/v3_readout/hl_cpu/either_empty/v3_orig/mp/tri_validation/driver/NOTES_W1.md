# tri-v1：輸入、點分、封存、交付

計畫 `bc910563749e68798263f376c76a01304a7b1b3d`。以下從 `tri_validation/driver`
執行，路徑由操作端提供。原機 venv、Agg、單執行緒 BLAS 與禁用 `-O` 同 RUN。
保留 `research` 的完整上層結構及未改動的 `ad_validation/driver`。

## 順序與命令

```sh
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
umask 077
"$PY" ../../check.py
CUDA_VISIBLE_DEVICES='' "$PY" test_w1.py -v
```

`test_w1.py` 為原機開發測試，舊真值委派比對會開舊標籤。測試封存及 ZIP 用暫存
SMOKE、人造點分和測試用替身。正式預測程序不匯入這些替身。
舊資料 CPU 補查及校準依 W2 說明。`CPU_PUBLIC` 指補查的 `public/`，
`CAL` 指實際凍結的 `calibration.csv`；預設位置為 `calibrate.PATH`。
`COMMANDS` 是操作人整理、已移除個資和絕對路徑的實際命令文字檔。

```sh
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$CPU_PUBLIC" --cpu --out "$CPU_DELIVERY" \
  --impl-sha "$IMPL_SHA" --commands "$COMMANDS" --calibration "$CAL"

# SMOKE 在自己的根目錄先跑同一組 predict/seal；正式資料另行登記。
CUDA_VISIBLE_DEVICES='' "$PY" real_manifest.py "$ROOT"
for b in S4 S5 S6 CLOSE Q2; do
  "$PY" predict.py "$b" "$ROOT/$b" --workers 3 --model "$MODEL" --eu "$EU" \
    --impl-sha "$IMPL_SHA" --calibration "$CAL"
  CUDA_VISIBLE_DEVICES='' "$PY" seal.py "$ROOT/$b" --workers 6 --calibration "$CAL"
done
```

`real_manifest.py` 以排他建立 `R_NEW/status.json`、`isolation.json`。只重建輸入，
檢查新六批、舊六批及舊 SMOKE、OLD 的種子、key 和值摘要。已知 R_P11 內部四對
同值依舊讀取器核對。若碰撞，報告只記批名與欄位，停止並保留紀錄，不重抽。
R_NEW 無合格來源，候選為 0，`NOT_RUN`。未讀任何保留來源。

**正式五批全部封存、公告後**才啟動 W2 的驗證、開標、評分與統計。完成後：

```sh
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$ROOT" --out "$DELIVERY" \
  --impl-sha "$IMPL_SHA" --commands "$COMMANDS" --calibration "$CAL" --deviation "$DEVIATION"
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$ARCHIVE" --verify
```

`--out` 必須尚不存在，預設 `輸入根目錄/delivery`。正式包預設五批；若有失敗，
可用 `--batches` 指定完成者，缺批列於 config，摘要仍須完整。輸入根目錄的
`README.md`、`config.json` 可補充發布 UTC、母包證明等，後者放在 `upstream`；
`--commands` 省略時嘗試 `code/commands.txt`。CPU 包依 RETURN §1 的**具名 11 張**
CSV（工作分派文字寫 12 張，清單含 calibration 共 11 張），缺表寫空表頭，
登記 `missing` 和 `INCOMPLETE`。若真有缺校準，省略兩階段的 `--calibration`
且預設檔不存在時記 `null`，不套 cal95。結果包附缺項表頭；重播時勿安裝此空表頭。

公開包只取明列檔案。私密字詞由 `AD_PRIVATE_WORDS` 提供（逗號分隔）。
依原機兩份舊 `real_manifest.csv` 掃描實例名與摘要，位置以 `TRI_ARCHIVE`
為基底，同 W2。含實例常數的依賴（例如舊 `cohort.py`）保留相對檔名及 SHA，
列為 `withheld_code`，重現時從釘選 repo 取回。CPU 另記 RUN 與兩張核對表摘要。
公開前仍需人工檢查小格和跨表識別風險。打包採 `zip -X`、`SHA256SUMS`、
`.zip.sha256`、`unzip -tqq`、空目錄解壓逐檔重驗；下載後另與公告 SHA 比對。

## 介面與解讀

- `cohorts.old` 以 importlib 載入舊 `cohorts.py`；舊程式的延遲 `import real`
  由本目錄 `real.py` 轉交以另一個模組名載入的舊實作。`REAL` 只供舊程式識別。
  舊 R 的整數 `events` 先驗相等再轉為連續陽性半開段清單。無獨立 block 的
  S 和舊 R，`truth.block=pair`。S 的 `group=family`。SMOKE 尾條的 key
  取第一對原字串加 `/tail`，不成對，`pair=""`。Q2 及 CLOSE 的 group 用 block ID。
  正常側的事件、實際寬度清單為空；CLOSE 正常側 `gap=None, amplitudes=[]`，
  `pattern` 仍為所屬向量。`truth` 以布林向量重建事件，逐段核對注入幾何。
- 預測程式只傳值給繪圖及編碼；偵測器只收 29 路、T、校準物件。僅 S4–S6
  載入校準值。`predict_config.json` 記 protocol、校準與去除 status 的有序清單
  SHA；seal 內的 manifest 摘要另指含 status 的實際 CSV。每份收據的 `nonfinite`
  按 V3 中間網格計格點，`D` 對應 M（D000–D111），`within` 對應 within000/111。
  同一網格多種索引只計一次，有限時 `{}`。歸零位置及算術沿用 v1.2。
- 每批 1–3 個 CUDA 程序，固定各 0.25；每個程序一個繪圖及一個回投工作執行緒。
  開發驗證以 `taskset` 限定共 8 個 CPU，數值庫各 1。`resources.full/v3.seconds`
  是每張圖的繪圖與編碼秒數累加，包含異步流水線的重疊；`elapsed_seconds`
  為首尾日誌 UTC 之差，含重試空檔。`peak_bytes` 是單程序 CUDA allocated 峰值，
  `reserved_bytes` 為 reserved 峰值。`unlogged_series` 記中斷時收據已落盤但尚未
  寫完成日誌者；這部分不能復原原始耗時。按同設定同目錄續跑，逐條核對收據、
  已記錄的收據 SHA、NPZ 與 29 路。拒絕覆寫 seal。

## 原機開發驗證（非正式封存）

- `../../check.py` 通過；隔離 6,344 個 key、6,340 個值摘要、12 個非空種子，
  新批無碰撞。`test_w1.py` 覆蓋舊 S1/R_P11、ID 與幾何、碰撞、收據竄改、
  三份預測、拒絕覆寫、CPU 和合成測試包，以及隱私掃描。
- 舊 S1 以 `predict.py S1 "$DEV/S1" --workers 3 --model "$MODEL" --eu "$EU"`
  重跑，再 `test_w1b.py "$OLD_S1" "$DEV/S1"`。576 份 NPZ 及去掉 `nonfinite`
  後的收據逐位元組相同，16,704 路摘要吻合，皆有限。牆鐘 418.97 秒，30,528 窗。
  `test_w1b.py "$OLD_P11" "$DEV/near" --model "$MODEL" --eu "$EU" --near ...`
  以 RUN §1.2 的 8 名作值限定回歸，不讀標籤、不偵測。8 份 NPZ、舊欄收據
  及 232 路一致；8 條均有紀錄，D 3,243 格、within 2,830 格，33.88 秒。
- SMOKE 三程序 7.32 秒、封存 0.35 秒，一程序 8.10 秒、封存 0.43 秒；
  兩次 `local/`、`predictions/` 逐檔相同。用當時 W2 真偵測器、無校準，
  `evaluate.verify` 重播 1,234 段、10,540 峰列、1,234 決策列與 261 陣列。
  另中斷自己的測試子程序，改動 `nonfinite` 被拒；恢復後續用 1 條，
  九條產物再比對一致。SMOKE 和 S1 每程序峰值 673,032,704 bytes allocated、
  832,569,344 bytes reserved。依 S1 窗數比例，S4–S6 各約 419 秒、CLOSE
  約 415 秒、Q2 約 336 秒，共約 33 分 28 秒，未含封存、評估和交付。
- 測試期間分階段同步開發快照，S1 在加入校準摘要及續跑日誌檢查前執行；
  之後 SMOKE 檢查完整流程。正式版須另行凍結和試跑。正式新批僅驗輸入與結構。
