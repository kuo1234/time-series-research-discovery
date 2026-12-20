# AD v1.1：既有真實資料重播與平行封存

本輪沿用 v1 的 S、Q 方法與 `FORMAL`，另列 `REAL=("R_P11","R_EXT6")`。
兩批均已曝光，僅供探索。R_P11 曾用於 O1、PAPER11、V3 讀出，R_EXT6
曾用於 either_empty、V3 讀出與 A＋D 選法。不能視為原計畫的未見 R，
不能與 S 合併聲稱獨立確認。下方 v1 段落中的 `NOT_RUN` 是上輪紀錄。

## 原機命令

環境變數沿用下方 v1 設定。正式目錄為全新 `ROOT`，在任何 R 預測前
先執行兩次登記、保存 UTC 與程式及清單摘要；登記拒絕覆寫。

```sh
for b in R_P11 R_EXT6; do
    mkdir "$ROOT/$b"
    "$PY" real_manifest.py "$b" "$ROOT/$b/real_manifest.csv"
done
for b in R_P11 R_EXT6; do
    "$PY" predict.py "$b" "$ROOT/$b" --model "$MODEL" --eu "$EU" --impl-sha "$IMPL_SHA" --workers 3
    "$PY" seal.py "$ROOT/$b" --workers 12
done
```

同一 GPU 一次只執行一個批次。開標與交付依本輪整合流程。開發用
`"$PY" test_w1b.py` 會讀註記做結構核對，不用於正式預測環境；
`--smoke "$SCRATCH" --model "$MODEL" --eu "$EU"` 在新目錄比較 1、3
程序，殺掉一個指定子程序，竄改再還原一份收據，續跑後比對。
`--compare "$V1/S1" "$DEV/S1"` 比對封存收據、每個 NPZ 的 SHA-256、
每份 JSON 位元組及兩個 gzip 摘要。`--longest --model "$MODEL" --eu "$EU"`
只做最長一條 PAPER11 值的效能測試，未寫點分、未讀標籤。

## 契約及解讀

- `inputs` 只給模型中繼資料和值；`seed=None` 寫成 CSV 空欄、JSON `null`。
  `scores.read_manifest` 將全空 seed 讀回 `None`。R 不配對，`pair=key`。
  `dataset=source=group=family`；`i` 是批次內從零起算的原順序序號。
  `name`、key 雜湊中的序列名：R_P11 用 `inventory.series`，R_EXT6
  用原始 ZIP 成員 basename（保留副檔名及通道），先以完整成員名驗舊 key。
- R_P11 僅讀固定 inventory 指定的原始值檔。逐條驗原檔、T、窗數及
  `pd.read_csv(...).value.to_numpy(float)` 的 little-endian float64 原始位元組
  SHA-256，定義與 `input_sha` 相同。`dev_overlap` 為 `dev` 非空指示（69），
  照原清單保留。`truth` 以與 PAPER11 相同 SHA 的 `gp.labels` 讀閉區間，
  同時核對註記區間數、正點總數與連續正段數。
- **批內重複**：492 條、488 個值摘要。A1 的 `real_12/33`、`real_18/49`、
  `real_24/53`，以及 A3、A4 的 `Benchmark-TS4` 各為同值一對。
  只容許固定清單這四對，各有獨立 key，不合併、不排除、不改值摘要。
  其中一對跨來源，不能假定來源互相獨立。
- R_EXT6 依 `cohort.real` 原順序及 `external.csv` 逐欄核對。`dev_overlap=0`
  依 either_empty 既有全值比對，不能排除切片、重採樣或共用設備。
  只在 `truth` 用 `labels=True`，依舊 key 與 `review/tables/shape.csv` 的
  source、T、events 逐條核對。兩批真值只留在記憶體；登記檔不含事件數或位置。
  公開範圍限衍生點分及彙總，不含原值、逐點標籤。
- 登記檢查 OLD、SMOKE、S1–S3、Q 與兩批 R 之間 key 及全值摘要互斥。
  共 3,391 個 key、3,387 個值摘要。R_P11 為 11 來源、24,057 窗、
  2,349 段；R_EXT6 為 6 來源、20,687 窗、1,107 段。

## 平行化與復原

- 協調程序只查 `nvidia-smi`，不建立 CUDA context。`--workers` 預設 3，
  可選 1–3，每個 spawn 子程序固定 GPU 0、記憶體比例 0.25 並斷言。
  未完成序列按窗數遞減，平手依原順序，分給累計窗數最少的程序，
  平手取較小 ID。每程序一個 GPU 主執行緒、一個 Agg 繪圖執行緒、
  兩個單執行緒 CPU 回投工作，最多兩條在途。BLAS、Torch 各設 1。
  原圖重用相同軸界的 Line2D；V3 沿用原生成器。維持 batch 16、FP32、
  關閉 TF32、原順序，不跨序列合批。token 留在 RAM，原檔案路徑保留給回歸。
- `predict.log` 的 `seconds` 是每條從開始處理至寫完且複驗的時間，
  包含與下一條重疊的時間；`encode_seconds` 含繪圖及兩視角編碼。
  `peak_bytes` 為該程序至當時的 CUDA allocated 高水位，結尾另列各程序尖峰。
  不要加總每條秒數當作牆鐘。失敗時停掉本次啟動的其餘程序，未回報項目
  標記 failed；可用原指令續跑，已落盤收據逐件驗證，無收據的暫存不算完成。
- `seal.py` CLI 預設 12 個程序（1–17），程式呼叫 `run(work)` 保留單程序。
  平行驗收據、偵測、格式化，以清單順序寫入原規格的單一 gzip 串流。

## 開發核對

- 原機 v1 抽測 S1，每個長度取前兩條。兩視角合計的 `encode.encode`
  （含繪圖與 token 寫入）及 `scores.project` 秒數：

  |窗數|編碼|CPU 回投（含距離）|
  |---:|---:|---:|
  |21|0.624、0.397|0.466、0.448|
  |45|0.815、0.809|0.931、0.927|
  |93|1.915、1.897|1.860、1.856|

- 另用 1,024 窗隨機 FP32 token 做單執行緒 CPU 壓力測試，原圖、V3 回投
  分別 9.86、11.44 ms/窗。R_EXT6 最長 4,743 窗，一份 token 約 3.56 GiB，
  另需池化、中位數、比對及其他在途序列的 RAM；CUDA allocator 尖峰不含這些。
- S2、S3、Q 各抽清單序號 0、49、96、167、366、543，比對 `full` 與
  `s4.render_views` 全部原圖像素，分別 318、318、270 窗一致。
- 登記檔 SHA-256（原機本輪資料版本）：
  R_P11 `3dcd45160975ee3be43143a1368fbc1bfdb1d3324fe206b0634e02bde4939967`；
  R_EXT6 `8c3d866d139e4512850768ee4f3e4f3d40c96ed402ed5694dbb782404eb53773`。
- S1 開發重跑：576 條、30,528 窗，無續跑或失敗。3 程序預測牆鐘 438.01 秒
  （14.35 ms/窗，含兩種圖及啟動；日誌內 436.57 秒），相對 v1 的
  1,275 秒為 2.91 倍。`time` 平均 CPU 463%；每程序 CUDA allocated
  尖峰 673,032,704 bytes，reserved 832,569,344 bytes；執行中 `dmon`
  連續 12 次取樣 SM 均 96%。12 程序封存牆鐘 6.41 秒、CPU 511%。
  完整收據與 v1 相等，576 個 NPZ SHA-256、576 個 JSON 位元組及以下
  兩個 gzip SHA-256 均吻合。時間、版本與平行設定會改變整份 seal 摘要。
  - `alarms.csv.gz`：`89015a2f8d634b63fb74bbaa0d20568a351850213b2ac9b5310c205a65053ee5`
  - `markers.csv.gz`：`92bac1de4144dc5e0f7c64356e88bbdd0f3e35a9db3fc84bd922e6b2a1cd7cde`
- 依 S1 每窗成本外推，R_P11 預測約 345 秒、R_EXT6 約 297 秒；後者有
  長序列 RAM 與 CPU 回投成本的不確定性。均未計入登記、封存、評估或打包。
  R_P11 最長一條（15,902 點、262 窗）單程序抽測，兩視角編碼 3.53 秒，
  至點分驗證 6.21 秒，含載入牆鐘 8.77 秒，CUDA allocated 尖峰 673,032,704 bytes。
- 最終 SMOKE 測試：一程序對三程序、SIGKILL 後竄改收據遭拒、還原後
  續用 2 份收據，完成 9 條。NPZ、JSON、兩份 gzip 均與 v1 一致。
  S1 使用平行化開發快照；其 `cohorts.py`、`predict.py`、`scores.py`、
  `seal.py` 與後續 R 測試快照逐檔相同。正式版請另行凍結並重做 SMOKE。

---

# AD v1：輸入、點分、封存與交付（歷史）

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

## v1.2：近常數序列的非有限 M（主模型，Owner 核可）

v1.1（`3fae84ba`）正式預測 R_P11 時，在 SMAP_A-1 觸發 `signals.vectors` 的 `D111 == D` 斷言（2026-12-20 12:44:01Z，尚未封存，未讀標籤）。原因：近常數序列的圖塊幾乎相同，餘弦距離出現極小負值，調和平均的分母正負抵消，M 與 within 網格出現 `+inf`。`D` 路徑與 `fuse` 依作者慣例先 `nan_to_num`，八種索引讀出與 within 沒有。預測前以不讀標籤的 V3 距離掃描 534 條 R：8 條受影響（R_P11 的 SMAP 6、MSL 2），R_EXT6 為 0。

`scores.project` 在呼叫 `signals.vectors` 前包裝 `signals.overview`：輸入先做 `nan_to_num(nan/±inf→0)`，只影響 D000–D111 與 within000/111 的讀出。A、B 的融合、P、`D` 路徑不變。審查方原檔不改。對有限網格為恆等，因此 S1–S3、Q、SMOKE 不變；以 v1.2 完整平行重跑 S1，須與 v1 封存逐位元組相同。
