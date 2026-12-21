# tri-v2：資料、封存、全批驗證與交付

計畫 `75571b782863501b2086c51d63b6a76417d7c054`。從 `tri_v2/driver`
執行，保留 `research` 起的目錄層級、兩個前版 driver 及 tri-v1 校準原檔。
`PY`、`MODEL`、`EU` 同 RUN。`IMPL_SHA` 用本輪凍結的實作提交或完整來源
SHA-256；`CAL` 是 W2 以 S4–S6 正常側凍結的 QUIET95 CSV。`COMMANDS`
須由操作端提供已移除私人資訊的實際指令和環境變數對照。不要用 `python -O`。

```sh
umask 077
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CUDA_VISIBLE_DEVICES='' "$PY" ../../check.py
CUDA_VISIBLE_DEVICES='' "$PY" test_w1.py -v
```

測試只委派舊真值、檢查新資料生成幾何、用測例替身和暫存目錄做雙批故障注入。
`test_w1b.py "$OLD_S4" "$DEV_S4"` 核對舊封存與開發重編碼，無標籤。

## 交付 CPU 階段

```sh
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$CPU_PUBLIC" --cpu --out "$CPU_OUT" \
  --commands "$COMMANDS" --calibration "$CAL" --impl-sha "$IMPL_SHA" --workers 6
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$CPU_OUT/tri_v2_cpu.zip" --verify
```

輸入 W2 的 `public/`。測試日誌預設 `public/tests.log`，可用 `--tests-log`
換成合併後的日誌。若沒有 `public/isolation.json` 或 `--isolation`，依
RETURN §1 從 C0 取舊來源核對狀態、條數和種子，註明新舊交叉檢查待登記。
`dev/{S4,S5,S6,CLOSE,Q2}/{predictions,tables}/` 只收具名明細。P11／EXT6
僅收彙總。真實個案常數所在的程式不入包，`config.json` 的 `withheld_code`
和 `code` 分別列相對路徑與 SHA，按釘選版恢復。公開前設定
`AD_PRIVATE_WORDS`（逗號分隔）；原機兩份 `real_manifest.csv` 供名稱、key 和
摘要掃描，位置以 `TRI_ARCHIVE` 為基底。另須人工審查小格與跨表還原風險。

## 試跑與正式登記

```sh
CUDA_VISIBLE_DEVICES='' "$PY" real_manifest.py "$SMOKE_ROOT" --smoke \
  --impl-sha "$IMPL_SHA" --calibration "$CAL"
CUDA_VISIBLE_DEVICES='' "$PY" real_manifest.py "$ROOT" \
  --impl-sha "$IMPL_SHA" --calibration "$CAL"
```

兩個根目錄必須分開。各次排他建立 `R_NEW/status.json`、`isolation.json`、
`registration.json`。每次均查六批輸入、tri-v1 正式與 SMOKE、AD 舊批、
SMOKE 和 OLD，含舊讀取器核對的 P11 四對同值例外。其他碰撞先記錄再停。
無獲准獨立來源，R_NEW 為 `NOT_RUN`。試跑只登記 SMOKE2，正式只登記五批。
登記清單 SHA 是移除 status 後的有序 CSV；seal 的 manifest SHA 是實際 CSV
（含 status）。登記複製校準至根目錄，正式必須有三長度、三方法、兩方向的
18 格，每格 288 條；試跑允許開發期間未校準。`code_sha256` 是
`scores.sha(scores.dump(scores.code_hashes()))`，清單固定包含三版 driver
及編碼依賴，不隨匯入順序變動。

先在 `SMOKE_ROOT` 依下列流程跑 SMOKE2 到解包。正式登記公告後再執行五批。

```sh
for b in S7 S8 S9 CLOSE2 Q3; do
  "$PY" predict.py "$b" "$ROOT/$b" --model "$MODEL" --eu "$EU" \
    --impl-sha "$IMPL_SHA" --calibration "$ROOT/calibration.csv" --workers 3
  CUDA_VISIBLE_DEVICES='' "$PY" seal.py "$ROOT/$b" --workers 6 --calibration "$ROOT/calibration.csv"
done
```

`predict.py` 負責兩圖 29 路，每個 CUDA 程序 0.25，同時最多三個，沿用單執行緒
數值庫及繪圖與回投流水線。相同命令續跑會檢查原配置、已完成收據、NPZ 和
各陣列，封存後拒絕改寫。`nonfinite` 計中間網格，一格只計一次；`D` 對應
M，`within` 對應 within000/111。`resources.elapsed_seconds` 從第一筆日誌至
最後一筆，含續跑空檔，單程序 `peak_bytes` 和 `reserved_bytes` 分列。
`seal.py` 負責 CPU 偵測，只有新 S 和開發重跑 S4 傳校準物件。每條獨立壓縮
後按清單順序寫入同一 gzip 串流，`mtime=0`，浮點 `.17g`。`settings`
含 QUIET95，`segment_counts[key]` 按同順序補零，未適用的 QUIET95 不能當成
實際測到的全空。`constant_scores` 另記常數路。`detect_cpu_seconds` 為純偵測
CPU 累計，`seal_worker_cpu_seconds` 另含解壓核對與寫表壓縮。

## 先公告、全批驗證、再開標

正式五批全部封存且同次公開之後，才由操作端寫入
`ROOT/published_seals.json`：`{"url":"公告網址","seals":{"S7":"完整 SHA", "...":"..."}}`。
試跑只在自己的目錄模擬公告。新 CPU 程序不載入 `cohorts`、`real` 或評分器。

```sh
CUDA_VISIBLE_DEVICES='' "$PY" gate.py "$ROOT" --published "$ROOT/published_seals.json" --workers 5
```

每批一個程序，逐條重播並比對**解壓後的 CSV 位元組**，壓縮檔本身另核封存 SHA。
等待所有返回碼、再核對全部檔案才原子建立 `verified/all_pass.json`。故障時
保留個別收據；只允許恢復原檔後整批重驗。已通行或已有開標紀錄時拒絕重跑。
記下 gate 印出的 SHA，交給 W2 開標程序；不可略過前一命令的返回碼。

```sh
CUDA_VISIBLE_DEVICES='' "$PY" evaluate.py "$ROOT" "$b" "$ALL_PASS_SHA" --workers 6
CUDA_VISIBLE_DEVICES='' "$PY" stats.py "$ROOT"
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$ROOT" --out "$OUT" --impl-sha "$IMPL_SHA" \
  --commands "$COMMANDS" --workers 6
CUDA_VISIBLE_DEVICES='' "$PY" export.py "$ZIP" --verify
```

每批各執行一次 evaluate，全部完成再跑 stats。export 核對
`max(verified_utc) ≤ all_pass_utc ≤ min(reveal_start_utc)`，各批開標時間另核結束時間。
若 W2 只提供各批 checks，正式根層 checks 由它們彙編。`--out` 須不存在。
`--batches` 可指定部分已公告且可驗證的批次；缺表補表頭，`config.json` 列
`missing` 及 `INCOMPLETE`，不製造通行檔。試跑加 `--smoke`，僅在本機產生
`tri_v2_smoke.zip` 和 `tri_v2_SMOKE2_points.zip`，勿發布。所有包用白名單、
乾淨 staging、`SHA256SUMS`、外部 `.sha256`、`unzip -tqq` 和空目錄解壓核對。
下載後再與公告 SHA 比對，逐包執行 `--verify`。

## 開發驗證紀錄（非正式資料）

- 原機單執行緒數值庫、CPU affinity 最多六核。`../../check.py` 通過 225 個脈衝、
  索引與原生融合、1,024 個容量檢查。`-m unittest discover -p 'test_w1*.py' -v`
  八測全過。舊 S4、CLOSE、R_P11 清單和真值與委派原版一致。
- 隔離檢查共 9,297 個 key、9,293 個不同輸入值摘要、18 個非空 seed；
  只見已知 P11 四對重複。臨時 18 格 `INSUFFICIENT` 校準測例只驗登記、
  五批輸入清單摘要及拒絕重登記，沒有做正式批的推論、偵測或評分。
- S4 三程序重編碼牆鐘 393.947 秒，30,528 窗、576 條，全部 NPZ 和收據
  位元組、16,704 路摘要與舊版相符，`nonfinite` 均空。六程序另對重跑點分
  量測無校準真偵測、讀檔、序列化和 gzip 共 5.790 秒，純偵測平均 22.07 ms
  CPU／條。CUDA 每程序峰值 allocated 673,032,704、reserved 832,569,344 bytes。
- 真偵測器 SMOKE2 三程序／單程序 predict 8.105／8.999 秒，seal 0.465／0.489 秒，
  gate 0.506／0.509 秒。中斷自己啟動的程序組，成功續用一條。三種執行的
  `local/` 和 `predictions/` 均逐檔相同，包含六份 gzip。整合試跑另以六程序
  封存、在 import hook 禁止 `cohorts`、`real`、`evaluate`、`torch` 下通行，
  W2 評分與統計完成、18 張摘要表、兩個本機試跑 ZIP 解包重驗通過。
  此時未取得凍結校準，試跑包明記 `INCOMPLETE: calibration.csv`，不作正式證據。
- 開發過程按階段同步程式，S4 編碼先於登記與閘門整合，最後用整合版再驗比對。
  依 S4 窗數比例和六程序後處理估算，S7–S9 各約 400 秒、CLOSE2 約 397 秒、
  Q3 約 322 秒，合計約 32 分鐘；五批平行全驗另估 35–50 秒。未含公告等候、
  評分、統計、打包及上傳。
