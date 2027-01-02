# NIGHT21｜重播與驗收命令

## 公開結果

在全新目錄放入 `night21_results_v1.zip` 與同名 `.zip.sha256`，使用 Python 3.12、NumPy 1.26.4，保留斷言。下列驗收只讀公開統計與程式。

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=''
sha256sum -c night21_results_v1.zip.sha256
unzip -tq night21_results_v1.zip
test ! -e night21_results_v1
unzip -q night21_results_v1.zip
python3 -IB night21_results_v1/verify_public.py night21_results_v1
```

驗收器核內部清單與外部公告的時間順序、逐表摘要、來源加總、兩主差與 Holm2、F1 三種分母、定位保護、上限和支出。每張表另變更一個儲存格，確認其摘要檢查拒絕變造。離線驗收不需要 GitHub 帳號。公告內容與 GitHub 時間由原機開標程序另核。公開包不含重算原生曲線及逐件見證所需的私有資料。

## 原機私有工作

以下為對應介面與依賴順序，供在具備相同父帳、環境、模型、權限及新目的目錄的原機重現。已封存的路徑保持唯讀。`S0`、`S1`、`S2`、`WORK`、`LEDGER`、`NOTICE` 均為對應收據的完整 SHA-256。`N` 依現場剩餘配額決定。CPU 包裝器從 `night14` 執行，套用 VP4 資源鎖、單工單執行緒、關閉 CUDA 與 NumPy hugepage 提示。

```bash
cpu() { n="$1"; shift; bash ../night20/run20.sh "$n" "$@"; }
cpu 1 ../night21_plan/test_host.py -v
cpu 1 -m unittest discover -s ../night21 -p 'test*21.py' -v
cpu 10 ../night21/setup21.py 10
cpu 1 ../night21/fixtures21.py
bash ../night21/gpu21.sh smoke21.py smoke2 "$PROBE" "$RENDER"
cpu 1 ../night21/freeze21.py "$BLIND_COMMIT" smoke2 "$SMOKE"
cpu 1 ../night21/slow21.py
```

S0 前另須由信任端核對計畫包、前輪發行包及舊收據，匯出環境、原 CTX 裁切清單，執行第二裝置探針與 20999 接線。`freeze21.py` 核對這些輸入。S0 後歷史分析及兩張 GPU 可並行，正式輸入依 `jobs.csv`。下列 `primary` 是原始執行紀錄，會在讀取真實特徵時出現 `KeyError: 'w60_4'`，已完成的三組 GPU 工作和相位重播均有收據。勿重送。

```bash
cpu 10 ../night21/history21.py "$S0" 10
python3 -IBu ../night21/launch21.py primary "$S0"
```

原機先保存 `primary1` 錯誤、程式及四份完成收據，核舊檔 SHA、測試新讀取介面，另封 `transport.json` 後接續。以下命令限該批原始收據，包含時間戳的摘要只適用當次環境。`resume` 平行重播全檔及原窗，接原版 `pay21`、`extract21` 和新增裁切重播。乾淨環境重現須以該次收據重新封存；三類真實特徵的 CPU 入口為 `archive21.py FOLDER GPU_DONE_SHA TRANSPORT_SHA WORKERS`，合成及相位仍使用 `read21.py`。

```bash
cpu 1 ../night21/test_archive21.py -v
python3 -IBu ../night21/resume21.py seal e9aa3627bff0cf46910c18c9c5ea17b368b14da6
python3 -IBu ../night21/resume21.py resume 444bb194408e009a7cf2ece37cd002d03f80cc9d6f92b3f0f3c85b0c9b7fd9fe
```

第二裝置只持有合成無標記分片。`synth_peer`、`synth_local` 是兩個分區名稱。循序執行下列兩個介面，完成後校驗每片並回送原機。

```bash
python -IBu extract21.py synth_peer peer21 "$S0" "$PEER_INDEX"
python -IBu extract21.py synth_local local21 "$S0" "$LOCAL_INDEX"
```

回送後在原機執行：

```bash
python3 -IBu ../night21/launch21.py peer "$S0"
cpu 8 ../night21/seals21.py seal 8
```

在 PR #128 留下 `seals21.announcement` 的完整文字，重新從 GitHub API 取得該則公告及時間，核對發文者、URL 和未編輯內容，保存 `announcement.json`。核對完成才執行後續命令。

```bash
python3 -IBu ../night21/open_jobs21.py open "$S1" "$NOTICE"
python3 -IBu ../night21/open_jobs21.py evaluate "$S2" "$PEER_A" "$PEER_B" "$LOCAL"
cpu 1 ../night21/report21.py "$LEDGER" "$NEW_PUBLIC_DIR"
cpu 1 ../night21/verify_public.py "../night21/$NEW_PUBLIC_DIR"
```

`evaluate` 先建原生工作清單，以同檔互斥鎖分發本機和兩個既有 VP4 端點；另建警報、定位、診斷及合成帳冊，收齊後執行上限求解。`witness21.py` 在獨立程序讀回 870 × 50 組上限結果，從盲決策和真值重建候選與支出，逐份驗解，不再呼叫求解器。不可行與最優性沿用求解器狀態及界限。完成公開表檢查及人工去識別複核後，在獨立發行目錄使用 `seal21.py` 驗原機檔案、製作 ZIP 並解壓重算。每個正式收據只建立一次。斷線時須先核對原程序及已完成收據，保留原檔及所有失敗紀錄。
