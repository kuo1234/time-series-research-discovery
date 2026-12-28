# 重算與驗收

公開驗收環境為 Python 3.12.3 和 NumPy 1.26.4。解壓後在結果根目錄執行：

```bash
sha256sum -c SHA256SUMS
python3 -IB verify_public.py ../vlm_rel4_results_v1.zip
```

驗收器先檢查檔案，再從 `cluster.csv` 重建各表與 `slates.json`，不連網。公開來源總和無法還原私有檔及位置。完整私有執行另需 SciPy 1.16.3、既有 NIGHT13–18、REL3 和 REL4 計畫封存。下列為原機命令，路徑改用別名。新建工作目錄，建立 `private`、`vlm_rel4_results_v1/code`，把程式及文件置於工作目錄。`PARENT` 為既有資料根、`REL3` 為上輪工作目錄，沿用既有依賴搜尋路徑。`T` 指計畫解壓目錄 `plan/relation_v4`，`R` 指結果目錄。所有步驟以 nice 19、閒置 I/O 類別執行，禁用 CUDA，BLAS、OpenMP、MKL、NumExpr 各一執行緒。`PY` 為既有執行環境，`OFFLINE` 為可在隔離模式載入相同 NumPy 的驗收環境。

```bash
umask 077
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
"$PY" -B test_blind.py
"$PY" -B "$T/check_host.py" private/sample0.npz private/sample1.npz
"$PY" -B blind4.py freeze
export F4
"$PY" -B blind4.py blind
"$PY" -B blind4.py reverse "$CANDIDATES" "$DECISIONS"
# 公告之後，從標準輸入讀原始公告 JSON，核對時間及三段摘要
"$PY" -B open4.py "$F4" "$CANDIDATES" "$DECISIONS" < "$POST"
export OPEN4
"$PY" -B capacity4.py 0 90
seq 0 2 | xargs -P3 -n1 bash -c '"$PY" -B capacity4.py "$1" 3' _
"$PY" -B - <<'PY'
from open4 import W, setup, s
_,items=setup()
print(s.save(W/'bounds.json',{k:s.digest(W/'bounds'/(k+'.json')) for k in items}))
PY
"$PY" -B choices4.py
"$PY" -B geometry4.py
"$PY" -B audit4.py
"$PY" -B sites4.py
"$PY" -B collect4.py
"$OFFLINE" -IB "$R/verify_public.py" --export
"$PY" -B package4.py "$COMMIT"
```

`capacity4.py` 先跑間隔 90 的真實測例，後三批跳過既有收據，依名冊將逐檔 SHA-256 以 `s.save` 寫成 `bounds.json`。`choices4.py` 同樣建立 `options.json`。其他私有重播輸出預設只能新建，須使用新目錄並填入當次封存摘要。封存時間和父摘要在 `manifest.json`。不應以不同重播的時間摘要替代本次父摘要。

於隔離副本加入暫存 `SHA256SUMS`，將離線驗收輸出寫為 `verify.log`。最終重新列全體成員摘要，排除摘要清單本身。發布前和回下載後均核對兩份資產、CRC、內部摘要、隱私和離線重算。

```bash
zip -X -qr vlm_rel4_results_v1.zip vlm_rel4_results_v1
sha256sum vlm_rel4_results_v1.zip > vlm_rel4_results_v1.zip.sha256
```
