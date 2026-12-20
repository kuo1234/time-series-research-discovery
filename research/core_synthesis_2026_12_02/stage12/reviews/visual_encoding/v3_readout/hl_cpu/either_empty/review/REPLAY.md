# CPU 審查重播

[審查結論](README.md) · [上輪事前計畫](../README.md) · [結果包](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7879422115) · [點分包](https://github.com/kuo1234/time-series-research-discovery/pull/123#issuecomment-7879620102)

本次已完成兩次 CPU 核對，第二次從空輸出目錄重建 24 份 CSV 和診斷圖，與第一輪逐位元組相同。操作者不必再跑。沒有執行 GPU。以下供重現與同行稽核。

## 取得資料

使用含本次提交的完整 repo，在本目錄執行。CPU 環境為 Python 3.12、NumPy 2.2.6、pandas 2.2.3、SciPy 1.15.3、Matplotlib 3.10.3，圖使用 Noto Sans CJK。請勿以 Python 最佳化模式關閉斷言。不要在本目錄存放資料包。保留父目錄固定程式、原始 LF 及上一輪的 `hl_cpu/review/tables/`。

```bash
set -euo pipefail
umask 077
work=$(mktemp -d)
export PYTHON_BIN=$(command -v python3)
root=https://github.com/kuo1234/time-series-research-discovery/releases/download/s12-explore-20261219-af5fbf82
for name in either_empty.zip either_empty_points.zip; do
    curl -fLsS --retry 3 "$root/$name" -o "$work/$name"
    curl -fLsS --retry 3 "$root/$name.sha256" -o "$work/$name.sha256"
    (cd "$work" && sha256sum -c "$name.sha256")
done
curl -fLsS --retry 3 https://raw.githubusercontent.com/ZLHe0/VLM4TS/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py -o "$work/eu.py"
data="$work/data"
"$PYTHON_BIN" -B -c 'import sys,pathlib; sys.path.insert(0,".."); import cohort; cohort.download(pathlib.Path(sys.argv[1]))' "$data"
bash replay.sh "$work/either_empty.zip" "$work/either_empty_points.zip" "$data" "$work/eu.py" "$work/out" > "$work/check.log" 2>&1
diff -qr tables "$work/out/tables"
```

若已保留公開包和兩個 v2 成員，可略過上面的資料下載步驟，將 `data` 指向原 `WORK/data`。伺服器不支援 Range 時依[原操作文件](../RUN.md)改放完整 `public2.zip`，再執行 `cohort.download`。不要在已封存工作目錄重新執行模型。輸出目錄須不存在。圖形引擎、字型或數值庫改版可能引起微小差異，先查核 618 個預測摘要、原計數與各差值。

## 證據層次

|程式|核對範圍|
|---|---|
|[audit.py](audit.py)|驗兩包中的結果包、來源輸入、外部第二欄與合成事件寬度，從每筆 TP/FP/FN 重算 690 格及最佳 α。用首事件編號和相交數重建 H 候選與事件的關聯，重算支持、回退、得失、逐來源刪除、理想刪除上限及驗收。|
|[points.py](points.py)|核對 618 個快取、3,090 個原精度陣列和全部預測摘要，以固定程式比對 `series/events/alarms` 全表。事後診斷另用兩端搜尋獨立計數。以 H、B0、ORIG 原分數重做平滑實驗、交換超標點數，並在同區間替換標點。|
|[transfer.py](transfer.py)|重播上一輪 `cells.csv`、`policies.csv`、`fallback_policies.csv`，輸出 `all_filters.csv`。每個來源的 0.1 計數重算，嚴格檔沿用 H。遮罩完全相同者共用一個 distinct_id。完整枚舉表在本地產生，避免把 4,096 列高度重複的資料再提交。|
|[fusion.py](fusion.py)|同一批五路點分，三個單路加三個雙路，各試單向與雙向。先逐條逐路平滑與標準化，合併後再按分布取作者三檔門檻。雙向兩向相加再標準化，與先除二等價。每個候選再逐路換標點，結果分表。|
|[location.py](location.py)|只在與真事件重疊的警報中取最近標記到事件的距離。無重疊記無窮遠。距離 0 才算精確。|
|[raster.py](raster.py)|在 CPU 用 Agg 重畫原值和鄰點替代版本，按 16×16 區塊取最大灰階差總量。固定 100 dpi、線寬 1、星號 0.1、無軸框，僅一個格位。這是控制畫法，沒有重現每一個模型前向。|
|[plot.py](plot.py)|只讀 `best.csv` 和 `variants.csv`，不依賴原始序列。|

### 統計備註

- 原始結果包 SHA-256 為 `d989a939a75f29686bc02cafdf141327bda3ff4054995aba75431782787127b6`。點分包為 `0e39305e272e4ec13eb7353c7e17d894f490d3055c4233d3790cfdb959efce41`。揭曉前 `blind.json` 為 `7347802c82909a3873f75e73388e561fe4ba8cf3f017b079cb9fda970cc30feb`。評估器先與封存設定中的 SHA-256 比對再載入。
- 主比較來源重抽 10,000 次，種子 61987124。合成結果另報。事後方法的區間使用同一批樣本，沒有多重探索校正。精確符號檢定略過平手。`fusion_tests.csv` 的逐組差可直接枚舉六個來源的 6⁶ 種等機率有放回組合取平均，再求 2.5% 與 97.5% 分位。
- `variants.csv` 的 `F1max` 取每來源最佳，其他欄固定 α=0.1。`paper` 是作者判定，`EE` 是主臂，`size_X` 借用 X 超標點數，`orig_if_no_core` 只在 H 全條達不到 0.01 時換 ORIG。`quantile` 是經驗百分位。`budget.csv` 是探索性 FP 上限，z 從 0.25 至 4 每 0.125 一格，加作者三檔及無預測。每一格六個來源共用門檻，同上限選最高來源等權 F1，平手選 FP 小者。不可視為試驗前選定的門檻。
- `fixed.csv`、`stress.csv`、`normal.csv` 的 `fallback` 均指主臂觸發條數，`duplicate` 是額外相交 TP 對數。`normal_fp` 和 `normal_alerted` 只統計全正常記錄。外部沒有全正常記錄，這兩欄的零表示無分母。`fusion_marks.csv` 中 H/L/G 標點需另有 V3 點分，單用 ORIG+B0 只能選 ORIG 或 B0 原峰，不可把其他路的標中歸入雙路成本。
