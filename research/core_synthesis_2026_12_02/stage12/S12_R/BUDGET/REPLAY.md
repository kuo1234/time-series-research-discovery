# 重現 BUDGET

在本目錄執行。`PACK` 指 Owner v1 解壓目錄，`R01` 指 lab `~/explore_2612/S12_R01/owner_v2` 的唯讀副本（含修復的 #189）。舊版 lab `e1/` 不適用。先在 R01 確認 R0 核對通過與包內 SHA256SUMS；本程式另驗逐檔 NPZ、逐流、輸入索引、切點、格點和官方四個對照的起點順序、命中及正常窗，另對 R1 兩個 2/4 臂核順序、命中及正常窗。`PACK` 內不要增添 `e1_scores`，外審程式會自動偵測。

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python3 test_budget.py
python3 tables.py --check
```

`tables.py` 只需 Python 3.12+ 標準庫；其餘需 NumPy，審查程式另需 SciPy。以下在乾淨副本執行，`replay.py` 會寫入本目錄；`LEDGER` 要指向尚不存在的 CSV 路徑。

```sh
python3 replay.py "$PACK"
python3 ../../reviews/pr123_review8.py "$PACK" --ledger "$LEDGER" --check
python3 ../../reviews/pr123_review8_stress.py "$PACK" --check
python3 compare.py "$PACK" "$LEDGER"
python3 replay.py "$PACK" --r01 "$R01"
python3 tables.py --check
```

外審 `--check` 逐字比對輸出，可能受運算環境影響。逐 ID 原始計數比對獨立於 bootstrap 種子。僅重建 E0 時，在第一行後執行 `python3 tables.py` 即產生 E0 專用版本。`--check` 不會產生檔案。

* `ids.csv`：每 ID 原 K、組、分層、切點、候選數、各支無效窗絕對起點（空白為無）、完整標籤向量 SHA、輸入與分數 SHA。
* `decisions.csv`：`early` 全列；`late`、`adverse` 只寫與 early 入選順序、分支或回退不同者，其餘繼承 early。`starts` 為絕對起點，`branches` 同序；`events_hit` 為測試段從零起算事件索引。`repeat_credits` 為事件與窗相交總次數減相異命中數。
* `estimates.csv`：召回為 %、差和區間為 pp；`units` 是有事件的重抽單位數。`ref_` 為右側對照，`gained/lost` 為同條事件集合差。SHA 版先按輸入內切點平均，各切點不是獨立樣本；其他版成本與件數都是實際 ID 加總。`TABLES.md` 摘錄全池、E0 與兩主比較的全部版本。
