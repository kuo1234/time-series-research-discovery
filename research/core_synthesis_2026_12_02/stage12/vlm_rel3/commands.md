# 重算入口

公開驗收：解壓獨立結果包，在 `vlm_rel3_results_v1` 下以 Python 3.12 和 NumPy 1.26.4 執行 `python3 -IB verify_public.py`。可另傳下載的 ZIP 路徑以逐位元及 CRC 驗收。從 `cluster.csv` 重算各表，包含曝光來源留一法與整群區間。`history.csv` 只驗收公開回歸數字。

下列原機命令已去識別化。依賴原機封存的父版本及索引，無法僅從公開檔重新進行私有運算。所有命令用 nice 19，停用 CUDA，BLAS、MKL、OpenMP 及 NumExpr 各一執行緒。工作目錄另建 `private`，程式置於工作目錄，計畫包展開在 `plan/relation_v3`。使用 NIGHT17 的原生環境，另加入既有 NIGHT14、NIGHT13、兩者計畫及原生評分模組的搜尋目錄。`PARENT` 指向既有資料根目錄，`PREV` 為 REL2，`CROSS` 為 CROSSCHECK1，`DEV`、`LOCAL`、`TRUTH` 只供舊資料核對。實際各 pin 另見清單。

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" -B plan/relation_v3/test_plan.py Controls.test_h18 Controls.test_views -v
"$PY" -B blind.py freeze
export SEAL
"$PY" -B blind.py d0
"$PY" -B blind.py check
"$PY" -B blind.py blind
"$PY" -B blind.py reverse "$CANDIDATES" "$DECISIONS"
"$PY" -B compare.py "$CANDIDATES"
```

盲算與開標分離。C0 在另建的重播目錄用 REL2 原版 `prepare.py DEV1` 和 `prepare.py H` 比對兩份舊決策，之後才做開標貼文。開標入口驗證公告時間、三個 SHA、空佇列和所有私有鍵。四段封存順序與時間見 manifest。另以 `compare.py` 的第二參數核對另一線的封存雜湊。沒有開啟另一線的評分檔。

```bash
export OPEN
"$PY" -B compare.py "$CANDIDATES" "$PEER"
seq 0 2 | xargs -n1 -P3 bash -c '"$PY" -B opening.py "$1" 3' _
"$PY" -B measure.py
"$PY" -B check.py
"$PY" -B plateau.py
"$PY" -B sensitivity.py "$PLATEAU"
"$PY" -B history.py
"$PY" -B export.py
"$PY" -B check_rank.py
```

C0 於 `history.py` 之前在隔離的 `private/replay` 執行原版 `audit.py` 及 `rel2_real.py`，逐一比對兩份開標紀錄及 12 份匯出表。舊版環境設定須匯出為環境變數，僅限該程序。以下參數以別名標示。

```bash
"$PY" -B "$C/prepare.py" DEV1 "$DEV" private/dev1.pred
"$PY" -B "$C/prepare.py" H "$LOCAL" "$BASE" "$ROSTER" private/h.pred
# 公告之後
"$PY" -B "$C/audit.py" private/dev1.pred "$DP" "$DEV" "$DI" "$DIP" private/dev1.score
"$PY" -B "$C/audit.py" private/h.pred "$HP" "$TRUTH" "$INDEX" "$IP" private/h.score
"$PY" -B "$C/rel2_real.py" "$REL1" "$LOCAL" "$BASE" "$TRUTH" "$ARCHIVED_QUESTIONS"
```

匯出後於新目錄以 `verify_public.py --export` 從來源表建立統計，`package.py <commit>` 產生實際成本、狀態與封存摘要；加入報告、測試與驗收紀錄後執行 `package.py archive` 建立 `SHA256SUMS`、ZIP 和外部摘要。原始資料、時序座標、模型回卷和獨立驗收使用的逐件配對只在原機比對。
