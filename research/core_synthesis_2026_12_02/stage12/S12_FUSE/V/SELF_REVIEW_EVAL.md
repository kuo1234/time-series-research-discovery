# Astra EVAL｜第六次 §5 自審

- 已做：`select` 對每個有效窗直接以 float64 取平均，保留整數缺值累計、固定 K、早窗優先、距離 120 的 NMS 規則。未設 epsilon。未改 max、七系統、權重、預登記、日誌、runner 或暫停狀態。
- 已做：舊版四項新測均重現問題，包含 FP32 常數尾段、不同前文下的重複窗、孤立 NaN/±Inf（101 候選、97 有效、仍取二）及約 1e−14 真分差。新版兩機 11 測通過。合成端到端測試驗 `state.json`、`summary.json` 既有 version 欄與程式 SHA 一致；未建立正式評估產物。
- 部分：只核對快照內 412 條；其餘 38 條當時沒有發布 sidecar。P0 讀檔與均值另案，未改。
- 界線：kuo `~/partv_eval_review6/` 使用 CPU；只從遠端 repo 讀已發布分數 NPZ 和 JSON。切點與長度來自本機複製的 FIX240 索引，對照 sidecar。未開啟、複製或讀取 hold、評估 metadata、原始 benchmark、E0 標籤或事件；未執行 dry-run、正式入口或 runner。測試中的標籤全部是合成資料。
- 可能錯處：兩版共用校準函式與候選格，無法偵測共同錯誤。驗證 run identity、runner SHA、分數 SHA、FIX240 和切點，但 x SHA 僅取自 sidecar，未獨立核對原始訊號。兩版選窗相同仍可能有窗均值差異；不同 NumPy 版本的浮點結果也可能不同。

## 重現

在 V 目錄執行 `python3 -B -m unittest test_eval_part_v`、`python3 -B tables.py --check`。另將 `git show f4ed546b:research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/eval_part_v.py` 存為隔離目錄的 `old_eval.py`，同目錄放新版、`run_part_v.py`（只匯入函式）、`compare_eval_review6.py`、`../../reviews/pr123_v_fix240.csv` 與快照 `eval_review6.json`（kuo 上原名 `audit.json`）。在該目錄執行：

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1
scores=~/tsrd-core/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/out/full/scores
python3 -B compare_eval_review6.py "$scores" eval_review6.json > replay.json
cmp eval_review6.json replay.json
```
