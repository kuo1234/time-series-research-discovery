# tri-v1 CPU 操作與表格口徑

從 `tri_validation/driver` 執行。`PY` 是原機 venv Python；不使用 `-O`。`TRI_ARCHIVE` 可指定舊資料母目錄（其下有 `S12_AD_V1`、`S12_AD_V12`），預設沿用原機；作者評估器可由 `AD_EVALUATOR` 指定。所有工作目錄均另建。測試只用人工點分、SMOKE 清單與人造計數，故意破壞 decisions 重算兩層摘要，預期先印一次 `SMOKE INCOMPLETE replay`。

```sh
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$PY" test_w2.py -v
"$PY" audit.py "$WORK/audit" --workers 8
"$PY" calibrate.py                         # 新建 ../calibration/calibration.csv
# export.py 的 CPU 輸入為 "$WORK/audit/public"，另給 --calibration ../calibration/calibration.csv
```

`audit.py` 先另開 `regress_old.py`。以 review 的 coverage 表驗六份 seal；比對原始兩個結果 ZIP、其中 checks、原機評分表、兩份預測與點分。舊版 detect 兩版同摘要，使用 v1.2 verify 核對原機各版 `code` 相依檔。在舊結果上重算 ORIG 歷史對照，再以 tri-v1 和原機真值重新驗證。C2–C5 的 A+D111 即舊 A+D，無刪報。`private/` 內有逐條、逐事件以及排除清單，**禁止發布**。程式從固定版本 `RUN.md` 取 8 條例外名單；重建需保留原計畫、review/evidence、舊程式樹和原機舊封存。`public/` 無個案識別碼。真實資料的 T 分層少於 5 條不公開；來源及總計保留全部，精確寬度明細留原機，公開 A1 反例與三大類。`paired_*` 是 CPU 公開表的配對重抽欄名。`claim_status.simulation=True` 是判決單元測例，與曝光資料測量分開。

`calibrate.py [PATH]` 只開 S1–S3 正常側 864 個 NPZ。每 T 的 `input_manifest_sha256` 對排序後的 `(batch,key,input_sha256,npz_sha256)` 串列以 UTF-8 緊密 JSON 取 SHA-256。`calibrate.load(path)` 不存在即拋出檔案例外。測試、無適用門檻或非新 S 時 `detect.predict` 傳 `None`；正式 S 缺格記在 checks，缺格不產生 cal95 數值。預測和評分使用同一校準檔。

正式批全數封存、公告之後，逐批由新 CPU 程序執行：

```sh
"$PY" evaluate.py "$ROOT/$BATCH" "$BATCH" "$EXPECTED_SEAL_SHA" --workers 8
"$PY" stats.py "$ROOT"                     # 新建 ROOT/summary
```

若校準檔不在預設位置，評分亦須帶 `--calibration PATH`。`stats.py ROOT [DEST]` 在只有 SMOKE 時可單獨驗流程。`evaluate` 拒絕覆寫 checks，先核對三份預測的逐位元組內容才讀 truth；單程序與平行共用清單順序。SMOKE 的截尾側以空真值計入正常分母，無投影。封存失敗保留 `INCOMPLETE`，完整批可各自統計。

## 讀表

- 主鍵為批、來源、方向、臂、α、政策，逐條另加 key。`mask_id` 於同一條內使用。`parent_id` 以同條、方向、臂、α 從 0 編號，政策只引用原編號。`support` 列出同一點同時過檻的確切組合；`nearby` 已限於同段有 L 中峰的中心。`rank` 從 1 開始。`NA` 指不適用。診斷臂保留原峰、四候選；補查另加 D000 提早與延後 16，先移後平滑、端點複製。
- A 的 raw 遮罩只計一次：`A_peak`（ORIG）和 `peak`（A3P，LGM_0）共用所有區間欄位。A 的其他政策已使用 V3。`projected_A`、`projected_LGM_0` 是投影到同一注入位置的峰。真事件表用寬格式，`related`、`marked_*` 是母段 ID，`-` 為空。`bits` 是 L/G/M₀ 權 4/2/1；`cover_cell_*`、`peak_cell_*` 的 0/1/2/3 表示皆無、僅當前、僅參照、皆有。`same_LGM` 以當列標點器減三路峰。`A3P` 風險完全相等，`A3P_risk_tie=1`；嚴格降 FP 測試不會因持平通過。
- `widths` 分 `all`、`one`、`two60`、`long`、`width`、`shared`（有同段競爭的事件）；只有 `width` 用非零確切寬度。各組分別建圖，兩側區間各自互斥且依序，任何兩條邊不可交叉，故依序取首個可用鄰點為最大配對；測試另以 SciPy 一般圖演算法交叉驗。候選邊取四個唯一輸出點的聯集。`K_pick` 和 `P` 僅解釋三路候選，`K_any` 適用同段所有標點器。CLOSE 在 widths 保留逐條以重建近距離子集；不跨子集相加。
- `multi_segments` 是圈多事件的段數、`shared_events` 是相關事件數、`split_events` 是多段重複覆蓋的事件數，`separated` 要求多件各恰一段且不共段，`missed_all` 是有事件但全漏。CLOSE 正常側 gap 為空，整體、近距離各計一次。Q2 的 `platform_v` 依生成公式。`blocks` 依 block 保留各條或成對診斷，不把它們當獨立來源。
- `contrasts` 原分為比例，所有差與區間為百分點。`delta_` 臂為同向融合差，Bi 對 F 即直接交互差。先合計來源的三檔計數再取最佳，兩種計數各自挑檔。`cal95` 僅固定檔。S 配對重抽按 seed、source、T、pair 排序產生共用索引，每次重選三檔。`primary` 只標記原樣雙向 AB3P 對雙向 ORIG 的作者 F1-max。R_NEW 無合格清單，跨域主張證據不足。共享背景的數值判決僅適用該壓力測試。
- `resources` 的 `full_*` 為原圖、`v3_*` 為第二視圖，時間相加為編碼工作量；`elapsed_seconds` 才是實際預測牆鐘。補查 checks 的 `peak_process_KiB` 為當時本程序及已結束子程序的最大單程序高水位，非全機或程序池加總。
