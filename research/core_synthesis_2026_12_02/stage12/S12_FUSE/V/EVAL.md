# Part V｜獨立 CPU 評估（Review 4，Review 6 修正窗均值）

**2026-12-18 已完成一次性開標，見 [RESULTS.md](RESULTS.md)。** Review 6 `eval_part_v.py` SHA-256：`0cab3bf7c7486e1fe226c14551fef6ede07d02cd94ffe3c9b05a76ad4a5aedb0`。正式輸出 manifest `state.json` 及 `summary.json` 的 `version` 均記錄實際評估程式 SHA-256。無標籤比對見 [EVAL_FIX_REVIEW6.md](EVAL_FIX_REVIEW6.md)，可用 `python3 -B tables.py --check` 唯讀核對。以下保留開標前流程供追溯；metadata 已還原，依賴 hold 的 dry-run 已不適用，勿重跑開標。

在 kuo 的 `stage12/S12_X/` 執行。先同步這三檔與 `stage12/reviews/pr123_v_fix240.csv`。預設 run 目錄相對於程式為 `out/full`。以下兩行檢查都不取 benchmark 的 `label`：

```bash
source env.sh
export CUDA_VISIBLE_DEVICES=""
"$py" ../S12_FUSE/V/test_eval_part_v.py
"$py" ../S12_FUSE/V/eval_part_v.py --dry-run
```

Dry-run 可與計分並行；核對全部 450 個 store B0、已發布 sidecar 的 NPZ、x 與分支 SHA，容許未發布的尾端。`evaluation_metadata.csv` 不在時只有 dry-run 會核對 `.HOLD_REVIEW4`。進度中的 SHA 只代表當次已驗集合。

**開標籤的條件**：先確認原 runner 已因缺 metadata 停止，manifest 為 scoring complete、450、labels_loaded=false、not_started。由主模型決定何時還原原檔、何時正式執行 `"$py" ../S12_FUSE/V/eval_part_v.py`。勿重啟 runner。正式模式持有既有 run.lock 的排他鎖，以唯讀方式開鎖檔；拒絕與 runner 或另一評估並行。鎖定原 run_identity（含資料名單、權重及來源指紋），重驗 450/450、217 組、390,812 窗及每系統總 K=4,131。

## 狀態與追溯

- 所有產物在 `out/full/eval_review4/`。`scores_sha256` 為所有 NPZ SHA-256 小寫十六進位字串排序後以 LF 連接（無尾 LF），再取 SHA-256。`cost.csv` 保留 ID 對應。`version` 為評估程式 SHA-256。
- `first_open.json` 在首次進入標籤路徑前以排他建立並同步磁碟，保守地將此刻起視為已開啟。`state.json` 分開記 `labels_ever_opened`、`phase` 及進度。每條只取一次測試標籤，七系統共用。
- 中斷預設拒絕。需明確加 `--resume-reason "原因"`，以原分數集合從頭重讀重建；`resumes.jsonl` 追加時間、原因、版本與上次進度。完成後先驗產物 SHA，再驗分數，唯讀退出；檔案缺漏或不符即停。

## 讀表

- `summary.json`：先檢查 `review_required`、`eventful_mismatches`、`part_L.match`（14,892／14,945）。complete 表示輸出已封存；有異常需先釐清。覆蓋率不改變主分母。樣本僅稱「未參與候選選法的驗證」。
- `series.csv`、`systems.csv`：每序列每系統的絕對起點（順位順序）、預算、完全正常窗、缺值窗、回退原因與負擔。逐窗以 float64 直接平均，僅缺值數使用累計；完全同分取早，不設容差。兩種池化都排除含非有限值的窗，不縮小 K。未填滿時保留實選、召回不可用。融合任一校準失效則回退 B0；單支 W6 依 runner 改用原值。各自前綴有限值 p99，測試段有限正常點嚴格大於門檻才計入；連續點算一段。無門檻仍含在 series 分母，負擔留空，零段時平均段長留空。B0、B0_max 及融合分支為全段擬合、自參照；前綴門檻只是離線負擔診斷。
- `estimates.csv`：每系統及每配對的有效數、排除 ID 與原因。無事件只計負擔與成本。官方 `evaluate_one` 取測試段 `whole_series` 的 AUC-PR（AP）及 VUS-PR；錯誤與非有限指標另見 series。配對一律 left − right，先同 ID 作差、組內平均、再組等權；來源組 bootstrap 10,000 次、seed 202712161000、百分位 95% CI。次要 − 主融合為正表示次要較高。多重比較均未調整。
- 唯一主要讀數為 B0+W6_mean − B0 的 1% 事件召回。下界 > 0 為 V_GAIN，上界 < 0 為 V_LOSS，其餘 V_NO_GAIN（不表示相當）；主要名單不完整則 UNAVAILABLE。V_NO_GAIN 且 AP 或 VUS-PR 名單完整、配對下界 > 0 時另標「排序收益、召回未定」。若僅勝 B0，須對照 B0_max、兩個替代讀出與成本解釋，不改選主方法。
- `events.csv`：測試相對半開區間、同格可覆蓋性、各系統命中、主融合四類與融合才中。`retention.csv` 為兩支獨有命中保留表；`sources.csv` 為救回／流失來源占比。
- `cost.csv`：共享前向的每千點編碼窗數、各階段與整體 GPU 作業實測經過秒數、CUDA 配置峰值與程序 RSS 峰值。秒數沿用 runner 計時，包含 CPU 工作，非純 GPU kernel 時間；彙總依全體點數、秒數總和及最大峰值。
