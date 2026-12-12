# V1′ Pilot 結果

## 結論摘要

- 【事實】第一次 Smoke `s2p-20261204-smoke-001` 完成 54 forwards，但 worker 寫入 JSON result manifest 時因 NumPy ndarray 序列化失敗，結案為 `failed`；帳列保守 GPU-device-hours 0.25。
- 【事實】依明確授權完成最小 worker 序列化修正及 bundle 重建後，第二次 Smoke `s2p-20261204-smoke-002` 成功，54 forwards 並有成功 receipt。修正與 Smoke phase cap 調整記於 `PILOT_DEVIATIONS.md`。
- 【事實】Block M 七臂全數完成，共 2,139 forwards；Block D 的 `D_KB`、`D_INTERP` 各完成 676 forwards，共 1,352 forwards。
- 【事實】M 三項預註冊判準全數通過，總判定為「路徑成立」。
- 【事實】D 兩臂最終均為 `NOT_DEMONSTRATED`；沒有臂進入 `PENDING_CONDITIONAL_SHAM`，因此無 sham trigger、未執行 sham，sham forwards 為 0。
- 【推論】在本 pilot 的凍結分析與判準下，M 支持 token 路徑、分數傳導及空間特異性；D 未證明遮罩路由帶來預註冊的 WS weak-local-AP 正增量。以上不外推為更廣泛的有效性結論。

## Block M

分析涵蓋六個 base，bootstrap 10,000 次、seed `20261204`。主臂 `KB_ALL` 三項 gate：

| 判準 | 估計值 | 95% CI | 判定 |
|---|---:|---:|---|
| token 路徑：ρ_KB_ALL | 0.7177 | [0.7009, 0.7360] | 通過；6/6 base 為正 |
| 分數傳導：R_KB_ALL（LMP，ref=c） | 0.8603 | [0.8463, 0.8742] | 通過；6 個可評估 base |
| 空間特異：ρ_KB_ALL − ρ_DISP（137 個可放置 view） | 0.9567 | [0.8998, 1.0315] | 通過；6/6 base 為正 |

KB_ALL 分數傳導的配對量 `Q_pair_raw` 為 0.006596（95% CI [0.005779, 0.007482]）；除以 BASE N0-IQR 後為 0.8822（[0.7115, 1.0519]）。敏感度分析 ref=c̃_FINAL 的 R 為 0.8616（[0.8479, 0.8752]）。

其他 M 臂摘要（ρ 與 R 均為六個 base 的 bootstrap 摘要；R 為 LMP、ref=c，僅描述，不替代主判準）：

| 臂 | ρ（95% CI） | R（95% CI） |
|---|---|---|
| KB_ALL | 0.7177 [0.7009, 0.7360] | 0.8603 [0.8463, 0.8742] |
| KB_CLSOPEN | 0.6976 [0.6818, 0.7151] | 0.8305 [0.8138, 0.8499] |
| KB_EARLY | 0.3386 [0.3069, 0.3629] | 0.5642 [0.5461, 0.5812] |
| KB_LATE | 0.2495 [0.2427, 0.2563] | 0.4328 [0.4069, 0.4637] |
| DISP | −0.0678 [−0.1198, −0.0325] | 0.2645 [0.2289, 0.3054] |
| ID3 | 0.0034 [−0.0144, 0.0244] | 0.3685 [0.3260, 0.4183] |

【事實】`INTERP` 依 prereg 僅報修補誤差描述表，不計算 ρ、R 或 paired Q；O\K、ref=c̃_FINAL、欄距分層與其餘次要量均保存在分析輸出中。

## Block D

主要 endpoint 為 WS weak local AP；按凍結的單側 base-bootstrap Holm step-down（10,000 次，seed `20261204`）：

| 臂 | 點差（相對 D_VIEWEX） | 單側 bootstrap p | CI | Holm 結果 |
|---|---:|---:|---|---|
| D_INTERP（rank 1） | −0.005443 | 0.9056 | [−0.013563, 0.001872] | 未通過（α=.025） |
| D_KB（rank 2） | −0.058387 | 1.0000 | [−0.095292, −0.026686] | rank 1 未拒絕後停止；未通過 |

【事實】兩臂都沒有 safety failure。D_INTERP 的 90% CI 落在 ±0.02 等效界內；D_KB 不符合該等效界。等效判定不改變主要 Holm 判決。

次要 safety 對比摘要（相對 D_VIEWEX，點差及 95% CI；完整指標及各組別列見 `D_decision_v1p/paired_deltas.csv`）：

| 臂 | S strong coverage | S inner-64 coverage | W point FAR |
|---|---|---|---|
| D_KB | +0.00174 [−0.00825, +0.01128] | −0.00868 [−0.03646, +0.01042] | +0.00006 [−0.00070, +0.00088] |
| D_INTERP | +0.01020 [−0.00239, +0.02452] | +0.00347 [−0.01302, +0.02344] | −0.00023 [−0.00070, 0] |

## 用量與執行帳

| 項目 | used / reserved | cap |
|---|---:|---:|
| Stage 2 forwards（含歷史） | 3,781 | 9,520 |
| exploration forwards | 3,781 | 7,000 |
| Smoke | 108 | 108 |
| M | 2,139 | 2,450 |
| D_main | 1,352 | 1,400 |
| D_sham | 0 | 1,400 |
| GPU-device-hours used-or-reserved | 0.444972655 | 4.0 |

【事實】3,781 = 歷史 182 + 失敗 Smoke 54 + 成功 Smoke 54 + M 2,139 + D_main 1,352。Canonical ledger 共 23 筆事件、11 筆 reservation／11 筆 terminal result、0 筆未結 reservation。GPU-device-hours 包含第一次失敗 Smoke 的保守 0.25 小時預留額，不代表該批實測 GPU 耗時。Smoke cap 由 60 調至 108 的理由與授權見偏差紀錄。

本機 canonical mirror 已與遠端同步：`ledger/canonical_stage2.jsonl`，SHA-256 `250a58e5cb99fbb760f011a1a51201ffb2b5279c0f313df8ce2af48c6375447c`。

## 可稽核輸出

- M：`pilot_results/M_analysis_v1p/`（`analysis_manifest.json` 綁定各輸出 SHA）。
- D scorer：`pilot_results/D_score_v1p/`，含條件分數、threshold、mask diagnostics、matched-FP summaries/targets 及 score hashes。
- D 判決：`pilot_results/D_decision_v1p/`，含 `decision.json`、`decision_manifest.json`、`holm_primary.csv`、`paired_deltas.csv`。沒有 `sham_trigger.json`，因 trigger 臂為空。
- D 兩臂原始 worker result manifest 與 score archives：`pilot_results/repair_cache/D_KB/`、`pilot_results/repair_cache/D_INTERP/`；manifest SHA 分別為 `d238b7b0d6971e347276a5d8f6aa1a8117e1705d2e546b0520d98dd7cfaf77be`、`75c3ee3bc6c85162b4efabfc2374429306d0bc6f1bd3900ffe2d0b91b5fc8c50`。
- M 分析器的最小 FINAL/N0 鍵驗證修正已記錄於 `PILOT_DEVIATIONS.md`，單元測試 8/8 通過；未改判準、門檻或已完成 GPU 批次。D scorer/decider 維持原執行 bundle provenance，副本保存在 `pilot_results/FREEZE_BUNDLE_V1P_D_RUN.json`。
