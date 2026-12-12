# Stage 2 計算用量彙總（主模型維護）

更新：2026-12-04（Stage 2 結束）。權威紀錄：`canonical_stage2.jsonl`（遠端 `~/core2612/S2_LEDGER/` 鏡像），查詢 `python3 ledger_status.py`。

| 項目 | forward | 備註 |
|---|---:|---|
| 歷史（S2C parity／fork 測試） | 182 | Round 1 |
| Pilot smoke | 108 | 第一次 54 因結果檔序列化失敗，照算 |
| Pilot Block M | 2,139 | 7 臂 |
| Pilot Block D 主臂 | 1,352 | D_KB、D_INTERP 各 676 |
| Pilot Block D sham | 0 | 未觸發 |
| CONF2 確認 | 5,103 | 9 base × 567 |
| **合計** | **8,884** | 上限 9,520；剩 636 |

GPU-device-hours：0.452／4（含失敗 smoke 的保守 0.25 預留；CONF2 實際 encode GPU 時間 25.9 秒）。0 訓練；CONFIRM 未使用。
