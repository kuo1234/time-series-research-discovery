# 審查入口：Stage 7 P2／P3／P4 正式結果與 EDB 判定（2026-12-14）

分支 `research/core-synthesis-2026-12-02`。路徑都相對於 `research/core_synthesis_2026_12_02/stage7/`。

## 已定案的結果
586 條序列，各組等權，組級 bootstrap，已曝光 DEV 上的巢狀外折估計。

| 階段 | 主要比較 | Δ VUS-PR [95% CI] | 判定 |
|---|---|---|---|
| P2 | P2 − P1 | +.007 [−.018, +.031]；UCR −.053 | `READOUT_NO_GAIN` |
| P3-RANK | − P2 | −.008 [−.022, +.006] | `P3_NO_GAIN` |
| P3-PATH | − P2 | +.014 [+.000, +.028]；Holm 調整後 p .090 | `P3_NO_GAIN` |
| P4-ROUTE | − P2 | **+.040 [+.026, +.056]** | `P4_EFFECTIVE` |

- P4 的次要比較：
  - − SERIES：+.034 [+.017, +.050]；
  - − LEN：+.023 [−.001, +.048]；
  - − B0：+.048，但拿掉 OPPORTUNITY 後是 +.017（不顯著）；
  - 同一個模型在推論時改用序列平均權重：全體 −.068，但 UCR 上 +.054，表示逐欄路由在 UCR 上有害。
- **EDB：BLOCKED。** P4-ROUTE 只差條件 (c)：UCR − B0 的 CI 下界 −.054，門檻是 > −.05。
- 決策總表：`agents/S7_RUN/S7_DECISION_P2_P3_P4.md`，由 `agents/S7_DECIDE/decide.py` 依預登記重算。

## 檔案
- 預登記：`PREREG_S7_P2.md`、`PREREG_S7_P3.md`、`PREREG_S7_P4.md`（v1 + A1–A6）、`PREREG_S7_EDB.md`（A8、A9）
- 結果：`agents/S7_RUN/phase{2,3,4}_formal/`
- 日誌：`STAGE7_LOG.md` 12-14 各節
- 結果前審查：`agents/S7_AUDIT/P2_PRE_RESULT_AUDIT.md`、`agents/S7_AUDIT/P3_P4_PRE_RESULT_AUDIT.md`
- 主要 commit：P2 結果 `7bf66ba`；P4 結果 `048575f`；P3 與 EDB `90f61a9`

## 請審查
1. **P4-ROUTE 的增益是否可信**
   - ROUTE 與 SERIES 是否只差「逐欄」與「整序列」（A3、A6 已修正兩處）；
   - 閘門是否間接接觸到標籤資訊。
2. **P2 的評估由平行影子完成**（`agents/S7_P2/p2_shadow*.py`）：是否與原流程等價。
3. **多重比較的揭露**：P2、P3（Holm）、P4、PT、A5 各自為獨立的比較家族，揭露是否足夠。
4. **下一步怎麼誠實地確認 P4-ROUTE**：EDB 已經擋下，判定不能事後放寬。要用哪些沒用過的資料、什麼設計？UCR 上的問題要不要先處理？

## 已知限制
- P2 的閘門不含 P5 EGR 的 novelty8。
- PT 的多通道規則在這批資料上沒有觸發。
- 數值重試被繞過，但沒有發生數值失敗。

## 尚未完成（不在本次審查範圍）
- PT 臂（P4-A2）：約 12-15 00:30
- MSAD 與 OE 對照（P4-A5）：約 03:30。P4-ROUTE 能不能主張勝過模型選擇或簡單平均，要看這項結果
- ALIGN：約 12-16
