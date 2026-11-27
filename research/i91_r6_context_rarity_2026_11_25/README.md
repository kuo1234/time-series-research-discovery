# Issue #91 — R6 第 1 步：管線情境下的正常分數分布診斷

- Issue：[#91](https://github.com/kuo1234/time-series-research-discovery/issues/91)（RESEARCH_BACKLOG）。Owner 於 2026-11-25 在對話中選定 R6 低成本診斷，交付到新分支與 Draft PR。
- 範圍：§7.1 數字重現與定義補齊，以及 §7.3 第 1 步。0 encode、0 label，只讀 Round 5 的 66 個正常分數檔。
- 不是 Round 6；不修改 #87/#89/#90、main 或任何 sealed artifact。

| 檔案 | 內容 |
|---|---|
| `PROTOCOL.md` | 封存協議（commit `5024abe`，推送於任何新統計量之前） |
| `prior_cell76_replay.py` | §7.1 原計算的逐字重播 |
| `result/R6_STEP1_RESULT.md` | 結果報告（zh-TW） |
| `result/r6_step1_diag.py` | 依協議執行的診斷腳本 |
| `result/r6_step1_posthoc.py` | post-hoc 穩健性檢查（不影響標籤） |
| `result/*.csv`、`result/r6_step1_summary.json`、`result/r6_step1_fig.png` | 輸出 |

重現方式（Round 5 目錄取自 PR #90 分支 `ddcb0b8` 的 `research/cross_paradigm_discovery_2026_11_23/experiments/track_b_scale_view_plugin_2026_11_24/`）：

```
python prior_cell76_replay.py <round5_dir>/
python result/r6_step1_diag.py <round5_dir>/ <out>/
python result/r6_step1_posthoc.py <round5_dir>/ <out>/
```
