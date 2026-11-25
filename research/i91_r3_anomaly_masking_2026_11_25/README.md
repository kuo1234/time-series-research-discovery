# Issue #91 — R3：全序列 min–max 造成的異常遮蔽（合成配對實驗）

- Issue：[#91](https://github.com/kuo1234/time-series-research-discovery/issues/91)（RESEARCH_BACKLOG §4）。Owner 於 2026-11-25 在對話中同意執行，完成後與 R6（PR #92）一起 review。
- 不是 Round 6；不修改 #87/#89/#90/#92、main 或任何 sealed artifact。0 訓練，只用合成資料。

| 檔案 | 內容 |
|---|---|
| `PROTOCOL.md`、`SEAL_NOTES.md` | 封存協議（`39e8cd6`），smoke gates 紀錄 |
| `AMENDMENT_A1.md`、`AMENDMENT_A1_SHA256.txt` | Stage 2 改在 kuo GB10（`7201fd3`，推送於 Stage 1 指標之前） |
| `code/` | `r3_common.py`（fixture）、`r3_run.py`（render、encode、評分）、`r3_metrics.py`（指標與判定） |
| `result/R3_RESULT.md` | 結果報告（zh-TW） |
| `result/*.csv`、`result/labels_stage*.json`、`result/run_summary_*.json`、`result/r3_masking_fig.png` | 輸出 |
| `result/stage{1,2}_scores_npz.tar.gz` | 每個 base 的 stitched 分數與事件 meta |

重現：上游 VLM4TS @`0be0fc5` 的 `src/`；權重 `vit_b_16_plus_240-laion400m_e31-8fb26589.pt`（open_clip v0.2-weights release）。

```
python code/r3_run.py 1 <VLM4TS/src> <weights.pt> <root>/stage1      # R3_DEVICE=cuda for GPU (A1)
python code/r3_metrics.py 1 <root>
python code/r3_run.py 2 <VLM4TS/src> <weights.pt> <root>/stage2
python code/r3_metrics.py 2 <root>
```
