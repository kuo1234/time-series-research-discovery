# research/paper — Paper-P0 論文證據地圖（Issue #58）

Docs only：0 GPU、0 encode、0 下載、0 標籤存取、0 調參。引用基準：main **d75623c**；PR #55 E-LAYER head **0997d52**；PR #57 E-HYB head **75afb72**。

| 檔案 | 內容 |
|---|---|
| [EVIDENCE_MAP.md](EVIDENCE_MAP.md) | D1：逐研究的假說／改動／封存 commit／資料與讀取狀態／指標／結果／狀態／來源 |
| [CLAIM_EVIDENCE_GAPS.md](CLAIM_EVIDENCE_GAPS.md) | D2：可主張／不可主張／需要什麼；Issue 指定的七個缺口 G-a～G-g |
| [TRADEOFF_AND_BASELINES.md](TRADEOFF_AND_BASELINES.md) | D3：各 family 的配對比較（OEWK／k1／k3 vs M0，DIFF／MP／POLY），大贏／小輸，競爭解釋與反例，先例 |
| [THESIS_OUTLINE_AND_POSITIONING.md](THESIS_OUTLINE_AND_POSITIONING.md) | D4：敘事 A（OEWK，預設）vs B（視覺 vs 數值適用性）；題目、RQ、章節、證據、風險 |
| [REVIEW_DECISION.md](REVIEW_DECISION.md) | D5：反方審查（9 項推論風險）、判定 `REFRAME → GO_WITH_SCOPED_CLAIMS`、單一補強實驗設計（未授權） |
| `appendix/` | 三條證據線的逐列表（O1 54、MM_E 26、Stage2 23 列）、筆記、OEWK 跨 family 表、P3 arm 表、先例定位 |

數字來源分級：正文只引用已提交統計量；`appendix/*.csv` 中 `provenance = RECOMPUTED` 的列是以已提交逐序列 CSV 唯讀重算的描述值，不是封存結果。先例定位以 web 檢索完成，部分項目標 `NOT_VERIFIED`。
