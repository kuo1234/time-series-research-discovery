# research/paper — Paper-P0 論文證據地圖（Issue #58）

> **現況（2026-11-04）：** Reviewer 正式驗收（PR #59 review 5762959811）：`PAPER_EVIDENCE_MAP_REVIEW_ACCEPTED_WITH_CORRECTIONS / THESIS_DRAFT_GO / E_OEWK_SRC_NOT_READY_TO_SEAL`。本版完成 docs-only 修正 R1–R3 與 §1／§3 的術語、敘事修正，逐項對照與自審清單見 [CORRECTIONS_R1_R3.md](CORRECTIONS_R1_R3.md)。D5 §3.2 的 E-OEWK-SRC 已降級為**未成熟的條件性候選**，不批准封存或執行。

Docs only：0 GPU、0 encode、0 下載、0 標籤存取、0 調參。引用基準：main **d75623c**；PR #55 E-LAYER head **0997d52**；PR #57 E-HYB head **75afb72**。

| 檔案 | 內容 |
|---|---|
| [EVIDENCE_MAP.md](EVIDENCE_MAP.md) | D1：逐研究的假說／改動／封存 commit／資料與讀取狀態／指標／結果／狀態／來源 |
| [CLAIM_EVIDENCE_GAPS.md](CLAIM_EVIDENCE_GAPS.md) | D2：可主張／不可主張／需要什麼；Issue 指定的七個缺口 G-a～G-g |
| [TRADEOFF_AND_BASELINES.md](TRADEOFF_AND_BASELINES.md) | D3：各 family 的配對比較（OEWK／k1／k3 vs M0，DIFF／MP／POLY），大贏／小輸，競爭解釋與反例，先例 |
| [THESIS_OUTLINE_AND_POSITIONING.md](THESIS_OUTLINE_AND_POSITIONING.md) | D4：敘事 A（OEWK，預設）vs B（視覺 vs 數值適用性）；題目、RQ、章節、證據、風險 |
| [REVIEW_DECISION.md](REVIEW_DECISION.md) | D5：反方審查（9 項推論風險）、判定 `REFRAME → GO_WITH_SCOPED_CLAIMS`、E-OEWK-SRC（R2 後降級為未成熟候選；原設計保留在 `<details>`） |
| [CORRECTIONS_R1_R3.md](CORRECTIONS_R1_R3.md) | Reviewer 5762959811 的 R1–R3 與 §1／§3 修正：逐項位置、原文、新文、自審清單、我不同意或保留的地方 |
| `appendix/` | 三條證據線的逐列表（O1 54、MM_E 26、Stage2 23 列）、筆記、OEWK 跨 family 表、P3 arm 表、先例定位 |

數字來源分級：正文只引用已提交統計量；`appendix/*.csv` 中 `provenance = RECOMPUTED` 的列是以已提交逐序列 CSV 唯讀重算的描述值，不是封存結果。先例定位以 web 檢索完成，部分項目標 `NOT_VERIFIED`。

## 附錄的釐清事項
- `appendix/prior_art_positioning.md` §1 第 12 列「我們的 A3（已讀 8 條）」指的是 Stage 2（i42／i44）使用的 8 條 A3 點異常序列；A3 全集為 100 條（全部已讀）。
- `appendix/evidence_notes_O1.md` 開頭的事故揭露（誤寫 `tree_main.txt`）已在當時經核准移至垃圾桶；本 PR 不含該檔。
- 子代理筆記中的 `RECOMPUTED` 數字未經 Reviewer 審查；D1–D5 正文只在明確標示時引用。

- 2026-11-04 勘誤 E-a／E-b（列讀出名稱、encoder 取層）的交叉引用見 [CORRECTIONS_Ea_Eb.md](CORRECTIONS_Ea_Eb.md)；主要判定與數字不變。

## 2026-11-10 附加：原論文 11 組三軌綜整

- Reviewer 第十四輪（PR #70 comment 6759117088）`RESEARCH_SYNTHESIS_NEXT`。
- [PAPER11_THREE_TRACKS_SYNTHESIS.md](PAPER11_THREE_TRACKS_SYNTHESIS.md)：Centering／Memory／Scale 三輪的 protocol／commit／hash／主結果／負面／異質性／因果限制／先例總表；增量基準分層；兩個可被反例推翻的候選問題（未授權）；主線選項交 Owner。docs-only。
- `appendix/paper11_three_tracks_descriptive.csv`：由 `p11sc_per_series_arm.csv`（@`0b052e0`）唯讀重算的描述表（`RECOMPUTED`，非封存統計量）。
- EVIDENCE_MAP 附加 §6（第 15–17 列）。
