# Issue #86：全研究證據盤點與新突破點探索（獨立 Draft PR，不合併）

> **Issue #88 Reviewer status: `ACCEPT_WITH_REVISIONS`.** The evidence map, research inventory, EVAL-ART-0, and EXT-JOIN-0 remain reviewable research assets with the claim limits recorded below. This is not a thesis or venue acceptance, does not close method research, and does not authorize new experiments. [Draft PR #87](https://github.com/kuo1234/time-series-research-discovery/pull/87) · [Issue #88](https://github.com/kuo1234/time-series-research-discovery/issues/88)

## Issue #88 reviewer follow-up

The original summary and sealed results are retained as history. Start with the additive review package:

- [Reviewer errata and claim corrections](REVIEWER_ERRATA_AND_CLAIMS.md)
- [Evidence validation method and results](EVIDENCE_VALIDATION.md)
- [Prior-art boundary](NOVELTY_BOUNDARY.md)
- [Analysis-thesis outline draft](THESIS_OUTLINE_DRAFT.md)
- [Open research questions](OPEN_RESEARCH_QUESTIONS.md)

**決策**：重新定義研究問題，不轉向原生 TSAD 方法，也不再改造 ViT4TS。以「ViT4TS＋有出處的記憶協定修復（OEWK）」為對象寫分析型論文，主軸為 (A) OEWK 的範圍化改進與 (C2) 評估條件分解；表徵是否必要只用一組輕量的配對簡單替代（C1-min）收尾。沒有候選能支撐方法型論文。詳見 `report/D_RESEARCH_DECISION.md`。

## 本輪新增的三項證據

| 項目 | 性質 | 主要結果 |
|---|---|---|
| **EVAL-ART-0**（`evalart/`；封存 `774bae6` → 結果 `f4557ee`；kuo job `8b070b1f`） | 已曝光 DEV、事前封存、只重評既有分數臂 | NAB 的「長事件」是 labeler 寬窗（55 個中 48 個長度等於 `int(0.1·T/n)`）。在 20 條 clean NAB 序列的單一 ±8 核心上：INC 對局部原始值 kNN 的窗口 VUS 優勢 +0.163 不再可辨識（−0.007 [−0.079, +0.054]）；A240_RAW 的 VUS 追平消失（+0.209，但與區塊解析度不可分）；INC 對 DIFF／Chronos 的優勢仍在；**OEWK 對 ViT4TS 的 NAB 增益也縮水**（VUS +0.139 → +0.057）。事前標籤 `INCONCLUSIVE`（結構上幾乎必然）。必讀勘誤 `evalart/EA_RESULT_ERRATUM_1.md` |
| **EXT-JOIN-0**（`extjoin/`） | 零運算：join 已發表的逐序列 VUS-PR；評估器口徑已核對 | TSB-AD-U 同序列上，ViT4TS FIXED（M0 記憶）高於 MMPAD（X +0.079、Z +0.069）與零樣本 TSFM，低於專有 CHARM_ZS 與使用乾淨前綴的 Syntropic／CHARM_kNN |
| **反方審查**（`report/appendix/red_team_review.md`） | 子代理，唯讀 | ACCEPT_WITH_CHANGES；撤回原「表徵歸因為主」排序，所有要求已採納（`report/C_ADVERSARIAL_REVIEW.md`） |

## 讀檔順序

1. `report/D_RESEARCH_DECISION.md`：決策、門檻聲明、研究排序（R1、R2、C1-min）、停止清單、流程規則、需要 owner 決定的事項。
2. `report/A_EVIDENCE_MAP.md`：可回溯的證據地圖（153 列全表在 `report/appendix/evidence_all.csv`）。
3. `report/B_PROBLEM_DISCOVERY.md`：從失效情境出發的問題探索與先例碰撞。
4. `report/C_ADVERSARIAL_REVIEW.md`：反方攻擊與逐項回應。
5. `evalart/`、`extjoin/`：本輪的兩項檢查（協定、程式、原始輸出、勘誤）。
6. `report/appendix/`：早期／晚期鑑識報告與證據表、假說覆蓋表、先例矩陣（86 列）與外部錨點、獨立探索備忘、反方審查全文。

## 方法與限制

- 四條子代理線（早期鑑識、晚期鑑識、2024–2026 先例、問題導向探索）＋一條反方審查；所有子代理都是唯讀，且都聲明了讀取範圍的限制（各報告 §0／§7）。主要結論由我回到原始檔案核對；凡二手或未驗證者已標示。
- 本輪所有新結果都在已曝光資料上，只能證偽、不能確認。0 CLIP 前向、0 GPU、0 訓練、不讀 HOLD、不開新來源標籤；沒有改動 `main` 或任何既有封存檔。
- 本輪的反方審查與鑑識由同一 agent 家族執行，不能替代人工外部審查。
