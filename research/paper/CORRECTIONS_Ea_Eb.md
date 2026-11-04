# CORRECTIONS_Ea_Eb — 論文證據地圖的勘誤交叉引用（2026-11-04）

> 只附加。依 Issue #60 Reviewer comment 6627817022（`ERRATA_DOCS_GO`）。完整勘誤見 `research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。D1–D5 的主要判定與數字都不變。

| 位置 | 原敘述 | 處置 |
|---|---|---|
| D1 第 8 列（E-CTX-0 v1） | E1 `CONTEXT_EFFECT_OBSERVED`、E2 `NO_HARMFUL_SPILLOVER_DETECTED` | 不變。若引用 E-CTX 的「融合時間分數」描述（遠場 Δt、argmax 比例），必須註明那是**下四分位數單窗讀出**，不是上游 ViT4TS 的讀出（E-a） |
| D1 第 9–10 列（E-LAYER） | B6 − A0 的數字與 `STAGE_B_HARM` | 不變。解讀「B6 較淺、較局部」時須加註：A0 經 `ln_post`、B6 未經過，深度與正規化混在一起（E-b） |
| `appendix/evidence_rows_O1.csv` O1-43 | 「0.25 row-quantile」用語 | 以本檔為準：上游讀出是每欄最高 60 個 row 的平均；E-CTX 的時間分數是下四分位數（CSV 不改） |
| `appendix/evidence_notes_MM_E.md` 第 65 行（E-CTX 不可主張清單）、C6 第 184 行 | 已列「融合時間分數遠端位移、mid-layer 較局部」為不可主張 | 方向一致；E-a／E-b 提供了更具體的理由 |
| D2 G-d、D4 第 7 章 | E-CTX「context 效應存在但無害」 | 不變；第 7 章不得把 E-CTX 的時間分數描述寫成 ViT4TS 定位弱的證據 |
| 方法與背景章節 | 「ViT4TS 使用 penultimate feature map」 | 改寫為「最後一個 block 經 `ln_post` 的未投影 patch token（D = 896）」，並註明論文用語不同（E-b） |
