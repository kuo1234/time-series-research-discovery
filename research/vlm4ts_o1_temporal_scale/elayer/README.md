# E-LAYER — mid-layer token readout in unchanged ViT4TS（Issue #54，PR #55）

## 現況與歸檔紀錄（2026-11-04）

- **Reviewer 判定（PR #55 review 5756080754，HEAD 1bc1a6c）：** `E_LAYER_TECHNICAL_ACCEPT / B6_NO_GO / RESEARCH_CONTINUE_DIFFERENT_MECHANISM / ARCHIVAL_READY_AFTER_DOC_TIDY`。
- **文件補件：** `20140e4`、`0997d52`（§4 的三項：PR／Issue 標題與摘要更新；`resultsB/E_LAYER_B_APPENDIX.md`＋機台彙總 CSV＋cluster 敏感度 JSON；`runB/E_LAYER_B_STATUS.md` 歷史索引註記）。分數、規則與判定都沒有改。
- **補件複審：** Reviewer 在 PR #59 review 5762959811 §4 要求「先對最小補件複審再合併」。這一步由 agent 依 owner 指示完成（PR #55 上的 audit comment），**不是 Reviewer 的複審**。複核內容：
  - `1bc1a6c..0997d52` 只新增 3 個附錄檔並在 STATUS 檔加 2 行；所有 `SHA256SUMS*` 檢查 OK。
  - 由 `resultsB/elayer_B_per_series.csv` 獨立重算：44 條、B6−A0 −0.0501、11/44 正向；27 clusters（SMD 23 台，17 台各 2 條）；channel-weighted −0.0501 [−0.0884, −0.0131]、cluster-equal −0.0507 [−0.0947, −0.0122]（10,000 次、seed 不同，與附錄的 [−0.0890, −0.0132]／[−0.0950, −0.0118] 在 bootstrap 誤差內一致）；B6 優於 A0 的 SMD 機台 5/23；來源均值 SMD −0.0517、NAB-KC −0.0507、Stock −0.0154。
- **合併：** owner 指示（2026-11-04「完成 #55、#57 的審查與合併」）後以 merge commit 歸檔至 `main`。這是**歸檔紀錄**，不是 PASS、確認或新穎性主張，也不授權重跑或新的 layer sweep。Reviewer 的判定維持原文。

## 結論（不變）

- Stage A（已讀 A3 100＋NABDEV 11；探索）：`STAGE_A_SIGNAL(B6)`，A3 +0.0297 [+0.0017, +0.0511]。
- Stage B（owner-authorised amended unread-source evaluation；SMD 40／23 台＋NAB-KC 2＋Stock 2）：**`STAGE_B_HARM`**，B6−A0 −0.0501 [−0.0889, −0.0124]，11/44。B6 不得採用。
- SMD 標籤是 `interpretation_label` 的 per-channel attribution proxy（T-C），納入流程有 label-presence 預篩；不是標準 SMD benchmark 結果。

## 檔案索引

`E_LAYER_PREREG.md`（封存 7646e95）；`run/`（Stage A scorer／metrics＋SHA256SUMS）；`resultsA/`；`runB/`（B0 v1–v3 稽核、A1／A2 amendment、Stage B scorer／metrics＋SHA256SUMS_*、歷史 STATUS）；`resultsB/`（結果、逐序列 CSV、附錄、機台彙總、cluster 敏感度）。


## 勘誤索引（2026-11-04）

- `E_LAYER_PREREG.md` 是封存原件，不直接編輯；其 §1「0.25 row quantile」的名稱錯誤與 B6／B9 vs A0 的 `ln_post` 差異，見旁附 [`ERRATA_2026-11-04_Ea_Eb.md`](ERRATA_2026-11-04_Ea_Eb.md) 與總勘誤 `research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
- 所有 Stage A／B 數字與判定（含 `STAGE_B_HARM`）不變；只縮小「較淺層較局部」的因果解讀。
