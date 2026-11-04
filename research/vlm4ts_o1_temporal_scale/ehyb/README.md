# E-HYB — label-free fusion of unchanged ViT4TS × raw-value detectors（Issue #56，PR #57）

## 現況與歸檔紀錄（2026-11-04）

- **Reviewer 狀態：** Reviewer 在 PR #59 review 5762959811 §4 要求 PR #57「須先完成 E-HYB 專項 Reviewer」再 retarget 與合併。**這個專項 Reviewer 審查沒有發生。**
- **owner 決定：** owner 指示（2026-11-04「完成 #55、#57 的審查與合併」）由 agent 完成技術稽核後合併。稽核見 PR #57 的 audit comment；它**不是 Reviewer PASS**，也沒有任何 Reviewer 判定可引用。
- **合併性質：** 歸檔的探索性紀錄（Stage A，已讀資料，CPU，0 encode）。不是 PASS、確認或新穎性主張；不授權執行 Stage B，也不授權重跑。若 Reviewer 之後補審，其判定以 Reviewer 原文為準，必要時以勘誤附加。

## 結論

- Stage A：**`NO_NONINFERIOR_CANDIDATE`**。沒有任何候選在 6 個 group 都 ≥ −0.02；H\* = G_10，在已讀 SMD 上 −0.054 [−0.080, −0.027]。
- H_max 在 A3／A4 +0.376／+0.349，但 NABDEV −0.072、NABU −0.106、ELB_SMD −0.076。
- 預先固定的 spike gate κ = max/p99(DIFF) 方向錯（A3 中位數 1.71、SMD 7.79）。
- 只有用 dataset identity 的 router 處處獲勝；label-free regime identification 仍未解。
- **Stage B：`NOT_RUN`**（amendment B1，揭露的偏離）。不可寫成「融合在新資料上確認失敗」。

## 稽核附註（不改變結論；原結果文件不改動，見 `resultsA/E_HYB_A_RESULT.md` 末尾附註）

1. NABU n = 33，預註冊 §2 寫 34：封存腳本 `ehyb_stageA.py` 第 55 行略過沒有標註異常的序列（VUS 無定義）。
2. CI 單位：封存腳本對 ELB_SMD 以 machine（23 個）為 cluster 重採樣 cluster 平均（cluster-equal），點估計則是 channel 平均；預註冊 §2 寫「series-bootstrap」。以 channel-weighted cluster 重採樣重算 G_10 的 ELB_SMD CI 為 [−0.083, −0.028]，結論相同（上界 < −0.02）。
3. B1 寫「pool 中沒有任何 SMD channel 被 label-read」，指 E-HYB 本身的動作；這 720 條在更早的 E-LAYER B0 v3 已有 channel 層級 label-presence 預篩（見 `research/paper/REVIEW_DECISION.md` §3.2）。

## 檔案索引

`E_HYB_PREREG.md`（封存 8c07e0b）；`run/ehyb_stageA.py`＋`run/SHA256SUMS_A`；`resultsA/`（結果、逐序列 CSV、JSON、log）；`run/E_HYB_AMENDMENT_B1.md`；`run/ehyb_b0v4_audit.py`、`run/ehyb_stageB.py`（**從未執行**，僅存檔）。
