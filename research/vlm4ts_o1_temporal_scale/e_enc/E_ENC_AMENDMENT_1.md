# E-ENC Amendment 1：精簡 Z 的 metrics 計算（owner 核准；在任何 Z 指標計算之前）

- 背景：執行（kuo job `85cdd876`）預計會超過 12 h 上限，主要耗時在最後的 metrics：Z 有多條 50 萬點以上的 ECG 序列，每條原本要算 26 次 VUS-PR。owner 在對話中選擇「資料不動、只精簡計算」（選項 1）。
- 修改時的狀態：Z 的 CLIP 評分約完成一半；**還沒有計算任何 Z 指標**，三組對照、基線與 TSFM 尚未在 Z 上執行。
- 唯一的修改（`ee_metrics.py`）：
  - Z 上的 S240 平滑基線原本要算全部 10 個，改為只算 C2 需要的那一個。
  - 它依原協定的同一規則選出（X 上 macro VUS-PR 最高的 S240 基線），只是改為一開始就從已 commit 的 PH1 結果計算；程式中有 assert 確認與原規則結果相同。
- 不變的部分：
  - C1、C2、C3 的估計量、比較對象與判定規則；
  - Z 的資料範圍（84 條）；
  - 其他所有腳本。
  - 原本另外 9 個 Z 上的 S240 只是描述用，現在不計算。
- 部署：在 runner 執行到 metrics 之前，替換 `$RUN/e_enc_scripts/ee_metrics.py`，並更新其中的 `SHA256SUMS`。
