# M-G1 協定 v1 — Amendment 2：修正 wrapper 的向量長度規格（append-only；讀任何 GT 之前）

> **觸發：** 第一次啟動在讀 GT 之前就 `TECH_STOP vector_completeness`（job `10aa608a-1ce8-49e5-9287-95a408e179f6`，記錄見 `mg1_eval/run1_techstop/`，commit `6d78285`）。
> **授權：** owner 在本對話中選擇「修正長度規格後重啟一次」（2026-11-07）。

## A2-1 偏離的揭露

Amendment 1 §A1-4 規定 `TECH_STOP` 時「當次停止」。這次重啟是依 owner 的明確決定，偏離了那個字面規定，特此揭露。

重啟前的狀態：
- `$RUN/mg1.claim` 沒有寫入；
- `mg1_eval.py` 沒有啟動；
- 沒有讀任何 GT，也沒有算任何指標或看到任何結果。

## A2-2 唯一的修改

錯誤在 wrapper 本身。A1-2 把每臂的向量長度預期成窗口數 n = ⌊(T − 240) / 60⌋ + 1，但 `mm_score.fuse` 輸出的是 stitched 的點層級向量。修改後的 A1-2 長度條件為：

- 每臂長度必須 = **L = (n − 1)·60 + 240**；
- 另外要求 **0 ≤ T − L < 60**，也就是 `align_anomaly_vector` 只需補齊不足一個 stride 的尾段到 T。

這比原條件更嚴格：既核對 stitched 長度，也核對它與 T 的一致性。

第一次啟動記錄的 870 筆形狀，在新規則下以 label-free 方式重新核對：870/870 符合。

## A2-3 不變的部分

以下全部不變：
- 其他 A1-1、A1-2、A1-3 檢查；
- 7 個來源 SHA 常數；
- `mg1_eval.py`（`5feaef9c…`）；
- 估計量、44 條資格、方法臂、判定門檻；
- 結果無論正負都保留，PR 不合併。

本次只再執行一次。若再出現 `TECH_STOP` 或 `INVALID`，就停止並交 Reviewer 審查，不再自行重啟。
