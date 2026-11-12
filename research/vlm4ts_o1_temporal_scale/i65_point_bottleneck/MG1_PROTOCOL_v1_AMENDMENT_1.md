# M-G1 協定 v1 — Amendment 1：執行前完整性保護（append-only；寫於讀取任何 GT 之前）

> **依據：** Reviewer 第七輪（PR #66 留言 6706774640）的 P0 缺口。
> **不變：** `MG1_PROTOCOL_v1.md` 的估計量、44 條資格、方法臂、判定門檻，以及封存的 `mg1_eval.py`（sha `5feaef9c…ec0e`）都不改。
> **新增：** 一個事前封存的 launch wrapper `mg1_eval/mg1_launch.py`。

## A1-0 授權來源

Owner 的授權原文（2026-11-07，本對話）：

> 「我授權你在 kuo 上讀取既有 NABDEV、NABU 與 Yahoo A3 標籤，依 PR #66 的 M-G1 v1 協定及 Reviewer 第七輪要求完成完整性檢查後，執行一次探索性評估。僅使用 M-G0 已封存的分數向量，不重新 Encoding、不重新計算 Memory、不修改主要判定條件。結果無論正負都完整保留，PR 暫不合併。」

授權範圍是：NABDEV 11 條、NABU 34 條（其中 33 條有標籤）、A3 100 條，執行一次。

## A1-1 來源 SHA（讀 GT 之前；任一不符 → `TECH_STOP`，不啟動 evaluator）

wrapper 內以常數寫死下列 SHA，逐檔核對：

| 檔案 | SHA256 |
|---|---|
| `mg1_eval.py` | `5feaef9ce757eb7004485d08007c3fd4fb2ffdb12ba83c66a407c91e1b29ec0e` |
| `mmd_metrics.py` | `eeac8b6f2b21b7c1d997f45511b9c11b47524a9d7c595d716d11ef6c3732058a` |
| `mmd_per_series_arm.csv` | `c9a438cd204240030bc30372df2b7104dec4133b5c18ed6b53b12d295a47a94d` |
| `mg0_vectors_manifest.json` | `b719d5ba528eddd84c60c918ec5d62181531cd5985080787f90f6c80b3ada291` |
| `mg0_per_series.csv` | `5000b172b5c03a0854a0654d69e3ba72d55a2effb93ee472a6cd709a5f33e5d3` |
| `MG1_PROTOCOL_v1.md` | `8394bb5d4feca85f0bce0dbd1f5ce026a3ec5c7f8a753e1dd13af81e50958ebe` |
| `ec_per_series.csv` | `75963812219d6e50eb7d1550c14ab94550c8aafcc384654c83fbabf57ce33bc4` |

- `ec_per_series.csv` 已在 M-G0 封存，這裡只用它的 `T` 欄位檢查向量長度。
- wrapper 也會記錄 `$RUN/e_confirm_scripts/{ec_sets,g1_pilot_metrics}.py` 的 SHA，但只記錄，不作判定。這兩個檔案的正確性由 cos parity 間接驗證。

## A1-2 label-free 完整性（讀 GT 之前；任一不符 → `TECH_STOP`）

- **向量（145 檔）：**
  - 各組檔數為 A3 100、NABDEV 11、NABU 34；
  - 每檔 SHA 與 manifest 相符；
  - 每檔恰好有六臂（cos、C、Wcos、WxS、Wxms、WcosR64）；
  - 每臂都是一維、全部有限，長度 = ⌊(T − 240) / 60⌋ + 1。
- **MM-D 參考表：**
  - (group, series, arm) 鍵唯一；
  - 序列集合與 145 個向量鍵**完全相等**；
  - `AP_k3_ovl`、M0、DIFF、MP、SubPCA、POLY、CHRONOS 各臂的有標籤序列數都是 (100, 11, 33)。
- **claim file：** `$RUN/mg1.claim` 已存在時拒絕執行。

## A1-3 執行後輸出完整性（不符 → `MG1_RESULT_INVALID`；保留，不重跑）

- `mg1_per_series_arm.csv` 與 `mg1_per_series_main.csv` 的 (group, series, arm) 鍵唯一。這一條用來排除 `pivot_table` 把重複列平均掉的情形。
- **序列數：**
  - 六臂與五個基線，各自的有標籤序列數都是 (100, 11, 33)；
  - 六臂全部序列數都是 (100, 11, 34)。
- 六臂的 VUS／M1／M2 全部有限。
- parity 的每個 join 都正好是 144 條。
- 若 `mg1_eval.py` 自己 `TECH_STOP`（回傳碼非 0），wrapper 記錄為 `TECH_STOP`。

## A1-4 不變的規則

- `TECH_STOP` 或 `INVALID` 時，當次停止，保留所有錯誤與 hash 記錄。
- 不改標籤、門檻或資料，也不刪除 claim file 後重跑。
- 結果無論正負都完整保留。
- PR #66 保持 Draft，不合併。
