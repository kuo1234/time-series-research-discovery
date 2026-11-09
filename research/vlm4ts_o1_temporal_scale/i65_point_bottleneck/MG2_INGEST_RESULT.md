# M-G2 SKAB ingest 結果：`SKAB_NOT_SUITABLE`（B2_FAIL_PRECISION）

> **封存：** `5b74478`（`MG2_INGEST_v1.md`、runner sha256 `2fcfef1f…2e04`）。
> **執行：** kuo，2026-11-09，wall 19.9 s。執行前 runner 的 sha256 與封存值相符（`SEAL_OK`）；claim 檔為 `$RUN/mg2_ingest.claim`。
> **讀了什麼：** 35 個 CSV 的 signal 與 datetime 欄。
> **沒讀什麼：** 標籤欄已隔離（`SHA256SUMS_QUARANTINE`，70 個 hash）。**0 次解析、計數或印出標籤**；0 encode、0 跑分。
> **輸出：** `mg2_ingest/out/`，全部是 label-blind 資訊。`session_gaps.csv` 是事後由同一輸出的 start／end 欄位算出的描述。

## 1. 依事前規則的判定

| 項目 | 結果 | 判定 |
|---|---|---|
| blob sha 核對 | 35／35 相符 | 通過 |
| **B1 資料品質** | T = 745–1327（33 個合格 session）；時間戳解析失敗 0；重複 0；非單調 0；非有限值 0；`SESSION_DEGENERATE` 0 | **通過** |
| channel 合格 | `Pressure` 在全部 35 檔都不合格（不同值只有 5–9 個 < 10，屬量化感測），其餘 7 個 channel 全部合格 | 依規則排除，每個 session 7 個 channel |
| **evaluator** | 33／33 parity `ok`：對齊長度 = T；區間路徑與直接向量相同；VUS 有限且落在 [0, 1] | **通過** |
| **B2 有效分組** | 合格 session 的起始日期只有 **3 個**：2020-02-08（10 個）、2020-03-01（4 個）、2020-03-09（19 個） | **n_eff = 3 < 17 → `B2_FAIL_PRECISION`** |
| B3 README 對應 | 實際檔名為 valve1 `0–15`、valve2 `0–3`，與 data README 的編號不符 | 只記錄 |

**總判定：`SKAB_NOT_SUITABLE`。** 依封存規則，SKAB 不作為 M-G2 的 confirm 來源，也**不**以 session 層的 n = 33 改判。

## 2. 比「同日相依」更強的結構：session 是連續錄製的切段

以下由輸出的起訖時間算出（`session_gaps.csv`），屬描述：

- **valve1／0–15：** 2020-03-09 10:14:33 → 15:34:41，前後檔相隔 1–2 s。這是**一段約 5.3 小時的連續錄製**，被切成 16 個約 20 分鐘的檔案。valve2／0–3（15:56:30 → 17:14:09）同樣是連續切段。
- **已曝露的 `valve1/1.csv` 不是孤立的。** 它與 `valve1/0`、`valve1/2` 首尾相接，屬同一段錄製。
- **時間區間重疊：** 有 5 處，前後檔的時間範圍交疊。
  - `anomaly-free.csv` 與 `other/5.csv` 重疊 599 s；
  - `other/12`／`other/13` 重疊 442 s；
  - `other/3`／`other/4` 重疊 239 s；
  - `other/2`／`other/3` 重疊 125 s；
  - `other/10`／`other/11` 重疊 20 s。
- 重疊區段的數值是否相同，本次**未檢查**，因為不在封存的統計中。
- **結論：** 33 個 session 最多是 3 天、約 4–6 段連續錄製。把 session 當作獨立樣本會嚴重高估有效 n，這正是 Reviewer 警告的情況。

## 3. 其他事實（供日後參考）

**長度估計的檢查：** 稽核時由 bytes 估計 T 為 730–1292，實際為 745–1327；窗口數 9–19。
- 只有 `other/1.csv` 有 |V| < 3 的 query（3 個）。`other/2.csv` 的實際長度為 780，窗口數 10，不再有。

**`find_length_rank`：** 各 channel 的中位數多為 125，看起來像 TSB-AD 找不到週期時的預設值。本次未檢驗這一點，只作描述。

**header：** 34 個異常檔都是 `…;Volume Flow RateRMS;anomaly;changepoint`，以 `;` 分隔；`anomaly-free.csv` 沒有標籤欄。

## 4. 下一步（未執行，需 Reviewer／owner 確認）

依 Reviewer 第九輪的規則：SKAB 判為 `NOT_SUITABLE` 時，只比較**一個**其他外部候選，而且只看 metadata。

為了避免「挑看起來容易贏的」，建議先固定選擇規則，再看任何候選：
1. **公開與授權：** 公開、授權可追溯。
2. **未曝露：** 依本 repo、Plan B、kuo 的曝露清單，從未讀過。
3. **與 univariate ViT4TS 相容：** 原生 univariate，或有逐 channel 標籤。
4. **獨立單位：** 獨立的 source／站點／設備，事前可驗證的 cluster 數 ≥ 27（與 B2 相同的門檻）。
5. **長度：** T ≥ 240，且有逐點或區間 GT。
6. **排序：** 符合 1–5 的候選中，以「可驗證的獨立 cluster 數」最多者為唯一比較對象。不看任何效能、不看任何標籤統計。

若沒有任何候選符合 4，則 M-G2 維持 `CONFIRM_BLOCKED_NO_UNSEEN_FAMILY`，C 停在研究候選。

## 5. 保留與清理

- **kuo 隔離區：** `$RUN/mg2_skab_20261109/quarantine/`（0400）與 `signals/` 保留，不刪除。
- **SKAB 的地位：** 不作 M-G2 confirm。若日後要用於任何描述性分析，需另行授權，並揭露 §2 的結構。
