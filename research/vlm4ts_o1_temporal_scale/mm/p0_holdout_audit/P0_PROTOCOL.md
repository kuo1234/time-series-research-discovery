# P0：UCR／WSD 非 eval 序列的資格與來源稽核（封存協定，2026-11-02）

> 狀態：**封存，尚未執行**。這份協定與 [`p0_audit.py`](p0_audit.py) 在同一個 commit 封存；之後只能以勘誤追加，不改原文。
> 依據：Reviewer review 5726309977 的下一步優先順序，以及 owner 2026-11-02「自行決定下一步」。範圍是 **CPU、metadata 與不含標籤的內容指紋**。**不讀標籤、不產生任何偵測分數、不做 encode、不呼叫模型。**

## 1. 目的
決定 TSB-AD-U 中 UCR 158 條與 WSD 91 條非 eval 序列，哪些可以作為 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`。標準有四條：
1. 從未被本專案讀過。
2. 從未參與任何模型選擇或超參數選擇。
3. 與已讀序列沒有內容重疊（近重複）。
4. 彼此之間沒有內容重疊。

P0 只產生**名單與資格判定**，不決定主指標、對照組或 k（那是 P2）。

## 2. 已知事實（執行前，從公開檔案清單取得）
- TSB-AD@`303dffb` 的 `Datasets/File_List/`：`TSB-AD-U-Eva.csv`（350）、`TSB-AD-U-Tuning.csv`（48）、`TSB-AD-U-Eva-Full.csv`（822 = 870 − 48）。三個清單複製在本目錄，SHA-256 列於 `SHA256SUMS`。
- UCR 共 228 條：Eva 70、Tuning 6、Eva-Full 中的非 Eva 152。WSD 共 111 條：Eva 20、Tuning 5、Eva-Full 中的非 Eva 86。
- **Tuning 集就是模型選擇集：** TSB-AD 用它選每個 baseline 的超參數，本專案沿用的 `Optimal_Uni_algo_HP_dict` 也來自這裡。因此 UCR 6 條與 WSD 5 條**一律排除**（`EXCLUDED_TUNING_MODEL_SELECTION`）。
- **檔名洩漏標籤：** TSB-AD 檔名格式是 `<n>_<family>_id_<k>_<domain>_tr_<train_len>_1st_<首個異常位置>.csv`，其中 `1st_` 是標籤資訊。UCR 原始檔名的後兩個數字（異常起點、終點）也是標籤。
- E-EXPAND X 讀過的 UCR／WSD 正好是全部 90 條 Eva（kuo 上 `e_expand/out/scores/X/` 有 90 個 UCR/WSD 檔）。

## 3. 標籤防火牆（程式強制）
1. 序列檔只用 `pd.read_csv(..., usecols=["Data"])` 讀取；第二欄從不被解析。程式原始碼中不出現該欄名。
2. `1st_` 欄位在解析檔名時丟棄。離開程式的識別碼只有 `oid = sha256(basename)[:12]`、family、`id_k`、domain 與 `tr`。`oid → 檔名` 的對照表是 **private**：只留在 kuo，不提交，只記錄 SHA-256。
3. UCR 來源：只以 HTTP Range 讀取 UCR archive zip 的 **central directory**（檔名清單，不下載資料）。解析時立即丟棄異常起點與終點，只保留 index、source、train_end；source 去掉 `DISTORTED` 前綴。
4. 不產生圖、分數或任何偵測器輸出。執行者不檢視序列內容，只看彙總計數。

## 4. 檢查項目與固定參數
| 檢查 | 定義 | 排除標記 |
|---|---|---|
| 已讀 | Eva 檔，或在 E-EXPAND X 分數目錄中 | `READ_EVA`／`EXCLUDED_READ` |
| 模型選擇 | 在 `TSB-AD-U-Tuning.csv` 中 | `EXCLUDED_TUNING_MODEL_SELECTION` |
| 不在任何清單 | 不在三個清單中 | `EXCLUDED_UNLISTED` |
| 磁碟接觸 | 候選檔名主幹出現在 kuo `$RUN` 或 `~/datasets` 下任何檔名或目錄名中（zip 本身除外） | `EXCLUDED_TOUCHED_ON_DISK` |
| 輸入品質 | 有非有限值，或常數序列 | `EXCLUDED_NONFINITE_OR_CONST` |
| 長度 | T < 240（w240 無法形成一個窗口） | `EXCLUDED_SHORT` |
| 與已讀序列重疊 | 同 family 內與任一已讀序列的 containment ≥ **0.05**；或所在近重複群集中任一成員符合此條件 | `EXCLUDED_NEAR_DUP_OF_READ` |
| 候選之間重疊 | containment ≥ 0.05 的候選以 union-find 連成群集，只保留 oid 最小者（與標籤無關的決定性規則） | `EXCLUDED_NEAR_DUP_WITHIN_CANDIDATES` |

**內容指紋：**
- 對每個 16 點 k-gram 的 float64 位元型樣計算 64 位元多項式 hash（加 splitmix64 混合），只保留 hash mod 16 == 0、且 k-gram 內至少 4 個不同值的樣本。這與位移無關，並會跳過平坦段。
- 原始值與 z-normalize 後四捨五入到 3 位小數的版本各算一次，後者用來抓縮放複本。
- 兩條序列的 containment = |共同 hash| / min(兩者 hash 數)，取兩種版本的較大值。SHA-256 完全相同時記為 1.0。
- 0.01 是敏感度門檻，只報告，不改主名單。

**統計單位：**
- UCR 的 `stat_cluster` = UCR archive source；WSD 沒有來源名稱，用內容群集。
- P2 的不確定性估計必須以 `stat_cluster` 做 cluster bootstrap。
- `same_source_as_read`（UCR 與已讀序列同一來源，但內容不重疊）不排除，而是另列 `strict_eligible` 名單作敏感度分析。

## 5. 預先固定的判定
- 各 family 分開判定：ELIGIBLE 的獨立 `stat_cluster` 數 ≥ **20** → `FAMILY_USABLE`，否則 `FAMILY_UNDERPOWERED`（只能作描述）。
- 整體標籤：
  - 兩個 family 都 USABLE → `P0_ELIGIBLE_LIST_FROZEN`。
  - 只有一個 → `P0_PARTIAL_ONE_FAMILY`。
  - 都不是 → `P0_NO_USABLE_HOLDOUT`，此時 MM-3 維持 `CONFIRM_BLOCKED`，只能走合成壓力測試。
- 同時報告 UCR archive 名稱的對應檢查：TSB-AD `tr` 與 UCR `train_end` 的一致率，作為 `id_k ↔ UCR index` 對應是否可信的不含標籤證據。一致率 < 0.9 時，UCR 來源群集標為不可信，改用內容群集。

## 6. 輸出（提交）與私有檔
- 提交：
  - `out/p0_eligibility.csv`：每條一列，只有 oid 與不含標籤的欄位。
  - `out/p0_containment_pairs.csv`：containment ≥ 0.01 的配對。
  - `out/p0_summary.json`（含 zip、UCR central directory 與私有對照表的 SHA-256）。
  - `out/SHA256SUMS`，以及執行紀錄。
- 私有（只在 kuo）：`out/private/oid_to_basename.csv`。

## 7. 這份 P0 **不**做的事
- 不看 UCR／WSD 任何標籤；P2 封存之前不讀。
- 不做 ViT4TS encode、不算任何分數。
- 不依長度或成本刪減名單。成本（`n_windows` 總和）只報告，供 P3 的 GPU 授權參考。
