# Q-BF Gate 0 稽核（不讀標籤）

- 執行：kuo CPU，job `ed9abac0-6e70-4bfd-ab0d-464d7c3f530a`，2026-11-22，`code/qbf_pre_seal.sh`（pre-seal bundle sha256 `433285d2…`）。
- 判定：**`GATE0_PASS = true`**（`gate0/qbf_gate0.json`）。逐序列明細在 `gate0/qbf_gate0_per_series.csv`。
- Gate 0 不讀任何 DEV／HOLD 異常標籤。評估器排名不變性只用**合成**序列與合成標籤檢驗。

## 1. 來源、版本與雜湊

| 項目 | 結果 |
|---|---|
| PR #83 `result/qb_scores_npz.tar.gz` | sha256 `e99c58b5036b55f68f83f95d3e69d04b1968daed90e8a441777fd03b47ab0874`，與 QB_RESULT 記載的 `e99c58b5…` 相同；含 65 個 npz |
| kuo `~/qb_20261121/run1/scores/*.npz` vs 封存檔內 npz | 65/65 sha256 相同（`qb_npz_sha_match_tarball`） |
| Q-B 封存程式 | kuo `~/qb_20261121/code` 的 `sha256sum -c SEAL.sha256` 全部 OK；本分支 vendored 的 6 個 Q-B 檔與 PR #83 SEAL 位元相同 |
| Q-B 逐序列／逐事件 CSV（parity 參考） | 由 PR #83 `af4bfd8` blob 取得，未改動 |
| 序列集合 | E-READ DEV 非 Yahoo 65 條（NAB_Art 3、NAB_AdEx 3、NAB_AWS 9、NAB_Traffic 4、NAB_Tweets 5、MSL 14、SMAP 27），與封存檔的序列集合完全相同 |
| 值檔 | 65/65 的 csv sha256 等於 `p11_series_manifest.csv` 的 `value_csv_sha`；T、n_win 與 manifest 相同。值檔以雜湊鎖定，與時區無關 |
| E-READ INC 向量 | 每條的 npz sha256 記錄於 `eread_npz_sha` 欄 |

## 2. 長度、對齊與有限性

- 每條序列的 `A16_RAW`、`A240_RAW`、`RAW_APk3_ovl` 長度都等於 pre-align 長度 240+(n−1)·60；Line B 臂長度都等於 T。
- 13 個 Q-B 數值臂全部有限。
- 對齊尾端補值 T − L 的範圍是 0–59 點（`tail_pad`）。
- `align_once` 只接受 pre-align 長度；已對齊的向量會被拒絕，所以不會 double alignment（單元測試 #9）。
- 同一 npz 重讀兩次，s16、s240、MIX、Q16、Q240 位元相同。
- MIX 範圍 [0.0016, 0.9990]；65 條中沒有任何常數的 s16、s240 或 MIX。

## 3. Q 的數值行為

- 單元測試（`code/qbf_tests.py`，19 項）：平手取平均名次、常數 → 0.5、非有限值 → TECH_STOP、嚴格遞增轉換不變、對稱、長度不符 → TECH_STOP、振幅資訊被丟棄（揭露的限制）。
- 真實向量上的嚴格遞增轉換（作用在 s16 與 s240）：

| 轉換 | MIX 最大 \|Δ\| | 改變的序列數 | 其中「沒有因浮點捨入產生新平手」的序列數 |
|---|---|---|---|
| x³ | 0 | 0 | 0 |
| log1p | 1.1e-4 | 3 | 0 |
| 3x+7 | 0.22 | 32 | 0 |

所有改變都來自浮點捨入把原本相異的值合併成平手（例如 3x+7 在 double 精度下合併相近距離），**沒有任何一條在沒有新平手時改變**。這是浮點表示的性質，不是 Q 的排名不穩定。

- 平手比例（每條序列中位數）：s16 0.8%、**s240 98.3%**、MIX 19.5%。s240 幾乎是 60 點區塊常數，所以 MIX 的區塊內排序完全由 s16 決定。

## 4. 評估器排名不變性（合成標籤）

12 條合成序列，長度 1,691–3,931，含高平手比例（最多 98.6%）與區塊常數分數。用與 Q-B 相同的公式比較 s 與 Q(s)：VUS-PR（`generate_curve` opt/250）、AP、AP8、EVT、LOCERR，**所有差值都 = 0**（`gate0/qbf_gate0_rank_invariance_fixture.csv`）。因此 MIX 與單臂的差異不會混入「排名轉換本身」的效果；正式執行仍會在真實 DEV 上以 Q16／Q240 做 P3 parity。

## 5. 未改變 Q-B 的 kNN 與參考資格

- MIX 只由 sha 驗證過的 Q-B 封存向量產生。score 階段原始碼不含 `lineA(`、`lineB(`、`raw_apk3_ovl(`、`lineA_window_scores(`（`score_stage_has_no_knn_calls = true`）。
- 因此參考資格（|i−j|>3）、每參考窗口最小、第 3 小、m 的選擇全部沿用 Q-B，本輪新增的只是在已對齊分數上的排名融合。

## 6. 與 `RAW_APk3_ovl` 及 INC 的標籤無關關係（描述性）

| benchmark | n | ρ(s16, s240) | ρ(MIX, INC) | ρ(MIX, RAW_APk3_ovl) | top-1% Jaccard(MIX, INC) |
|---|---|---|---|---|---|
| NAB_Art | 3 | 0.299 | 0.759 | 0.716 | 0.143 |
| NAB_AdEx | 3 | 0.287 | 0.754 | 0.814 | 0.000 |
| NAB_AWS | 9 | 0.546 | 0.682 | 0.872 | 0.333 |
| NAB_Traffic | 4 | 0.311 | 0.618 | 0.800 | 0.494 |
| NAB_Tweets | 5 | 0.460 | 0.803 | 0.866 | 0.656 |
| MSL | 14 | 0.391 | 0.717 | 0.837 | 0.000 |
| SMAP | 27 | 0.238 | 0.643 | 0.785 | 0.217 |

（各欄為該 benchmark 內逐序列 Spearman／Jaccard 的中位數。）全體中位數：ρ(s16, s240) 0.327、ρ(MIX, INC) 0.682、ρ(s240, INC) 0.510、ρ(MIX, RAW_APk3_ovl) 0.814。兩個基礎分數相關性低，所以融合確實會改變排序；MIX 與既有數值融合 `RAW_APk3_ovl` 的排序相關比與 INC 更高。

## 7. 封存前 SMOKE（3 條 NAB 序列；MIX 從未寫入或評估）

- score SMOKE 只寫 Q16／Q240。metrics SMOKE 程式中有 `assert "MIX" not in arms`。
- P1（INC/FP/FIXED/DIFF/CHRONOS）、P2（全部 21 個 Q-B 臂，逐序列與逐事件）、P3（Q16≡A16_RAW、Q240≡A240_RAW）全部 ≤ 1e-9（`gate0/qbf_parity_SMOKE.json`）。這些都是已曝光舊臂的重算，沒有讀出任何 MIX 資訊。

## 8. Gate 0 結論

契約、對齊與重現來源完整，沒有 `TECHNICAL_COMPARISON_BLOCKED` 條件。可以封存並執行一次。
