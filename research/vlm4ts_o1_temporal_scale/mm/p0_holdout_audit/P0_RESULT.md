# P0 結果：UCR／WSD 非 eval 序列的資格與來源稽核（2026-11-02 執行）

> 封存協定：[`P0_PROTOCOL.md`](P0_PROTOCOL.md)（commit `e5f2de2`，未修改）。**0 標籤讀取、0 分數、0 encode、0 模型呼叫。**
> **整體判定：`P0_ELIGIBLE_LIST_FROZEN`。** UCR 與 WSD 都是 `FAMILY_USABLE`。凍結名單為 [`out/p0_frozen_list.csv`](out/p0_frozen_list.csv)，SHA-256 `21d8e497…5467`。

## 1. 執行紀錄
| 項目 | 值 |
|---|---|
| kuo job | `4055befb-466e-45f7-9b48-f7298e43d5a7`（system python3，CPU） |
| 偏差 | 第一次送出（`58fe83c2`）在 shell 重導向時就失敗（`out/../run.log` 的目錄還不存在），**稽核程式沒有執行、沒有讀任何資料**。修正重導向路徑後重送，程式與輸入檔不變（`SHA256SUMS` 檢查 OK） |
| 時間／記憶體 | wall 6.9 s，peak RSS 373 MB |
| 輸入 | TSB-AD-U.zip sha256 `0c47020d…0961`；File_List @`303dffb`（SHA 見 `SHA256SUMS`）；UCR archive central directory：273 個名稱，250 個可解析，sha256 `6335de0e…7614`（只抓檔名，沒有下載資料） |
| 私有對照表 | 只在 kuo `$RUN/p0_holdout_audit/out/private/oid_to_basename.csv`，sha256 `aa4ee527…`（完整值見 `out/p0_summary.json`） |

## 2. 各項檢查
| 檢查 | UCR（228） | WSD（111） |
|---|---|---|
| Eva（E-EXPAND X 已讀；X 中的 UCR/WSD 正好是全部 90 條 Eva） | 70 | 20 |
| Tuning（模型選擇）→ 排除 | 6 | 5 |
| 非 eval 且在 Eva-Full 中 | 152 | 86 |
| 磁碟接觸／非有限值／常數／T < 240 | 0／0／0／0 | 0／0／0／0 |
| 與已讀序列近重複（containment ≥ 0.05，或所在群集碰到已讀）→ 排除 | **58** | 6 |
| 候選之間近重複（非代表者）→ 排除 | 11 | 1 |
| **ELIGIBLE** | **83** | **79** |
| 敏感度：與任何序列 containment 都 < 0.01 | 75 | 69 |

- **UCR 的重疊很嚴重：** 152 條候選中，58 條與已讀 Eva 序列共享內容，containment 中位數 0.52、最大 0.998。UCR archive 的許多序列是同一錄音的不同片段，或同一片段加上不同的人工異常，這和公開說明一致。未經稽核直接用「UCR 非 eval」當 holdout，大約 1/3 其實是已讀資料的重疊版本。
- **WSD** 的近重複都很低（containment ≤ 0.072），可能是低熵 KPI 的巧合或相關指標。依封存規則保守排除 6 條。
- ELIGIBLE 序列對已讀序列的最大 containment：UCR ≤ 0.041，WSD ≤ 0.043。

## 3. 統計單位與 UCR 來源（依 §5 的 fallback）
- TSB-AD `tr` 與 UCR `train_end` 的一致率只有 **0.0088（2/228）**，遠低於 0.9。所以「TSB-AD `id_k` = UCR archive index」的對應**不可信**（TSB-AD 可能重新編號或裁切）。
- 依協定 §5：
  - UCR 的 `stat_cluster` 改用內容群集。
  - `same_source_as_read` 與 `strict_eligible` 標為 **NOT_ASSESSED**。
  - `out/p0_eligibility.csv` 中的 `ucr_source` 欄只是未驗證的對應，不得使用。
- **實作缺口：** 封存腳本沒有自己套用這條 fallback，由 [`p0_finalize.py`](p0_finalize.py) 對封存輸出做決定性的後處理（不重讀任何資料），產生 `out/p0_eligibility_final.csv`、`out/p0_final.json` 與凍結名單。排除決定與 fallback 無關，所以不受影響。
- 結果：UCR 83 條 = 83 個獨立內容群集；WSD 79 條 = 79 個。兩者都遠高於 20。
- **限制：** 內容群集只能抓到內容重疊。同一病人、同一機台但內容不重疊的片段無法辨識，所以獨立性仍可能被高估。P2 應以 family 內的 domain（UCR：Medical 54／Facility 22／HumanActivity 7）報告分層結果。

## 4. P3 的成本（不含標籤，只供授權參考）
| | UCR | WSD |
|---|---|---|
| encode 總數（w240/s60） | 74,368 | 22,887 |
| 每條窗口數 min／中位數／p90／max | 108／497／2,003／**14,958** | 176／300／302／311 |
| 窗口數 > 2,000 的序列 | 9 | 0 |

- 合計 97,255 次 encode，在 GB10 上約 2.1 小時。
- patch 比對的成本約為 O(n²)，最長的 UCR 序列（14,958 個窗口）單條就很重。
- P2 必須**事先**固定一個不看標籤的成本政策，例如窗口數上限或固定的子取樣規則，不能看完結果再決定。

## 5. 這個結果允許與不允許的事
- 允許：把凍結名單作為 `SEQUENCE_DISJOINT_WITHIN_FAMILY_VALIDATION`，UCR 與 WSD 分開報告。這不是全新 family 的 holdout，兩個 family 的 Eva 部分都已讀過。
- 不允許：
  - P2 封存前讀任何 UCR/WSD 標籤。
  - 依標籤或結果改名單。
  - 把這份名單當成已經驗證的 confirm 證據。
