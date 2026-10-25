# S2 審查修正（回應 #20 Reviewer 6393576773）

> 狀態：A 節（協定）在執行前封存；B 節（結果）於執行後補上。原始 S2 協定、harness、`results/` 與 S2_RESULT.md 的判定皆不改寫，只以本文件作為附註。

## A. 修正協定（執行前封存）

### A.1 我對各點的獨立判斷

| Reviewer 意見 | 我的判斷 | 依據 |
|---|---|---|
| P0：逐序列 argmax F1 再 pooled，不是 pooled F1 的上界 | **同意** | pooled F1 = 2ΣTP / Σ(2TP+FP+FN) 是比值的和，逐序列最佳化不保證比值最佳。Reviewer 的兩序列反例我已用求解器驗證：逐序列選 B 得 0.908，全域最佳選 A 得 0.957。 |
| P1：φ_F1 > 0 不等於「改善且不增誤報」 | **同意** | 從已提交的 `s2_candidates.csv` 重算：A3-CF 的 124 個 φ_F1 > 0 中，68 個 φ_FP > 0；A3-SP 26 個中 14 個；AdEx 16 個中 7 個；Art 6 個中 0 個。 |
| P1：REP 在子集內重做 moment matching，候選效應耦合；Shapley 是平均邊際效應 | **同意** | 這是 Shapley 的定義，S2_RESULT 不應寫成「單獨細看的效果」。 |
| P1：分層置換的 null 中心不一定是 0.5 | **同意** | 序列內打亂保留各序列的正負比例與特徵分布，跨序列合併的 AUC 在 null 下的期望值不必是 0.5。 |
| P2：agree／fcon／shift 需先算出細分數，不能用來省推論 | **同意** | 只有 ccon、extent 只用 coarse 分數。S2 問的是「細分數算出後要不要採用」，不是推論前的路由。 |
| P2：NAB 只有 CF，沒有真實 sparse | **同意** | 真實 sparse 只有 A3 五條；≤1.88× 的成本沒有 NAB 的品質實證。 |
| 另外，我自己的錯誤 | 補記 | S2_RESULT §2 寫「Art 上任何子集的事件 F1 都一樣」，但 Art 有 6 個 φ_F1 > 0、4 個 < 0，逐序列 F1 並非處處相同。這句話是由 pooled 的 NONE = ALL = ORACLE 推論而來，沒有直接檢查；本次以「每條序列 1,024 個子集中不同 (TP,FP,FN) 結果的個數」直接檢查。 |

### A.2 計算（`amendment/s2_amend.py`，CPU-only，不做任何模型運算）

1. 用封存的 `s2_harness.one()` 重跑同樣 36 個工作，得到每條序列 1,024 個子集的 TP／FP／FN／M2'／coverage（原 run 沒有保存這些逐子集數值）。
2. **對等檢查（R0）**：重算的 NONE／ALL／原 ORACLE_F1 的 F1 與計數、原 p 值、規則 − 隨機，必須與已提交 `s2_summary.json` 差距 ≤ 1e-9；φ 與特徵必須與 `s2_candidates.csv` 差距 ≤ 1e-6。置換 null 以相同 seed、相同順序重放，因此原 p 值必須逐位重現。未通過則只回報失敗，不回報任何修正數字。
3. **真正的 pooled 上界**：以 Dinkelbach 求 max over 各序列子集選擇的 pooled F1，並以二分可行性檢驗交叉驗證。此方法在分母為正時精確；已在 1,000 個隨機小例上與暴力枚舉核對，0 個不一致。
4. **置換 p 值**：以 null 平均為中心，p = (極端數 + 1) / (N + 1)，N = 2,000；同時保留原值。
5. 逐序列不同結果數；φ_F1 > 0 與 φ_FP 符號的交叉表。

### A.3 事先寫定的判讀規則

- **R1**：原 `ORACLE_F1` 一律改稱 `PER_SERIES_ORACLE_HEURISTIC`。「天花板」一詞只用於 `EXACT_POOLED_ORACLE`，且只限此動作空間（K = 10、α = 0.01、REP+E16、CF 分數、兩種選擇）。
- **R2**：若 NAB 的 exact pooled 增益 ≥ 0.05，則撤回「NAB 沒有可爭取的空間」，原天花板 gate 的 FAIL 記為「以 heuristic 判定、不成立」。若 < 0.05，則該 FAIL 在此動作空間內以精確上界確認。兩種情況都不新增規則，也不改特徵方向。
- **R3**：p 值修正不可能改變判定。五個特徵在「A3 與 NAB 規則 − 隨機都 ≥ 0.02」這一條都已失敗（agree NAB −0.083、fcon NAB +0.003、ccon A3 +0.002、extent A3 −0.061、shift NAB −0.039），且這些數值與置換 p 無關。修正後的 p 只作為報告用的關聯強度。
- **R4**：S2 原判定 `S2_NOT_IDENTIFIABLE_STOP` 保留為歷史紀錄；可接受的陳述上限是「五個 tested label-blind median rules 失敗並停止」，不是「選擇性細看不可能」。
- 不授權、也不使用：GPU、VLM forward、A4、未讀 NAB、新特徵、S2 方法重跑。

### A.4 腳本修訂 1（執行失敗後、無任何輸出）

第一次執行（c44748f 版腳本）在建立 process pool 時即失敗：以 `spec_from_file_location("h", …)` 載入的模組無法被 pickle（`Can't pickle <function one>: import of module 'h' failed`）。失敗發生在任何工作開始之前，沒有產生任何數字。修訂只把載入方式改成 `import s2_harness as h`，計算內容、判讀規則與對等檢查不變。
