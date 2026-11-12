# M-G1 審查結論與決策對照（append-only，docs-only）

> **回應：** Reviewer 第八輪（PR #66 comment 6707001458）
> 正式判定：`MG1_RESULT_ACCEPTED_EXPLORATORY / Wcos_PRIMARY_INCONCLUSIVE / WHITENING_WORSE_THAN_CENTERING_ON_NAB / C_FOLLOWUP_CANDIDATE_ONLY / MG2_CONFIRM_BLOCKED`
> **本文件只整理已提交的數字。** 沒有新的執行：0 標籤、0 token、0 encode、0 kuo。sealed 檔一律未改。
> 數字來源：`mg1_eval/out/mg1_contrasts.json`、`mg1_per_series_main.csv`（結果 commit `43fb046`）。

## 1. 四個臂的地位與結果

VUS-PR 差值，fixed-stratum series bootstrap，B = 10,000，95% CI。

| 對照 | 地位 | NAB（n = 44） | A3（n = 100） | 結論 |
|---|---|---|---|---|
| **Wcos − cos** | **唯一事前主要 gate** | +0.0068 [−0.0133, +0.0271] | +0.0205 [+0.0072, +0.0322] | `MG_INCONCLUSIVE`。**H-Wcos 未獲支持** |
| **C − cos** | 事前定義的**控制臂**；看過標籤後才成為焦點 | +0.0806 [+0.0445, +0.1185]，34/10 | **−0.0308** [−0.0544, −0.0129]，28/71 | **只算探索性正向**。未做多重比較校正，不是 pre-registered primary finding |
| **Wcos − C** | 歸因對照 | **−0.0738** [−0.1140, −0.0353] | +0.0513 [+0.0338, +0.0696] | NAB：`WHITENING_WORSE_THAN_CENTERING` |
| **WcosR64 − cos** | **事後**描述臂（依據合成 preflight 而設） | +0.1218 [+0.0787, +0.1663] | **−0.0908** [−0.1066, −0.0750]，7/91 | 只作描述。不升格、不選 rank，NAB 與 A3 的數字一併揭露 |

**分層重算**（Reviewer 由逐序列 CSV 獨立重算，本文再驗一次，數字相符）：

| 分層 | Wcos − cos | C − cos | Wcos − C |
|---|---|---|---|
| NABDEV（n = 11） | +0.03925844 | +0.13928421 | −0.10002577 |
| NABU（n = 33） | −0.00399981 | +0.06108196 | −0.06508177 |

NABDEV 含人工生成序列，NABU 各子群同源，可能彼此相關。所以 fixed-stratum CI **不代表**能推廣到外部 family。

## 2. 指標間的矛盾：A3 上 Wcos 的取捨

| A3，Wcos − cos | 平均 | 95% CI | gain／harm |
|---|---|---|---|
| VUS-PR | +0.0205 | [+0.0072, +0.0322] | 73/27 |
| point AP M1 | **−0.0289** | [−0.0515, −0.0111] | 35/65 |
| point AP M2 | +0.0044 | [+0.0008, +0.0082] | 64/36 |

只看 VUS 會把 Wcos 讀成「在 A3 上有改善」。但零容忍的 M1 顯著變差，表示尖峰的**定位**更差。往後凡是引用 A3 的 VUS，都要同時列出 M1。

## 3. 假說判定

| 假說 | 判定 |
|---|---|
| H-Wcos：LW 全維白化 cosine 優於 cos | **未支持**。不再在已讀的 NAB／A3 上調 shrinkage、rank、eigen floor 來追 gate |
| H-C：去除每條序列、每個尺度的共同 token 成分可改善分離 | **保留為可否證的候選**，不是現成的方法。NAB +0.0806（M1 +0.0917、M2 +0.0760），A3 −0.0308。機制與適用條件見 `C_MECHANISM_SELF_REVIEW.md`（docs-only） |
| H-R64 | post-hoc 描述。若要研究，必須重新獨立設計，並在真正未讀的資料上，與 PCA64（不白化）、center-only 等公平基線比較 |
| H-G3：協方差污染 | 預測 Spearman(ΔWcos, 事件數) < 0，觀察到 **+0.394**，**方向未獲支持**。事件數與長度、事件密度、背景複雜度混雜，所以也不能推論「沒有污染」 |

## 4. 程序偏離（永久保留）

1. **第一次啟動：** wrapper `mg1_launch.py`，sha256 `2d33718ca6feae8098418e8279ea0714e5360be257c79b271a1024cddcdbfe80`（`mg1_eval/run1_techstop/launch_sha.txt`）。
   - 在讀任何 GT 之前就 `TECH_STOP`。
   - 原因是形狀契約寫錯：誤用窗口數 n，實際的 stitched 長度是 (n − 1)·60 + 240。
2. **Owner 准許一次重啟：** 依 Amendment 2（`6ea72d3`）修正規格後重啟。
3. **第二次啟動：** wrapper sha256 `e02e699477e5e52cd6f1065306c2a8ed892d1b82ad8f7b723e06c2789426b5b9`（`mg1_eval/out/launch_sha.txt`），結果 `VALID`。
4. 此例外**只**屬工程／可重現性的更正，不構成「看過標籤後可重設 gate 或重跑」的先例。全流程**不能**稱為「毫無偏離」。

## 5. 決策

| 項目 | 狀態 |
|---|---|
| M-G 線（Wcos 為主） | **收束**：主要問題 INCONCLUSIVE，對 C 有害 |
| C | **只是研究候選**。下一步限於 docs-only 機制自審（已附），不做新的 real-label 回測 |
| M-G2 | **`CONFIRM_BLOCKED_NO_UNSEEN_FAMILY`**。若 owner 指定一個真正未讀、也沒參與方法或資料族挑選的 family：先封存 C − cos 為唯一主要 estimand，固定 OEWK／readout、分層與 CI，並事前檢查 A3 類資料的負作用。Wcos／R64 不得事後與 C 競爭 primary |
| 授權 | 本文件與第八輪審查都**沒有**授權新的 real-label benchmark、token fit、GPU／encode 或 M-G2。也不撤銷 Issue #60 的既有探索授權 |
| PR #66 | 保持 Draft，不自動合併 |

**一句話：** 改變 CLIP token 的比較幾何確實有影響，但不是所有白化都有利。在這次已讀的 NAB 上，只做中心化的探索性效果比全維協方差白化強；它能否成為可推廣、具新穎性的方法，仍需獨立驗證。
