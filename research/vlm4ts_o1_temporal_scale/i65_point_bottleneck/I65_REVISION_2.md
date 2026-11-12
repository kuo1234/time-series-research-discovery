# I65 修訂 2 — 回應 Reviewer 第三輪（PR #66 comment 6704090768）與自審補充（6704543487）

> **Append-only。** 不改 `p0c/`、`ro1_gate0/` 的任何封存檔、SHA 或結果；不重跑。本輪 0 執行。

## E7 — min-stitch 漏報敏感度未評估

Reviewer comment 6702564927 曾要求一組合成負對照：4 個重疊窗口中有 1 個或 2 個窗口低分（3-of-4、2-of-4）。`GATE0_SEAL.md` 沒有列入這一項，`gate0_run.py` 也沒有產生這個指標。

**狀態：`MIN_STITCH_MISSING_WINDOW_SENSITIVITY_NOT_ASSESSED`。**

主 Gate 已經 FAIL，依 Reviewer 指示不補跑。由定義可以推論它的風險：只要任一窗口對事件給低分，min 就會取到那個低分。但這只是算子層面的推論，**不是經驗證據**。`GATE0_RESULT.md` 沒有完成 Reviewer 指定的全部對照。

## E8 — 修正 E3（取代 Revision 1 E3 的「只會增加 D_N」）

C1 的三條雙胞胎序列各自做全序列 PREP。這造成的 detrend 與 min-max 差異，在部分 pixel 可能與事件區的差相互抵消。L1 距離不保證單調增加，因此：
- **偏差方向可正可負，不能由代數保證，也沒有實測。**
- 「≤ 0.0052 原始單位」只在當時的特定條件下成立（一個額外的 h 點、事件位置在 300…T−300、OLS 直線），**不是**所有情況的通用上界。
- C1 的 CNR = 1.29 仍保留，只作為既定 pipeline 下的 proxy，不重跑。

## E9 — 收回 `GATE0_RESULT.md` §3.4 的過強句

原句「融合之後的時間重建在 VUS 上的 oracle 空間本來就小」**收回**：描述性的 BIL_MIN（VUS +0.034／+0.078）本身就是反例。

正確寫法：
- **GIR** 在 specified oracle 下的預先設計辨識力不足（`NO_GO_WITHIN_SPECIFIED_ORACLE`）；
- score→point 的時間擴散是一個可觀測的算子特性；
- 讀出的真實增量，以及它在整體瓶頸中的佔比，都未確認。

BIL_MIN 是看過同一批 seed 的結果之後才看到的探索臂。未來若要研究，需要新的、獨立、事前封存的機制命題。

## E10 — 封存與工程修正的關係（明示）

- **Gate 0 封存：** `d0ec3ca`（`GATE0_SEAL.md` sha256 `2341c841…`、`gate0_run.py` 原始 sha256 `f4498f3a…`）。
- **run-1 卡住：** `sys.argv` 被覆寫，spawn 子程序讀到錯誤路徑。修正後 `a2c9906d…`（`SHA256SUMS_RUN2`）。
- **run-2 彙總錯誤：** `DataFrame.map` 是方法。最終 `aeaf5e1e…`（`SHA256SUMS_RUN3`）。
- 報告的所有輸出都來自 run-3。宣告、門檻、operator 都沒有改。

## E11 — 授權語義（依 Reviewer 6704543487）

- PR #66 的 `NO_NEW_RUN_AUTHORIZED` 只指本 PR 沒有授權 RO-1 Gate 1/2 或其他特定工作。
- 它**不撤銷** Issue #60 comment 6633397832 的 `OPEN_EXPLORATION_AUTHORIZED` 研究政策。
- Memory 也**不是**已確定的下一個瓶頸。下一階段方向的獨立評估見 [`I65_NEXT_DIRECTION_REVIEW.md`](I65_NEXT_DIRECTION_REVIEW.md)。
