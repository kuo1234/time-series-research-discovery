# M-G0 結果勘誤 1（append-only；回應 Reviewer 第六輪 6705274437）

> `MG0_RESULT.md`、`MG0_PROTOCOL_v1_AMENDMENT_2.md` 已封存或已發布，**不修改原檔**。以下更正以本檔為準。

## E1 — Amendment 2 的標題用語

- **原文：**「寫於讀取任何真實 token 之前」
- **更正為：**「寫於正式 M-G0 排序評估之前；封存前有一次已揭露的 3 序列 smoke（§B5）」

## E2 — smoke 的精確描述

- **原文（§B5）：**「smoke 期間沒有看到任何 ρ、O、E、J 值」
- **更正為：** smoke 路徑**計算了** pair metrics，但只用來檢查數值是否有限，**沒有呈現或輸出**這些值（`mg0_run.py` 第 122–126 行）。

正確的說法是「未呈現 ranking metrics」，不是「完全未計算」。

## E3 — 撤回 `MG0_RESULT.md` §4.2 的檢定力算術

§4.2 寫道：「若效果集中在 6 條，每條約需 +0.15 ΔVUS」。這是把 v1 §5.1 的算術分攤又當成檢定力論證。Amendment 1 早已刪除這一類主張，我在結果文件中重犯了，現**撤回**。

撤回的理由：
- 這只是平均值的算術分攤，沒有考慮 VUS 上界、效果異質性、bootstrap 變異與混合傷害；
- 6 條尾端觸發序列是依無標籤分數選出的**機制描述子群**，不是評估母體。

41/45 不能預測增益，6/45 也不能宣告無價值。

## E4 — NAB 有標籤序列是 44 條，不是 45 條

`NABU/ec2_cpu_utilization_c6585a` 沒有任何 GT 事件，VUS-PR 無定義。MM-D 的既有結果也是 n = 44（`mm/mmd/out/mmd_summary.json`，NAB 對照 n = 44；`mmd_per_series_arm.csv` 中 labeled：NABDEV 11、NABU 33、A3 100）。

- M-G0 的 45 條（label-free）不受影響。
- M-G1 的主要估計量母體為 **44 條**（NABDEV 11 ＋ NABU 33），見 `MG1_PROTOCOL_v1.md` §2。
- Reviewer 第六輪 (a) 寫的「mean over 45 NAB series」依此更正為 44。這是資料事實的更正，不是事後剔除。
