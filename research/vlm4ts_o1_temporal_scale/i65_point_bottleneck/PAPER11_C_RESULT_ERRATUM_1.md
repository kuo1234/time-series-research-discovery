# PAPER11_C_RESULT 勘誤 1（append-only；回應 Reviewer 第十二輪 6735142724）

本勘誤以已提交的 `paper11_c/out/` 檔案為準。sealed runner 與結果檔都沒有修改，也沒有重算。

## E1：G3 超過 1e-6 的案例不只一條

依 `gate.json` 的 `detail.G3`（347 條新序列），**超過舊門檻 1e-6 的有 3 條**，最大差都正好是 4.784825e-6：

| 序列 | T | n | value_sha 前綴 |
|---|---|---|---|
| SMAP_G-2 | 9,839 | 160 | 735c0f84 |
| SMAP_P-4 | 10,392 | 170 | 6eb350b2 |
| SMAP_D-8 | 10,476 | 171 | 30128f1b |

- **為何原文只寫一條：** 第一次執行在 G-2 就停止；後兩條是在重跑中才出現。
- **原文更正：** 原文「SMAP_G-2，其餘更小」應改為「3 條為 4.78e-6，其餘 ≤ 7.23e-7」。≤ 7.23e-7 的最大值出現在 SMAP_A-1 與 SMAP_R-1。
- **G3 的整體分布：** 中位數 8.4e-8；94 條超過 1e-7。
- **原因仍未證明：** 「浮點差經 median 選擇放大」是 plausible hypothesis，不是已證明的根因。三條相同的最大差值同樣未解釋。

## E2：evaluator parity「OEWK vs MM-2（A4）」的範圍

- **錯誤：** `p11_evaluator_parity.json` 這一項報 n = 244。原因是 join 只用 `series` 交集，沒有先篩選 `benchmark = A4`，所以混入了 A3 與 NAB。
- **補充核對（A4 限定）：** 取 `mm2_per_series.csv` 中 `group = A4`、`arm = AP_k3_ovl` 的 100 列，與 `p11_per_series_arm.csv` 中 `benchmark = A4`、`arm = OEWK` 的 100 列，以序列 ID 配對。
  - 覆蓋 **100／100**；VUS、M1、M2 的 max\|Δ\| 都是 **0.0**。
  - 加上標籤前 G4 的逐向量 parity 最大值 0.0，A4 的一致性成立。
- **結論：** 這是顯示範圍的錯誤，不影響任何結果。

## E3：指標措辭

- **原文需更正：** 結果文件 §4 不應被讀成「C 在任何總體指標上都沒有改善」。
- **實際情況：** P1 的 **M1 +0.0282**、**M2 +0.0343**，CI 下界都 > 0。唯一事前主要指標 **VUS-PR 未確認**（INCONCLUSIVE）。S1 的 M1 為 −0.0334（HARM），M2 為 −0.0127（INCONCLUSIVE）。
- **不改主指標：** 不會事後改用 M1 或 M2 作為主要指標。

## E4：OEWK 增量的集中程度（描述，事後計算，無 CI）

**ΔOEWK = OEWK − FIXED（VUS）：**

| 類別 | Benchmark |
|---|---|
| GAIN | NAB Art +0.376、AWS +0.104、Tweets +0.072、MSL +0.102、SMAP +0.102、A3 +0.015 |
| INCONCLUSIVE | AdEx +0.001、Traffic −0.011、A1 −0.024、A2 +0.001、A4 +0.011 |

- **不是 11／11 全勝。**
- **事後的留一平均**（以各組平均計算，無 CI）：
  - 拿掉 NAB Art 的等權平均為 +0.0373；
  - 拿掉全部 NAB 為 +0.0344。
- **解讀：** 效果明顯集中在 NAB Art、NASA 與 NAB AWS／Tweets，不能寫成 uniform gains。
- **新穎性：** OEWK 的新穎性仍待處理，見 Reviewer 第十二輪 §3。
