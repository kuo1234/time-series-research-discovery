# I102｜偏離與追加紀錄

全部發生在 PROTOCOL 提交（`a9cdd54`）之後，依時間排列。

- **D1｜追加 B2 與 P（看過 2 base 的 A/B 乾跑後）。** 2×2 token swap 的單一交換格（query c＋reference c⁻ 等）把壓縮後與未壓縮的 renderer 混在一起：Q、R 各約 +10 IQR，交互作用約 −20 IQR。A 的加法分解因此不可解讀，只作「renderer 不一致」的證據。B 的 C(t) 也建在這個不一致的基線上。追加兩項：
  - **B2**：在各自自洽的序列內（c 與 c⁻ 各自 self 打分），算同時間點 E 與 NE view 的差，再減去夥伴序列在同一組 view／時間點的同一差（difference-in-differences）。
  - **P**：E 與 NE view 的 v_c − v_c⁻ 依強事件距離分段。

  預先聲明的判讀規則改用 B2 的 DiD 取代 B 的 C。原 A／B 仍照實報告。
- **D2｜Phase 2 候選 CWD（看過 2 base 的 B2 後設計）。** 依據 B2 的機制（視窗內 context、TILE 近乎無 context），用跨視窗差異識別 context 核，再做 readout 校正。β／核寬／margin 只用其他 base 的無標籤序列擬合（LOBO）。這是事後設計的探索臂，不是預先聲明的方法；同 6 base 既用於機制分析也用於評估，沒有獨立確認。
- **D3｜數值融合控制。** #99 的 `LMP_DIFF1`（0.5 rz(LMP) + 0.5 rz(NUM_diff1)）當作強數值融合基線。數值分數取自 `kuo:~/i96_r1/numeric/scores`（#96 匯入的 #95 numeric_core），與 P1 同 base、同條件。
- **D4｜matched-FP-budget oracle。** 改為對每條序列、每方法，在共同的 bg8 FP 預算（0.5／1／2／4%）下取最低純量 τ。這是 #101 e1 oracle 的對稱版，標籤感知、不可部署。
