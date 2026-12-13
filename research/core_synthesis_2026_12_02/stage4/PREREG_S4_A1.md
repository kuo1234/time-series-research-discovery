# PREREG_S4 修正案 A1：比例式稀有度（解封前登記）

狀態：**已登記（記錄版）**——在 INCART／MCM 任何標籤解封與指標計算之前 commit 並 push。確認資料上 x05／x10／x30 三個臂都會 label-free 計算，但判準只用下列選定的 X。
日期：2026-12-07｜主模型：Claude Code（OpenCode 執行環境，claude-opus-5-5）｜Owner 已授權主模型自主決定後續實驗。

## 1. 動機（全部來自 DEV-A，已曝光資料）
- OEWK 的稀有度是「每參考視窗最小 patch 距離」取第 k=3 小。k 不隨序列長度變化；在異常反覆出現的序列上，同類異常會互相解釋。RareCLIP（ICCV 2025）與 MuSc（ICLR 2024）以比例式統計（最高 X% 相似度／最小 X% 距離的平均）估計稀有度。
- E15（DEV-A ≥3 事件的真實序列）與 E16（DEV-A UCR、E5 非 UCR 樣本）：見 `agents/S4_MAIN/MAIN_LOG.md`。
- X 選擇規則（在 E15／E16 完成前寫入 MAIN_LOG）：X ∈ {.05,.10,.30} 中取 DEV-A 聯集（group 去重、group 等權）上 PCW_xX 平均 VUS-PR 最高者；差 < .005 取較小的 X。**揭露：規則寫下時已看過 E15 前 28 條與 E16 前 54 條 UCR 的中間結果，不是盲選。**
- 套用結果（聯集 222 組）：PCW_x05 .701｜PCW_x10 .727｜**PCW_x30 .753**｜PCW_k3 .680 → **選定 X = 0.30**（與 RareCLIP 預設相同）。
- DEV-A 各清單（group 層級）：
  - UCR（E12，18 組）：PCW_k3 .658｜PCW_x30 .573｜raw k3 .433 → PCW_x30 − raw k3 +.140 [.089,.194]；PCW_x30 − PCW_k3 −.086 [−.148,−.036]。
  - 非 UCR 分層樣本（E5，39 組）：PCW_x30 .745｜PCW_k3 .692｜raw k3 .686 → PCW_x30 − raw k3 +.059 [.014,.110]。
  - 多事件（E15，185 組）：raw k3 .763｜PCW_k3 .678｜PCW_x30 .769｜raw x30 .793 → **PCW_k3 − raw k3 −.085 [−.108,−.063]**；PCW_x30 − raw k3 +.006 [−.011,+.024]；PCW_x30 − PCW_k3 +.091 [.067,.117]。ECG 族群（14 條，前 40,000 點）：raw k3 .556｜PCW_k3 .422｜PCW_x30 .643。
- **由此可預期主假說 H1（PCW k3 − raw k3）在 INCART（多事件 ECG）上可能失敗。** H1 與其判準不因本修正案改變。

## 2. 新增臂（label-free，在確認資料上補算；不改變 PREREG_S4 的任何既有臂、假說或判準）
- `AP_x30_ovl_PCW`（P-only；X=0.30）：與 M\* 相同，只把「第 3 小」換成「最小 ⌈X·m_q⌉ 個參考視窗距離的平均」（m_q＝允許參考視窗數）。
- 對照：`AP_x30_ovl`（raw，P-only）。

## 3. 新增假說（次要；不做多重比較校正，報告時明寫）
| 代號 | 內容 | 判準 |
|---|---|---|
| H6 | INCART：PCW-x30 − A1（raw OEWK k3，P-only） | 病患平均 VUS-PR 差 > 0 且 95% CI 下界 > 0 |
| H7 | INCART：PCW-x30 − M\*（PCW k3） | 差 > 0 且 CI 下界 > 0 |
| H8 | MCM：PCW-x30 − A1 | domain 平均 VUS-PR 差 ≥ −0.02 |
| H9（描述） | INCART／MCM：raw-x30 − A1；PCW-x30 相對 MatrixProfile、Sub-PCA 等 | 只報告 |

統計、指標、資料與排除規則同 PREREG_S4 §2–§3。
