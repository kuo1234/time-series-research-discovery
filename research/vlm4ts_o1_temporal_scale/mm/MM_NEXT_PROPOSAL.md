# MM 後續提案：ViT4TS memory 的修改與優化方向（依 MM-1／MM-2 證據排序）

> **已被 v2 取代（2026-10-31，MM-R）**：本版把 PCWK 列為主線，並寫了「唯一……」與「勝過 POLY」，這兩點都已更正，見 [MM_NEXT_PROPOSAL_v2.md](mmr/MM_NEXT_PROPOSAL_v2.md) 與 [mmr/MMR_RECONCILIATION.md](mmr/MMR_RECONCILIATION.md)。以下原文保留。

> 本文件是提案，不是結果。所有候選都必須先在**未讀資料**上預註冊驗證，才能做任何方法宣稱。新穎性一律標為 UNVERIFIED。

## 0. 外部評論逐點核對（不全盤接受）
| 評論主張 | MM 證據 | 判定 |
|---|---|---|
| 論文 all-pairs 值得重建 | NAB 上 Orion F1-max：NABDEV 0.546 → 0.595、NABU 0.500 → 0.552（約 +0.05，論文 NAB 為 +0.060）；Yahoo 約 0 | 部分重現（評估器不同，只作描述） |
| Self-contamination 要先量測，不能假設 | LOO（M1）在四組的 \|dM2\| ≤ 0.003；合成資料上 LOO 甚至略差 | 同意：不是動機 |
| Exclusion 應依時間重疊定義 | 只排除自身的 kNN 在 NABDEV −0.155、NABU −0.065（相對排除重疊版本） | 同意，而且是必要條件 |
| Window-diverse kNN | NABU 最佳（+0.083 [+0.036, +0.134]，F1-max 0.614，FP 103 → 38），也勝過 POLY | 同意，但只在非點異常資料上 |
| Phase-aware memory | 合成資料 +0.061；真實資料只在「每窗口週期數少」的日週期 Art 上有效（NABDEV +0.214，n=11）；A3/AdEx 的 P≈24 沒有效果 | 部分同意：適用條件比評論設想的窄 |
| 方向 C（temporal geometry） | 未做，與已 STOP 的 G2-FC 重疊 | 維持不開 |
| 題目「Contamination-Robust」 | 污染不是失效原因 | 不同意，應拿掉 |

## 1. 主線候選：PCWK（Phase-Conditioned, overlap-excluded Window-kNN memory）
- **定義（= MM 的 PH_k3_ovl，參數不變）：**
  - 對 query window i、尺度 s、token p，d_ijp = 0.5·min_r(1 − cos)。
  - 合法參考集合 V_i = {j : |i−j| > 3（時間不重疊），且若序列有週期（不讀標籤的 ACF，acf_h ≥ 0.3）則 j 與 i 同相位（tol 0.05P）}；同相位窗口少於 3 個時退回所有不重疊窗口。
  - 分數 = V_i 上的第 3 小 d_ijp；之後沿用 FIXED 的三尺度融合與 stitch。
- **為什麼是它：** 它是唯一在兩組 NAB 都顯著、在 A3/A4 也不傷的 arm（NABDEV +0.217、NABU +0.071、A3 +0.001、A4 −0.001）。它合併了兩個已分別驗證的機制：相位混合（MM-1 H2）與重疊窗口的自我匹配。
- **成本：** 不增加 ViT forward（每條序列只需 n 次 encode，上游是 2n 次）；pairwise 比對為 O(n²·N²)，在 GB10 上是毫秒到秒級。
- **先行研究風險：高。** 相關的有 MMPAD（exclusion-zone kNN）、Matrix Profile（排除 trivial match 的最近鄰）、MuSc（無標籤互評分）、VISTA（2D 表示加 PatchCore memory bank）、PaAno+（patch memory bank 加 kNN），以及傳統的季節性 profile 基線。可主張的不是新模組，而是一組可否證的機制條件：何時 median reference 會失效（相位混合、重疊自我匹配），以及這組修正只在那些條件下有效。
- **驗證方式（MM-3，需另外授權）：**
  - 在未讀的情境異常資料上預註冊 PCWK、M0、AP_k1_ovl、POLY、Chronos。
  - 主要指標：M2 與 VUS-PR；次要指標：Orion F1、FP。
  - 判定條件：PCWK − M0 的 CI 下界 > 0，而且不輸 POLY。

## 2. 次要候選
1. **相位對齊取代相位分組。** 日週期 P=288 有 24 個相位類別，同相位窗口很少。可以把 j 的 token 依相位差做水平位移（以 patch 為單位）後再比對，或改用 period-locked stride。後者會改變窗口契約，要和「不調 context」的規則一起審。價值：讓長週期序列也能使用全部窗口。
2. **依重複率調整 order statistic（recurrence-aware k）。** MM-1 顯示異常重複時 kNN 會 masking（LEVEL R=12 時 k1 比 M0 低 0.067），但 A3/NABU 沒有看到。只有在 holdout 出現重複的長事件時才值得做。
3. **原始數值 × vision 的 regime 融合（沿用先前的 R6）。** A3/A4 的 M1 差距 0.42–0.44 是 memory 補不了的；NAB 上 PCWK 勝過所有原始數值基線。兩者互補，可以考慮不讀標籤的路由，或 rank-max 融合。這是系統層級最有實用價值的方向，但必須和 raw-only 以及 max-fusion 基線比較，並使用未讀資料。
4. **工程面：向量化 LOO／phase median。** NABU 每條序列的 arm 計算要 33 s，主要花在逐窗口重算 median。可以排序一次後用遮罩取 order statistic；PCWK 本身只需要 pairwise 張量。

## 3. 端到端與資料
- Stage 1 換成 PCWK 後候選集合會改變，必須用同一套固定的 Delete-only VLM 規則重新執行，並同時保留 Stage-1-only 的結果。
- **holdout 資料：** 這 11 個資料集都已讀過。可能的 holdout 是 Yahoo A1/A2、NASA MSL/SMAP、TSB-AD 未用子集；它們的讀取狀態在紀錄中是 UNKNOWN，需要先核對 ledger，並由 owner 授權。
- **不做的事：** 不針對 A3/A4 的點異常繼續調 memory；不調 k、tol；不改 renderer 或 context。
