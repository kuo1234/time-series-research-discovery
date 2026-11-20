# CANDIDATE_RESCUE_PROTOCOL — 最小可否證實驗（草案，未封存、未執行）

狀態：**DRAFT / NOT SEALED / NOT RUN**。本輪沒有任何授權執行 F0 或 F1。本文件只把「若要回答 owner 的機制問題，最便宜且能推翻假說的實驗」寫到可以封存的精度。封存前須依 owner 決定，在 Issue #79 留言公告，封存後不可改 STOP 規則。

設計原則：先做**零 encode** 的 F0；只有 F0 的 H1 通過才考慮 F1（需新 encode）。F0 用的全部是已讀資料，所以**最好結果也只能是 EXPLORATORY**；它的用途是**否證**，不是確認。

---

## F0 — 零 encode、location 層級的 router 否證（CPU，kuo）

### F0.1 問題
在 paper-11 的 488 條已標註序列上，用 coarse pass 已有的逐層分數，`D6 = z_B6 − z_FINAL`（ROUTER_SIGNAL_AUDIT §1）是否比 final 層 coarse 置信、尺度差、|diff| 等簡單 router 更常把有限預算的 60 點 ROI 放在「fine view 實際救回的事件」上？

### F0.2 輸入（全部已存在；先在 kuo 上驗 sha，任何一項缺失 → `F0_DATA_BLOCKED`，不得改用其他資料）
| 輸入 | 位置（文件所述） | 用途 |
|---|---|---|
| E-READ stitched 向量 | `kuo:~/eread_20261114/run1/scores/<bench>/<series>.npz`，key `B3|…`、`B6|…`、`B9|…`、`FINAL|OEWK|P|TOP25|MEAN` 與 `FINAL|OEWK|LMP|TOP25|MEAN`；manifest `scores_manifest.json` | coarse router 的逐點分數 |
| Addendum B 融合向量 | 由上列向量與 T60P 依 `addB_metrics.py` 的 robust-z 規則重建 `Z2_DEPTH_MEAN`、`Z3_MEAN`；先對已提交 `addB_{DEV,HOLD}.csv` 的逐序列 VUS 做 parity（≤ 1e-6） | S_c、S_f |
| PXD-1 T60 向量 | `kuo:~/eread_20261114/pxd1_scores/`，key `T60_PONLY` | fine-everywhere 反事實（final 層、1 版、disjoint tile、transductive bank＝全部其他 tile） |
| DIFF | 由原始數值計算（`|x_t − x_{t−1}|`），與 E-READ addendum A 同定義 | 數值 router 與數值第二視角 |
| DEV/HOLD 切分 | `PR77/eread/eread_split.csv` | 兩半分開報告 |
| 標籤 | `g1_pilot_metrics.labels(...)`（`pxd1.py:141`） | **只用於 outcome**；在所有 router 分數與 ROI 集合寫盤並記 sha 之後才載入 |

可行性風險：kuo 上的 `run1/scores` 與 `pxd1_scores` 是否仍存在，本輪未驗證（`REPO_CONTRACT_AUDIT.md` 未驗證清單 1–2）。

### F0.3 單位、coarse 基準與 miss-pool（依紅隊審查修訂）
- **coarse 基準 S_c = `Z2_DEPTH_MEAN`**（INC 與 `B6|OEWK|P` 的逐序列 robust-z 平均；PR #77 Addendum B 已存）。理由：router 已經算出 B6，B6 融合是零額外 encode 的「免費」最強 coarse；以 INC 為基準會把「B6 分數本身」的增益錯記為 Zoom 的救回。INC 基準只作次要報告。
- **fine 融合 S_f = `Z3_MEAN`**（INC、B6P、T60P 三者 robust-z 平均；Addendum B 已存）。S_f 與 S_c 只差 T60P 一項，救回因此只歸因於 fine view。
- tile 網格 `[60i, 60i+60)`（與 T60 tile 對齊）；尾端 `T mod 60` 點不可選，列為不可救回。**格網平移 30 點**作為敏感度（tile 改為 `[60i+30, 60i+90)`，outcome 同步平移）。
- 告警門檻：各序列 `Q_0.99(S_c)`、`Q_0.99(S_f)`。
- **miss-pool**：`max_{t∈tile} S_c(t) < Q_0.99(S_c)` 的 tile。所有 router 只在 miss-pool 內排序與選取。這消除兩個循環：R_INC 不能靠選「已告警」的 tile 失分，R_UNC 不能靠門檻鄰近性得分。
- 預算 ρ ∈ {5%, 10%, 20%}，`K = ceil(ρ·⌊T/60⌋)`，**主預算 ρ = 10%**；離線 top-ρ（retrospective，不是因果串流）。

### F0.4 Router 臂（全部 label-free、事前固定；不得增刪）
| 臂 | miss-pool 內的 tile 分數 |
|---|---|
| R_RAND | 隨機，20 個固定種子平均 |
| R_PER | 等間隔 |
| R_DIFF | tile 內 max \|diff\| |
| R_INC | tile 內 max z_INC（final 層 coarse 置信；S2 `ccon` 的對應物） |
| R_SC | tile 內 max S_c（coarse 基準本身） |
| R_FINP | tile 內 max z_FINP |
| R_B6 | tile 內 max z_B6（「淺層分數本身」） |
| R_SCALE | tile 內 max (z_FINP − z_INC)（**不涉及深度**的尺度差對照） |
| **R_D6（主）** | tile 內 max (z_B6 − z_FINP)，z 為 `B6|OEWK|P` 與 `FINAL|OEWK|P` 的逐序列 robust-z |
| R_D6rank | 同上，但 z 改為逐序列 rank/T（變異數匹配對照） |
| R_D3、R_D9 | z_B3 − z_FINP、z_B9 − z_FINP（深度劑量對照，描述性） |
| R_D6⁺ | z_B6 · 1[z_FINP < Q_0.9(z_FINP)]（「淺層高、深層低」，描述性） |

尺度一致性說明：分歧在 P 尺度上定義，coarse 基準含 LMP；R_SCALE 與 R_SC 就是為此設置的對照。

### F0.5 Outcome（標籤只用於 outcome；在全部 router 分數、miss-pool、ROI 集合寫盤並記 sha 之後才載入）
- **rescuable 事件（exact）**：事件區間內 `max S_c < Q_0.99(S_c)` 且 `max S_f ≥ Q_0.99(S_f)`。
- **rescuable 事件（±8）**：同上，事件區間兩端各擴 8 點。兩種定義分開報，不混用。
- **rescuable tile**：每個 rescuable 事件只歸屬一個 tile＝事件內 `argmax S_f` 所在 tile（避免長事件跨多 tile 重複計數）；若該 tile 不在 miss-pool（理論上不會發生），記錄為異常並排除。
- **harmful tile**（描述性）：無事件、`max S_f ≥ Q_0.99(S_f)` 且 `max S_c < Q_0.99(S_c)`。

### F0.6 主要指標、可識別性門檻與 STOP（封存時凍結）
- **門檻 0（可識別性）**：rescuable 事件（exact）≥ 30 個；並且**非 Yahoo 族群** rescuable 事件 ≥ 30 個。前者不成立 → `F0_NOT_IDENTIFIABLE_ON_READ_DATA`（STOP，只報描述）。只有後者不成立 → 照跑，但結果一律標 **`YAHOO_ONLY_SCOPE`**，不得寫成一般機制結論。（已提交 `pxd1_per_series_arm.csv` 的 events 欄：Yahoo A1–A4 共 2,152 個事件，非 Yahoo 7 個 benchmark 共 197 個；rescuable 只會是其中一小部分，所以非 Yahoo 門檻很可能不成立。）
- **主指標 M1**：miss-pool 內「rescuable tile vs 其他 miss-pool tile」的序列內 AUROC，先在序列內計算、再 benchmark 內平均、再 benchmark 等權；只含至少一個 rescuable tile 的序列。DEV+HOLD 合併為**單一主檢定**，CI 用 benchmark 內以序列重抽的分層 bootstrap（B = 10,000，種子 79）。
- **次指標 M2**：ρ = 10% 時 rescuable 事件召回；M1/M2 依事件長度（1–4／5–16／>16 點）分層報告。
- **H1 通過條件（全部成立）**：
  1. 對 R_INC、R_SC、R_FINP、R_DIFF、R_SCALE 五個比較，`M1(R_D6) − M1(X)` 的 Holm 校正（族內 5 個）95% CI 下界 > 0，且點估計 ≥ +0.05；
  2. `M1(R_D6) − M1(R_B6)` 點估計 ≥ +0.03 且 CI 下界 > 0（分歧必須勝過淺層分數本身）；
  3. DEV 與 HOLD 各自的點估計方向與合併一致；格網平移 30 點與 ±8 定義下點估計方向不變；
  4. 在 1–4 點事件層之外（5–16 點）點估計不為負（排除「只是尖峰偵測」）。
- 任一不成立 → **`F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE`**：STOP selective zoom 與 F1，只保留描述。不得改預算、分歧定義、層或基準後再測。
- **H2 代理（只在 H1 通過時解讀）**：`S_sel` = S_c（未選 tile）／S_f（選中 tile），以 VUS-PR、exact point AP、固定 Q_0.99 門檻下事件 F1 比較：S_c、fine-everywhere S_f、同 ρ 的 R_SC／R_DIFF／R_RAND 選擇性。通過：ALL11 VUS 與 AP 同時勝過最佳同預算簡單 router ≥ +0.01（CI 下界 > 0），且非 Yahoo 族群等權 VUS 相對 S_c 不低於 −0.01。失敗 → `F0_H2_FAIL / DIAGNOSTIC_ONLY`。
- **事前預測（封存時凍結）**：H1 條件 1 會在 R_SCALE 或 R_SC 上失敗；門檻 0 的非 Yahoo 部分可能不成立，結果最多是 `YAHOO_ONLY_SCOPE`。若預測錯誤，照實記錄。

### F0.7 必報混淆與限制
1. **fine 分數用 full bank**：選擇性部署時拿不到；F0 的 rescuable 定義與 H2 代理都是樂觀版本。F0 無法做 bank 降級敏感度（需新 encode），留給 F1。
2. **robust-z 用整條序列**：選擇性部署時 fine 校準母體不同（ROUTER_SIGNAL_AUDIT §2.2）。
3. **事件長度**：短事件同時讓淺層偏離高、讓 Zoom 有用；R_DIFF 與 R_SCALE 是控制「只是尖銳度」的必要對照；另報按事件長度（1–4／5–16／>16 點）分層的 M1。
4. **benchmark 身分**：主指標為 benchmark 內計算後等權；另報「序列內 tile AUROC」（rescuable tile vs 其他 tile），排除跨序列族群差。
5. **已讀資料**：488 條全部曾在 E-READ／PXD-1／DX-2 中看過標籤；HOLD 不是盲測（PR #78 §1 第 1 點）。
6. `T60_PONLY` 是 PXD-1 八變體之一，曾在標籤可見下被選中（PR #77 Addendum A caveat）。
7. 只用 final 層 fine view（PXD-1 沒有 T60 的 B6 token）。

### F0.8 成本與交付
0 encode、0 GPU；kuo CPU。計算量是 488 條序列的向量排序與交集，屬分鐘級（估計，未量測）。**執行前第一步：在 kuo 上驗證 `run1/scores` 與 `pxd1_scores` 仍存在且 sha 與 manifest 一致**，否則 `F0_DATA_BLOCKED`。腳本 `f0_router_replay.py`（封存 sha）、`F0_PROTOCOL.md`、`F0_RESULT.md`、逐事件與逐 tile CSV（含 router 分數 sha，於載入標籤前寫盤）。封存→執行一次→結果，不重跑。

---

## F1 — 受控合成 fixture（僅在 F0 H1 通過後才可提出；需新 encode，需另行授權）

目的：在可控條件下補上 F0 無法回答的三件事——選擇性 bank 的可部署版本、淺層對正常尖銳結構的誤導（CE1）、長事件與漂移的傷害。

- **生成器**：沿用 E-CAUSE `cf_common.py` 的三個基礎族群；新種子區段 **8301–8310（DEV）／8401–8410（CONFIRM）**，與 E-CAUSE 8001／8101–8110／8201–8210 及 G2 保留 7201–7220 不重疊。
- **事件**：E-CAUSE 14 類，加三類負例（不標為異常）：(a) **斜率／幅度匹配的正常短脈衝**：與 SPK1/SPK4 同幅度、同最大斜率，但以固定週期在參考段也出現（＝正常模式）；(b) **正常 regime drift**：測試段中段起 level shift＋變異數 ×1.5，持續到結尾；(c) **長事件**：64 點事件（量 Zoom 對長事件的傷害）。
- **記憶合約**：兩種都跑，分開報：(i) transductive（同序列其他單位，`|i−j|>3`），(ii) reference-only（E-CAUSE）。
- **選擇性 fine bank**：被選 tile + 每序列固定 16 個隨機未選 tile（種子固定）作參考；k_eff = min(3, m)；bank 不足 3 則該 tile fallback 為 coarse 分數（記錄比例）。
- **臂**：與 F0.4 相同的 router，加 coarse-only、fine-everywhere（同 bank 規則）、uniform tile 同預算、INC+B6、數值 NK4R／DIFF。
- **主指標**：rescuable 事件召回（同 F0.5，但 S_f 用**選擇性 bank** 計算）與端到端 EVT／exact AP；負例 (a) 上的 router 選中率與誤報率；(b) 上的 FPR；(c) 上的 AP 變化。
- **STOP**：R_D6 在負例 (a) 上的選中率 ≥ 真事件選中率的 50% → `F1_SHALLOW_CONFUSED_BY_NORMAL_TRANSIENTS`；端到端相對 INC+B6 在 EVT 無增益（CI 跨 0）→ `F1_ZOOM_NOT_NEEDED_GIVEN_ROUTER_SCORE`。
- **成本（算術估計，未量測）**：每 base 測試段 2,400 點 → coarse 37 窗＋選擇性 ρ=10% 約 4 tile＋16 參考 tile；30 base×2 種子集合 ≈ 3.4k 張影像，GB10 上分鐘級。

## 不在本計畫內（明確排除）
新來源標籤確認；以 test 標籤選 ROI、門檻、層、權重；LoRA／訓練 router；無限臂 grid；主線 scorer 覆寫；G2 保留種子；PR 自動合併；因果串流版本（需另立協定：left-only 記憶、running 正規化）。


---

## 增補 2026-11-20：F0 v2 封存（只附加，以上原文未改）

Owner 於 Issue #79 留言 6907813422 授權 `F0_CONDITIONAL_GO`（PR #80 review 5915251656）。依其要求補強的 F0 協議為 **`f0/F0_PROTOCOL.md`（v2）**，本段以上的 F0 文字僅保留為 P0 草案紀錄，**執行一律以 v2 為準**。v2 補上：(a) 可定義性／benchmark N/A／Yahoo 與非 Yahoo 的 coverage 規則；(b) 單側 bootstrap p、Holm adjusted p 與 Bonferroni 同時下界的實作，未校正 CI 不得稱 Holm-adjusted；(c) 分列 final-only／coarse+B6／fine-only（1.061×）／full dual（2.061×）／routed（1.115×、補 bank 1.337×）成本，B6 matching 非零；(d) R_DIFF、R_SCALE、R_B6、R_SC、R_D6rank、格網平移與 exact／±8 全部保留；(e) F0 僅為 retrospective oracle-scoring 診斷，不具 streaming deployability。完整 v1→v2 差異見 v2 §13。程式與 SHA 見 `f0/SEAL.sha256`。`MANIFEST.sha256` 仍對應 369b5d6 的 P0 版本，未改寫。
