# 03 — TRAINING_OBJECTIVE_CANDIDATES：三個訓練目標及其失敗條件（Gate 3）

日期：2026-11-21。依任務書，Gate 3 只有在 Gate 1 顯示表徵訓練有合理必要時才進行。Gate 1（01 §2–§3）**沒有**找到這樣的必要性；
本文件仍把三個候選完整寫出，目的是讓每一個都有明確的「為何不做」與「什麼結果會讓它復活」，避免日後以新名稱重提。

共同符號：影像 x（240×240 灰階折線圖），凍結 CLIP 編碼器 E，插入位置 ℓ 的可訓練模組 A_θ（殘差 adapter：`h ← h + λ·A_θ(h)`，或 LoRA），
第 ℓ 層之後的 token `z_i(x; θ)`，i 為 225 個 patch 位置；每個 token 欄涵蓋 16 個時間點。

---

## A. Temporal Locality-preserving Representation

**假說。** 讓局部波形改變只影響對應時間欄的 token，可使 OEWK 的 patch 比對更集中在事件位置，改善 1–4 點事件。

**公式（normal-only，自監督擾動）。** 對正常窗口 x 與只改動第 c 欄像素的編輯 x̃（合法的正常局部變化，例如從參考庫取同相位片段替換）：
`L_loc = Σ_{i ∉ col(c)} ‖z_i(x̃) − z_i(x)‖² − γ·Σ_{i ∈ col(c)} ‖z_i(x̃) − z_i(x)‖²`（第一項壓抑遠端擴散，第二項維持局部敏感），加上
`L_keep = ‖z(x; θ) − z(x; 0)‖²`（防止偏離凍結表示太遠）。

| 問題 | 回答 |
|---|---|
| 正樣本／負樣本 | 無類別標籤；配對（x, x̃）由正常資料的局部替換產生 |
| 需要異常標籤？ | 否 |
| 合成異常？ | 否（但「局部替換」本身是一種注入器，模型可能學到替換的邊界特徵） |
| 正常罕見事件誤報 | 高風險：目標就是放大局部差異，正常尖峰與雜訊同樣被放大 |
| 特徵塌縮 | γ 過小會讓 token 對局部變化不敏感（塌縮到情境）；γ 過大會讓 token 只剩像素 |
| 為何 MLP／凍結讀出不能 | **其實可以**：TN-1 顯示 B6 已有最高的線性可解碼性，E-READ 顯示 `B6\|OEWK\|P` 已取得局部性的好處 |
| 需要改 ViT 內部權重？ | 只有在「局部性在 block 4–6 之間流失且無法由較淺層讀出取回」時才需要；E-READ 的單 patch 編輯探針顯示流失發生在 block 4–6，但 B3/B6 本身是可取得的凍結特徵 |

**關鍵障礙。** 16 點的 token 時間支持是由 patch 大小決定的；任何層內 adapter 都無法讓一個 token 只看 4 點。E-CAUSE 的主因（跨度 16→4 點，+0.450）只能靠改渲染／tiling 取得，而那已探索過（NOVELTY_INSUFFICIENT）。
**先例。** MoECLIP（patch 專家 MoE-LoRA）、ACD-CLIP（Conv-LoRA）、AA-CLIP（前 6 層殘差 adapter）都以層內適配強化局部性。
**判定：`SIMPLE_BASELINE_SUBSUMED`＋`PRIOR_ART_SUBSUMED`。**
**復活條件。** 出現一個凍結讀出（任何層、任何尺度）都無法取回、但像素層級存在的局部訊號（TN-1 Addendum A 中 probe(PIX 或 B0) − max probe(B3, B6, F) > 0.05）。

---

## B. Rendering-consistent Representation Learning

**假說。** 同一段原始波形在語義不變的渲染變化下，正常特徵結構應一致；學到這個不變性可降低正常變異、提高異常對比。

**公式。** 合法渲染變換 r ∈ 𝓡（例如：窗口相位偏移 1–15 點、線寬 1↔1.25 pt、y 範圍 ±5%、邊框有／無），建立時間對應 π_r（token i ↔ token π_r(i)）：
`L_cons = Σ_i (1 − cos(z_i(x), z_{π_r(i)}(r(x))))`，再加上防塌縮項（VICReg 式方差下限 `L_var = Σ_d max(0, 1 − std_d(z))`）。

| 問題 | 回答 |
|---|---|
| 正樣本／負樣本 | 正樣本 = 同波形不同渲染；負樣本 = 不同時間位置（或用方差項替代負樣本） |
| 需要異常標籤？ | 否 |
| 合成異常？ | 否 |
| 正常罕見事件誤報 | 中風險 |
| 特徵塌縮 | **主要風險**：一致性目標的最簡單解是忽略細節；小振幅異常正是「細節」 |
| 會不會壓低異常敏感度（Q4） | 會。y 範圍 ±5% 的不變性等於要求模型忽略約 12 px 的垂直差異，而 LO 尖峰只有 14.4 px |
| 為何不用凍結做法 | **凍結做法已存在**：E-CAUSE 的多視角（V4）在推論時對相位取平均，標準窗 +0.080、tile +0.108；相位多樣性 +0.050。測試時多視角平均就是「渲染一致性」的零訓練版本 |
| 需要改 ViT 內部權重？ | 否 |

**時間對應的困難。** 相位偏移 1–15 點時，token 格線與時間不再對齊，π_r 只能是插值對應，必然把 16 點跨度內的位置資訊模糊化——這正好是短事件需要的資訊。
**先例。** 一般的自監督不變性學習；VisionTS 顯示在時序影像上調 attention／MLP 會退步。
**判定：`TRAINING_OBJECTIVE_INVALID`**（目標與短事件敏感度直接衝突）＋`SIMPLE_BASELINE_SUBSUMED`（測試時多視角）。
**復活條件。** 能證明存在一組渲染變換，對所有目標事件類型都保持 ≥ 1 像素欄的可分差異，且在 TN-1 式 fixture 上同時提高 kNN 下的正常緊緻度與異常對比；目前沒有這樣的變換集合。

---

## C. Local–Context Compatibility Learning

**假說。** 讓模型判斷局部形狀是否符合全域波形情境，可偵測情境異常。

**公式（要避開已否決的三種契約）。**
* 不能是 `ẑ_local = g(z_context)` 的迴歸殘差 → 那是 CLP-1（`CROSSLAYER_RESIDUAL_CLOSED`）與 L2BT／FATE。
* 不能是「遮蔽目標後由情境檢索參考」→ 那是 G2（NO-GO），而且在 self-attention 之後遮蔽一定洩漏目標。
* 不能是 joint-vs-shuffled 相容性分類器 → 那是 G1A 的 NCE（NO-GO：不勝過 joint kNN 與 MLP predictor）。
剩下的唯一形式是**在像素層遮蔽、重新前向**的相容性：`L = BCE(s_θ(E(x_masked), patch(x)), 1) + BCE(s_θ(E(x'_masked), patch(x)), 0)`，x' 為另一個正常窗口。

| 問題 | 回答 |
|---|---|
| 正樣本／負樣本 | 正 = 同窗口的情境＋局部；負 = 不同窗口的情境＋局部（打亂配對） |
| 需要異常標籤？ | 否；但「不相容」由打亂定義，不是由異常定義 |
| 合成異常？ | 打亂配對是一種合成負樣本；模型可能只學到「這兩段不連續」（邊界接縫） |
| 正常罕見事件誤報 | 高：罕見但合法的局部形狀在任何情境下都被判為不相容 |
| 為何 MLP／凍結不能 | G1A 已顯示：在相容性問題上，凍結特徵上的 joint kNN 與 MLP predictor 不輸 NCE |
| 需要改 ViT 內部權重？ | 不需要；s_θ 可以完全在凍結特徵之上 |
| 成本 | 每窗 15 次遮蔽前向（G2 的成本），推論成本 ×16 |

**先例。** TimeRCD（patch 對情境的相對差異，合成監督）、PaAno（patch 時間連續性 pretext）、Anlu、L2BT／FATE。
**判定：`PRIOR_ART_SUBSUMED`＋`TRAINING_OBJECTIVE_INVALID`**（與 G1A／G2／CLP-1 沒有實質不同的訓練契約）。
**復活條件。** 無；除非出現新的、不經打亂或注入就能定義「不相容」的 normal-only 訓練訊號。

---

## 總表

| 候選 | 判定 | 決定性理由 |
|---|---|---|
| A 時間局部性 | `SIMPLE_BASELINE_SUBSUMED`、`PRIOR_ART_SUBSUMED` | token 支持由 patch 大小固定；局部資訊在 B6 已線性可取得；層內局部性 adapter 已有先例 |
| B 渲染一致性 | `TRAINING_OBJECTIVE_INVALID`、`SIMPLE_BASELINE_SUBSUMED` | 不變性目標與小振幅敏感度衝突；測試時多視角已是零訓練版本 |
| C 局部–情境相容 | `PRIOR_ART_SUBSUMED`、`TRAINING_OBJECTIVE_INVALID` | 只剩 G1A／G2／CLP-1 已否決的契約或其等價形式 |

**沒有候選通過 Gate 3。** 04 因此不建議執行任何訓練 pilot。
