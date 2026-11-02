# P1：重複異常 masking 與長事件自我遮蔽的合成否證設計（設計封存，2026-11-02；未執行）

> 狀態：**設計與生成器封存，尚未執行任何 encode**。執行需要 owner 另行授權 GPU（估計 42,195 次 encode，約 1 小時，0 API）。
> 依據：Reviewer review 5726309977 要求「獨立生成的合成 masking 否證測試」；MM-D/RXF 的 k=3 只是凍結候選，k=3 是否比 k=1 更抗 masking 從未被否證測試過。
> 生成器 [`p1_gen.py`](p1_gen.py) 與 MM-1 的 `mm_gen.py` 獨立：背景、異常形狀、T 與 seed 都不同。結構測試 [`test_p1_gen.py`](test_p1_gen.py) 為 `P1_GEN_TESTS_PASS 5942`（不讀任何真實資料）。

## 1. 要否證的主張
- **C1（MM 提案 v2 選 k=3 的理由）：** k=3 比 k=1 更能抵抗重複異常的 masking。
- **C2（RXF 的機制解讀）：** OEWK 的增益來自排除時間重疊窗口。由此可推出一個失效條件：事件長到在**不重疊**的窗口裡也出現時，OEWK 會自我遮蔽。

## 2. 由機制推導的計數模型（事前，不看任何結果）
- ViT4TS 的 patch 比對是 `d_ij = 0.5·min_r(1 − cos)`，對參考窗口內的位置不敏感。
- 在 w240/s60 下，一次異常的每個 16 點 sub-patch 會落在 **3–4 個**窗口裡，與事件長度 L 無關（`test_p1_gen.py` 已驗證）。
- 若有另一次相同波形的異常，且與 query 窗口相距 > 3 個窗口，它就給 OEWK 提供約 3–4 個可匹配的參考窗口。
- 因此，若只看計數，第 k 小的距離在 (R−1)·c ≥ k（c ≈ 3–4）時就會被遮蔽。
- **計數模型的預測：** k=1 與 k=3 在 **R ≥ 2 時都已被遮蔽**，所以 C1 不成立。
- 可能使預測失準的原因：
  - 每個窗口獨立做 min-max 繪圖，同一波形在不同窗口的垂直位置與縮放不同，patch embedding 會有差異。
  - 窗口邊緣的截斷。
  
  這正是實驗要量的東西。
- **長事件（C2 的失效條件）：** L = 480 時，事件內部的完全內含窗口 i 與 i+4 都在同一事件內，OEWK 允許的參考裡含有同一事件的其他部分。預測自我遮蔽：OEWK 相對 AP_k3_self 的增益消失。

## 3. 資料（`p1_gen.py`，BASE seed 20261102）
- T = 6000（97 個窗口）。
- 背景：
  - `TT`：兩個不可公約的週期 37/91 加上 AR(0.6) 噪音。
  - `RG`：兩種正常 regime 交替，區塊長 400–900。
  - `OU`：AR(0.99) 非週期。
- 每種背景 5 個 seed。
- 異常形狀：
  - `BUMP`：高斯形，+2.5 SD。
  - `BURST`：週期 8 的振盪，2 SD，Hann 包絡。
  - 同一序列內**每次重複都是完全相同的波形**（最強的 masking 壓力）。
- 擺放：離邊界 ≥ 300 點；兩次異常之間 ≥ 480 點；沒有任何窗口同時含兩次異常；不同次異常的窗口距離都 > 3（OEWK 不會把它們排除）。
- 實驗格：

| 區塊 | 因子 | 序列數 |
|---|---|---|
| H1 masking | R ∈ {1, 2, 3, 5} × L ∈ {30, 120, 240} × 2 形狀 × 3 背景 × 5 seed | 360 |
| H2 長事件 | R = 1，L = 480 × 2 形狀 × 3 背景 × 5 seed | 30 |
| H4 稀有正常模式 | R = 1，L = 120，另加一段**未標記**、只出現一次的 240 點正常 regime（週期 12，0.8 SD）× 2 形狀 × 3 背景 × 5 seed | 30 |
| 乾淨對照 | 3 背景 × 5 seed | 15 |
| **合計** | | **435 條，42,195 次 encode** |

## 4. Arm（全部凍結，不調參）
- **ViT4TS memory**（`mm1/mm_score.py`，sha256 與 MM-D／RXF 相同，不修改）：
  - M0（論文 median）
  - AP_k1_self、AP_k3_self
  - AP_k1_ovl
  - **AP_k3_ovl = OEWK**
  - AP_med_ovl
  - 渲染、w240/s60、FIXED 融合都不變。
- **原始數值的 memory matching 對照（先行研究的最簡版本）：**
  - `MP_k1`：STUMPY `stump`，m = 60，預設 exclusion zone，取最近鄰距離。
  - `MP_k3`：同上，`k=3`，取第 3 近鄰距離。
  - `DIFF`：|一階差分|。

## 5. 指標與統計
- 主指標：每條序列的 VUS-PR（TSB-AD `generate_curve(..., 'opt', 250)`，與 MM-D/RXF 相同）。
- 配對差的 bootstrap 以 (背景, seed) 為 cluster，共 15 個 cluster，重抽 2,000 次，取 percentile 95% CI。
- Masking 比：`MR_arm(R, L) = VUS(R, L) / VUS(1, L)`，在同一 (背景, seed, 形狀) 內配對。

## 6. 預先固定的判定（各自獨立的描述性標籤，不是 PASS/STOP 樹）
| 代號 | 規則 | 計數模型的先驗 |
|---|---|---|
| **H1a** `K3_ANTI_MASKING` | R ∈ {2, 3}、L ∈ {30, 120} 合併：VUS(AP_k3_ovl) − VUS(AP_k1_ovl) ≥ 0.02 且 CI 下界 > 0 → `SUPPORTED`，否則 `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **H1b** `MASKING_ONSET_R2` | 同一合併範圍：AP_k3_ovl 與 AP_k1_ovl 在 R=2 的 masking 比都 < 0.8 → `SUPPORTED` | `SUPPORTED` |
| **H1c** `K3_CROSSOVER` | 依 R 列出 k3 − k1；若 R=1 時 ≤ 0、R=2 時 > 0 且 CI 下界 > 0 → `CROSSOVER`（C1 的較弱版本） | 不成立 |
| **H2** `LONG_EVENT_SELF_MASKING` | R=1：G(L) = VUS(OEWK) − VUS(AP_k3_self)。G(480) ≤ 0.5·G(30)，且 VUS(OEWK, 480) < VUS(OEWK, 120) − 0.05 → `SUPPORTED` | `SUPPORTED` |
| **H3** `RAW_MP_COMPARATOR` | 描述：每個 R×L 格列出 MP_k3 − OEWK。若所有格的平均都 ≥ 0 → `RAW_MP_DOMINATES_SYNTHETIC` | 可能成立（MM-1 的原始週期模板勝過所有 ViT arm） |
| **H4** `RARE_NORMAL_FP` | 描述：各 arm 前 q 高分的點中（q = 標記事件點數），落在稀有正常段的比例。不比較 arm 之間的優劣，只標出適用範圍的限制 | 所有 memory arm 都高 |

- **解讀規則：**
  - H1a 為 `NOT_SUPPORTED` 時，MM 提案 v2「選 k=3 是為了抗重複異常」的理由視為**被合成否證**。P2 必須把 k=1 與 k=3 都列為主要比較或重新論證，且不得用已讀的 NAB 事後選 k。
  - H1a 為 `SUPPORTED` 時，只代表在這個合成構造下成立，不是泛化證據。
- 執行時的閘門：
  - 先封存不看標籤的分數 SHA-256，再讀 `manifest.json` 的事件。
  - M0 與 E-ALIGN FIXED 的 parity 必須在 1e−6 以內（沿用 MM-1 的閘門）。

## 7. 成本與授權
- 估計：42,195 次 encode（GB10 約 12.6 窗口/秒，約 56 分鐘）。patch 比對 n=97，每條序列為毫秒級。STUMPY 在 CPU 上執行。
- **需要 owner 授權一次性 GPU 執行**，上限 45,000 次 encode，0 API 呼叫，不用新資料。
- 未授權前只交付本設計、生成器與結構測試。
