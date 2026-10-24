# G2-P0 memory fidelity 診斷協定（5 條 A3，等待 owner 授權）

**狀態：v2 `G2P0_SEALED_AWAITING_OWNER`（2026-10-24）。** Reviewer 判為 `G2_P0_CONDITIONAL_APPROVAL`（6386373851），v2 完成其要求的兩項修補（見 §7）：在這之後才可執行 5 條序列的診斷，並且仍需 owner 授權。

v1 狀態：`G2P0_SEALED_AWAITING_OWNER`。 依據 Reviewer 6386081219：G2-D0 判為 REFRAME_ACCEPTED，但原本的 P0 草案沒有有效的對照組。

- 本檔、[g2_p0_harness.py](g2_p0_harness.py) 與無 forward 的測試證據（[results_p0_preflight/](results_p0_preflight/)）一起封存。
- 本檔**不授權**任何 forward，要等 owner 另外授權。
- **不授權**：20 條序列、G2 完整演算法、A4、新的 NAB 子集。PR #21 維持 Draft。

## 1. 問題：只分離「memory 來源」這一個因素

D0 的 P0 草案同時改了四件事：(a) reference memory、(b) fine 窗是否覆蓋整條序列、(c) 重疊聚合與時間對齊、(d) hybrid 校準。所以它無法量到 memory 本身的近似誤差。本協定的對照做法是：**固定同一組 K 個候選窗、同一份 fine 影像與 embedding、同一套上游 patch matching 與逐窗輸出，只改 memory 來源。**

```mermaid
flowchart LR
  IMG["G1 pilot 的 w28 影像<br/>(上游 preprocess 產生，記錄 SHA-256)"] --> ENC["CLIP_AD.encode_image<br/>每窗只編碼一次 → token 快取（私有）"]
  ENC --> MEM{"memory 來源（唯一的變數）"}
  MEM -->|F：全部 237 窗| FS
  MEM -->|FmK：去掉候選窗的 ±3 鄰近窗| FS
  MEM -->|U12／U25：均勻抽樣| FS
  MEM -->|H12／H25：粗尺度低分區抽樣，排除候選窗| FS
  COARSE["Phase R w240 分數<br/>(只用分數，不看標籤)"] --> CAND["K = 10 個不重疊候選窗<br/>(window-max 由大到小 greedy)"]
  CAND --> FS["上游 few_shot → harmonic_aggregation → 平均 → bilinear<br/>同一組候選窗、同一段程式"]
  FS --> VEC["逐窗 aggregate_anomaly_map 向量（240 欄）"]
  VEC --> FID["步驟 C：fidelity，各臂與 F 在同一窗上比較"]
  VEC --> LOC["步驟 D：局部 stitch（上游像素座標）→ align 映射<br/>→ 在被選點上與 w240 做 moment matching"]
  LOC --> HYB["hybrid AUPRC，對照 w240 與 F-local"]
```

## 2. 設定（事先固定）

- **序列**：A3Benchmark-TS2、4、5、13、23，也就是 pilot 名單的前 5 條（探索集）。
- **fine 影像**：G1 pilot 臂 B 由上游產生的 `<f>_line_img.npy`（w28、stride 7、240 px），每條都記錄 SHA-256。
- **模型**：`0be0fc5` 的 `CLIP_AD`（ViT-B-16-plus-240、laion400m_e31；checkpoint SHA 為 `f65b63da…`），kuo GB10，同一個 venv。
- **候選窗**：K = 10 個不重疊的 w28 窗。依 Phase R w240 的對齊分數算每窗的 window-max，由大到小 greedy 選出。**在看標籤之前就固定**，與 D0 的 R1 規則相同。
- **memory 臂**：抽樣臂各做 5 次，seed = 20261024 + 1000·序列索引 + 抽樣序號。

| 臂 | memory 內容 | 用途 |
|---|---|---|
| F | 全部 237 窗（原版；**包含被評分的窗本身**） | 參照組 |
| FmK | 237 窗扣掉所有與候選窗重疊的窗（候選窗 ±3） | **自加的臂**：分離「排除受評窗」與「縮小 memory」 |
| U12／U25 | 從 237 窗均勻抽 12／25 窗 | 子抽樣近似 |
| UX12／UX25（v2） | 在「不與候選窗重疊」的窗中均勻抽 12／25 窗 | **與 H 相同的排除規則、m、抽樣次數**；用來分離「低分區抽樣」與「排除受評窗」 |
| H12／H25 | 在「粗尺度 window-max ≤ 中位數，且不與候選窗重疊」的窗中均勻抽 12／25 窗 | D0 假設 H；可抽池 < m 時判 TECH |

## 3. 計量與判定（事先固定，不依標籤調整）

- **步驟 B：快取 parity**，0 次額外編碼。harness 的 F（全窗評分）經上游 stitch 與 align 後，必須重現 G1 pilot 上游的 `<f>_agg.npy`，max|Δ| ≤ 1e-4；否則判 **`P0_TECH_BLOCKED`**，表示快取與上游不等價。
- **步驟 C：fidelity**（診斷用）。在同一組候選窗上，比較各臂與 F 的逐窗 240 欄向量：
  - 逐窗 Spearman 的中位數；
  - argmax 欄位是否一致（|Δ| ≤ 9 px，約 1 點）；
  - std 比值與平均位移。
  - **FAITHFUL**：Spearman 中位數 ≥ 0.90，且 argmax 一致率 ≥ 0.80。
- **步驟 D：hybrid 效應**（探索性，用於判定）。
  - 合併方式：對候選窗做局部 stitch，使用與上游相同的像素步長 60 與 align 的 `linspace` 映射；未覆蓋的時間點保留 w240。在被選點上做 moment matching。
  - **gainₐ** = macro(hybridₐ AUPRC − w240 AUPRC)，**gain_F** 為 F-local 的同一個量。
  - **RETAINS**：gain_F > 0，且 gainₐ ≥ 0.5 × gain_F。
- **判定**：
  - **`P0_TECH_BLOCKED`**：parity 失敗、檔案缺失、可抽池 < m、編碼 > 2,000，或牆鐘 > 1 小時。
  - **`P0_INCONCLUSIVE`**：gain_F ≤ 0，也就是 F 的局部 refine 本身就沒有增益可保留。
  - **`P0_APPROX_VIABLE`**：U12、U25、H12、H25 中至少一臂 RETAINS。
  - **`P0_APPROX_STOP`**：四個抽樣臂都沒有 RETAINS。
  - FAITHFUL 與 FmK − F 的差距**一律報告，但不進判定**。
- **STOP 的範圍**：`P0_APPROX_STOP` **只否定「m = 12／25 的這幾種 memory 近似方案」**，不否定所有 coarse-to-fine 或 adaptive 路線。反過來，`P0_APPROX_VIABLE` 也**不代表**已經有安全的「何時不 refine」決策，或已具可發表的新穎性。n = 5，全部只是技術層級的結論。

## 4. 成本（診斷成本，不是部署預算）

- **實際的 CLIP 影像編碼**：每條序列的 237 窗各編碼 1 次，5 × 237 = **1,185 次**。所有臂與步驟 B／C／D 都重用這份快取，不再編碼。
- **快取等價的驗證**：步驟 B 對照 G1 已有的上游輸出，0 次額外編碼。
- **上限**：≤ 2,000 次編碼、≤ 1 小時。0 VLM、0 訓練。
- **與部署成本的對照**：真正部署時，F 臂本身就不可行（237 > 2× 預算 50），U／H 臂每條序列的成本是 m + K = 22 或 35 次，加上 coarse 的 50 次。
- 這 1,185 次是**診斷成本**：要建立 F 這個參照組，就必須完整編碼。

## 5. 無 forward 的前置證據（已完成，kuo CPU）

- **mock 測試**（[g2p0_mocktest.json](results_p0_preflight/g2p0_mocktest.json)）用固定隨機投影的 MockCLIP 替換上游子程序的 `CLIP_AD`，跑上游的 `main()`：
  - **T1**：上游與 harness 的輸出 max|Δ| = **0.0**；
  - **T2**：用全部窗做局部 stitch，與上游全域 stitch+align 的差距為 5.6e-17，覆蓋範圍內沒有 NaN；
  - **T3**：局部覆蓋只落在候選窗的時間範圍內；改用子集 memory 確實改變分數；H 與 FmK 都排除了候選窗。
- **run 路徑 smoke 測試**（[摘要](results_p0_preflight/g2p0_smoke_mock_summary.json)）：用真實的 w28 影像加上 MockCLIP，在 CPU 上完整跑一次 `run`。
  - 計入 1,185 次編碼，耗時 47 秒。
  - 因為 mock token 無法重現 G1 的分數，parity 差 0.11，按設計判為 `P0_TECH_BLOCKED`，代表防護有作用。
  - mock 的指標沒有意義，已刻意刪除。
- harness 的 SHA-256：`af8079c2…56c3f`。

## 6. 我對 Reviewer 提案的獨立判斷（不全盤採納）

1. **採納**：不再稱「上界」，改稱 counterfactual；只分離 memory 這一個變數；成本必須照實計入；F 的局部參照不能借用 G1 整段 stitch 好的分數；5 條序列、≤ 2,000 次編碼。
2. **補充 FmK 臂**：上游的 median memory **包含被評分的窗本身**（transductive）。H 臂同時改變了「memory 大小」與「排除受評窗」兩件事，沒有 FmK 就無法區分。FmK − F 也直接檢驗「G1 的增益是否來自 memory 比較乾淨」這個尚未隔離的假說（G1 每窗的事件密度從 1.55 降到 0.18）。
3. **以 RETAINS 而不是 FAITHFUL 判定**：F 本身含有被污染的受評窗，「和 F 很像」不必然是好事，例如 H 或 FmK 若比 F 更好，fidelity 反而會變低。所以 fidelity 只作診斷，判定看的是同一套局部合併下的 hybrid 效應保留比例。
4. **研究價值的保留意見**：即使結果是 VIABLE，NAB 長事件上的傷害與方法新穎性弱的問題都還在，P0 不會解決它們。我認為 P0 最有價值的部分是它**成本很低**（1,185 次編碼，GPU 只需數分鐘），而且附帶回答了一個**機制問題**（FmK vs F）。若 FmK 與 F 沒有差異、U／H 也 STOP，碩論的貢獻比較適合收斂為「評估與機制面的實證」，包括 Phase R 的精確重現、E1 的計數膨脹、w28 在 A3 PASS 但在 NAB FAIL、ACF 依週期選窗會選錯尺度，而不是硬推一個新方法。

## 7. v2 修補（回應 Reviewer 6386373851）

### P0-1：fail-fast 與預算安全

- **任何編碼之前**先檢查：
  - 5 條序列都有 G1 的影像與分數檔，而且每條都是 237 窗；記錄每條的 SHA-256；
  - 未啟用 `P0_MOCK`；
  - checkpoint 的 SHA-256 等於 `f65b63da…`；
  - CUDA 可用；
  - cache 目錄不存在，也就是全新的一次 run。
- **每條序列編碼後、下一條編碼前**立即檢查：F 的 stitch 結果形狀與 G1 相同、數值全部有限，且與 G1 上游 `_agg.npy` 的 max|Δ| ≤ 1e-4。不符就寫出目前為止的證據，判 **`P0_TECH_BLOCKED`** 並停止。**第一條就失敗時只花 237 次編碼。**
- **累積上限**：每條序列開始前檢查「已用編碼 + 237 ≤ 2,000」，以及牆鐘 ≤ 1 小時；執行入口另外加上 `timeout 1h`。
- 任何臂的分數出現非有限值，就判 TECH_BLOCKED。
- **沒有 fallback、不自動重跑**，失敗後不得修改閘門再跑。
- 輸出明列：encoder 種類（真實 CLIP_AD 或 MockCLIP）、實際編碼數、每條序列的快取 parity、`fallback: none`。MockCLIP 的結果一律帶 `MOCK_SMOKE_ONLY` 前綴，**嚴禁**當作 P0 的證據。

### P0-2：排除候選窗造成的混淆

- **新增 UX12／UX25**：與 H 用同一個「排除候選窗 ±3」的池、相同的 m、相同的 5 次抽樣、相同的 K 與 fine 影像，只是不限制低分區。重用 237 窗的 embedding，**額外 CLIP 編碼為 0**。
- **報告**：
  - H12 − UX12 與 H25 − UX25 的逐序列與 macro hybrid 差異；
  - FmK − F 的差異，代表 full-size memory 下的排除效應。
- **原本預登記的 `P0_APPROX_VIABLE`／`STOP` 判定集合不變**，仍是 U12、U25、H12、H25，只代表技術可行性。
- **H 的額外價值**另行判定（探索性，n = 5 不作正式推論）：**`H_BETTER_THAN_UX_m`** = macro(H_m − UX_m) > 0，且 5 條中至少 4 條為正。只有成立時，才可把「依粗分數選 memory」提為後續的機制假設。

### v2 的無 forward 證據（[results_p0_preflight/](results_p0_preflight/)，harness SHA-256 `8f66b96a…0954`）

- **mock 測試**：T1 上游 `main()` 與 harness 的 max|Δ| = 0.0；T2 為 5.6e-17；T3 新增 UX 的排除與大小檢查，全部 PASS。
- **smoke 1（fail-fast）**：MockCLIP 在 TS2 parity 不符，判 `P0_TECH_BLOCKED`，**只計入 237 次編碼**，下一條沒有被編碼。
- **smoke 2（完整路徑）**：只有在 MockCLIP 下才能啟用 parity 旁路，用來走完 8 個臂、H−UX 與 FmK−F 的報表。判定帶 `MOCK_SMOKE_ONLY:` 前綴，指標已刻意刪除。
- 5 條序列 fine 影像的 SHA-256 已記錄在 smoke 摘要中。真正執行時會再驗證一次。

### 核准範圍（Reviewer 的條件，照錄）

- 只執行 TS2／4／5／13／23 一次：計畫 1,185 次編碼，硬上限 2,000 次。
- 不得自動追加重跑，也不包含 20 條、A4、新的 NAB 子集、G2 方法、訓練或 VLM。
- 遇到 parity FAIL、雜湊或設定不一致、非有限分數、超支或超時，一律 STOP。
