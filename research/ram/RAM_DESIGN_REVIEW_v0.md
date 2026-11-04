# RAM-0 — Reliability-aware Memory（RAM）設計審查請求

> **狀態：docs-only 設計審查。未授權、未執行。** 0 GPU、0 encode、0 下載、0 新標籤讀取、0 調參。
> 基準：`main` **d75623c**；Paper-P0 修正後 PR #59 head **b03338e**；P3 結果 **ba37afc**；PR #55 head **0997d52**。
> 依 Reviewer 在 PR #59 review 5762959811 §5 的要求（「請勿開更多 Draft PR」），本設計只放在分支 `research/ram-design-review` 並以 Issue 請求審查，**不開 Draft PR**。
> 本文件不改變 Paper-P0 的判定：論文寫作（`THESIS_DRAFT_GO`）不需要等待 RAM。

## 0. 一句話

**RAM = 讓 ViT4TS 的自建記憶「知道哪些參考窗口不可靠」，用不看標籤的污染估計，決定跨參考窗口的聚合要多穩健（k1 → k3 → 下尾平均 → median），而不是像 OEWK 一樣把 k 固定為 3。**

「Reliability-aware Memory」這個名稱先前不在 repo、記憶或 Reviewer 文字中出現；以下定義是我根據現有證據提出的，owner 若另有指涉，請以 owner 版本取代 §2。

## 1. 動機：現有證據指出的同一個瓶頸

ViT4TS 的記憶是從**同一條測試序列**自建的，所以記憶本身含異常。已封存或已提交的結果顯示，最佳聚合器隨「記憶被污染的程度」改變：

| 證據 | 數字 | 來源 | 狀態 |
|---|---|---|---|
| UCR（每條恰 1 個事件）k1 優於預封存的 k3 | AP_k1_ovl 0.5153 vs OEWK 0.4826；S2 k3−k1 −0.0328 [−0.0470, −0.0206]；k1 勝 60、k3 勝 10 | `p3_summary.json`@ba37afc；逐序列重算 | 封存結果＋描述 |
| WSD（事件數中位數 4）k3 優於 k1，median 型最好 | S2 +0.0457 [+0.0273, +0.0670]；AP_med_self 0.6625 > OEWK 0.6464 | 同上 | 封存結果 |
| P1 合成：重複異常會遮蔽 k1 | H1a k3−k1 +0.0685 [0.036, 0.105]（R ∈ {2,3}）；R=1 時 k1 較好 −0.015 | P1 result fc617e8 | 合成、已封存 |
| P1 合成：kNN 對稀有正常模式誤報較多 | 前 q 名落在稀有正常段：kNN ≈ 0.60 vs median ≈ 0.45 | 同上 | 合成 |
| MuSc（影像 AD）偏好下尾平均 30% 而非 1-NN | MVTec 影像 AUROC 97.8 vs 96.8 | MuSc Table 4（文獻稽核） | 外部 |

**本輪新做的設計算術（唯讀，用已提交的 `p3_per_series_arm.csv`@ba37afc；事後、依標籤分層，只作描述）：**

| WSD 子集（依標註事件數） | n | AP_k1_ovl | OEWK（k3） | AP_med_ovl | M0 |
|---|---|---|---|---|---|
| 1 個事件 | 17 | **0.541** | 0.540 | 0.379 | 0.340 |
| 2–3 個事件 | 22 | 0.573 | **0.652** | 0.634 | 0.580 |
| ≥ 4 個事件 | 40 | 0.641 | 0.688 | **0.797** | 0.773 |

- 這張表在同一個 family 裡重現了「事件越多（記憶污染越重）→ 需要越穩健的聚合」的梯度：1 個事件時 k1 ≈ k3 ≫ median；2–3 個時 k3 最好；≥ 4 個時 median 最好。UCR 全部是 1 個事件，k1 最好，與此一致。
- **可得空間（oracle，依標籤逐序列選 arm，不可部署，只表上限）：**

| family | OEWK | 最佳固定 arm | 逐序列 oracle {k1, k3, med}（ovl） |
|---|---|---|---|
| UCR（82） | 0.4826 | AP_k1_ovl 0.5153 | 0.5177 |
| WSD（79） | 0.6464 | AP_med_self 0.6625 | 0.7431 |

  WSD 的逐序列上限比 OEWK 高約 0.097，比最佳固定 arm 高約 0.081；UCR 的空間主要就是「選 k1」（約 0.03）。
- **限制：** 這是在已讀資料上、依標籤事件數分層的事後描述；事件數是標籤量，RAM 本身不能用它。這張表只證明「若能不看標籤估出污染程度，就有東西可贏」，**不**證明這種估計做得到。

## 2. 候選定義（三個變體；本審查建議只推進 RAM-B）

記號：查詢窗口 i，參考窗口 j ∉ 時間重疊區（|i−j| ≤ 3，與 P2 相同）；d_ij = 查詢 patch 對窗口 j 所有 patch 的最小 cosine 距離（AP 系列已有）。

| 變體 | 機制 | 需要什麼 | 最近先例（見 `prior_art/`） | 碰撞 |
|---|---|---|---|---|
| **RAM-B（建議）** | **不看標籤的污染估計 → 選擇聚合強度**：每條序列先算 k1、k3、median（以及新增的 MuSc 型下尾平均 IA30）分數，用一個事先凍結的 label-free 統計量估計「被遮蔽的異常量」，據此選 arm（或在 arm 之間插值）| 只要每個 arm 的逐點分數；P1／P3 已有快取 → **0 encode** | MMPAD（固定 k、排除區）、MuSc IA（固定 30%）、AnomalyDINO batched（固定 α） | **PARTIAL**：固定參數的順序統計量是先例；**不看標籤地選 k／X 的規則**未找到（非窮盡） |
| RAM-A（二階段淨化） | 第一階段以穩健統計（k ≥ 3）給每個參考窗口可疑度，丟棄（A-hard）或降權（A-soft）後再算 k1 | 需要 patch token；只有 A3／NABDEV／NABU 有快取（`mmd_tokens_w240`，5.2 GB），UCR／WSD／P1 需重新 encode | ReMem（CVPR 2026 Findings）、SoftPatch（NeurIPS 2022）、InReaCh（ICCV 2023）、CleanCon（2026 預印本） | **DIRECT**：只能當有出處的遷移，不能主張二階段想法 |
| RAM-C（patch 可靠度） | 以 renderer 精確算出的墨跡佔有率加權 patch，降低空白 patch 的影響 | 需要 token 與 render 幾何 | ReMem DPFE、AnomalyDINO masking | PARTIAL–DIRECT；增量小 |

**為什麼建議 RAM-B，而不是 RAM-A：**
1. RAM-A 的核心想法被 ReMem 直接占據；RAM-B 的「label-free k 選擇」是文獻稽核找到的唯一真實缺口（但很薄）。
2. RAM-A 有一個已知的反效果風險：可疑度高的參考窗口裡也包含**稀有正常模式**；丟掉它們會讓稀有正常查詢看起來更異常。CleanCon 也報告「最乾淨的記憶不一定最準」。WSD ≥ 4 事件時 median 最好，正是 RAM-A 最可能傷害的 regime。
3. RAM-B 第一步可以完全用已有快取做，**0 encode**；RAM-A 在 UCR／WSD／P1 上需要約 82,297＋42,195 次 encode。

### 2.1 RAM-B 的 label-free 污染統計量（需在任何計算前凍結；以下為候選，供 Reviewer 選一）

機制預測：若有 R ≥ 2 個相似異常，k1 會被互相遮蔽（異常處 k1 分數低），而 k3／median 不會；若 R = 1，k1 與 k3 的高分區一致。所以「k1 與 k3 高分區的不一致程度」是一個不看標籤、由機制推出的污染訊號。

| 候選 | 定義 | 預測方向 | 已知風險 |
|---|---|---|---|
| S1 top-overlap | k1 與 k3 各自前 q%（q 事先固定）分數點的 Jaccard 重疊 | 重疊低 → 污染高 → 選更穩健的 arm | **E-HYB 教訓**：以上尾百分位為基礎的統計（κ = max/p99）曾方向錯誤；必須先在 P1 合成上驗證方向 |
| S2 rank-correlation | k1 與 k3 逐點分數的 Spearman ρ | ρ 低 → 污染高 | 對稀有正常模式也會降低 ρ，可能與污染混淆 |
| S3 masked-mass | Σ max(0, z(k3) − z(k1))（robust z）佔 Σ|z(k3)| 的比例 | 比例高 → 被 k1 遮蔽的量多 | 依賴標準化方式 |

選擇規則（候選）：以 P1 合成的已知 R 事先校準一個單調閾值表（例如 S → {k1, k3, IA30, median}），**只用 P1 校準，不用 UCR／WSD／NAB 校準**；校準後凍結，再看真實資料。

## 3. 假說與判定（草案，待 Reviewer 修正後才封存）

主要指標沿用 P3：Stage 1 raw 分數的 VUS-PR（TSB-AD `generate_curve(..., 'opt', 250)[7]`）。

| 代號 | 假說 | 判定草案 |
|---|---|---|
| H-B0（機制方向，P1 合成） | 污染統計量 S 與已知 R 單調相關，且 R=1 與 RARE 對照不會被誤判為高污染 | Spearman(S, R) > 0 且 95% CI 下界 > 0；RARE 對照的 S 分佈與 R=1 無差（事先設界）。不成立 → **STOP，不碰真實資料** |
| H-B1（取代選 k，P1 合成） | RAM-B 不比「每個 R 格最佳的固定 arm」差，且優於 OEWK | 所有 R 格 RAM-B ≥ 最佳固定 arm − 0.01，且合計 RAM-B − OEWK 的 CI 下界 > 0 |
| H-B2（真實資料描述，已讀） | 在 UCR／WSD 上，RAM-B 接近各 family 的最佳固定 arm | 只報描述值與 CI；**不構成確認**（UCR／WSD 是已讀資料，且其結果已啟發本設計） |
| H-B3（確認） | 在新的、來源可追溯的 family 上 RAM-B − OEWK > 0 | **CONFIRM_BLOCKED**：目前沒有乾淨資料（見 §5） |

必要對照（Reviewer 對 MM-3 的要求延續）：M0、AP_k1_ovl、OEWK、AP_med_ovl、**IA30_ovl（MuSc 型下尾平均，新增的歸屬基線）**、MP、POLY、DIFF；以及**隨機選 arm**（同樣比例隨機分配 arm，排除「混合本身」造成的增益）與 **oracle**（只作上限）。

## 4. 與既有結論的一致性檢查

- **不重開已關閉路線：** RAM-B 不是決策層／後處理調參（已關閉），也不是 E-HYB 的 vision × numeric 融合（`NO_NONINFERIOR_CANDIDATE`）；它只在 ViT4TS 自己的記憶聚合內部選擇，且選擇統計量由遮蔽機制推出。但它**本質上仍是一個 router**，E-HYB「label-free router 失敗」的教訓直接適用，所以 H-B0 必須先在合成資料上通過。
- **不改 OEWK 的封存主張：** MM-3 主判定仍是預封存 k3；RAM 是之後的獨立研究，不能回頭替換 P3 的主方法。
- **forking paths：** UCR k1 較好、WSD median 較好，都是在設計 RAM 之前就看過的。所以 UCR／WSD 只能是開發資料，RAM 在它們上面的任何數字都只能寫成 `EXPLORATORY`。

## 5. 資料與確認能力（誠實的上限）

| 資料 | 狀態 | 可用於 |
|---|---|---|
| P1 合成 435 條（OU／RG／TT；BUMP／BURST；R ∈ {1,2,3,5}＋RARE 30＋CLEAN 15；7 個 arm 的逐點分數已快取） | 已讀、已知真值 | H-B0／H-B1 的機制檢定（0 encode） |
| P3 UCR 82／WSD 79（7 個 arm 的逐點分數已快取，無 token） | 已讀，且已啟發本設計 | H-B2 描述（0 encode）；IA30 需要 d_ij，**快取中沒有** → 需重新 encode |
| A3／NABDEV／NABU（`mmd_tokens_w240` token 已快取） | 已讀、大量探索 | RAM-A／IA30 的 0-encode 描述 |
| SMD 720 條保留 channel | 同一 family；machine-disjoint ≤ 5 台；已依 label-presence 預篩 | **不建議使用**（Reviewer 5762959811 R2） |
| 新的獨立 family（例如 KPI／AIOps-2018，或 UCR 以外來源可追溯的資料） | 尚未取得 | H-B3 唯一可信的確認；**需要 owner 決定** |

因此 RAM 目前能達到的最高主張是：**「在合成機制檢定上成立、在已讀真實資料上描述性接近最佳固定 k」**。這比 OEWK 的 UCR 封存確認弱。依 owner 在 Issue #38 的標準，這仍值得作為一個有對照的探索章節，但不能寫成已確認的方法改進。

## 6. 分階段計畫與成本（全部待授權）

| 階段 | 內容 | 計算 | 前置條件 | 停損 |
|---|---|---|---|---|
| RAM-0（本文件） | 設計審查 | 0 | — | Reviewer 判定 |
| RAM-1a | 在 P1 快取分數上凍結 S 與選擇規則，檢定 H-B0、H-B1 | CPU、0 encode（kuo `p1_masking/scores`） | Reviewer 接受設計＋協定封存（推送＋SHA256） | H-B0 不成立 → STOP |
| RAM-1b | 在 P3 快取分數上做 H-B2 描述 | CPU、0 encode | RAM-1a 通過 | 描述性，無判定 |
| RAM-1c（可選） | 新的獨立合成產生器（新增稀有正常模式與不同 R），作為 Reviewer 允許的「獨立合成壓力測試」；並補 IA30 arm | GPU，約數萬次 encode（kuo GB10 上 2.9k 次約 20 s，量級為數分鐘） | owner 授權 GPU | 同 H-B1 |
| RAM-2 | 新 family 上的一次性確認 | 視資料而定 | owner 決定新資料來源＋另一次預註冊 | 依預註冊 |

## 7. 自我審查：我認為 RAM 最可能失敗的地方

1. **污染統計量可能分不開「重複異常」與「稀有正常模式」。** 兩者都會讓 k1 與 k3 不一致。P1 有 RARE 對照，所以 H-B0 能直接檢查；若分不開，RAM-B 應停。
2. **WSD 的 oracle 空間可能大多來自雜訊。** 逐序列 oracle 必然大於任何固定 arm（選擇偏差）；+0.097 不是可得增益。隨機選 arm 的對照用來量化這一點。
3. **router 的歷史紀錄不好。** E-HYB 和 S2 的 label-free 選擇規則都失敗過。RAM-B 的差別只在於統計量由遮蔽機制推出，這仍可能不夠。
4. **新穎性薄。** 即使成功，貢獻是「把 MMPAD／MuSc 的固定順序統計量改成 label-free 選擇，並與時間排除結合」，必須明確歸屬。

## 8. 請 Reviewer 回答

1. RAM-B 作為下一個研究候選是否成立？或 Reviewer 認為 RAM-A（ReMem／SoftPatch 遷移）更值得做？
2. §2.1 的 S1／S2／S3 選哪一個當唯一主要統計量？H-B0 的 RARE 對照界限應如何設定？
3. 在沒有新 family 的情況下，「合成機制檢定＋已讀資料描述」是否足以讓 RAM 成為論文的一節（標 `EXPLORATORY`），或應只列為 future work？
4. 是否同意本設計不開 Draft PR、只用分支＋Issue 審查，等設計通過後再決定是否開 PR？

## 附錄

- `prior_art/ram_prior_art.csv`（23 列；DIRECT 6、PARTIAL 8、BACKGROUND 9；`verified_from` 欄逐列標示讀取深度）與 `prior_art/ram_prior_art.md`。部分條目只讀摘要或搜尋片段；「未找到先例」不是窮盡結論。
- MuSc MSM 已核對到原始碼：每個其他影像取 patch 間 L2 最小距離，再取**最小 ⌊0.3(N−1)⌋ 個參考分數的平均**（`models/modules/_MSM.py`、`models/musc.py` 第 211 行 `topmin_max=0.3`）。這可以解掉 Paper-P0 prior-art 中「MuSc §3 聚合公式 `NOT_VERIFIED`」的一項，但要寫進論文方法章前仍需由論文正文再確認一次。
