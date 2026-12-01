# #98 R2｜P2 自審診斷與有限 adapter 改良協議

狀態：**本檔在 P2 任何新訓練、新 encode 與 held-out 評估之前提交**（git 時間序見 PR #99）。append-only；之後的修正只在檔尾「修正紀錄」新增。PR #99 維持 Draft，不 merge。依據：Reviewer「P1 驗收與 P2 自主研究授權」留言。

本檔之前已做的事（全部 0 encode、0 訓練、只用 P1 凍結 checkpoint 與已曝光 E1／E2／val）：§1 的 D1–D4 診斷（`code/diag_p1.py`，結果在 `diag/`）、文獻重查（`LITERATURE_P2.md`）。這些診斷看過 E1／E2，因此 **E1／E2 在 P2 只作開發／診斷集，不作確認**；確認只看 §5 的新 held-out 集 H1／H2。

## 1. 自審：P1 為什麼在 E1 弱定位上變差（診斷結果）

| 診斷 | 結果（P1 checkpoint，3 seed 平均） | 判讀 |
|---|---|---|
| D1 分族 AP，訓練生成器的 **val**（in-distribution） | WS 的 weak local AP：BASE 0.256 → MOR 0.128／NONE 0.112／STFT 0.147（9 個 checkpoint 全部下降）；WEAK-only 的 weak local AP 反而上升（0.685 → 0.78–0.83）；val BURSTAMP point AP 0.755 → 0.30–0.43、FUP 0.660 → 0.82–0.96 | **負遷移不是（只是）生成器偏移**：在訓練生成器上、同一監督下，「強事件旁的弱事件」就已經變差。E1 的 W-only 也沒變差（0.858 → 0.89–0.92），崩的是 WS（0.452 → 0.27–0.31）。 |
| D2 殘差幾何 | Δ 的能量有 **71%–95% 是「整個 view 共用的常數向量」**（view 內 225 token 的平均 Δ；依集合／生成器平均：MOR 0.85–0.95、NONE 0.92–0.95、STFT 0.71–0.90）；相對殘差 ‖Δ‖²/‖x‖² 0.6–19；token OEWK 距離的 Spearman 0.86–0.93；k=3 reference view 的 Jaccard 0.70–0.82 | adapter 主要在做「每個 view 一個全域偏移」，等同對整個 view 重新定義 cosine 尺度，而不是逐 token 的局部修正。 |
| D3 E1-WS 欄位距離變化 vs 與弱事件的距離 | adapted − base 的 token 距離變化在所有距離區間幾乎相同（MOR −0.032～−0.049，含／不含弱事件的 view 都一樣） | 改變不具局部性：弱事件與其鄰域被一起壓縮，局部對比消失。E1-WS 的 robust-z 剖面：峰值（0–4 點）5.47 → 4.28，40–80 點肩部 0.83 → 1.30（P readout）。 |
| D4 訓練 loss／梯度分配（train 150 條） | 初始化時每個事件的梯度範數合計中 **FQT 約 70%**、WEAK 18%、WS 10–12%、STRONG 1–2%；WS 中弱事件的「近鄰負樣本」pair loss 訓練後沒有下降（0.180 → 0.213／0.198），遠處負樣本在下降 | 目標被長、35% 抽樣比例的 FQT 事件主導；排序損失對「事件 vs 遠處」有效，對「弱事件 vs 自己鄰域」沒有壓力，與 D3 的非局部改變一致。 |

另一個程式審查事實（寫入 P1 勘誤）：P1 的 guide 由 OWN canvas（detrend＋全序列 min-max）計算，但 STFT／MORLET 使用零 DC 核並除以全序列中位能量、RAWD 為 (z−med)/MAD，因此對 min-max 仿射映射不變；「OWN guide」與「raw guide」只差 detrend 線與 window 邊緣 padding。故本輪**不另做獨立 raw guide 臂**（預期與 OWN guide 幾乎相同；勘誤中驗證），把預算用在 D1–D4 指出的主要變因。

## 2. 文獻定位（詳見 `LITERATURE_P2.md`）

- 殘差比例控制（AA-CLIP 的 `λ·res+(1−λ)x`、CLIP-Adapter、Tip-Adapter）、獨立數值分支＋視覺融合（VETime）、短／長事件分開平均（VETime AWCL）、合成異常監督（Time-RCD、VETime）都是**已知手法**，本輪不主張這些的新穎性。
- 查核範圍內未見：以 window-disjoint reference kNN 排序為訓練目標、並對 token 殘差做「view 共模移除＋正常距離保持」的設定。這只是「未見」，不是新穎性主張；本輪的目的是判斷該機制是否能消除負遷移、且增量是否超過簡單對照。

## 3. 假說與要分離的變因

- **H-O（目標）**：事件長度與族別不平衡、且缺少局部負樣本，使 adapter 學到非局部的 view 級改變。介入 `EB`＝事件平衡排序損失（每個事件權重相同；每個事件的 pair loss ＝ ½·對「局部負樣本」＋ ½·對「遠處負樣本」）＋族別平衡抽樣。
- **H-G（幾何）**：無約束殘差的共模分量改寫 cosine 幾何，破壞原 LMP 的 reference ranking。介入 `GP`＝(a) view 共模移除：Δ ← Δ − mean_view(Δ)（view 內 225 token 平均）；(b) 正常序列 token OEWK 距離保持（相對 base 的距離蒸餾）。
- **驗證標準**：P1 的 val（事件序列平均 point AP）偏向長事件。P2 全部新臂改用 `VAL_BAL`（§4.3）。為分離「只換 val」的效果，保留 P1 目標＋新 val 的臂（A1）。
- guide 的角色在固定的 EB+GP 下重新檢查（MORLET、STFT），回答「目標修正後 guide 是否仍有 BURST 等時頻事件的增量」。

## 4. 臂、架構與訓練契約

### 4.1 共同凍結條件（同 P1）

CLIP 主幹、renderer、LMP／P 讀出、baseline 全部不變；架構同 P1（逐 token bottleneck MLP，hid 128，D 零初始化，≈0.26M 參數）；訓練資料同 P1（150 train／40 val 事件序列＝P1 已 encode 的 3,990 張、228 train／22 val 正常序列；4 個非 DEV 生成器）；lr 1e-3、wd 0.01、cosine 至 0.1×、最多 600 steps、每 50 steps val、patience 3、每 run 8 分鐘硬上限、batch 4 事件＋4 正常；tail loss（w 0.2）與殘差正則（w 0.05）同 P1。每臂 3 個 seed（0,1,2），抽樣只由 seed 與抽樣規則決定。

### 4.2 臂（6 臂 × 3 seed ＝ 18 run）

| 臂 | 目標 | 殘差 | guide | 用途 |
|---|---|---|---|---|
| A1 `P1O-FREE-NONE` | P1 排序損失、均勻抽樣 | 無約束（同 P1） | 無 | 只換 val 的參照 |
| A2 `EB-FREE-NONE` | EB | 無約束 | 無 | H-O 主效應 |
| A3 `P1O-GP-NONE` | P1 排序損失 | GP | 無 | H-G 主效應 |
| A4 `EB-GP-NONE`（**主候選，預先指定**） | EB | GP | 無 | 合併 |
| A5 `EB-GP-MOR` | EB | GP | MORLET（同 P1） | guide 貢獻 |
| A6 `EB-GP-STFT` | EB | GP | STFT（同 P1） | constant-Q vs 固定窗 |

P1 的 `AD-NONE`、`AD-MOR`、`AD-STFT` checkpoint 原樣重新打分作為「原 adapter」對照（不重訓）。

### 4.3 精確定義

- **EB 排序損失**（事件序列）：對序列中每個事件 e：P_e＝事件點；N_loc(e)＝距 e 的區間 ≤240 點、且不在任何事件 ±16 halo 內的點；N_far(e)＝其餘非 halo 點。`L_e = ½·mean_{P_e×N_loc} softplus(κ(s_n−s_p)/scale) + ½·mean_{P_e×N_far} softplus(·)`（某集合為空時只用另一項）；序列損失＝mean_e L_e。κ＝4，scale＝序列分數 IQR_{10–90}（detach），同 P1。
- **族別平衡抽樣**（EB 臂）：每步 4 條事件序列＝WEAK、STRONG、WS、FQT 各抽 1 條（族內均勻、無放回於該步）；P1O 臂沿用 P1 的均勻抽樣。正常序列抽樣兩者相同。
- **GP (a) 共模移除**：`Δ ← Δ − Δ.mean(dim=token)`，對每個 view 的 225 個 token；推論同樣套用。
- **GP (b) 正常距離保持**（正常序列）：`L_geo = mean_tokens ((d_adapt − d_base) / IQR_{10–90}(d_base))²`，d＝P-scale OEWK token 距離（`i96_core.oewk`，k=3），d_base 於訓練前對每條正常序列預先計算；權重 w_geo＝1.0（事前固定，不掃）。
- **VAL_BAL**（所有新臂的 early stop 與 checkpoint 選擇）：對 40 條 val 事件序列，序列分數＝½·（序列 point AP）＋½·（序列內各事件 local AP 的平均；local AP＝事件點 vs 距事件 ≤240 點、且在任一事件 ±16 外的點，tie-aware），先在族內平均，再對 4 族取平均。只用 val，不看任何評估集。

### 4.4 預算

| 項目 | 上限 | 計畫 |
|---|---|---|
| 新訓練＋對照 GPU device-hours（含 held-out encode 與打分，保守把整段 wall 計入） | 4 | 18 run × ≤8 min ≤ 2.4 h 上限；預期 < 1 h |
| 新 encode | 4,000 張 | **3,528 張**（§5） |
| 可訓練參數／候選 | 1M | ≈0.26M |
| seed | ≤3 | 3 |

## 5. 新 held-out 確認集（R2 新 seed；在 checkpoint 凍結並寫入 hash 之後才打分）

- **H1（DEV 型生成器、新 seed）**：`i94_fixture` 的 AR2／SEAS／RWS，seeds `202612993001–202612993003`（每個生成器 3 個 base，共 9 base；以 `make_base(gen, seed, idx, "R2P2_HOLD")` 直接建立，不經 `split_seeds`，不碰 DEV／CONFIRM／SMOKE／R3 seed）。每 base 12 條：`N0, N1, W|SPIKE4_a0.4, W|SHIFT32_a0.4`，以及 `WS|{SPIKE4_a0.4, SHIFT32_a0.4}|{SPIKE4_a5, SHIFT128_a3}|{NEAR, FAR}`（8 條）。108 條 × 21 = 2,268 張。
- **H2（頻率夾具、新 seed 與新 namespace）**：`frequency_fixture` 的生成器，`SEED_NAMESPACE = "i98:r2:frequency-pairs:heldout-p2:v1"`、`BASE_SEEDS = 202612994001–202612994012`（12 base × {N0, N1, BURST, FREQ, PHASE}）。60 條 × 21 = 1,260 張。
- 合計 168 條、3,528 張。訓練生成器（MULTISIN／SAW／PWLIN／AR1N）與 H1／H2 不相交；H1 與 E1 生成器相同但 seed 不同（測試 E1 型資料，不是生成器外推的新證據）。程式檢查 seed 不與任何既有 namespace 重疊。
- 每條：raw sha256、OWN、渲染、凍結 CLIP encode（fp32 保存），BASE_LMP／BASE_P 由同一 token 以封存讀出計算；NUM_knn1_m4（`p2x_numeric.knn_profile(prep(x),4,1)`）與 GO_STFT／GO_MORLET 由 raw 計算。

## 6. 評估與預先登記的對比

- 評估集：E1、E2（開發／診斷，已曝光）；**H1、H2（確認）**。指標與門檻同 P1（`i94_eval.evaluate`；LOBO 名目 1%，H1 由其餘 8 base 的 N0/N1、H2 由其餘 11 base 校準；實測 FAR 與 episodes 一併報；matched FAR 只作 oracle 診斷）。主指標 VUS-PR（LMP readout），次指標 weak local AP、weak recall、strong coverage、正常 point FAR／false episodes。統計：base 為單位、seed 先在 base 內平均、配對 percentile bootstrap 10,000 次（種子由 (set, contrast, metric) 雜湊決定）；同時報每個 seed 的配對差。CI 含 0 不是等價。
- 簡單對照（不掃參）：`BASE_LMP`、`BASE_P`、`NUM_knn1_m4`、`RK(LMP+NUM)`、`RK(LMP+GO_STFT)`、`RK(LMP+GO_MORLET)`、主候選的 anchor 融合 `RK(LMP+A4)`；P1 `AD-NONE/MOR/STFT`。

預先登記的對比（H1 的集合＝WS 條件；H2 的集合＝BURST、FREQ、PHASE 各自）：

| 代號 | 對比 | 回答 |
|---|---|---|
| K1 | A4 − BASE_LMP | 相對原 ViT4TS 的淨效果 |
| K2 | A4 − P1 `AD-NONE` | 是否修正 P1 的負遷移 |
| K3 | A2 − A1、A3 − A1、A4 − A1 | EB、GP 的主效應與合併 |
| K4 | A5 − A4、A5 − A6 | 固定目標後 guide 的貢獻、constant-Q 特異性 |
| K5 | A4 − RK(LMP+NUM)、A4 − RK(LMP+GO_STFT)（以及 A5 對同兩者） | 增量是否超過簡單融合 |

判定規則（結果出來後不改）：

1. **負遷移已修正（H1-WS）**：K1 的 weak local AP CI 下界 > −0.05 **且** VUS-PR CI 下界 > −0.02，**且** K2 的 weak local AP CI 下界 > 0。
2. **H2 特定族的特徵層增量**：某族 K1 的 VUS-PR CI 下界 > 0 **且** K5 兩個簡單融合對照的 VUS-PR CI 下界 > 0；只有 K1 成立而 K5 不成立 → 「增量被簡單融合涵蓋」，不宣稱方法增量。
3. **guide 增量**：某族 A5 − A4 的 CI 下界 > 0；再加 A5 − A6 下界 > 0 才稱 constant-Q 特異。
4. **代價守衛**：H1／H2 正常序列實測 point FAR 與 false episodes/1k ≤ 2× BASE_LMP；H1-WS strong coverage 下降 ≤ 0.05；未通過則寫「有增量但有代價」。
5. 1 不成立 → 主候選不可作為原 ViT4TS 的安全替代；若 2、3 也不成立 → 依 Reviewer 授權誠實收尾，停止此 adapter 路線。
6. E1／E2 的結果只用於描述與一致性檢查，不參與判定。不做多重比較校正（探索性）；不宣稱新穎性。

## 7. 交付

`reviews/p2/`：`code/`（`diag_p1.py`、`p2_train.py`、`p2_heldout.py`、`p2_score.py`、`p2_metrics.py`、`p2_analyze.py`）、`tests/`、`diag/`、`split_manifest_p2.json`、`hashes_p2.sha256`、`ledger_p2.json`、`P2_RESULTS.md`（中文，正負證據並陳）、`erratum/`（P1 勘誤）、`LITERATURE_P2.md`。checkpoint 存 `training/runs/`；token／分數大檔留在 kuo `~/i98_adapter/p2/`，以 hash 登記。

## 修正紀錄（append-only）

（無）
