# #98 R2｜P2 結果：自審、目標／幾何修正與 held-out 確認

依據：[`P2_PROTOCOL.md`](P2_PROTOCOL.md)（commit `e439168`，在任何 P2 訓練、encode、held-out 評估之前提交）；18 個 checkpoint 在 commit `f90646a` 凍結並寫入 hash，之後才 encode H1／H2 並打分。數字來源：`results/paired.csv`、`results/levels.csv`、`results/seed_spread.csv`、`results/decision.json`（`code/p2_analyze.py` 產生）。PR #99 維持 Draft，不 merge。

## 0. 結論

1. **P1 負遷移的主因已找到，修正後回收了大部分，但沒有完全消除。** P1 adapter 的殘差有 71%–95% 是「整個 view 共用的常數向量」，而且訓練梯度約 70% 來自 FQT 長事件。結果是改變不具局部性，強事件旁的弱事件被抹平；這在訓練生成器的 val 上就已發生，不只是生成器偏移（§1）。在新的 held-out H1-WS 上，EB+GP（A4）相對 P1 adapter 的 weak local AP **+0.172 [+0.123, +0.213]**、VUS **+0.062 [+0.044, +0.082]**，三個 seed 都為正。但相對原 ViT4TS（BASE_LMP）仍有 weak local AP **−0.095 [−0.171, −0.006]**、VUS −0.016 [−0.042, +0.013]。**判定規則 1「負遷移已修正」不成立。**
2. **H2-FREQ 有超過簡單融合的增量（規則 2 成立，但只有這一族）。** A4 − BASE_LMP 的 VUS **+0.142 [+0.085, +0.204]**；相對 `RK(LMP+NUM)` +0.182 [+0.119, +0.244]，相對 `RK(LMP+GO_STFT)` +0.166 [+0.103, +0.228]；三個 seed 皆 +0.13～+0.15。這個增量來自**合成監督的 CLIP-only token adapter**（A4 沒有 guide），訓練中又有概念相近的 FUP／FDOWN 事件。所以它是 synthetic-supervised 下「同類事件、不同生成器」的遷移，**不是 zero-shot，也不是時頻 guide 的貢獻**。
3. **時頻 guide 在 P2 設定下沒有增量，P1 的 BURST 線索沒有重現。** A5（Morlet）− A4 的 VUS：H1-WS −0.043、FREQ −0.072、PHASE −0.061，CI 都排除 0；BURST +0.005 [−0.076, +0.095]。A5 − A6（Morlet vs STFT）在所有 H 集合都為負，A5 seed 2 還出現崩壞。H2-BURST 上，最好的是簡單融合 `RK(LMP+GO_STFT)`：A4 比它低 −0.208 [−0.356, −0.080]，也比 BASE_LMP 低 −0.103 [−0.214, −0.016]。**停止時頻 guide adapter 這條路線。**
4. **成本守衛通過**：H1／H2 正常序列實測 point FAR 與 false episodes 都 ≤ BASE_LMP 的 1.1 倍，H1-WS strong coverage +0.042。但 WS 事件序列上的事件外 point FAR 增加 +0.062 [+0.044, +0.079]（§3.3）。
5. **建議**：不把 A4 當作原 ViT4TS 的安全替代（規則 1 不成立）。可保留為「頻率型事件的 synthetic-supervised 專用分支」的線索，但前提是處理 WS 弱定位代價與 LMP 讀出不匹配（§4 有事後線索，尚未確認）。本輪預算合計 1.41 GPU device-hours（保守計法）、3,528 張新 encode。

## 1. 自審：P1 為什麼負遷移（0 encode、0 訓練；`diag/summary.txt`）

| 發現 | 證據（P1 checkpoint，9 個） |
|---|---|
| 負遷移在**訓練生成器的 val** 上就發生，限於「強事件旁的弱事件」 | val WS weak local AP 0.256 → 0.09–0.18（9／9 下降）；val WEAK-only 0.685 → 0.78–0.83（上升）；E1 W-only 0.858 → 0.89–0.92，E1 WS 0.452 → 0.27–0.31 |
| 殘差主要是 **view 共模偏移**，改變不具局部性 | Δ 能量的 view 共模比例 0.71–0.95；相對殘差 0.6–19；E1-WS token 距離變化在各距離區間幾乎相同（MOR −0.032～−0.049） |
| 弱事件峰值被壓平、肩部被抬高 | E1-WS robust-z 剖面（P readout）：峰值 5.47 → 4.28，40–80 點 0.83 → 1.30 |
| 目標被長 FQT 事件主導，對「弱事件 vs 自己鄰域」沒有壓力 | 初始化時各事件梯度範數合計 FQT 約 70%；WS 弱事件的近鄰 pair loss 訓練後 0.180 → 0.213（沒有下降） |

程式審查：P1 guide 由 OWN canvas 計算，但對 min-max 仿射不變，與 raw guide 只差去趨勢線與窗邊 padding，所以不另做 raw guide 臂。詳見 [`erratum/P1_ERRATUM_P2.md`](erratum/P1_ERRATUM_P2.md)。

## 2. 實驗設計（摘要；全文見協議）

- 共同條件：凍結 CLIP、P1 架構（0.26M 參數，D 零初始化）、P1 的訓練資料（0 新訓練 encode）。新臂一律用 `VAL_BAL` 選 checkpoint（族別平均的 ½ point AP＋½ 事件 local AP）。
- **EB**：每個事件等權，每個事件的 pair loss ＝ ½ 局部負樣本（≤240 點）＋ ½ 遠處負樣本；族別平衡抽樣。**GP**：view 共模移除（Δ − mean_view Δ）＋正常序列 token OEWK 距離保持（w=1）。
- 臂：A1 P1 目標（只換 val）／A2 EB／A3 GP／**A4 EB+GP（預先指定主候選）**／A5 EB+GP+Morlet／A6 EB+GP+STFT，各 3 seed。
- **確認集（新 R2 seed，訓練前就固定）**：H1＝`i94_fixture` AR2/SEAS/RWS 的新 seed `202612993001–003`（9 base × 12 條件）；H2＝頻率夾具新 namespace、新 seed `202612994001–012`（12 base × 5）。共 3,528 張 encode。E1／E2 已曝光，只作描述。

## 3. 結果

### 3.1 水準表（seed 平均後對 base 平均；LMP readout）

| 臂 | H1-WS VUS | H1-WS weak local AP | H1-W VUS | H2-BURST VUS | H2-FREQ VUS | H2-PHASE VUS |
|---|---|---|---|---|---|---|
| BASE_LMP（原 ViT4TS） | 0.549 | 0.577 | 0.722 | 0.531 | 0.385 | 0.272 |
| BASE_P | 0.579 | 0.728 | 0.663 | 0.557 | 0.328 | 0.234 |
| RK(LMP+NUM) | **0.763** | 0.792 | 0.738 | 0.440 | 0.346 | 0.226 |
| RK(LMP+GO_STFT) | 0.513 | **0.860** | **0.815** | **0.636** | 0.362 | 0.252 |
| P1 AD-NONE（＝A1） | 0.472 | 0.310 | 0.743 | 0.481 | 0.486 | 0.332 |
| P1 AD-MOR | 0.466 | 0.312 | 0.783 | 0.547 | 0.495 | **0.346** |
| A2 EB | 0.486 | 0.371 | 0.750 | 0.464 | 0.502 | 0.337 |
| A3 GP | 0.489 | 0.326 | 0.642 | 0.415 | **0.557** | 0.309 |
| **A4 EB+GP** | 0.533 | 0.482 | 0.707 | 0.427 | 0.528 | 0.308 |
| A5 EB+GP+MOR | 0.490 | 0.378 | 0.565 | 0.432 | 0.456 | 0.247 |
| A6 EB+GP+STFT | 0.525 | 0.485 | 0.721 | 0.494 | 0.519 | 0.295 |
| RK(LMP+A4)（anchor 融合） | 0.549 | 0.529 | 0.759 | 0.489 | 0.474 | 0.300 |

**A1 與 P1 AD-NONE 完全相同**（三個 seed 的分數最大絕對差 0.0）：`VAL_BAL` 選到的 step 與 P1 val 相同（400／50／150），所以「只換 validation」的效果為 0。協議中 A1 對照的角色因此等同於 P1 AD-NONE。

### 3.2 預先登記的對比（VUS-PR／weak local AP；配對 bootstrap 10,000 次，單位 base；H1 n=9、H2 n=12）

| 對比 | H1-WS VUS | H1-WS weak local AP | H2-BURST VUS | H2-FREQ VUS | H2-PHASE VUS |
|---|---|---|---|---|---|
| K1 A4 − BASE_LMP | −0.016 [−0.042, +0.013] | **−0.095 [−0.171, −0.006]** | **−0.103 [−0.214, −0.016]** | **+0.142 [+0.085, +0.204]** | +0.036 [−0.008, +0.077] |
| K2 A4 − P1 AD-NONE | **+0.062 [+0.044, +0.082]** | **+0.172 [+0.123, +0.213]** | −0.054 [−0.121, −0.004] | +0.042 [+0.014, +0.073] | −0.023 [−0.060, +0.006] |
| K3a A2 − A1（EB） | +0.015 [+0.008, +0.022] | +0.061 [+0.044, +0.080] | −0.018 [−0.043, +0.009] | +0.016 [+0.005, +0.029] | +0.006 [−0.016, +0.031] |
| K3b A3 − A1（GP） | +0.017 [+0.002, +0.035] | +0.015 [−0.010, +0.046] | −0.067 [−0.143, −0.004] | +0.072 [+0.036, +0.108] | −0.023 [−0.069, +0.013] |
| K3c A4 − A1（EB+GP） | +0.062 [+0.044, +0.082] | +0.172 [+0.123, +0.213] | −0.054 [−0.120, −0.005] | +0.042 [+0.014, +0.072] | −0.023 [−0.059, +0.006] |
| K4a A5 − A4（Morlet guide） | −0.043 [−0.059, −0.029] | −0.104 [−0.122, −0.088] | +0.005 [−0.076, +0.095] | −0.072 [−0.105, −0.037] | −0.061 [−0.085, −0.038] |
| K4b A5 − A6（Morlet vs STFT） | −0.035 [−0.045, −0.026] | −0.107 [−0.139, −0.076] | −0.062 [−0.126, −0.004] | −0.063 [−0.100, −0.025] | −0.048 [−0.069, −0.028] |
| K5a A4 − RK(LMP+NUM) | −0.229 [−0.277, −0.181] | −0.310 [−0.454, −0.176] | −0.013 [−0.161, +0.136] | **+0.182 [+0.119, +0.244]** | +0.082 [+0.035, +0.147] |
| K5b A4 − RK(LMP+GO_STFT) | +0.020 [−0.009, +0.048] | −0.378 [−0.485, −0.272] | −0.208 [−0.356, −0.080] | **+0.166 [+0.103, +0.228]** | +0.056 [+0.011, +0.120] |

EB 與 GP 在 H1-WS 弱定位上**超加成**：單獨 EB +0.061、單獨 GP +0.015（CI 含 0），合併 +0.172。E1-WS（已曝光）方向一致：K2 weak local AP +0.141 [+0.098, +0.189]，K1 −0.196 [−0.322, −0.079]。

**機械判定**（`results/decision.json`）：

| 規則 | 結果 |
|---|---|
| 1 負遷移已修正（H1-WS） | **不成立**（K1 weak local AP 下界 −0.171 < −0.05；VUS 下界 −0.042 < −0.02；K2 成立） |
| 2 特定族增量且超過簡單融合 | **H2-FREQ 成立**；BURST、PHASE 不成立（PHASE 的 K1 CI 含 0；BURST 的 K1 為負） |
| 3 guide 增量／constant-Q 特異 | 三族皆不成立 |
| 4 代價守衛 | 通過 |

### 3.3 seed、門檻與代價

- 每個 seed 單獨看：H1-WS K2 weak local AP +0.233／+0.121／+0.161；K1 −0.052／−0.107／−0.127；H2-FREQ K1 VUS +0.144／+0.151／+0.131；BURST K1 −0.097／−0.118／−0.095。主結論在三個 seed 上方向一致。A5 seed 2 崩壞（H1-W weak local AP −0.517），seed 0／1 則接近 A4，說明 guide 臂不穩。
- 名目 LOBO 1% 門檻下的正常序列（A4 vs BASE_LMP）：H1 point FAR 1.25% vs 1.29%，false episodes 0.32 vs 0.42 /1k；H2 1.03% vs 1.02%，0.54 vs 0.61 /1k。H1-WS strong coverage 1.000 vs 0.958。
- 代價：H1-WS 事件序列的事件外 point FAR 增加 +0.062 [+0.044, +0.079]（A4 − BASE_LMP），weak recall +0.116 [+0.028, +0.213]。也就是說，在強事件存在時 adapter 讓更多事件外的點越過門檻；這與殘留的肩部抬升一致（下列剖面）。
- 描述性剖面（`results/profile_ws.csv`；H1-WS，robust-z 中位數，排除強事件 ±32 點）：峰值 0–4 點 BASE_LMP 3.26、P1 AD-NONE 3.15、A4 3.44；40–80 點分別 0.53、0.91、0.69。A4 把峰值補回、把肩部降低了一半左右，但仍高於原 LMP。

## 4. 事後觀察（未預先登記，僅作下一步假說）

- **讀出不匹配可能是殘留負遷移的一部分**：訓練用 P-scale 讀出，評估用 LMP。A4 的 P readout 在 H1-WS 相對 BASE_P：VUS +0.006 [−0.026, +0.042]、weak local AP −0.030 [−0.115, +0.074]，接近持平；FREQ +0.193 [+0.120, +0.275]、PHASE +0.061 [+0.029, +0.095]；BURST −0.151 [−0.291, −0.031]。A4[P] 的水準（H1-WS VUS 0.584、weak local 0.699；FREQ 0.521）也高於 BASE_LMP。因為 H 已經用過，這只能作為下一輪假說（「訓練與評估用同一讀出」），不能在本輪宣稱。
- `RK(LMP+A4)` 的 anchor 融合在 H1-WS VUS 持平，但 strong coverage 掉到 0.563（BASE_LMP 0.958），**不是安全的部署形式**。
- 數值融合仍是 WS 最強的選擇：`RK(LMP+NUM)` H1-WS VUS 0.763，比 A4 高 0.229。BURST 則是 `RK(LMP+GO_STFT)` 最強。adapter 只有 FREQ（和部分 PHASE）勝過它們。

## 5. 限制

- H1 n=9、H2 n=12 base，屬小樣本；沒有做多重比較校正（探索性）。H1 與 E1 生成器相同（seed 不同），所以不是生成器外推的證據；H2 與 E2 生成器相同、namespace 不同。
- FREQ 增量依賴 synthetic-supervised 的 FQT 訓練事件（FUP/FDOWN 與 FREQ 概念相近），不是 zero-shot，也沒有在真實頻率異常上驗證。
- GP 把兩個成分（共模移除＋距離保持）合併成一個因子，沒有分開消融。w_geo、局部半徑 240 都是事前固定，沒有掃參。
- 文獻僅依 `LITERATURE_P2.md` 的有限查核；殘差比例控制、事件分開平均、合成異常監督都是已知手法，**不宣稱新穎性**。

## 6. 預算與重放

| 項目 | 上限 | 實測 |
|---|---|---|
| 新 encode | 4,000 | **3,528**（GPU encode 18.1 s；建置 process wall 104 s） |
| 訓練 | — | 18 run，GPU busy 1,814 s（0.50 h）；smoke 20 steps 5.8 s |
| 打分 | — | 372 序列 × 27 模型，wall 3,076 s（LMP 讀出 10,044 次，CPU 2,977 s） |
| **GPU device-hours（保守：診斷、smoke、訓練、held-out 建置與整段打分 wall 全部算 GPU）** | 4 | **1.41 h** |
| 可訓練參數 | 1M | 255,233 |

重放（kuo）：`bash code/run_p2.sh` → `python p2_heldout.py ../heldout` → `python p2_score.py ../runs ../../pilot/runs ../heldout ../scores` → `python p2_metrics.py ../scores ../eval_rows_p2.csv.gz`；本地：`python code/p2_analyze.py results/eval_rows_p2.csv.gz results`。測試：`tests/test_p2.py`（5 項，kuo 上通過）。雜湊：`hashes_p2_checkpoints.sha256`、`results/scores_hashes_p2.sha256`；ledger：`ledger_training_p2.json`、`ledger_p2.json`；held-out 規格：`heldout/plan.json`（每條 raw／z／image／token sha256 與標籤）。打分前的一致性檢查：重新打分的 P1 checkpoint 與 P1 封存分數最大絕對差 0.0（408 個 key）；E1 的 NUM_knn1_m4 重算與封存值差 0.0。
