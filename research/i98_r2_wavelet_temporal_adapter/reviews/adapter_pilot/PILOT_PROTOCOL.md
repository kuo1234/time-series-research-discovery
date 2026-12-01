# #98 R2｜有限 adapter pilot 協議（P1，Reviewer 6114996354 授權）

狀態：**本檔在任何訓練、評估與新 encode 之前提交**（git 時間序見 PR #99 commit 紀錄）。append-only；之後若有修正，只在檔尾「修正紀錄」新增並另 commit，不改本文。PR #99 維持 Draft。基準 HEAD `34d0ab4`（P0 勘誤 commit 在本檔之前）。

## 0. 要回答的問題

**凍結 CLIP layer-12 token 的「局部時頻條件化殘差修正」，是否在保留原始完整 LMP anchor 的前提下，帶來超過（i）原 LMP、（ii）簡單分數融合（rank／截斷 z 融合含同一個數值 guide）、（iii）同容量同監督的 CLIP-only adapter 的增量？** 若有，在哪個事件族、代價為何；若無，明確回報。此前 PR #99 與 rejudge1 全是分數層測試，從未測過特徵層 adapter。本 pilot 不以「Haar 必須先勝 FIR」為前提，也不預設小波有效。

## 1. 凍結與預算上限（Reviewer 設定）

| 項目 | 契約 |
|---|---|
| 凍結 | CLIP 主幹（ViT-B-16-plus-240，laion400m_e31，sha256 `8fb26589…`）、renderer（i94 `draw`，OWN canvas）、LMP／P 讀出（upstream `ViT4TSScorer.arms` OEWK、`i96_core.score_grid`）、所有 baseline 全部不變。禁止 full CLIP fine-tuning。 |
| 可訓練參數 | 每個候選 ≤ 1M（實際 ≈ 0.26M，見 §4；實際值與 FLOPs 寫入 ledger）。 |
| 架構 | 1 個主架構；**不加變體**（若之後要加，先在檔尾以修正紀錄登記機制理由，≤1 個）。 |
| seed | 每個臂 3 個固定 seed（0,1,2）；各臂使用同一批 train 抽樣序列（抽樣只由 seed 決定，與臂無關），即配對訓練。 |
| GPU | 全輪（含 encode、全部訓練與控制）≤ **4 GPU device-hours**（實際單卡 busy wall，非多進程加總）。每個訓練 run 硬上限 **8 分鐘**（共 15 run ≤ 2.0 h）加 encode；early stop；實耗寫入 ledger。 |
| 新 encode | ≤ **4,000** 張 global image。計畫 **3,990 張**（190 條事件序列 × 21 views），詳見 §2.3；不重編全庫；不碰 #94/#96 CONFIRM。 |
| CPU 工作 | LMP 讀出（upstream scorer 在 CPU）與評估不計 GPU，但耗時與 CPU 設定寫入 ledger。 |

## 2. 資料、split 與 reference visibility

### 2.1 快取盤點（已核查結構，未讀任何分數／標籤做選擇）

| 快取 | 內容 | 用途 |
|---|---|---|
| kuo `~/i96_r1/teacher/train_{coarse,z,meta}`、`val_*` | #96 的 **normal-only** 序列：每條 21 views 的 layer-12 global token（float16 `[21,15,15,896]`）與 OWN canvas windows；seeds `202612110001+`（train 400）／`202612120001+`（val 40），7 個生成器各約 1/7 | 訓練／驗證的正常序列（0 新 encode） |
| kuo `~/i96_r1/p1/run/tokens/{000..143}.npz` | #97 P1：6 個 DEV base（AR2/SEAS/RWS × seeds `202612010001/2`）× 24 條件的 global token（float32） | **評估集 E1**（不參與訓練／選模） |
| kuo `~/i98_r2/out/frequency_clip/tokens` | #99 頻率夾具 12 base × {N0,N1,BURST,FREQ,PHASE} global token（seeds `202612980001–12`） | **評估集 E2**（不參與訓練／選模） |
| `~/i96_r1/stageA`、`numeric` | DEV 30 base 封存 BASE_LMP／NUM 分數（無 token） | E1 的 BASE_LMP／NUM_knn1_m4 對照（比對自算分數作契約檢查） |

缺口：快取中**沒有任何含事件、且與評估 base 不相交的訓練／驗證 token**（teacher 是 normal-only，P1／頻率夾具是評估用）。合成事件監督需要新 encode，見 §2.3。

### 2.2 group split（以 base／seed／generator 為單位）

- **訓練與驗證只用與 DEV 生成器不相交的 4 個生成器**：`MULTISIN, SAW, PWLIN, AR1N`（排除 DEV 的 `AR2, SEAS, RWS`）。E1 的三個 DEV 生成器因此完全不在 train/val；E2 頻率夾具另有自己的生成器（季節正弦背景＋packet，`code/frequency_fixture.py`），不在 train/val 中。
- Train：teacher train 中這 4 個生成器的 **228 條**正常序列（seeds 在 `202612110001–202612110400` 內）。Val：teacher val 中這 4 個生成器的 **22 條**（seeds 在 `202612120001–202612120040` 內）。一個 base 的所有衍生序列（N0／事件序列）同在 train 或同在 val。
- 不跨 PR 重複：E1／E2 的 seed 與 teacher seed 在值與 namespace 上皆不相交（程式檢查：`tests/test_splits.py`）。#94／#96 CONFIRM seeds（`202612020001–10` 等）不讀、不生成。
- Reference visibility：每條序列的 kNN reference 只含**同序列**的 window-disjoint views（`|s_i−s_j|≥240`，與原 OEWK 相同）；訓練時不使用任何跨序列的 reference。Guide 以每個 view 的 240 點 window 計算（window 邊緣 edge padding，與 CLIP 看到的範圍相同），僅以全序列的中位數做尺度參考（OWN 本來就用全序列 min-max），不使用標籤、clean base 或其他序列。

### 2.3 新 encode 與合成事件（synthetic-supervised）

事件序列 = 重新生成 teacher base 的 raw x（`i96_train_data.series(gen, seed, split)`，生成後以 `pl.Own` 的 z 與快取 `*_z.npy` 逐 window 核對，不一致即中止）→ 注入事件 → OWN → 渲染 → 凍結 CLIP encode。

- **train 事件序列 150 條**（由 228 個 train base 以固定種子抽 150 個不同 base，各 1 條）；**val 事件序列 40 條**（22 個 val base，各 1 條，其中 18 個再加第 2 條事件）。**共 190 條 × 21 = 3,990 張** ≤ 4,000。事件 RNG namespace：`i98:r2:adapter-pilot:v1`，seeds `202612990101+`（先前未用）。
- 事件取樣（每條序列；比例固定，位置在 [150,1290] 均勻、strong 與 weak 的間距依 `SAME/NEAR/FAR = 24/120/300`、方向隨機）：
  - 25% `WEAK`：`SPIKE4_a0.4 / BUMP16_a0.5 / SHIFT32_a0.4 / VAR64_a0.06` 擇一（幅度乘以 log-uniform 0.7–1.4，不固定在 DEV 的精確幅度）；
  - 15% `STRONG`：`SPIKE4_a5 / BUMP64_a3 / SHIFT128_a3` 擇一；
  - 25% `WS`：一個 weak＋一個 strong；
  - 35% `FQT`（時頻事件族，本 pilot 自訂生成器，與 `frequency_fixture.py`、`run_freq.py` 的參數與背景皆不同）：在 base 上疊加持續振盪 `A·sin(phase(t))`，`A=0.15·R_b`，背景週期 `U(6,40)`；事件段長度 ∈ {48,64,96}，四型等機率：`FUP`（週期 ÷U(1.8,3)，相位連續）、`FDOWN`（週期 ×U(1.8,3)）、`PHASE`（事件段起點相位翻轉 π、終點翻回）、`BURSTAMP`（事件段振幅 ×U(2.5,4)）。
- 標籤 = 注入區間（含端點）；訓練時事件周圍 ±16 點為 halo，不當負樣本。標籤只用於 loss 與評估，guide 與 adapter 的輸入看不到。
- 這是 **synthetic-supervised**：frozen backbone 不是全方法 zero-shot。所有監督臂（含 CLIP-only、guide 對照）使用相同資料、相同 loss、相同預算（§5）。

### 2.4 評估集（只在 checkpoint 凍結並寫入 hash 後讀取，不用來選候選）

- **E1（exposed DEV，6 base × 24 條件）**：由 `i94_fixture` 以 seeds `202612010001/2` 重建 raw x，與 `plan.json` 的 `raw_sha256` 核對；標籤用 stageA `meta`。n=6 base，僅能給大尺度判斷。同生成器 base 數＝2 per gen。
- **E2（#99 頻率夾具，12 base）**：N0/N1/BURST/FREQ/PHASE。n=12。
- 本輪**不**生成獨立的 R2 held-out seed 評估集：4,000 encode 上限已被 §2.3 的訓練／驗證使用。這是一個範圍縮減，結論只限 E1／E2（皆為已曝光合成夾具）。

## 3. Guide（時頻條件）與實際支援

全部從 OWN canvas 座標 z（CLIP 實際看到的序列）以 §2.2 的方式計算；不是分數（無 kNN、無標籤）。每個 view 輸出 `[15 columns, 16 sub-positions × C]`，column c 對應 window 像素 `[16c,16c+16)`＝序列點 `s+16c…s+16c+15`（1 px/pt）。**guide 以原解析度（16 子位置）逐點輸入，不平均回 coarse column 後宣稱解析度提升**；本 pilot 也不宣稱逐點解析度提高。

| guide | 通道 | 實際支援（taps；`guides.kernel_supports`，由程式計算） |
|---|---|---|
| `RAWD` | 標準化 raw 值、標準化一階差分（signed log 壓縮） | 1–2 點 |
| `STFT` | 週期 P∈{4,8,16,32} 的 Hann 窗傅立葉係數模，固定窗長 LW=36（零 DC 增益） | 每個 band 36 taps；eff99 = 26/26/26/28（平均 26.5） |
| `MORLET` | 同 4 個週期的 Morlet 模（w0=3，constant-Q，σ=w0·P/2π，±3σ，零 DC 增益） | taps 13/25/47/93；eff99 = 7/14/28/56（平均 26.25） |

STFT 與 MORLET 的**平均 eff99 以整數 LW 對齊（`matched_lw()`＝36，測試 `test_guides.py` 檢查）**，中心同為 0 偏移，通道數同為 4；差別只在被測性質：固定窗 vs 支援隨週期增長。**不用 185 點 vs 32 點稱 matched**；本 pilot 的 MORLET 為了控制支援而刻意用 w0=3，與 `indep.py` 的 w0=6（185 點）不同，勿與之前 MORLET_E 結果直接比較。RAWD 不是支援匹配對照，是「普通 raw/diff guide」。

## 4. 架構（1 個主架構）

逐 token 的殘差 bottleneck MLP（保留原始 token 為 anchor，零初始化 ⇒ 訓練開始時輸出與原 token 完全相同，`P` 分數等於 `BASE_P`）：

```
x  : frozen token  [N,896]          g : guide of the token's column [Din]  (Din = 32 for RAWD, 64 for STFT/MORLET)
h1 = GELU( A x + B LN(g) + b )      A: 896→128 (no bias), B: Din→128
h2 = GELU( C h1 )                   C: 128→128
x' = x + s · D h2                   D: 128→896 (zero init), s: learnable scalar (init 1)
```
參數 ≈ 114,688+Din·128+128+16,384+114,688+896+1 ≈ **0.25–0.26M**（≤1M）。CLIP×guide 的交互通過 `h1` 的非線性產生。臂：

| 臂 | 設定 | 隔離的因素 |
|---|---|---|
| `AD-MOR`（**主候選**） | MORLET guide | — |
| `AD-STFT` | STFT guide（匹配平均支援） | wavelet 特異性（constant-Q vs 固定窗） |
| `AD-RAWD` | RAWD guide | 普通 raw/diff guide |
| `AD-NONE` | guide 輸入恆為 0（同架構同容量） | CLIP-only adapter（guide 是否有貢獻） |
| `AD-NUMONLY` | token 輸入置 0、以 MORLET guide 為唯一資訊（`x'` = 序列內中位 token + Δ(0,g)）；同 loss | 同監督的 numeric-only |
| 推論期消融（不重訓） | `AD-MOR` 檢查點分別餵入 guide=0、guide 循環平移 120 點（錯位） | CLIP×guide **對齊**交互、guide 的必要性 |

另外原樣報告：`BASE_LMP`（不變）、`BASE_P`、E1 的 `NUM_knn1_m4`、guide-only kNN（MORLET／STFT／RAWD 特徵本身，window gap 240，3 近鄰，全序列 conv，同 `indep.knn_profile` 的 kNN 規格）、固定融合（見 §6）。

## 5. 訓練契約

- Loss（每步 batch = 4 條事件序列＋4 條正常序列，取樣只由 seed 決定）：
  1. **排序損失**（事件序列）：以**可微的 P-scale OEWK**（`i96_core.oewk`，k=3、window-disjoint views、cosine/2、min over reference-view tokens）→ column 分數（top-25% rows，與讀出相同的 `grid_to_window_vectors`＋stitch）得 1440 點分數 s；正樣本＝事件點，負樣本＝非事件且非 halo 點；`mean softplus(κ·(s_neg−s_pos)/IQR_{10–90}(s))`，κ=4（序列內尺度，`detach`）。
  2. **正常尾端抑制**（正常序列）：`mean relu( (s−median(s))/MAD(s) − 4 )²` 於 top-2% 點，權重 0.2，防止以抬高尾端換排序。
  3. **殘差正則**：`0.05 · mean(‖Δ‖² / ‖x‖²)`。
  不使用 teacher cosine／重建 loss 作為成功判準。
- 優化：AdamW，lr 1e-3、weight decay 0.01、cosine 退火至 0.1×；最多 600 steps；每 50 steps 在 **val**（22 條正常＋40 條事件）評估 P-readout 的事件序列平均 point AP（tie-aware），patience 3（150 steps 無提升則停），取 val 最佳 step 為 checkpoint。所有選擇（step、normalization 常數）只用 train／val。
- 所有臂用**同一組超參數**，不掃參。lr 只在 smoke（≤100 steps、只用 train）顯示 train loss 完全不下降時**調整一次**，且在檔尾登記後才跑正式 run。
- 訓練讀出（P-scale）與評估讀出（完整 LMP）不同：評估時 adapted token 以原封存的 `ViT4TSScorer.arms(...,'OEWK')` 讀出（`AD_LMP`），同時報 `AD_P`（對應 `BASE_P`）。此不匹配是已知限制，列為風險。

## 6. 評估端點、對照與決策規則

評估契約同 #94/#97：同一 timeline／label／prefix；`i94_eval.evaluate`（point AP、VUS-PR、weak local／halo AP、weak recall／coverage、strong coverage、normal／benign point FAR 與 false episodes）；E1 的名目 1% 門檻由**其餘 5 個 base 的 N0/N1**（LOBO，各臂分開）校準，E2 由其餘 11 個 base 的 N0/N1 校準，**實測 FAR 與 episodes 一併報**；matched realized FAR 只作 oracle 診斷。統計：以 base 為單位，3 個 seed 先在 base 內平均，配對 percentile bootstrap 4,000 次；不把重疊點／窗當 iid；CI 含 0 不是等價。

固定分數融合對照（**不掃參**）：`RK`＝tie-aware percentile-rank 平均；`ZC5`＝robust-z 截斷 ±5 平均；對象為 `LMP + guide-only kNN(MORLET)`、`LMP + NUM_knn1_m4`（E1）、`LMP + AD_LMP`（anchor 融合，僅主臂與 CLIP-only）。

**預先登記的對比**（主指標 VUS-PR；次指標 weak-local AP（E1）、point AP）：

- C1 `AD-MOR(AD_LMP) − BASE_LMP`
- C2 `AD-MOR(AD_LMP) − RK(LMP, guide-only MORLET)`（簡單融合）
- C3 `AD-MOR − AD-NONE`（guide 的貢獻）
- C4 `AD-MOR − AD-STFT`（wavelet 特異性）
- C5 `AD-MOR − AD-MOR[guide 錯位 120]`（對齊交互）
- 集合：E1-WS、E2-FREQ、E2-BURST、E2-PHASE（共 4 個，不做多重比較校正，視為探索性）。

**判定規則**（先寫好，結果出來後不改）：
1. 「特徵層增量存在於事件族 f」＝在 f 上 C1、C2、C3 的 CI 下界皆 > 0，且 C5 的點估計 > 0。
2. 「增量具 wavelet 特異性」＝在 1 成立的族上 C4 的 CI 下界 > 0；否則稱「time-frequency guide 有增量但未證明 wavelet 特異」（C4 CI 含 0 不是等價）。
3. 代價守衛：E1-WS 的 strong coverage 相對 `BASE_LMP` 的下降 ≤ 0.05，且 E1／E2 N0/N1 實測 point FAR 與 false episodes/1k 皆 ≤ 2× `BASE_LMP`；任一不過則寫成「有增量但有代價」。
4. 若僅 C1 成立而 C2 或 C3 不成立 → 「增量已被簡單融合（或 CLIP-only adapter）涵蓋」，不宣稱 adapter 方法新穎性。
5. 其餘 → 「無特徵層增量／無法判定」，如實保留。三個 seed 的離散度與每臂 val 曲線一併報。
6. 文獻（PRISM、VETime、時頻 adapter 等）未在本輪獨立重新核對，**不宣稱新穎性**。

## 7. Ledger、hash 與測試

交付於 `reviews/adapter_pilot/`：`code/`（源碼）、`tests/`、`split_manifest.json`（train/val/事件序列 base 與 seed、事件規格、raw／canvas／token hash）、`ledger.json`（encode 張數與 wall、每個 run 的 GPU busy 秒數／steps／參數量／FLOPs／延遲、CPU 讀出耗時、總 GPU device-hours）、`hashes.sha256`（checkpoint、score、cache、輸入快取）、`ADAPTER_PILOT_RESULTS.md`（中文；正負證據並陳）。測試：guide 支援與尺度不變性、splits 不相交（base／seed／generator）、可微 OEWK 與 `i96_core.oewk` 一致、零初始化 adapter 的 `AD_P` 等於 `BASE_P`、事件生成標籤與注入區間一致、不讀 CONFIRM seed。

## 8. 風險（事先聲明）

- 事件類型與 E1 的 weak core 同家族（train 有 `SPIKE/BUMP/SHIFT/VAR` 的隨機化版本）：E1 是「同家族、不同生成器與 seed」的測試；E2 的頻率夾具家族與 train 的 `FQT` 概念相近但生成器、背景與參數不同。這是 synthetic-supervised，不是零樣本。
- 逐 token adapter 無跨 token 混合；時間脈絡只來自 CLIP token 與 guide 的 column 內 16 點。
- E1 n=6、E2 n=12 base：檢定力有限。
- P-scale 訓練 vs 完整 LMP 讀出不匹配。

## 修正紀錄（append-only）

（無）
