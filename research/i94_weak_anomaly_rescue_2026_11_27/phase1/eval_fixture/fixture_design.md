# Issue #94 第一階段：共用評估器、管線與非飽和夾具（fixture_design）

> **範圍聲明**：本文件是 #94 研究第一階段「評估與夾具」軌的設計說明。所有 smoke 數字僅來自 **6 個 SMOKE base**（`202612019001/2`，不屬於 DEV/CONFIRM），為 **smoke／探索性**，不是確認結果；CI 為以 base 為單位的配對 bootstrap（B=2000）。DEV（30 base）只用於**不經 encode** 的幾何分析（僅讀數值與標籤，未讀任何 CLIP 分數）；CONFIRM 全程未產生。

## 1. 交付檔案

| 檔案 | 用途 |
|---|---|
| [i94_eval.py]({{artifact:5a2f974e-0553-46df-90bb-5dfef0e2ab8c}}) | 共用評估器（numpy/sklearn；TSB-AD 1.5 VUS-PR 鎖版本） |
| [test_i94_eval.py]({{artifact:6c220af3-6d16-41bb-b930-83a2e9b4dca8}}) | 46 項單元測試（評估器、夾具、normalizer；含 R3 archive 子集重放，需 `I94_R3_ROOT`） |
| [i94_pipeline.py]({{artifact:f533bc06-d8a2-47b9-b066-a4f81d1eaba6}}) | 可插拔 normalizer/renderer 的 scorer 包裝、閘門與時間投影／memory 檢查 |
| [i94_fixture.py]({{artifact:7918b604-4e35-4b2c-a3f9-b463611548b2}}) | 種子、事件庫、位置/phase 控制、設計表、條件生成 |
| [i94_geometry.py]({{artifact:f0bc0d91-f2f2-45a2-a07c-2837fa90a4c3}}) / [i94_geometry_summary.py]({{artifact:735beed9-3bd3-45f8-a4d8-1735caf5bcf6}}) | 不 encode 的幾何分析；結果 [geometry_dev.csv]({{artifact:fdb91fb8-1c9c-4e17-9975-a94b8fc4ae85}})、[geometry_summary.csv]({{artifact:4fed528a-91e3-465f-8790-220cb49cd135}}) |
| [i94_r3_replay.py]({{artifact:6edafab2-17f2-4b37-be4f-f0044fef9984}}) | R3 archive 重放（結果 [i94_r3_replay_report.json]({{artifact:4c43e502-3a7d-4b7f-b413-60ddf8a56a6d}})） |
| [i94_checks.py]({{artifact:25f466c6-0dd0-4e23-a4eb-9f611ae162c6}}) | kuo 上的閘門與 R3 平價檢查（結果 [i94_kuo_checks.json]({{artifact:d3867c22-cd95-4e06-bc0a-9640ec056f97}})） |
| [i94_smoke_run.py]({{artifact:97c10674-3517-46c8-963b-6a50e82e69e1}}) / [i94_smoke_eval.py]({{artifact:fe823b5c-acec-4544-ac22-b86b8ad79df5}}) / [i94_smoke_report.py]({{artifact:5bd6c9df-d7b9-4e57-99d1-90c221f93388}}) | smoke 打分、評估、彙整；表格 [smoke_summary.md]({{artifact:2c8d4c60-8267-44b1-8e6f-e0730ad2edac}})、[T1]({{artifact:bd42fb12-d509-4389-8cc9-d167c90b8b8b}})、[T2]({{artifact:19a18917-ad1c-4ead-b990-4c0e80d3e79c}})、[T3]({{artifact:9908c065-21fa-45d3-980f-2c419f9ec8d6}})、[T4]({{artifact:bec8acd9-99b8-4066-b36e-d4514371e237}})、[T5]({{artifact:d478705f-2c1f-4c2f-a353-ed17f77f5a95}})、[T6]({{artifact:badb2894-beae-4212-ba38-d9254c719069}})、[T7]({{artifact:e120130a-946e-4728-9c6e-b1127fb00ca3}})、[T8]({{artifact:2dbf208d-70be-4468-931d-bf7d9341352a}})；逐列結果 [smoke_eval_rows.csv.gz]({{artifact:e18aaf62-3870-408d-a42b-359dfe91bd63}}) |
| [i94_smoke_scores_meta.tar.gz]({{artifact:76670574-f9b3-4c58-9bce-cb216f2da813}}) | smoke 的 stitched 分數 NPZ、標籤/meta、run_summary（含 sha256 manifest） |
| [tsbad_basic_metrics_v1_5.py]({{artifact:063cc859-9827-4602-8b81-1ae32f92e013}})、[r3_common.py]({{artifact:cf60ae2e-18cb-4c0d-af0e-fa0ba0a85626}}) | 鎖定的 TSB-AD 1.5 `basic_metrics.py`（sha256 `1fcddedf…`）；R3 封存 `r3_common.py`（`211d291b…`，僅供測試/重放） |

使用方式（第二階段方法軌）：
```python
import i94_fixture as fx, i94_pipeline as pl, i94_eval as ev
sc = pl.ViT4TSScorer(VLM4TS_SRC, WEIGHTS, device="cuda")                 # frozen CLIP；encode 以影像 sha1 快取
base = fx.bases("DEV")[0]; C = fx.conditions(base, fx.WEAK_CORE, fx.STRONG_CORE, fx.POS_CORE)
nf = my_normalizer                       # normalize_fn(series)->(T,) 畫布座標 [0,1]（或 21 個視窗陣列）；renderer 同理 render_fn(vals,x0)->uint8[240,240]
s  = sc.score_images(pl.render_series(C["WS|SPIKE4_a0.4|SPIKE4_a5|FAR"]["x"], nf, render_fn), which=("M0","OEWK"))["OEWK"]
res = ev.evaluate(s, C["WS|SPIKE4_a0.4|SPIKE4_a5|FAR"]["labels"], calib_scores=[normal_scores], calib_source="pure_normal", far=(0.01,0.02))
```
第二階段新增方法只需提供 `normalize_fn`／`render_fn`／新 arm；打分流程、快取、評估、統計不變。

## 2. 評估器契約（`i94_eval.py`）

**標籤**：`{"T","kind":anomalous|normal|benign,"events":[{"id","cls":weak|strong,"start","end"}]}`（半開區間）。

| 指標 | 定義 |
|---|---|
| `ap_all` | 全序列 point AP：所有事件點為正、其餘為負（sklearn tie-aware） |
| `ap_weak_masked` | **R3 契約**：正例=弱事件點；負例排除每個事件 ±16。`buffer=16` 與封存 `neg_mask` 一致；用 `mask_spans` 讓 W-only 序列共用其配對 WS 的 Neg 集合 |
| `ap_weak_halo` | 同上，但另一類事件（及 `mask_spans`）以**一個視窗(240)**為邊界排除：強事件會使所有與它重疊的視窗內所有點分數升高，±16 會把這圈 halo 留在負例中 |
| `ap_weak_local` | 負例只取弱事件 ±240 內且在任何事件 ±16 之外：衡量弱事件在自己鄰域內是否被定位 |
| `ap_strong_*` | 以上三者的強事件版本（強事件 guard） |
| `vus_pr_all` | TSB-AD 1.5 VUS-PR（vendored，sha256 鎖定；window=16 → 每側延伸 8；**不是 ±16 指標**） |
| `er_diag_weak` | R3 的 ER，**僅診斷**（非 recall；iid 期望 k/(k+1)） |
| `recall_{weak,strong,all}@far`、`joint_recall@far` | 事件層級：事件 ±`tol`(預設 8) 內 `max(score) > τ` 即命中（嚴格 `>`）；`joint` = 同一序列弱、強皆命中 |
| `cover_*@far` | 事件點中分數 > τ 的比例（描述） |
| `far_point@far`、`fa_episodes@far`、`fa_ep_per_1k@far` | 事件 ±tol 之外的點 FAR；不碰任何事件 ±tol 的 alarm episodes（間隔 ≤8 合併） |
| `far_point_halo@far`、`fa_episodes_halo@far` | 只計離所有事件 > 240 的 alarm（排除事件自身 halo） |

**門檻合法性**：τ = 校準點中「恰好 ≤far 的點超過 τ」的分位（嚴格 `>`；同分不超額）。`evaluate` 要求 `calib_source ∈ {pure_normal, same_base_normal, pooled_other_bases_normal}`；校準標籤若含事件、為 benign/anomalous、或校準序列與被評序列相同，一律 `IllegitimateCalibration`（有測試）。校準必須用**同一方法**（同 normalizer/arm）打分的正常序列。

**統計**：`by_base` 先在 base 內平均，`paired_bootstrap` 以 base 為單位重抽（B=2000，種子 `202612990001`）；`boot_mean_ci` 與封存 `r3_metrics.boot` 逐位相同（有測試）。時間點不作獨立單位。

### 2.1 R3 重放驗證（[i94_r3_replay.py]({{artifact:6edafab2-17f2-4b37-be4f-f0044fef9984}})，結果 [json]({{artifact:4c43e502-3a7d-4b7f-b413-60ddf8a56a6d}})）
- 兩階段 archive：**60/60 NPZ 的 sha256 與 `run_summary.scores_manifest` 相符**（stage1 30、stage2 30），無缺漏。
- 以 `i94_eval` 的 tie-aware masked weak AP 重算：stage1 **3600/3600**、stage2 **9720/9720**（共 13,320，含 S-only 強事件 guard）與已提交 per-base CSV 在 6 位有效數字下完全一致（最大差 4.97e-7＝CSV 捨入）；ER 3600/3600 一致；36 個 cell 的 dAP 與 95% CI 重現誤差 5.2e-7。
- 與 R3 勘誤一致：跨標籤同分在封存資料中為 0，舊 AP 與標準 AP 無差別；新評估器有單元測試涵蓋「同分舊偏差」。

## 3. 管線與時間投影／memory eligibility（kuo GB10，[i94_kuo_checks.json]({{artifact:d3867c22-cd95-4e06-bc0a-9640ec056f97}})；`smoke_out/run_summary.json` 內亦重跑）
| 檢查 | 結果 |
|---|---|
| R0 renderer 與上游 `draw_image` | 3 個視窗像素差 0 |
| G1 `harmonic_fast` vs 上游（isin(idx) 修正） | max\|d\| 1.4e-17 |
| G2 M0 arm vs 上游 `few_shot`+harmonic | 2.8e-17；G3 有限值/長度 1440 通過 |
| **R3 平價**（`AR2_202611260001`，OWN/D1/FULLFIX/DTFIX，M0/OEWK/REF） | stage2（kuo GPU）5 條件×3 arm **max\|d\| = 0（逐位相同）**；stage1（本機 CPU）≤ 1.7e-6，Spearman = 1.0 |
| M0 median 記憶 vs 獨立 numpy 實作 | max\|d\| 8.9e-8 |
| OEWK（k=3、\|i−j\|>3）vs 獨立 numpy 實作 | max\|d\| 1.2e-7；`\|i−j\|>3 ⇔ 視窗不重疊` 對全部 21×21 成立 |
| OEWK 重疊排除（探針） | 重疊的完全複本 → k=1 距離 0.136（不可見）；視窗不重疊的複本 → −1.8e-7≈0（可見） |
| stitch 時間投影 | 合成 map 在 t∈{130,721,1000,1439} 還原為 exactly one-hot（argmax 與位置一致、長度 1440） |
| 端到端（SMOKE，6 base，T7 [csv]({{artifact:e120130a-946e-4728-9c6e-b1127fb00ca3}})） | S|SPIKE4_a5：FIXED M0/OEWK argmax 偏移中位 +1.0，100% 在 ±8 內；**ORIG（idx+1 membership）系統性偏左，中位 −6.0 點**；長 SHIFT128 的分數峰在平台邊緣（偏移≈−59＝半長），非投影錯誤 |
| ORIG vs FIXED（T8 [csv]({{artifact:2dbf208d-70be-4468-931d-bf7d9341352a}})） | FIXED 較佳：弱事件 masked AP W-only +0.06 [0.02,0.11]、WS local +0.06 [0.04,0.07]；ap_all +0.14～+0.18；VUS-PR +0.06～+0.12 |

`D1_SAFE`（零/近零分位距安全）：detrend 後全距 ≤1e-9·scale → 常數畫布 0.5；q 範圍 <1e-6·全距 → 退回 min–max→[0.1,0.9]；非退化時與封存 `D1` **逐位相同**（有測試，且與封存 `D1` 在零序列上會產生 NaN 的行為區分）。`Own` 對 R3 `norm_windows` OWN/D1/D2/FULLFIX/DTFIX 逐位（或 1e-12）相同。

## 4. 夾具設計（`i94_fixture.py`）

**基底**：沿用 R3 三族 AR2/SEAS/RWS（T=1440、窗 240、步 60＝21 view），但用**新命名空間 `i94:`** 與新種子（`SeedSequence([seed, sha256("i94:<gen>:<ns>")])`），不與 R3 的 `202611260001–10`、`202611269001`（命名空間 `r3:`）重疊（`assert_disjoint_from_r3()` 與測試；同整數種子在兩命名空間下序列不同）。
**種子**：DEV `202612010001–10`×3 族＝30 base（探索）；**CONFIRM `202612020001–10`×3 族＝30 base（保留；`bases("CONFIRM")` 需 `unlock=CONFIRM_TOKEN`，只在協議凍結後使用，本軌從未產生其序列）**；SMOKE `202612019001–2`×3 族＝6 base（僅 smoke）。評估 bootstrap 種子 `202612990001`。
**事件庫**（振幅以 R_b＝detrend 後無事件基底全距為單位）：SPIKE{L}、Hann BUMP{L}、暫時性 SHIFT{L}（平台，2 點斜邊）、VAR{L}（額外白雜訊 sd=amp·R_b）。
**位置**：強事件放在弱事件的左/右（每 base 隨機），以兩事件 span 間距 gap 分類：SAME 24、NEAR 120、FAR 300（≥240 ⇒ 不共享任何 view；測試驗證 FAR 的 `n_views_both_any=0`、SAME ≥1）。強事件位置只依（強設計, 位置類）決定，與弱設計無關，故 **S-only 與對應 WS 位置完全配對**（guard 配對差不受位置混淆）。
**Phase / coverage 控制**：弱事件中心 `c_w = 4q + ph`，`ph = base 序號 mod 4`（DEV 分佈 8/8/7/7；stride 60≡12 mod 16，各 view 看到的 patch phase 為 {ph, ph+4, ph+8, ph+12} mod 16，故 `ph` 是可分層的完整 phase 類）。每個條件的 meta 紀錄 `n_views_weak_full/any`、`n_views_both_any/full`、`oewk_ref_strong_share`（弱事件所在 view 的 OEWK 參照中含強事件的比例）、`m0_strong_share`，供分層與記憶污染分析（標籤端資訊，打分器不讀）。
**其他序列**：N0（基底本身＝所有事件序列的正常版本）、N1（獨立正常實現＝REF bank／校準；`N2…` 可追加更多）、BEN_LVL（永久位準 +0.8R_b）、BEN_AMP（變化點後波動×2，連續）。
**設計表**（`WEAK_CORE × STRONG_CORE × POS_CORE`；`full` 層另加 BUMP32_a0.5、SPIKE4_a0.8、SPIKE4_a0.5、SHIFT64_a1、SHIFT128_a1、SHIFT128_a8）：

| 層 | 弱事件（amp×R_b） | 強事件 |
|---|---|---|
| core | SPIKE4_a0.4（＝R3 弱 spike）、BUMP16_a0.5、SHIFT32_a0.4、VAR64_a0.06 | SPIKE4_a5、BUMP64_a3、SHIFT128_a3、BUMP64_a0.8 |
| 位置 | SAME / NEAR / FAR（`POS_LITE`＝SAME+FAR） | |

每 base core 為 4 W + 48 WS + 12 S + N0/N1 + 2 benign＝68 條件，約 1,400 次 encode／normalizer（去重前）。

## 5. 幾何分析如何決定設計（不 encode；30 DEV base；[geometry_summary.csv]({{artifact:4fed528a-91e3-465f-8790-220cb49cd135}})）
弱事件在 240 px 畫布上的像素高度（中位數）：

| 弱事件 | 強事件 | κ(中位) | 弱 px (W-only) | 弱 px OWN | 弱 px D1 | 弱 px FULLFIX | 強事件被 D1 裁切比例 | 被 FULLFIX 裁切比例 |
|---|---|---|---|---|---|---|---|---|
| SPIKE4_a0.4 | SPIKE4_a5 | 5.7 | 96 | 17 | 79 | 96 | 1.00 | 1.00 |
| SPIKE4_a0.4 | BUMP64_a3 | 3.5 | 96 | 27 | 23 | 96 | 0.00 | 0.74 |
| SPIKE4_a0.4 | SHIFT128_a3 | 3.9 | 96 | 24 | 20 | 96 | 0.00 | 1.00 |
| SPIKE4_a0.4 | BUMP64_a0.8 | 1.4 | 96 | 68 | 56 | 96 | 0.00 | 0.40 |
| SPIKE4_a0.4 | SPIKE4_a0.8 | 1.5 | 96 | 65 | 80 | 96 | 0.87 | 0.90 |
| SPIKE4_a0.4 | SHIFT128_a8 | 9.2 | 96 | 10 | 8 | 96 | 0.00 | 1.00 |
| BUMP16_a0.5 | SPIKE4_a5 | 5.7 | 115 | 21 | 98 | 115 | 1.00 | 1.00 |
| BUMP16_a0.5 | BUMP64_a3 | 3.5 | 115 | 34 | 28 | 115 | 0.00 | 0.73 |
| BUMP16_a0.5 | SHIFT128_a3 | 3.9 | 115 | 30 | 25 | 115 | 0.00 | 1.00 |
| BUMP16_a0.5 | BUMP64_a0.8 | 1.4 | 115 | 84 | 70 | 115 | 0.00 | 0.38 |
| BUMP16_a0.5 | SPIKE4_a0.8 | 1.5 | 115 | 81 | 98 | 115 | 0.86 | 0.90 |
| BUMP16_a0.5 | SHIFT128_a8 | 9.2 | 115 | 13 | 10 | 115 | 0.00 | 1.00 |
| SHIFT32_a0.4 | SPIKE4_a5 | 5.7 | 91 | 17 | 77 | 91 | 1.00 | 1.00 |
| SHIFT32_a0.4 | BUMP64_a3 | 3.5 | 91 | 27 | 22 | 91 | 0.00 | 0.72 |
| SHIFT32_a0.4 | SHIFT128_a3 | 3.9 | 91 | 24 | 20 | 91 | 0.00 | 1.00 |
| SHIFT32_a0.4 | BUMP64_a0.8 | 1.4 | 91 | 68 | 57 | 91 | 0.00 | 0.37 |
| SHIFT32_a0.4 | SPIKE4_a0.8 | 1.5 | 91 | 64 | 78 | 91 | 0.78 | 0.87 |
| SHIFT32_a0.4 | SHIFT128_a8 | 9.2 | 91 | 10 | 8 | 91 | 0.00 | 1.00 |
| VAR64_a0.06 | SPIKE4_a5 | 5.7 | 37 | 7 | 31 | 37 | 1.00 | 1.00 |
| VAR64_a0.06 | BUMP64_a3 | 3.5 | 37 | 10 | 9 | 37 | 0.00 | 0.75 |
| VAR64_a0.06 | SHIFT128_a3 | 3.9 | 37 | 9 | 8 | 37 | 0.00 | 1.00 |
| VAR64_a0.06 | BUMP64_a0.8 | 1.4 | 37 | 26 | 22 | 37 | 0.00 | 0.42 |
| VAR64_a0.06 | SPIKE4_a0.8 | 1.5 | 37 | 28 | 31 | 37 | 0.83 | 0.90 |
| VAR64_a0.06 | SHIFT128_a8 | 9.2 | 37 | 4 | 3 | 37 | 0.00 | 1.00 |

要點：
1. **短強 spike**（SPIKE4_a5, κ=5.7）：OWN 把弱 spike 壓到 17 px，D1 因強 spike 被裁切（100%）而還原到 79 px（≈0.8×oracle 的 96）→ D1 可修。
2. **長強事件**（BUMP64_a3、SHIFT128_a3, κ≈3.5–3.9）：D1 的 q99.5 落在平台/凸起內部，**裁切比例 0.00**，弱 spike 仍只有 20–23 px（甚至比 OWN 的 24–27 px 更小，因 D1 只用 0.8 畫布）→ **D1 不是長事件的解法**；oracle FULLFIX 才把平台裁到畫布外（裁切 0.74–1.00）。這是 R3（只有 4 點強 spike）看不到的失效區，也是 R3 的 D1 結論要限縮的理由。
3. 中等強度（BUMP64_a0.8, κ=1.4）：壓縮輕微（弱 spike 68 px），用於檢查強弱**共存但不壓縮**時指標與 guard 是否正常，並給 guard 非飽和的樣本。
4. 弱事件振幅用 **W-only 階梯**（SMOKE，OWN M0/OEWK 弱 AP）選定使其有餘裕且不貼地板：SPIKE4_a0.4 0.97/0.84、BUMP16_a0.5 0.60/0.71、SHIFT32_a0.4 0.71/0.90、VAR64_a0.06 0.90/0.97；原先的 BUMP16_a0.3（0.36/0.18）、SHIFT32_a0.25（0.25/0.47）貼地板而淘汰。AR2 基底的 W-only AP 明顯較低（0.66 vs RWS 0.94；各 n=2，描述性）。

## 6. Smoke 結果（6 SMOKE base；**provisional**）
規模：4 次 kuo 作業合計 35,814 次 CLIP encode（核心 18,260；選擇階梯 5,166；補跑 10,000 與 2,388），打分 2,094 條序列，GPU 總時間約 30 分鐘；方法：OWN{M0_ORIG, M0, OEWK}、D1_SAFE{M0, OEWK}、FULLFIX oracle{M0, OEWK}。圖：

![弱事件像素高度（DEV 幾何）與 smoke 的遮蔽診斷]({{artifact:c46d8ed1-6877-4b1d-923b-367f5aba8963}})

*圖：左，SPIKE4_a0.4 弱 spike 在畫布上的高度（30 DEV base 中位數；κ＝壓縮比）。中、右，OEWK 在 6 個 SMOKE base 上弱事件 AP 的配對差（WS−W-only；4 種弱設計平均；誤差線＝base 級配對 bootstrap 95% CI）：中為 R3 契約（負例含強事件 halo），右為鄰域內 local AP。*

**(a) 遮蔽是「共享視窗」的局部效應；FAR 位置的 R3 AP 崩落大半是強事件 halo**（[T1]({{artifact:bd42fb12-d509-4389-8cc9-d167c90b8b8b}})）
- OEWK、SPIKE4_a5：local AP 弱事件 SAME −0.32 [−0.50,−0.17]、NEAR −0.42 [−0.63,−0.23]；但 FAR **+0.09 [−0.02,+0.22]**（無抑制），而 R3 契約的 masked AP 在 FAR 為 −0.48 [−0.71,−0.26]。halo AP 的配對差（排除強事件 ±240）在 FAR 為 +0.12，即弱事件相對於一般正常區仍排在前面；R3 的 FAR 崩落與「**強事件使其重疊的視窗整片抬高分數**（全域壓縮使這幾個視窗影像異常），這些點留在 ±16 負例內」一致（此為與 halo 一致的解讀，未做 view 層級因果實驗；6 base，provisional）。
- **D1 對短強 spike 有效、對長強事件無效**：SPIKE4_a5 的 D1−OWN local 回復 SAME +0.29 [0.19,0.40]、NEAR +0.34 [0.18,0.53]（[T2]({{artifact:19a18917-ad1c-4ead-b990-4c0e80d3e79c}})）；SHIFT128_a3 的 local AP 在 SAME 為 OWN −0.25 [−0.43,−0.10]、D1 −0.31 [−0.48,−0.14]（D1−OWN −0.03 [−0.05,−0.01]）；BUMP64_a3 NEAR 同樣（OWN −0.26、D1 −0.28）。FULLFIX oracle 對 SHIFT128_a3 只回復 +0.12 [0.05,0.21]（SAME）。
- M0 與 OEWK 同向；OEWK 的 W-only 弱 AP 較高（0.79 vs 0.74）。

**(b) 強事件 guard 不再全部飽和**（[T3]({{artifact:9908c065-21fa-45d3-980f-2c419f9ec8d6}})，`smoke_T3b_fullfix_guard.csv`）
- S-only 強事件 AP≥0.99 的比例（OWN M0+OEWK，base×位置）：SPIKE4_a5 1.00、BUMP64_a3 1.00（兩個上限對照）、**SHIFT128_a3 0.36、BUMP64_a0.8 0.25**；其他 full 層設計 0.17–0.97。S-only AP：SHIFT128_a3 0.90–0.98、BUMP64_a0.8 0.60–0.83。長平台事件分數峰在邊緣，AP<1 屬於偵測本身的難度，而非指標缺陷。
- 共存下（WS vs 位置配對的 S-only）OWN／D1 的強事件 AP 變動 ≤0.04（SHIFT128_a3 約 −0.02；BUMP64_a0.8 −0.04～+0.01）：**在本夾具中弱事件的存在幾乎不傷強事件**。
- guard 能抓到作弊式 oracle：FULLFIX 因把強平台/凸起裁出畫布，強事件 AP 較 OWN S-only 下降 BUMP64_a3 −0.31～−0.78、SHIFT128_a3 −0.26～−0.53（OEWK/M0，95% CI 皆排除 0）；短 spike 多為 −0.04（M0 的 SAME 為 −0.20，CI 含 0）。→ 任何「靠裁切強事件換回弱事件」的方法會在此被標出。

**(c) 正常／benign 的假警報與校準**（[T4]({{artifact:bec8acd9-99b8-4066-b36e-d4514371e237}})）
- 校準的可轉移性很差：以 N1（獨立正常）校準 1% 點 FAR，N0 上實測 3–4%（OEWK 3.2%、M0 4.2%）；以 N0 校準，N1 上 8–16%（M0 16.4%、OEWK 7.7%）。跨 base 池化校準（other bases 的 N0+N1）對 OEWK 明顯改善（N0 2.2%、N1 1.1%），M0 在 N1 上仍 13%。→ 「固定 FAR」只是**校準目標**；比較 recall 時必須同時報告 held-out 正常序列的實測 FAR，且校準集宜含多條正常序列（夾具支援 N2…）。
- benign 位準/波動 regime 變動使 1% 目標的點 FAR 升至 ~3–18%（OEWK：BEN_LVL 0.09–0.12、BEN_AMP 0.12–0.16；M0：0.11 / 0.11），平均每序列 2.5–4.7 個 alarm episode。D1_SAFE 並未降低 benign FAR（BEN_AMP 0.16 vs OWN 0.12）。

**(d) 固定 FAR 的 recall**（[T5]({{artifact:d478705f-2c1f-4c2f-a353-ed17f77f5a95}})，pure_normal 校準，2%）：W-only 弱事件 recall OEWK 0.88、M0 0.62、D1|OEWK 0.88；SPIKE4_a5 FAR 的 WS 弱事件 recall OEWK 0.79（D1 0.92）。n 小、校準不穩，僅供管線驗證。

**(e) 點層級指標**（[T6]({{artifact:badb2894-beae-4212-ba38-d9254c719069}})）：WS 條件下 OWN|OEWK 的 ap_all／VUS-PR／masked 弱 AP＝0.66／0.70／0.65；W-only 為 0.77／0.78／0.79；FULLFIX|OEWK 的 WS ap_all 僅 0.60 而 masked 弱 AP 0.79（oracle 丟掉強事件，ap_all 把它算進正例）。三種指標數值可相近但意義不同，不可互換。

## 7. 已知限制
1. **smoke 規模只有 6 base**：CI 寬，phase（`ph` 每類 1–2 base）、生成器分層、NEAR/SAME 的細節都不能下結論；DEV 30 base 才有統計力。
2. **各 smoke 作業使用不同時點的程式快照**（核心作業在選定最終設計前執行，其 `strong_core` 為舊清單 SPIKE4_a0.8、SPIKE4_a5、BUMP64_a3、SHIFT128_a3；後續 extra/final/final2 補齊最終設計）。最終 `i94_fixture.py` 對 smoke 全部 828 個條件（4 次作業）重建，標籤與 κ 完全一致（0 不符）。`STRONG_CORE` 中 SPIKE4_a0.8 已降為 full 層（OWN 下 S-only AP 0.97 近飽和）。
3. FULLFIX 無自己的 N0/N1：評估時以 OWN 的正常序列校準（FULLFIX(ref=N)(N)=OWN(N)）；其 guard 以 OWN S-only 為基準。M0_ORIG 沒有 N1，只有 same_base/pooled 兩種校準。
4. 事件層級 `tol=8` 比 patch（16 px）細；NAB 等真實資料的標籤容忍度更寬（前次審查已指出），不要把 ±8 視為通用定義。
5. `ap_weak_halo` 在 SAME/NEAR 偏樂觀（弱事件搭 halo 的便車），local AP 才是該位置的鑑別指標；`ap_weak_masked`（R3 契約）保留作為對照而非主指標。
6. 長平台（SHIFT128）事件：點層級 AP 本質上<1（分數峰在邊緣），event recall 與 coverage 更合適。
7. 合成基底只有三族，AR2 近共振使弱 bump/shift 很難；結論不能外推到真實資料（P1/semi-synthetic 由其他軌處理）。
8. VUS-PR 的 buffer 是 `window//2`；本夾具 window=16（±8）。未提供對「遮掉強事件」的 VUS 版本（TSB-AD 需要連續序列）。
9. 打分器的輸出在 CPU/GPU 間有 ≤1.7e-6 差異；跨平台比較需同平台重算 OWN 基準。

## 8. 對第二階段的建議（摘要，細節見回報）
- 主要指標建議：**local AP（弱事件）＋ 固定 held-out FAR 下的事件 recall（強/弱分開）＋ halo 外的 FAR/episodes ＋ benign FAR**；R3 的 masked AP 與 ER 僅作對照。
- 候選方法必須在 **SHIFT128_a3／BUMP64_a3（長強事件）** 上勝過 D1（D1−OWN≈0）才算有增量；在 SPIKE4_a5 上勝過 D1 已不足為新穎。
- 以 FULLFIX 為上界時，須同時報 guard（它會丟掉長強事件）。
