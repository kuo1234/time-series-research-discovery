# RCTR 軌（參考座標）交接筆記 — #94 第二階段

> **狀態：未完成（因額度限制，依主代理指示提前收尾）。** 沒有任何 encode／GPU 實驗被執行；沒有 kuo／lab 遠端 job；沒有 CONFIRM 種子被產生。所有數字僅為單一序列的本機煙霧測試，**provisional，不可作為結論**。

## 1. 已完成
1. 讀完共用背景、第一階段備忘錄／適用性報告、管線 `i94_pipeline.py`、夾具 `i94_fixture.py`、評估器 `i94_eval.py`、semi-syn 程式與評估（`i94_semisyn_run/eval.py`、`i94_common.py`）、smoke 腳本。
2. 在本機（工作區 `code/`）複製第一階段程式，並新寫 **`i94_rctr.py`**（已能 import、已對 1 條序列煙霧測試）：
   - 正規化器：`RobustMAD`(MAD, K=8)、`TrimQ`(q 2/98 → [0.1,0.9])、`WinMed`(以視窗全距中位數為單位, 寬度 0.6)、`SelfRef`(RS_CLIP / RS_SOFT；零樣本自參考)、`SelfRef(oracle_spans)`(RSO_*；以標籤選視窗，僅診斷)、`FewShot`(RH_CLIP / RH_SOFT；以獨立 normal-only 序列決定尺度，query 只提供 Theil–Sen 線與中位數；`amp` 參數可做錯誤參考壓力測試)。
   - `select_trusted()`：純數值、label-free 的可信視窗選擇（視窗 range ≤ ρ·中位視窗 range，ρ=2，迭代 2 次並用可信點重擬合 detrend 線；中位數為 0 時退回全部視窗）。尺度 [lo,hi] 只由可信點池決定，映射到 [0.1,0.9]。
   - `soft_tail()`：單一一種軟飽和（核心外 log 尾端，tmax=50，邊界斜率 0.25×，連續單調；0.9→1.0 內保留順序但像素上很難分辨量級，此點須在實驗中檢驗）。
   - `RCTRScorer.score_P()`：在 M0/OEWK 之外加入 **trust-gated** 記憶（`M0g`、`OEWKg`，記憶／kNN 參考只取可信視窗，不足時回退）與 few-shot `REF`；支援任意視窗數（真實序列）。gating 不需額外 encode（沿用同一批 token）。
3. 煙霧測試（DEV 第 1 個 base，`WS|SPIKE4_a0.4|SHIFT128_a3|FAR`，**n=1，provisional**）：自參考選擇的不可信視窗為 k=1..6，恰等於與強事件 [240,368) 相交的 6 個視窗；RS_SOFT 的畫布範圍 0.02–0.90，RS_CLIP 的 z 最小值 −2.19（被硬裁切，顯示長強事件在參考尺度下大幅超界）；WINMED 在此序列有 1.9% 點 >1（寬度 0.6 偏窄）。

## 2. 未完成（依序）
1. **無 encode 的幾何篩選**（DEV 30 base，本機即可）：各正規化器的弱事件像素高度、強事件裁切／尾端像素、正常序列超界比例、line shift，以及可信視窗選擇的污染率（含事件視窗被信任的比例）與過度排除率（乾淨視窗被丟掉的比例）；掃 ρ∈{1.5,2,3} 僅限幾何、並記錄。尚須檢查長水平位移 ≥240 點、BEN_AMP（跨 regime）、RWS 非平穩正常序列的誤排除。
2. 小規模 SMOKE（6 base）encode：OWN、D1_SAFE、RS_CLIP、RS_SOFT、RSO_*、RH_*（含 amp 0.5/2 錯誤參考）、各 arm 的 gated 版本；與第一階段 smoke 分數（artifact `76670574-f9b3-4c58-9bce-cb216f2da813`）做 OWN/D1 平價檢查。
3. DEV 30 base 正式跑：建議校準池 = 每 base 的 N2–N5（`fx.build(base,"N2")`…，≥4 條正常池化），held-out FAR = N0 與 N6，few-shot 參考 = N1；評估沿用 `i94_smoke_eval.py` 的 `METHODS` 擴充 + `i94_eval.evaluate`（local/halo weak AP、強事件 guard、ap_all、VUS-PR、recall@FAR、benign FAR），以 base 為單位配對 bootstrap。RCTR 的 N 系列影像因尺度固定，跨條件 sha1 去重率高（需 dry-run 計數確認 encode 數，每 job ≤60k）。
4. 真實 42 序列 semi-syn：基線 OWN/D1/FIX0 分數可直接重用第一階段 `i94_scores_meta.tar.gz`（artifact `a1d9452c-5670-4963-a67c-fa0d2e145b30`；`out_inj`、`out_fix`、`out_nat`），只需對 RS_*（及 gated 版）重新渲染／encode；few-shot 在真實資料沒有獨立 normal 歷史，應宣告不做。366 條自然序列／ratio_q≥4 子集做不退步檢查（約 7.7k 影像／arm）。
5. 對照：numeric subsequence-kNN（不需 encode）、CLIP 選參考（僅對照；以選到相同視窗數公平比較；可先只算選擇準確率，無需額外 encode）、MAD/TRIM/WINMED 的幾何結果。
6. 報告 `rctr_report_i94.md`、凍結候選或建議停止。

## 3. 遠端狀態
- **kuo**：只做了唯讀檢查（`ps`、`ls`、`nvidia-smi`）。當時 GPU 閒置、無 python3 工作、**沒有任何 `~/i94*` 目錄**（第一階段目錄已不存在，需自行重傳程式）。`~/vlm4ts_phase_r` 存在（VLM4TS、真實資料 raw、`e_expand`/`e_confirm`）。尚未建立 `~/i94_p2_rctr/`，沒有 job id、沒有 run root。
- **lab**：未使用。

## 4. 接手者第一步
1. 把 `i94_rctr.py`、`i94_pipeline.py`、`i94_fixture.py`、`i94_eval.py`、`tsbad_basic_metrics_v1_5.py`（皆在本軌 artifact）放在同一目錄。
2. 本機執行幾何篩選（只需 numpy/scipy）：對 `fx.bases("DEV")` × `fx.conditions` 的 WS 條件，用 `fit(X_with_event)` / `apply(X_without_event)`（同第一階段 `i94_geometry.py` 做法）比較各正規化器的 weak_px、strong_crop、可信視窗污染率；先決定是否值得進入 encode。
3. 若通過，才在 kuo 建 `~/i94_p2_rctr/`，先 `ps` 檢查，跑 SMOKE 小規模。

## 5. 注意事項
- 依賴第一階段 `ViT4TSScorer` 固定 T=1440；`RCTRScorer.score_P` 才支援變長，但 `score_images` 的 shape 斷言仍是 1440。
- `select_trusted` 內有一行條件式 `if A and B or C:` 的優先順序寫法（目前行為等同「forced 時一律重擬合；否則需可信點 ≥360」），接手時建議改寫清楚並補單元測試。
- 長度 ≥240 的水平位移（或 regime 變化）會使視窗全距正常而被信任，屬此方法的已知盲點，需列入限制。
- 尚未驗證：軟飽和在 240px 內是否保留長強事件 guard；跨 regime（BEN_AMP）FAR；RWS 是否過度排除。
