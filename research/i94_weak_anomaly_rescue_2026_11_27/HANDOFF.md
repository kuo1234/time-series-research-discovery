# I94 交接文件（HANDOFF）— 給下一位接手的研究代理／研究者

狀態時間：2026-11-27。因 Owner 週額度限制，研究**在第二階段開始後不久暫停**。本文件說明目前位置、證據、尚未完成的工作，以及接手的第一步。

## 0. 一句話現況
第一階段已完成並提交（`32ef0c9`）：文獻、真實資料適用性普查、共用評估器、非飽和夾具與 smoke。第二階段三個方法軌只完成程式骨架，**尚未產生任何方法比較結果**（0 encode）。目前沒有候選方法，也沒有結論。不得把任何第二階段內容當成結果引用。

## 1. 背景與授權
- Issue #94（Owner 開立）授權開放式研究：避免強異常在 ViT4TS 渲染與比對中抹除弱異常，同時保留強異常、正常情境與長事件能力。授權範圍為合理實作與實驗，不必逐步詢問。限制：不做完整 backbone 訓練、線上偵測、R6 Step 2、Round 5 P/LMP routing；不 merge；不宣告論文題目。
- 前置證據：R3（PR #93，勘誤驗收 `9f7f8fe`）與 R6（PR #92，`0b2540b`）。兩者的 Reviewer 二審皆為 `ERRATUM_ACCEPTED_WITH_QUALIFICATIONS`。新實驗必須使用 tie-aware AP、非飽和 guard，以及正常／benign FAR。
- 本分支：`research/i94-weak-anomaly-rescue-2026-11-27`，起點 `9f7f8fe`。Draft PR #95 的 base 是 R3 分支，diff 只含本目錄。#90/#92/#93/main 都不修改。

## 2. 第一階段結論（探索性；細節見 README.md 與各子目錄）
1. **真實盛行度窄。** paper-11 的 ratio_q 中位數 1.46，只有 12% 的序列 >4；Yahoo A3/A4 為 0%。風險集中在 NAB Tweets（90% >4）、AWS、Yahoo A1/A2 的一部分。
2. **semi-synthetic 配對介入（42 條 Yahoo/NAB，注入強事件）。**
   - OEWK 使真實事件 AP 下降 0.25–0.39。
   - D1 能回收短事件（L=4：+0.21~+0.29），但強事件 guard 從 0.98 降到約 0.81。
   - 長事件（L=32/128）D1 無回收，因為強事件本身膨脹了 q99.5。
   - 固定映射 oracle（FIX0）在 L=128 仍殘留 −0.10~−0.18 → 指向 memory／上下文污染。
3. **自然資料上 D1 增益很小。** D1−OWN 僅 +0.02；在 ratio_q≥4 的子集反而 −0.12。
4. **合成 smoke（只有 6 base）。** 遮蔽以共享視窗的局部效應為主；FAR 位置的 R3 masked AP 崩落與強事件 halo 一致。FULLFIX 以裁切長強事件換回弱事件，會被非飽和 guard 抓到。
5. **校準轉移差。** 1% 目標下 held-out 正常 FAR 實測 3–16%。主校準應改用 ≥4 條正常序列池化，並報告 held-out FAR。
6. **文獻。** 映射函數（asinh、截斷等）已有先例（covered）。「由正常參考決定共同尺度」在 vision TSAD 內為空缺，但數值端已有相同原則（partial）。raw guide、跨層、小波屬 partial~covered，建議降優先。ViTST 曾試過 IQR/SD/MZ 截斷並放棄。
7. **研究缺口的重新定位。** 真正值得做的是兩件事：一是不被長強事件污染、且不需裁切強事件的尺度（尺度主權）；二是 memory／reference 污染。短 spike 的部分 D1 已大致解決。

## 3. 第二階段 WIP（`phase2_wip/`，只有程式與筆記，沒有結果）
| 軌 | 檔案 | 完成度 | 接手第一步 |
|---|---|---|---|
| 參考座標（RCTR／尺度主權） | `reference_coordinates/i94_rctr.py`、`rctr_handoff_i94.md` | 正規化器：MAD/TRIM/WINMED 基線、零樣本自參考 RS（數值可信視窗加硬裁切或 log 軟飽和）、few-shot RH、oracle；trust-gated M0g/OEWKg。只做過 1 條序列 smoke | 修 `select_trusted` 條件優先順序並補單元測試；放寬 `score_images` 中寫死 T=1440 的斷言；先跑不 encode 的幾何篩選（DEV 30） |
| 尾端保留 | `tail_preserving/tp_norms.py`、`tp_geometry.py`、`tail_preserve_handoff_i94.md` | 正規化器：asinh、分段線性、MAD 截斷、固定畫布。geometry 腳本**從未成功執行** | 本機跑通 `tp_geometry.py`，用像素預算挑 1–2 個映射後再 encode |
| 跨層互補（診斷＋數值基線） | `cross_layer_diag/p2x_numeric.py`、`p2x_numeric_run.py`、`p2x_eval.py`、`crosslayer_handoff_i94.md` | 數值基線（subsequence kNN m=4/16/32/64、diff、local z、volatility、range 代理、label-free 集成）已在 DEV 30 × 68 條件上產生分數，**尚未評估**。分數封存檔 323 MB，超過 GitHub 限制而未 commit；本機約 77 秒可重新產生 | 先評估數值基線，這是 0 encode、最便宜、最能決定方向的一步 |

已知 WIP 問題：
- 數值基線的 POS_CORE 有 3 種位置，與 ViT 契約的 POS_LITE 不同，比較前要先對齊。
- kNN 的 m 對齊事件長度屬於 oracle，可部署版本應看 label-free 集成。
- scipy linear detrend 不 robust，長 shift 會移動趨勢線。

## 4. 建議接手順序（成本由低到高）
1. **（0 encode）** 用 `p2x_eval.py` 或 `phase1/eval_fixture/i94_eval.py` 評估數值基線。要回答的問題：在「長強事件＋弱事件共存」條件下，數值基線是否已解決？如果是，ViT4TS 端的改進必須另找價值，或誠實判定 novelty insufficient。
2. **（0 encode）** 跑 RCTR 與尾端保留的幾何篩選，指標為弱事件像素高度、強事件裁切比例與可區分度、可信視窗污染率。各留 1–2 個設定。
3. **（約 50k encodes，kuo）** DEV 30 正式比較，臂為 OWN、D1_SAFE、MAD／trimmed、RCTR-RS、尾端映射、FIX0（僅診斷）。端點：SAME/NEAR 的 local AP 與 halo AP、長強事件下的弱事件回收（以 D1_SAFE 為比較對象）、共存 guard、held-out normal/benign FAR、ap_all/VUS。
4. **（可重用第一階段分數）** 在真實 42 序列 semi-syn 與 366 條自然序列上做不退步檢查，特別是 ratio_q≥4 子集。
5. 若有候選存活：做紅隊審查，再凍結設定，接著在 **CONFIRM 種子**（i94_fixture.py 中已鎖定、從未生成）做有限確認。若沒有存活者，寫停止理由。
6. 寫中文研究總結，以新增 commit 推到本分支，在 PR #95 與 Issue #94 留言，停止並等待 Reviewer。

## 5. 執行環境與慣例（重要 gotchas）
- **kuo**（GB10）：`source ~/vlm4ts_phase_r/venv/bin/activate`。CLIP 權重在 `~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`。約 33k encodes 需 19 分鐘。multiprocessing 必須用 spawn。call_command 有 60 秒上限。開工前先用 `ps` 檢查。目前**沒有**任何 i94 遠端工作在跑，也沒有 `~/i94*` 目錄殘留（第二階段 0 encode）；第一階段的 run 已結束，分數在封存檔中。
- **lab**（RTX A6000，conda）：尚未建立 ViT4TS 環境。
- Git：sandbox 內需 `HOME=<workspace>/ghome`；明確 URL 加 x-access-token extraHeader；commit identity 為 `research-docs <research-docs@local>`；只 fast-forward，append-only。GitHub 單檔上限 100 MB。
- 評估：一律用 tie-aware AP（sklearn）。封存的 `r3_metrics.py` 有同分偏差，新實驗不要使用。ER 只作配對診斷（iid 期望 k/(k+1)）。
- 夾具種子：DEV 30、SMOKE 6、CONFIRM 30（鎖定）。與 R3 種子不重疊。
- 資料：Yahoo/NAB 全部已曝光，任何結果都只算探索。若要確認性的真實資料，需要 Owner 決定新的外部資料來源。
- 回報與文件使用繁體中文。

## 6. 尚未決定、需 Owner/Reviewer 判斷的事
- 若數值基線（步驟 1）已解決共存問題，本研究應收斂為「診斷＋歸因＋適用範圍」，還是另找 ViT4TS 特有價值？
- 真實盛行度窄（12%）是否足以支撐論文主張？或應聚焦 NAB Tweets／AWS 類高風險資料，並取得新的未曝光資料來確認？
