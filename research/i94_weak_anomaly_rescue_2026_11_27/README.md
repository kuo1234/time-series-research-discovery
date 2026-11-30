# I94 — ViT4TS 弱異常資訊救援與情境保留表徵（Issue #94，#91 R3 延伸）

- 分支：`research/i94-weak-anomaly-rescue-2026-11-27`，起點 `9f7f8fefc10c14ebe64d304c0d56c3fb4dc7b831`（R3 勘誤驗收 HEAD，PR #93）。
- Draft PR 的 base 為 R3 分支，diff 只包含本目錄。#90/#92/#93/main 不修改。
- 第一階段建立問題適用性證據與共用評估。第二階段在 kuo 完成候選比較。兩階段均為探索性研究。

## 第一階段內容
| 子目錄 | 內容 |
|---|---|
| `phase1/literature/` | 先行工作矩陣 `prior_art_matrix.csv`（46 列）與繁中備忘錄 `prior_art_memo_i94.md` |
| `phase1/real_applicability/` | P1 label-free 尺度風險普查（680 條：paper-11 492 + TSB-AD-U X 188），以及 semi-synthetic 配對介入（42 條已曝光 Yahoo/NAB 序列，48,701 encodes）與 366 條自然觀察；報告見 `real_applicability_i94.md` |
| `phase1/eval_fixture/` | 共用評估器 `i94_eval.py`（tie-aware AP、R3 masked/halo/local AP、VUS-PR 使用 TSB-AD 1.5 鎖版、事件 recall@FAR、FAR/episodes、base 級 bootstrap）與 46 項測試；可插拔管線 `i94_pipeline.py`；非飽和夾具 `i94_fixture.py`（DEV 30／CONFIRM 30 鎖定未生成／SMOKE 6）；6-base smoke 結果，見 `fixture_design.md`、`smoke_summary.md` |

## 第一階段要點（provisional）
1. **真實盛行度窄。** paper-11 的 ratio_q（detrended range／q99.5−q0.5）中位數 1.46，只有 12% 的序列 >4。Yahoo A3/A4 沒有 >4 的序列，風險集中在 NAB Tweets、AWS 與 Yahoo A1/A2 的一部分。ratio 不等於反事實 κ，也不等於遮蔽率。
2. **semi-synthetic 配對介入。** 上游 OWN 使真實事件 AP 下降 0.25–0.39。D1 能回收短事件（+0.21~+0.29），但強事件 guard 從 0.98 降到約 0.81；對 32／128 點的長強事件則沒有回收。固定映射 oracle 在 L=128 仍殘留 −0.10~−0.18，來源不是縮放。
3. **自然資料上 D1 的增益很小。** D1−OWN 僅 +0.020；在 ratio_q≥4 的子集反而為 −0.12。
4. **合成 smoke（6 base）。** 遮蔽主要是共享視窗的局部效應；FAR 位置的 R3 masked AP 崩落與強事件 halo 一致。FULLFIX 靠裁切長強事件換回弱事件，會被非飽和 guard 抓出。
5. **校準轉移差。** 1% 目標下，held-out 正常 FAR 實測為 3–16%。
6. **文獻。** 映射函數本身已有先例（covered）。「由正常參考決定共同尺度」在 vision TSAD 內為空缺，但數值端原則已存在，判定為 partial。raw guide、跨層、小波的新穎性低。

## 計算與資料
- kuo GB10：普查軌 48,701 encodes（含 smoke 共 49,871）；夾具軌 35,814 encodes 加 193 次閘門檢查。沒有訓練，沒有額外參數。
- 評估器在 R3 封存資料上重放：60/60 NPZ digest 一致，13,320 AP 與 3,600 ER 一致。新管線與 R3 stage2 archive 的 max|d|=0。
- 已曝光資料：Yahoo A1–A4、NAB。TSB-AD-U X 只用於 label-free 普查與標籤描述。
- 分數封存檔：`phase1/real_applicability/i94_scores_meta.tar.gz`、`phase1/eval_fixture/i94_smoke_scores_meta.tar.gz`；sha256 見 `MANIFEST_phase1.sha256`。

## 第一階段已揭露的偏差
- 文獻：多數為關鍵字檢索加段落閱讀，「無人做過」不是窮盡證明。
- 普查：配對介入未含 NAB Tweets 與 TSB-AD-U；FAR 閾值為 per-series 校準，僅作診斷；未跑 numeric kNN 基線與 VUS。
- 夾具：smoke 只有 6 base，分數來自 4 次程式快照，但標籤與 κ 已用最終程式重建驗證。

## 第二階段

- [評估結果](phase2/RESULTS.md) 收錄幾何篩選、與固定數值基線和簡單 ViT4TS 基線配對的 DEV 30 比較，以及 Yahoo/NAB 重放與候選評估。
- [評估契約與重跑方式](phase2/PROTOCOL.md) 記錄候選選擇、正常池校準、分層指標、計算環境與沿用的封存資料。
