# manifest — #94 真實序列軌

## 基底與環境
- R3 程式來源：kuo1234/time-series-research-discovery PR #93 head `9f7f8fefc10c14ebe64d304c0d56c3fb4dc7b831`（r3_common.py sha256 `211d291b60ac3ab312eda7d5800078775426ead0b08350781d2806ebe926b734`、r3_run.py sha256 `71e5feb984dd42c8c0f07ac4281d8bfe2fe3306d7124bd3b4feb7bafd6278dbc`；未修改）。
- 上游：VLM4TS@0be0fc5（kuo 上 ~/vlm4ts_phase_r/VLM4TS），渲染／打分走 R3 的 `draw`、`make_scorer`（FIXED harmonic，M0／OEWK）。
- CLIP 權重 sha256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`；device `cuda`（kuo，GB10）。
- 啟動閘門（每個 run 皆通過）：R0 渲染與上游 draw_image 像素差 0（3 個 generator）、G1 fast harmonic vs 上游 2.78e-17、G2 M0 vs 上游 few_shot 路徑 2.78e-17、G3 True。
- 逐 NPZ 摘要核對：418 個分數 NPZ 與各 run_summary.scores_manifest 的 sha256 全部一致（不一致 0）。

## 執行與 encode 次數（frozen CLIP，去重後 unique images）
| run | 內容 | 序列數 | encodes | wall (s) |
|---|---|---|---|---|
| smoke | 2 條 A1/A3，完整條件格 | 2 | 1170 | 52.7 |
| inj | 42 條注入序列（BASE＋12 注入條件，OWN／D1 兩種渲染） | 42 | 30524 | 1395.5 |
| nat | A1–A4 中未入選且有事件的自然序列（BASE，OWN／D1） | 334 | 15170 | 546.4 |
| fix | FIX0 oracle 診斷（42 條，12 條件） | 42 | 3007 | 573.2 |
| 合計（不含 smoke） | | | 48701 | |
| 合計（含 smoke） | | | 49871 | |

P1 普查與 P1b 為 CPU 工作（無 CLIP encode）。注入集 encode 時間合計 299 s、打分合計 1059 s（單一 GB10，打分在 CPU）。額外可訓練參數：0。

## kuo 工作
- P1 普查：job 08f64024（初版）、e9cfc301（加入 mode_share；ratio 欄位與初版逐值相同）。
- P1b：ad5b85a5。smoke：fcb14294。完整注入＋自然：de5e28ee。FIX0：e1d8fa5f。

## 程式 sha256
- `i94_analysis.py` `b92ff921dbebb714deda26d1771c4c6a25a14b784eb9418b42480d673c90992e`
- `i94_common.py` `4b9d5c30f2d736e4c6785a59716a476a96f32851175d59bec9f6f0afcaeed3bd`
- `i94_semisyn_eval.py` `ef70dfa7c973c9055704bf3ee67b684c47f5b1b16d1503b82c89cec1e6f62739`
- `i94_semisyn_run.py` `56aba2f7dba96963c4aaa94d48018ff474de1be38aa2eab4e2ce0d7eba4e912e`
- `p1_census.py` `6fea92e95c42c2e975d2a0c7eea31208f274547d2e701e6cd09ba00144a323e5`
- `p1b_label_coexistence.py` `baec36abb2ab1b402816410fe796486bd61c2865ef36453990f5dc1fc8dbbad4`
- `r3_common.py` `211d291b60ac3ab312eda7d5800078775426ead0b08350781d2806ebe926b734`
- `r3_run.py` `71e5feb984dd42c8c0f07ac4281d8bfe2fe3306d7124bd3b4feb7bafd6278dbc`

注意：`i94_semisyn_run.py` 在 inj／nat 跑完後新增了 `fix` 模式（只新增分支，inj／nat 路徑未改）。inj／nat 實際執行的版本 sha256 為 `be3e3a347d1fa37b13f878ebcd02d26f390799a123acaa2ffb616f544a80c426`；fix 的 run_summary 記錄的是新版 `56aba2f7dba96963c4aaa94d48018ff474de1be38aa2eab4e2ce0d7eba4e912e`。

## 設計與資料範圍（宣告）
- 選樣：`select()`，種子 94；配額 A1 8、A2 4、A3 9、A4 9、NAB Art 2／AdEx 5／AWS 2／Traffic 3；資格＝T≤4100 且在視窗涵蓋範圍內有事件（A1/A3/A4 至少 2 個、其餘 ≥1）。選樣完整名單見 `semisyn_selection.csv`。
- 自然觀察：A1–A4 中未入選且標籤非空者 334 條；其中 10 條 A1 的事件全在未涵蓋尾端（T=1435、Tc=1380），評估時無正例而排除，餘 324＋42＝366 條。
- 評估前綴：[0, Tc)，Tc＝(n_win−1)·60+240。
- Bootstrap：序列為單位、B=4000、種子 94（每次呼叫重新設種）。
- 檔案 hash 全表：`manifest_hashes.csv`。
