# S4_WINCLIP 預登記：CLIP 文字塔 patch 語意判讀

**版本／鎖定日期：** v1.0，2026-12-07（任何 image forward 前）  
**研究域：** 僅 DEV-A；不讀 DEV-B 標註、不碰 INCART／MCM／Stage 1 CONFIRM。  
**模型：** `open_clip ViT-B-16-plus-240 laion400m_e31`，固定原始 backbone／權重；不訓練模型或提示。  
**主要問題：** 凍結 CLIP 的視覺 patch token 投影進 CLIP joint space 後，文字語意異常分數是否能補足 ViT4TS 同序列自參照的 RAW_x30，尤其是不因同序列內重複異常而被副本遮蔽？

## 1. 文獻先例與差異判斷

| 先例 | 已有方法 | 與本候選的關係／不能混同處 |
|---|---|---|
| **WinCLIP**（Jeong et al., CVPR 2023） | 以 normal/anomalous 兩類的 compositional prompt ensemble（CPE：狀態詞 × 任務模板）建文字原型；CLIP image embedding 對兩類文字作分類。定位時使用 window/多尺度特徵；論文也測過直接對 penultimate patch feature 做文字比較，指出它語言對齊不足、分割效果差。 | 這是最直接的「固定提示 + CLIP patch/window 語意異常分數」類比先例。但本候選不做 WinCLIP 的遮罩視窗 CLS 重編碼，而直接測試 ViT4TS 現成視窗圖中每個 patch 的 `ln_post → proj` token。WinCLIP 對未經語言監督 patch 的負面結果是本候選的主要風險。 |
| **AnomalyCLIP**（Zhou et al., ICLR 2024） | 以 object-agnostic normal/abnormal prompt，並在輔助異常資料上學習文字 prompts，透過 global/local abnormality objectives 強化跨物件泛化。 | 本候選不使用可學習 prompt、不使用輔助標註或 target labels；只是凍結自然語言模板的零樣本檢驗。 |
| **APRIL-GAN / VAND 2023**（Chen et al.） | VAND 是 CVPR 2023 workshop 的 zero-/few-shot 異常檢測挑戰，不是單一演算法。APRIL-GAN 的 zero-shot 路線使用 WinCLIP 式提示，但對多層 patch feature 另加 stage-specific 線性映射到 joint space，並以輔助資料的異常分割標註訓練；few-shot 另用 memory bank。 | APRIL-GAN 證明「patch 對文字」可作 segmentation，但其 patch 對齊依賴額外訓練頭與標註；本候選沒有此 head／訓練，不能借用其效果作預期證據。 |
| **AdaCLIP**（Cao et al., ECCV 2024） | 將靜態可學 prompt 與依輸入影像生成的 dynamic prompt 混合，並適配 CLIP 影像／文字分支以作 zero-shot image AD。 | 不是固定 CPE；依賴 prompt learning／訓練。候選不作輸入條件提示或權重適配。 |
| **TAMA**（Zhuang et al., 2024）、**Can LLMs Understand Time Series Anomalies?**（Zhou & Yu, 2024；ICLR 2025） | 將折線圖交給通用 multimodal LLM，以自然語言提示辨識／定位異常；研究發現圖像輸入有時優於純數值文字，但能力隨模型、異常型態而異。 | 是生成式 VLM/MLLM 的整圖或短窗推理，不是同一 CLIP 的 patch–text embedding cosine／逐點連續分數；論文使用的評估與此處 DEV-A VUS-PR 契約不同。 |
| **VLM4TS / ViT4TS**（He et al., AAAI 2026） | 第一階段 ViT4TS 用 CLIP **影像塔** patch features 在同序列跨窗自參照比對；第二階段 VLM4TS 把全序列折線圖與候選區間交給 GPT-4o 等 VLM 驗證／修正。 | 最直接的 TSAD 對照，但第一階段不使用 CLIP 文字塔；第二階段是大模型全域推理而非凍結 CLIP patch 的文字機率。此候選只增加「同 backbone 的固定語意 patch score」，不取代原自參照分數。 |
| **VisualTimeAnomaly / TSAD-Agents**（Xu et al., WWW 2026） | 比較通用 MLLM 對數值文字、折線圖及混合輸入的零樣本偵測，並測試多粒度／不規則序列；再以多代理組合傳統工具與 MLLM。 | 研究的是生成式 MLLM 的輸入模態與工具使用，不是凍結 CLIP joint-space patch score。 |
| **VETime**（Yang et al., 2026 preprint） | 視覺特徵與 TS encoder 共同建模，經 patch-level temporal alignment、對比學習與動態融合；使用訓練程序，不是單純凍結文字塔 cosine。 | 共享「視覺 patch 與時間點對齊」問題，但方法、監督及推論分數不同。 |
| **ViTs**（Wang et al., 2025 preprint/2026稿）、**VisAnomReasoner**（Zhou et al., 2026 preprint） | 以合成圖文／解釋資料對 VLM 作 SFT/RL 或參數高效微調，再直接從折線圖輸出異常區間與說明。 | 都把「文字判讀」做成訓練過的生成模型；本候選維持同一凍結 CLIP backbone 與 zero-shot patch scoring。 |

**新穎性判斷：**固定 CPE、CLIP 異常語意、patch/window 異常圖都已有影像 AD 先例，不能主張首創。可測的差異是把原 ViT4TS 的同一 CLIP 文字塔用於無訓練、patch-level line-chart TSAD 分數，並與現有 RAW_x30 同契約融合。直接投影 patch token 未必恢復 CLS 的語言對齊；即使維度可乘，也不等於該 token 已被文字監督。

## 2. 固定提示（不看標籤調整）

### 主版本 P1（唯一 pilot 主版本）

每類 6 個狀態描述 × 3 個模板，合計每類 18 個 prompt。各 prompt 的文字向量先個別 L2-normalize，再對類別內 18 向量取平均並 L2-normalize，作為該類 prototype。

**Normal states**
1. `a smooth periodic waveform`
2. `a regular repeating cycle`
3. `a stable continuous plateau`
4. `a gradual smooth trend`
5. `a consistent low-noise signal`
6. `an oscillation with consistent shape and amplitude`

**Anomalous states**
1. `a sudden sharp spike`
2. `an abrupt level shift`
3. `a broken or discontinuous plateau`
4. `a burst of irregular noise`
5. `a distorted cycle`
6. `an isolated sharp dip`

**Templates**
1. `A line chart of a univariate time series showing {state}.`
2. `A time-series plot with {state}.`
3. `A plotted signal that has {state}.`

### 事前列出的替代版本 P2（不在此 pilot 使用）

P2 只作事前固定的後續候選，不得在看過 P1 pilot 分數後改用同一批資料重測或挑選較優者。其 normal states 為 `a clean regular oscillation`; `a steady flat segment`; `a smooth gradual trend`; `a repeating waveform with stable amplitude`; `a continuous low-noise curve`; `a consistent seasonal pattern`。Anomalous states 為 `a sudden isolated peak`; `a long abrupt plateau`; `an irregular noisy burst`; `a broken discontinuous trace`; `a stretched or compressed cycle`; `an abrupt baseline jump`。模板為 `The line in this time-series plot is {state}.`、`A graph of a signal with {state}.`、`This plotted time series shows {state}.`

## 3. 方法、分數及評估契約

1. 依 DEV-A `e20_list.csv` 的 `crop` 欄決定是否截至 40,000 點；`lab.own`、240 點視窗、stride 60、`lab.draw` 與 ViT4TS 原始預處理固定。
2. **必須重新跑影像塔**：原 layer-12 cache 是投影前的 `ln_post` patch token，不能直接當成 joint embedding。每個 patch 先取 ViT 最終 transformer 後 `ln_post` token，再乘同模型 `visual.proj`；不額外學習或校準投影。
3. patch 與文字 prototype 均 L2-normalize。logits 為 CLIP `exp(logit_scale) × cosine`；對 normal/anomalous 兩 logits 做 softmax，取 anomalous 機率作每 patch 分數。
4. 每視窗 15×15 patch 機率圖以 `lab.readout`（同 i96 P-only readout，top-25% rows）回到 240 點，再依視窗覆蓋平均至原時間座標。評分與比較沿用 TSB-AD VUS-PR `sw=100`、`lab.metrics`。
5. 參照窗依 E20 固定契約：均勻取樣最多 R=400 個視窗，排除與 query 時間重疊的窗。RAW feature 用 layer-12 的 `ln_post`、cosine；`RAW_x30` 為前 `ceil(0.3 × allowed references)` 距離平均；另計 RAW_k3 對照。
6. 單獨報 WinCLIP P1；預先固定合併臂為每條序列整段點分數的 **WinCLIP rank percentile 與 RAW_x30 rank percentile 等權平均**，不調權重。rank percentile = `(average_rank - 1)/(T - 1)`，分數方向均為越高越異常。
7. **主要對比**：合併臂 VUS-PR − RAW_x30 VUS-PR。次要對比：WinCLIP 單獨 − RAW_k3；另報 AUC-PR。統計單位為 group；主樣本每組只抽一條。
8. 以 10,000 次 paired group bootstrap、seed `202712070432`，報平均 paired delta 及 percentile 95% CI；另按 MULTI/UCR/NONUCR 分層報告。pilot 有訊號定義為主要對比點估計至少 `+0.01 VUS-PR` 且 95% CI 下界 `>0`。未達即停止，不換提示版本。

## 4. 分層 pilot 清單與前向預算

- 抽樣母體：DEV-A `e20_list.csv`（289 series、222 groups）。先以 `group` 去重、每組取該清單中的第一條代表序列，再依 stratum 隨機抽 MULTI 27、UCR 10、NONUCR 3；每 stratum 的 `random_state` 依序為 20271207、20271208、20271209。只以清單欄位及 raw `Data` 欄長度估計成本，未以標註或分數選樣。
- 固定樣本見 `pilot_sample.csv`；40 條、40 個 group。套用 crop 後預估 10,642 張視窗圖。
- toy 重播使用 `S4_MAIN/e21a_toy.py` 的三個來源、既有 seed 202712070201–203、none/single/repeat5；每個 source×variant 164 張圖，預估 1,476 張。
- pilot + toy 預估共 12,118 個 image forwards；完整代理總配額硬上限 25,000，所有重跑、錯誤嘗試亦計入。文字塔 forward 不計影像 forward，但另記版本與執行時間。
- 若達 Go，僅在剩餘額度內依固定 seed 202712070433 起抽一個不重複 group 的第二批分層樣本作有限擴大；不宣稱完整 289 條全清單結果。全清單若超出 25,000 配額，停止並回報所需額外額度，不削減單序列 views 來冒充同契約。

## 5. toy 機制對照（事前預期）

完全重播 `S4_MAIN/e21a_toy.py` 三來源及注入位置：single 在 t=5700；repeat5 在 t=3300/4500/5700/6900/8100；同一 60 點、平滑噪音型 pattern。對無注入 none 不計 supervised 指標。single/repeat5 報 WinCLIP 與 RAW_x30 的 VUS-PR，並報注入區間平均異常分數及背景分數。預期 WinCLIP 不會像自參照分數那樣因五個相似副本而直接取得鄰居遮蔽；操作化為 3 個來源中至少 2 個的 repeat5 注入區平均 WinCLIP 機率達 single 的 80%，且 repeat5 注入區均高於其背景。此 toy 僅作機制診斷，不代替真實 DEV-A pilot。

## 6. 可否證預期與資源紀錄

- 若投影後 patch 文字分數沒有超過 RAW_k3，或其 rank 融合沒有改善 RAW_x30，則不支持把文字塔投入主模型。
- 若 repeat5 仍大幅下滑，可能是全序列 Own/min-max、patch token 語意不穩或視窗 readout 造成，不把「不依賴副本」當既成事實。
- 逐序列 metrics CSV 留在本機交付資料夾；逐點分數只存遠端 `~/core2612/S4_WINCLIP/`。每批 encode 記入遠端與本機 ledger；不改寫 S4_MAIN 唯讀實驗台。

## 7. 參考文獻（主要來源）

- WinCLIP, CVPR 2023: https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html
- AnomalyCLIP, ICLR 2024: https://arxiv.org/abs/2310.18961
- APRIL-GAN, VAND 2023 report: https://arxiv.org/abs/2305.17382
- VAND 2023 challenge: https://sites.google.com/view/vand-cvpr23
- AdaCLIP, ECCV 2024: https://arxiv.org/abs/2407.15795
- Can LLMs Understand Time Series Anomalies?, ICLR 2025: https://arxiv.org/abs/2410.05440
- TAMA, See it, Think it, Sorted: https://arxiv.org/abs/2411.02465
- VLM4TS, AAAI 2026: https://arxiv.org/abs/2506.06836
- VisualTimeAnomaly, WWW 2026: https://arxiv.org/abs/2502.17812
- VETime, 2026 preprint: https://arxiv.org/abs/2602.16681
- ViTs, 2025 preprint: https://arxiv.org/abs/2510.04710
- VisAnomReasoner, 2026 preprint: https://arxiv.org/abs/2605.30344

