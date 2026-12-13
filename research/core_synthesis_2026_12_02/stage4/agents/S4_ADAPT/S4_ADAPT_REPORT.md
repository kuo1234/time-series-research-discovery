# S4_ADAPT｜P3 adapter 真實 DEV-A 轉移檢驗

## 摘要

- 【事實】評估對象凍結為 P3 最終候選 C1＝R4@α0.75；使用 R4 seeds 0/1/2，checkpoint SHA-256 已與 P3 歸檔值核對。
- 【事實】抽樣規則已在讀取本批分數前固定：DEV-A 中所有 UCR `T≤30,000`；TSB-AD-U 其他族群按固定 seed 分層、每族最多 4 個不同 `group_id`。
- 【事實】凍結樣本 99 條、59 個 `group_id`，預估 22,883 次 image forward；上限 120,000。
- 【事實】BASE 與三個 P3 seed 共用一次 frozen CLIP encode；OEWK `AP_k3_ovl`、排除時間重疊視窗，並同時計算 LMP 與 P-only readout。
- 【事實】99/99 條 score archive、TSB-AD 官方指標、10,000 次 group-paired bootstrap 與 8 張代表波形圖均已完成；所有結果雜湊與分析 manifest 一致。實際共 23,523 次 image forwards（含失敗／中斷嘗試），低於 120,000 上限。
- 【主要結果】P3 seed-mean 的整體 LMP VUS-PR Δ=+0.0062（95% CI −0.0069 至 +0.0187）、AUC-PR Δ=+0.0029（−0.0129 至 +0.0180），均未排除零；UCR top-1 group-mean Δ=−0.0556（−0.1667 至 0）。DEV-A 僅支持族群間有異質性的探索性訊號，未證明整體正向轉移。

## 1. 研究問題與候選凍結

本實驗只回答：P3 adapter 在這批真實開發資料上是否相對原始 ViT4TS 有正向轉移，以及其增量出現在哪些資料族群或異常型態。資料均屬 DEV-A 開發資料，不是獨立確認集。

依 `research/i98_r2_wavelet_temporal_adapter/reviews/p3/P3_PROTOCOL.md` §3，P3 主候選 C1 是 `R4@α_R4`；R4 的 VAL_BAL 在 α∈{0.25, 0.5, 0.75, 1.0} 中以三 seed 平均最高者選擇，結果為 α=0.75。依協定與 `selection.json`，推論使用 R4 seeds 0、1、2，逐 seed 報告並以三 seed point-score 算術平均形成 `P3_MEAN`。沒有重選 α，也不載入 A4/C2。

P3 是以合成事件監督訓練的 frozen-CLIP layer-12 P-scale patch-token 殘差 adapter：896 維 token 經 128 維 bottleneck 後投影回 896 維；參數 255,233。推論遵循 `x′ = x + 0.75·centre_views(Δ(x,0))`，numeric guide 置零；LMP 讀出由轉換後 P token 依 harness masks 池化重建 L/M/P。checkpoint 遠端唯讀路徑為 `~/i98_adapter/p3/runs/R4_s{0,1,2}.pt`；三個 state dict 均已以同參數結構 strict-load 驗證。

| Seed | 凍結 checkpoint SHA-256 |
|---:|---|
| 0 | `15dda0a9245d7bd24cc69cd420e2b8ed8ef0da2bf8b5d355194181a27dc3c0c4` |
| 1 | `6da60e28212034e1f502156d9848059022336057153eb654c911db291c523a03` |
| 2 | `df727d3ea7ba32c4fddec649e8ce4072bffa2ad0a864a386ac43d2d8255fb314` |

## 2. 分數檢視前固定的資料抽樣

輸入為 `agents/S4_DATA/dev_split_v1.csv` 的 `split == DEV-A` 列，並以 Stage 4 benchmark manifest 的 `source_file` 對齊 T 與 canonical raw SHA-256。完整規則程式為 `select_dev_a.py`；凍結清單 `selection_dev_a.csv` 不含標籤或事件座標，規則摘要在 `selection_rule.json`。

1. UCR Archive 2021：納入 DEV-A 中全部 `T≤30,000` 序列，不再抽樣。
2. TSB-AD-U：僅納入 DEV-A、`T≤30,000` 且 `group_family != UCR-linked-source` 的候選。UCR-linked-source 排除是為避免與完整納入的 UCR 源序列重複代表。
3. 依 `group_family` 分層；各層先將 `group_id` 排序，再用 `numpy.default_rng(202712060201)` 無放回均勻抽最多 4 個不同群組。若入選群組含多條候選序列，先依 `series_id` 排序，再用同一 RNG 均勻抽 1 條。
4. 固定結果：UCR 52 條／12 群組；TSB-AD-U 47 條／47 群組；總計 99 條／59 群組、22,883 個 240 點視窗。只看長度、群組欄位與 manifest，未以任何 detector 分數或標籤選樣。

來源型態註記：固定樣本中有 5 條 TSB-AD-U `series_id` 明確含 `Synthetic`（TODS 4、YAHOO 1）；依預定抽樣規則保留，報告不把這 5 條當作實體感測器資料的證據。整體與逐族群數字仍依原樣本完整報告。

選樣輸入雜湊：DEV-A split `c01e17421b4c6918577c10fe20db4872e409c1f2fb2ad55283af8f96d8a15573`；benchmark manifest `3ae502adbe19f7bc30ff7bf1d9e54b2bde1a272ca05a6052e7cfa1a8112f7616`；凍結選樣 CSV `9a7649e32d4d931c72512edf5349b184de558f6fab1ff5c9377e921f8c1cfe77`。

## 3. 執行與評估契約

- 使用 Stage 4 `harness/s4_vit4ts.py` 的 upstream renderer、`encode_image` layer-12 L/M/P tokens、OEWK scorer、harmonic L/M aggregation、view stitching 與尾端對齊；核對 upstream commit `0be0fc5`、ViT 權重 SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。所有臂共享一次 encode，未為 adapter 增加 image forward。
- 偵測契約為 zero-shot self-reference：每序列只用自身未標註的所有 views 作 reference，排除時間重疊；不使用 train 前綴訓練、跨序列校準或標籤。DEV-A labels 只由評估器讀取以計算指標。
- 主要對比：`BASE` vs 三個 `P3_s{0,1,2}`；同 token 另報 `BASE_P`、`P3_P`。兩種讀出均為 OEWK `AP_k3_ovl`，reference 為序列內全部 views；所有選樣序列 ≤768 views，故不用近似抽樣 reference。
- 官方排序指標採 Stage 4 harness 所用 TSB-AD `get_metrics`；`slidingWindow=find_length_rank(raw_x.reshape(-1,1), rank=1)`。另報官方 AUC-PR、UCR 單事件序列 top-1 命中（±100 點）；逐序列、逐族群結果完整留存。
- 統計先在 `group_id` 內平均多序列，再以 group 為 paired bootstrap 單位，10,000 次、seed `202712060202`；報整體與 `group_family` 分層的 P3−BASE 配對差及 percentile 95% CI。R4 seed 個別結果與 pointwise seed-mean 結果分開列出。
- 事件型態檢視會結合分數增減尾端的波形圖，以及標註事件相對正常區段的水準、振幅、差分／尖峰與主週期診斷；週期 heuristic 只用於候選篩查，型態判讀以波形檢視為主。
- 所有大 token、point/view scores、含標註資料與波形圖先留在遠端 `~/core2612/S4_ADAPT/`；本機只帶回程式、彙總、逐序列指標、必要的小型圖與雜湊。Forward ledger 遠端寫 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`，完成後同步本代理每次程序執行的 ledger 行到本機 `stage4/ledger/stage4_ledger.jsonl`。
- 執行紀錄：首輪在 242 次 forward 後因清理 adapter 物件的 Python 作用域錯誤中止（非 OOM）；已修正為重用同一 adapter，重跑時保留並跳過首輪已完整輸出的第一條序列。首輪失敗與重跑 forward 均保留於 ledger，預算按實際嘗試累加。
- 第一條序列沿用首輪完整 score archive，因此逐序列 provenance 中其 runner code hash 會與其餘序列不同：首輪 `c5b813f5…`、修正版 `ee295bd6…`。兩版差異僅為 adapter 物件的生命週期清理，影響續跑穩定性而不改變 renderer、encode、adapter 數值計算或 scorer。
- 中斷、OOM 與續跑紀錄：修正版第二輪在 94/99 條 score archive 後停止；該輪完成 score rows 的 forwards 合計 21,310，第 95 條 497 個 views 的 L/M/P token memmap 尾端均有完整有限值，但未產生 score archive，故該輪共 21,807 forwards。其後曾於 host available 32 GB 時啟動一次未持鎖續跑，CLIP 權重 `.to(cuda)` 發生 CUDA OOM，尚未 image encoding，0 forwards；依使用者更新規則取得 `~/core2612/S4_LEDGER/gpu_slot4.lock` 後再續跑一次，available RAM 38 GB、持鎖 owner／時間已記錄，成功完成剩餘 5 條（1,474 forwards），無 OOM，並立即釋鎖。累計實際 forwards 為首輪 242 + 中斷輪 21,807 + OOM 輪 0 + 成功續跑 1,474 = 23,523，低於 120,000；所有嘗試均記入 ledger。

## 4. 結果與解讀

### 4.1 整體主指標

以下為先在 `group_id` 內平均、再對群組等權平均的官方指標／UCR top-1；P3 seed-mean 是三個 point-score 向量先平均再重算指標。括號為相對同一 readout BASE 的差。

| Readout / metric | BASE | P3 s0 | P3 s1 | P3 s2 | P3 seed-mean |
|---|---:|---:|---:|---:|---:|
| LMP VUS-PR（59 groups） | 0.6404 | 0.6462 (+.0057) | 0.6464 (+.0060) | 0.6442 (+.0038) | 0.6466 (+.0062) |
| LMP AUC-PR（59 groups） | 0.5141 | 0.5150 (+.0009) | 0.5134 (−.0006) | 0.5188 (+.0047) | 0.5170 (+.0029) |
| LMP UCR top-1 ±100（12 groups／52 series） | 0.6797 | 0.6519 (−.0278) | 0.6242 (−.0556) | 0.6519 (−.0278) | 0.6242 (−.0556) |
| P-only VUS-PR（59 groups） | 0.6060 | 0.6178 (+.0119) | 0.6159 (+.0099) | 0.6132 (+.0072) | 0.6171 (+.0112) |
| P-only AUC-PR（59 groups） | 0.4659 | 0.4710 (+.0051) | 0.4706 (+.0047) | 0.4708 (+.0048) | 0.4726 (+.0066) |
| P-only UCR top-1 ±100（12 groups／52 series） | 0.5686 | 0.5762 (+.0076) | 0.6178 (+.0492) | 0.5762 (+.0076) | 0.6178 (+.0492) |

seed-mean 的 95% group-paired bootstrap CI：LMP VUS-PR Δ +0.0062 [−0.0069, +0.0187]、AUC-PR Δ +0.0029 [−0.0129, +0.0180]；P-only VUS-PR Δ +0.0112 [−0.0047, +0.0278]、AUC-PR Δ +0.0066 [−0.0105, +0.0244]；LMP UCR top-1 Δ −0.0556 [−0.1667, 0]、P-only Δ +0.0492 [−0.0694, +0.1818]。所有對應 seed 0/1/2 的 CI 也均包含或觸及零。UCR 未加權逐序列命中數為 LMP BASE 34/52、P3 s0/s1/s2/mean 為 33/52、32/52、33/52、32/52；P-only BASE 29/52、P3 seed-mean 31/52。推論以群組配對結果為主，原始命中數僅作描述。

### 4.2 資料族群與事件型態

各 `group_family` 的 LMP seed-mean VUS-PR paired Δ（10,000 draws）如下。族群分層屬探索分析；部分族群只有 1–2 個群組，CI 離散或退化，不能視為穩健的族群定論。

| Family | groups | Δ VUS-PR | 95% CI |
|---|---:|---:|---:|
| IOPS | 2 | −0.1288 | [−0.2128, −0.0449] |
| MSL | 4 | +0.0170 | [−0.0008, +0.0348] |
| MULTI-IOPS+WSD | 3 | +0.0007 | [0, +0.0020] |
| NAB | 4 | +0.0155 | [−0.0491, +0.0746] |
| NEK | 4 | +0.0070 | [−0.0064, +0.0203] |
| OPPORTUNITY | 4 | +0.0423 | [+0.0057, +0.1047] |
| SED | 1 | −0.0249 | 單一群組，CI 不具推論力 |
| SMAP | 4 | +0.0104 | [−0.0009, +0.0274] |
| SMD | 4 | −0.0053 | [−0.0123, 0] |
| Stock | 4 | +0.0060 | [+0.0035, +0.0085] |
| TAO | 1 | +0.0080 | 單一群組，CI 不具推論力 |
| TODS | 4 | −0.0181 | [−0.0313, −0.0049] |
| UCR-linked-source（UCR） | 12 | +0.0327 | [+0.0028, +0.0657] |
| WSD | 4 | −0.0136 | [−0.0397, +0.0035] |
| YAHOO | 4 | +0.0002 | [−0.0242, +0.0325] |

AUC-PR 亦呈異質性：NEK +0.0369 [+.0199, +.0535]、Stock +.0035 [+.0018, +.0056]；IOPS −.0779 [−.1433, −.0125]，MULTI-IOPS+WSD −.0510 [−.1333, −.0008]。這些分層比較未校正多重檢定。UCR-linked-source 的官方 VUS-PR 有正向群組平均，但同一 UCR 子集的 LMP top-1 下降，故不能解讀為所有 UCR 任務均改善。

事件型態 heuristic（允許重疊）標記：水準／平均位移候選 38 條、振幅／變異候選 54 條、短尖峰候選 24 條、週期／頻率候選 29 條、其他形狀 24 條。各類型的 LMP VUS-PR 平均 Δ 分別約 +.0035、+.0158、+.0019、+.0064、+.0291；同類內正負例並存，且 heuristic 僅供篩查，不支持明確的機制歸因。

已檢視 8 張依兩端分數差挑出的波形／分數圖。例：`TSBADU::275_IOPS...`（level/amplitude 候選）Δ VUS −.2128，事件附近 P3 峰值較 BASE 低；UCR distorted Mesoplodon（週期候選）Δ −.0840，局部異常峰亦較低。相對地，UCR InternalBleeding5、InternalBleeding10 分別 Δ +.3211、+.3160；NAB Facility 兩例分別 +.0451、−.0805。正負結果並未按「頻率型／水準型」等粗分類一致分開，波形只作現象核對，不作因果解釋。

圖檔：IOPS loss [5ce0518f](results/plots/5ce0518f7ec844ef1dc4af8d.png)、Mesoplodon loss [cff7a94](results/plots/cff7a94bc8056e81a99a57ee.png)、InternalBleeding5 gain [ee4d81c](results/plots/ee4d81c8aa70488e42e32669.png)、InternalBleeding10 gain [45cfb399](results/plots/45cfb3990e329bec52abf941.png)；另外四張代表圖亦保留於 `results/plots/`。

### 4.3 證據層級與結論

- 【事實】在凍結 DEV-A 99 條／59 群組上，三個 seed 的整體 LMP VUS-PR 與 AUC-PR paired CI 均包含零；seed-mean 沒有整體統計支持的正向增益。UCR LMP top-1 點估計下降，P-only 點估計上升但 CI 寬且包含零。
- 【推論】結果支持「可能有族群依賴的增益／退化」，不支持目前宣稱候選 C1 在 DEV-A 有一致、可泛化的正向轉移。IOPS/TODS 損失及 Stock/OPPORTUNITY 局部增益值得在預先指定、獨立資料上複驗；小樣本分層與未校正多重比較限制其證據強度。
- 【假說】P-only 相對 BASE 的點估計增益略大，可能反映 adapter 修改的 P-scale token 對某些局部形狀有用，而 LMP 重建／聚合未必保留同等排序訊號；本實驗不能辨識此機制，也不能以合成 FREQ/FREQX、H3 結果代替真實資料證據。
- 【範圍限制】全部樣本來自 DEV-A，非獨立確認集；選樣中保留 5 條明確標為 Synthetic 的 TSB-AD-U 序列（TODS 4、YAHOO 1），不得當成實體感測器轉移證據。不可據此宣稱封存集表現、部署效益或因果機制。

## 5. 重放檔案

- 選樣：`select_dev_a.py`、`selection_dev_a.csv`、`selection_rule.json`
- 推論：`s4_adapt_run.py`
- 指標／bootstrap／波形診斷：`s4_adapt_analyze.py`
- 逐序列指標、bootstrap、事件型態摘要、run／analysis manifest 與 8 張代表波形：`results/`；遠端完整輸出保留於 `~/core2612/S4_ADAPT/out/`。本地分析檔與圖檔 SHA-256 均已逐項核對 `analysis_manifest.json`。
- 遠端執行環境採 `~/vlm4ts_phase_r/venv/bin/python3`。成功續跑前取得 `~/core2612/S4_LEDGER/gpu_slot4.lock`（owner `S4_ADAPT`），當時 host available RAM 38 GB；完成後立即釋鎖。分析器以 nice、最多 6 threads 執行，峰值 RSS 約 405 MB（低於 8 GB 限制）。所有四次推論程序嘗試（242、21,807、0、1,474 forwards）均留在遠端／本地 ledger；不得操作 Owner vLLM。
