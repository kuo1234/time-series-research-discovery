# S2B Follow-up 1｜尺度、事件保留與融合規則

**狀態：** DEV 探索性；0 encode、0 ViT forward、0 訓練；未讀取 CONFIRM。  
**執行模型：** `openai/gpt-6-luna`，variant `xhigh`。  
**修正後 evaluator：** `../s2_harness.py`；六 held-base outer LOBO，先凍結 other-five gate，再以相同 gate 評分校準五 base 與 held base。  
**預註冊：** 原文 SHA-256 `d4e3ed9cc7b0334cd5be10b57a015ef4c0c03851aa754db580f713430b5f3a96`；Sol R1 校正 addendum SHA-256 `4349b23da8e5cc3e1b74adc487fddd2066da492bbf9fe8253f25d0bf780afc4b`。完整輸入、程式和輸出雜湊見 `followup1_manifest.json`。

## 摘要

- 【事實】ORACLE_GOLD 2×2 顯示，在長 SHIFT128 的 inner64 提升中，遮罩內保留 LMP 是主要因素：TILE 的 Shapley 主效應 S/WS 為 +.926/+.883；尺度重算為 +.055/+.099。NUM 對應 +.494/+.420 與 +.141/+.116。
- 【事實】遮罩外 c̃ 替換後，原始 LMP 的 scaled-MAD 比 c̃ 版高：S 中位比 1.657（P10–P90 1.287–1.927），WS 中位 1.539（1.181–1.902）。
- 【事實】12 個新 0-encode 臂中，`SCALE_SAFE_VIEWEX_DET_TRIM_NUM` WS VUS=.798、弱 AP=.940、強覆蓋=.927、inner64=.837；對 ZFUSE_NUM 的 VUS 差 +.017，95% CI 跨零。
- 【事實】同一臂 S-only 強覆蓋/inner64=.931/.841；N0/N1 FAR 與 episodes=.0105/1.157、.0113/1.273。BEN_LVL/BEN_AMP FAR=.0296/.0203，未消除良性條件風險。
- 【診斷】WS matched-FP（用各 held base 的事件外標籤配平至 ZFUSE_NUM FAR）下，該臂強覆蓋=.903、inner64=.761、弱召回=1.000；這不是合法 LOBO 指標。
- 【建議】若只做有限辨識力 pilot，凍結 `SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 作 primary fusion，並以 ZFUSE_NUM、修正後 VIEW_EXCLUDE、SEGPRESERVE、同 view 成本 sham 為必要對照；不建議直接展開大型 encode sweep。

## 1. 分析與統計契約

共 144 條件、6 DEV bases。新候選為 `SEGPRESERVE`、`SCALE_SAFE_VIEWEX`、`OR_VIEWEX` 三規則，各配 DET_TRIM／CP_SEGMENT 主遮罩與 TILE／NUM，共 12 臂。候選走同一 label-free `candidate(cond_inputs)` 路徑，輸入不含條件 ID/type、標籤、c̃ 或其可用性；parent invariant checks 17 項候選規則。主遮罩依 R1 修正：VIEW_EXCLUDE 排除與 mask±16 相交 query views；CP_SEGMENT 僅在 LMP 閘段 `[a,b)` 搜尋。`VIEW_EXCLUDE_RAW0_*` 與 `CP_SEGMENT_PM32` 只作事後 DEV 對照。

每個 held H 只以其他五 base 的 N0/N1 校準 gate/change-point 等正常門檻；凍結後同時跑校準側與 H，再由校準側完整分數輸出取得每臂 1% tau。主要指標沿用共享 evaluator：每 base 內條件等權，base paired bootstrap 10,000 次、seed `202612021003`、95% percentile CI，正／負 base 數見 `paired_deltas.csv`。完整 method×group×metric 的均值、CI、SAME／NEAR／FAR、W/S/WS、N0/N1、BEN_LVL/BEN_AMP 見 `metric_summary.csv`；逐條件數值見 `condition_metrics.csv`。

ORACLE_GOLD 2×2 與 c̃ 相關臂只作 label-aware 機制診斷，不是候選或部署結果。Matched-FP 是另一個 label-aware WS 事件外閾值診斷，與上述合法 outer-LOBO tau 明確分開。

## 2. ORACLE_GOLD 2×2：保留事件證據 × LMP robust-z 尺度

四格為：遮罩內保留／不保留原 LMP，交叉原序列尺度凍結／修補序列尺度重算。Local 分支固定自身 full-series robust-z，融合等權。下表列四格中「保留＋重算」減「不保留＋凍結」的總差，及配對 base mean 的 Shapley 平均主效應；交互作用另外列出，避免把交互項歸給單一來源。數字是原始 metric 方向；FAR 越低越好。效應 CI 及四格絕對指標見 `oracle_2x2_factor_decomposition.csv`／`oracle_2x2_metric_summary.csv`。

### WS：兩因素分解

| 分支 | 指標 | 遮罩內保留效應 (a) | 尺度重算效應 (b) | 交互作用 | 總差 |
|---|---|---:|---:|---:|---:|
| TILE | 強覆蓋 | +.385 | +.034 | +.050 | +.419 |
| TILE | SHIFT inner64 | +.883 | +.099 | +.192 | +.981 |
| TILE | FAR（越低越好） | −.00094 | +.00694 | −.00187 | +.00600 |
| TILE | VUS-PR | +.142 | −.015 | +.049 | +.127 |
| TILE | 弱局部 AP | −.001 | +.020 | −.003 | +.019 |
| NUM | 強覆蓋 | +.234 | +.050 | +.092 | +.283 |
| NUM | SHIFT inner64 | +.420 | +.116 | +.220 | +.536 |
| NUM | FAR（越低越好） | −.00042 | +.00324 | −.00083 | +.00283 |
| NUM | VUS-PR | +.130 | +.005 | +.026 | +.134 |
| NUM | 弱局部 AP | −.003 | +.031 | −.006 | +.028 |

### S-only：長事件覆蓋因素比例

| 分支 | 指標 | 保留效應 (a) | 尺度重算效應 (b) | 交互作用 | (a)/(b) 占總差 |
|---|---|---:|---:|---:|---:|
| TILE | 強覆蓋 | +.391 | +.023 | +.018 | 94.5% / 5.5% |
| TILE | SHIFT inner64 | +.926 | +.055 | +.091 | 94.4% / 5.6% |
| NUM | 強覆蓋 | +.271 | +.055 | +.103 | 83.0% / 17.0% |
| NUM | SHIFT inner64 | +.494 | +.141 | +.267 | 77.8% / 22.2% |

【解讀】對最關心的 TILE 長事件內部覆蓋，事件證據保留效應遠大於 MAD 重算效應；NUM 融合下尺度效應占比上升至約 17–22%，仍小於保留效應。尺度重算會改善部分弱 AP，但在這組 oracle TILE/NUM 結果中提高 FAR；VUS 的方向則依分支而異。因交互作用不小、樣本只有六 bases，比例是這個 2×2 的描述性分解，不是獨立因果估計。

### c 與 c̃ 的 robust scale

定義比值為 `scaled_MAD(original LMP c) / scaled_MAD(gold-mask-patched LMP c̃ outside strong±8)`：

| 組別 | 條件數 | 平均 | 中位 | P10–P90 | 平均 scaled-MAD：c → c̃ |
|---|---:|---:|---:|---:|---:|
| S | 36 | 1.647 | 1.657 | 1.287–1.927 | .00803 → .00498 |
| WS | 72 | 1.532 | 1.539 | 1.181–1.902 | .00911 → .00613 |

此分布支持 halo 可能抬高序列尺度，但 2×2 表明其對 TILE inner64 的貢獻小於遮罩內原 LMP 證據保留。

## 3. 12 個新增 0-encode 融合規則

下表為 WS base 平均操作點；各列每一欄的 95% CI 均在 `metric_summary.csv`。弱召回是合法 1% LOBO tau 下的 recall。Episodes 為 false-alarm episodes/1k。

| 新臂 | 弱 AP | 弱召回 | 強覆蓋 | SHIFT inner64 | FAR | Episodes/1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| SEGPRESERVE DET TILE | .734 | 1.000 | .977 | .936 | .062 | .637 | .638 |
| SEGPRESERVE DET NUM | .929 | 1.000 | .892 | .720 | .017 | 1.128 | .785 |
| SEGPRESERVE CP TILE | .717 | .986 | .978 | .938 | .059 | .540 | .624 |
| SEGPRESERVE CP NUM | .935 | 1.000 | .889 | .714 | .017 | 1.090 | .768 |
| SCALE_SAFE DET TILE | .717 | 1.000 | .992 | .980 | .091 | 1.138 | .608 |
| SCALE_SAFE DET NUM | .940 | 1.000 | .927 | .837 | .021 | 1.215 | .798 |
| SCALE_SAFE CP TILE | .694 | 1.000 | .992 | .980 | .085 | 1.051 | .597 |
| SCALE_SAFE CP NUM | .946 | 1.000 | .926 | .833 | .024 | 1.157 | .785 |
| OR_VIEWEX DET TILE | .631 | 1.000 | .973 | .924 | .072 | .839 | .565 |
| OR_VIEWEX DET NUM | .935 | 1.000 | .872 | .690 | .018 | 1.235 | .779 |
| OR_VIEWEX CP TILE | .633 | 1.000 | .980 | .947 | .069 | .762 | .549 |
| OR_VIEWEX CP NUM | .941 | 1.000 | .855 | .647 | .019 | 1.196 | .760 |

### 主要對照

| WS 方法 | 弱 AP | 弱召回 | 強覆蓋 | SHIFT inner64 | FAR | Episodes/1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZFUSE | .837 | 1.000 | .940 | .800 | .056 | .367 | .669 |
| ZFUSE_NUM | .888 | 1.000 | .830 | .559 | .023 | 1.100 | .781 |
| VIEW_EXCLUDE_DET_TRIM_NUM（R1 ±16 主版） | .930 | 1.000 | .867 | .662 | .017 | 1.128 | .785 |
| VIEW_EXCLUDE_CP_SEGMENT_NUM（`[a,b)` 主版） | .935 | 1.000 | .856 | .648 | .017 | 1.090 | .776 |
| VIEW_EXCLUDE_RAW0_DET_TRIM_NUM（事後對照） | .938 | 1.000 | .873 | .672 | .017 | 1.138 | .787 |
| VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_NUM（事後對照） | .947 | 1.000 | .862 | .664 | .017 | 1.090 | .778 |
| ORACLE_CT_OLDCONTRACT（TILE） | .952 | 1.000 | .891 | .735 | .025 | .309 | .801 |
| ORACLE_CT_OLDCONTRACT_NUM | .957 | 1.000 | .864 | .670 | .017 | 1.022 | .793 |
| ORACLE_GOLD（TILE） | .968 | 1.000 | .999 | .995 | .022 | .289 | .798 |
| ORACLE_GOLD_NUM | .960 | 1.000 | .926 | .785 | .013 | 1.042 | .827 |

`SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 是本輪最高 VUS 的 score-only 新臂；相對 ZFUSE_NUM：弱 AP +.052 `[+.016,+.094]`（6/0 bases）、強覆蓋 +.097 `[+.006,+.204]`（5/1）、inner64 +.277 `[+.057,+.542]`（5/1），但 VUS 僅 +.017 `[−.018,+.051]`（3/3）；FAR −.0024 `[−.0091,+.0052]`，episodes +.116 `[−.058,+.280]`。因此可說有局部 AP 與覆蓋訊號，不能說 VUS 或整體操作點已勝過 ZFUSE_NUM。

### S-only 強覆蓋／inner64 代價

| 方法 | 強覆蓋 | SHIFT inner64 | FAR | Episodes/1k |
|---|---:|---:|---:|---:|
| ZFUSE | .969 | .899 | .059 | .675 |
| ZFUSE_NUM | .864 | .617 | .025 | 1.235 |
| VIEW_EXCLUDE_DET_TRIM_NUM | .909 | .769 | .016 | 1.292 |
| VIEW_EXCLUDE_CP_SEGMENT_NUM | .903 | .752 | .016 | 1.331 |
| SEGPRESERVE DET TILE / NUM | .983 / .923 | .954 / .810 | .062 / .016 | .810 / 1.292 |
| SEGPRESERVE CP TILE / NUM | .983 / .924 | .952 / .809 | .058 / .018 | .714 / 1.273 |
| SCALE_SAFE DET TILE / NUM | .997 / .931 | .992 / .841 | .079 / .017 | .868 / 1.447 |
| SCALE_SAFE CP TILE / NUM | .997 / .934 | .992 / .843 | .074 / .021 | .868 / 1.466 |
| OR_VIEWEX DET TILE / NUM | .982 / .920 | .957 / .802 | .072 / .016 | .656 / 1.331 |
| OR_VIEWEX CP TILE / NUM | .983 / .904 | .957 / .747 | .066 / .018 | .598 / 1.312 |

### SAME／NEAR／FAR

`SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 的 WS SAME／NEAR／FAR 弱 AP 為 `.932/.931/.956`，強覆蓋 `.978/.910/.893`，inner64 `.947/.796/.768`，VUS `.825/.807/.761`；對應 point FAR `.027/.014/.021`。ZFUSE_NUM 的 VUS `.805/.795/.743`、inner64 `.698/.611/.370`。完整 CI 和每組 episodes 見 `metric_summary.csv`。

### BEN 與正常條件誤報

下列為 selected NUM 臂的 `(point FAR, false episodes/1k)`；所有 TILE/NUM 規則的完整 group rows 在 `metric_summary.csv`。

| Group | ZFUSE_NUM | VIEW_EXCLUDE DET NUM | SEGPRESERVE DET NUM | SCALE_SAFE DET NUM | SCALE_SAFE CP NUM | OR_VIEWEX DET / CP NUM |
|---|---:|---:|---:|---:|---:|---:|
| N0 | .0105 / 1.157 | .0105 / 1.157 | .0105 / 1.157 | .0105 / 1.157 | .0105 / 1.157 | .0119 / 1.273 / .0119 / 1.273 |
| N1 | .0113 / 1.273 | .0113 / 1.273 | .0113 / 1.273 | .0113 / 1.273 | .0113 / 1.273 | .0095 / 1.273 / .0095 / 1.273 |
| BEN_LVL | .0350 / 2.431 | .0296 / 2.315 | .0296 / 2.315 | .0296 / 2.315 | .0458 / 2.315 | .0262 / 2.546 / .0318 / 2.546 |
| BEN_AMP | .0203 / 1.389 | .0203 / 1.389 | .0203 / 1.389 | .0203 / 1.389 | .0237 / 1.736 | .0204 / 1.620 / .0204 / 1.620 |

CP_SEGMENT 主 mask 仍會觸發 BEN_LVL **3/6**、BEN_AMP **1/6**、N0 **1/6**、W **2/12**；PM32 也有相同觸發條件，但 mask 面積／view budget 不同。不能只看 event-set coverage 選 mask。

## 4. Label-aware matched-FP 診斷（非合法 LOBO）

每個 held base 先取 ZFUSE_NUM 在 WS 所有事件±8外點的實測 FAR（用它自己的合法 outer-LOBO tau），再用同一 held-base WS **標籤事件外點**調其他方法 tau。六個 target FAR 範圍 `.0173–.0296`，平均 `.0232`。這個步驟使用 held labels，僅作 operating-point 診斷，不得替代／混稱 1% N0/N1 LOBO 結果。

| 方法 | 弱召回 | 強覆蓋 `[95% CI]` | inner64 `[95% CI]` |
|---|---:|---:|---:|
| ZFUSE_NUM | 1.000 | .830 `[.745,.914]` | .560 `[.350,.769]` |
| VIEW_EXCLUDE_DET_TRIM_NUM | 1.000 | .868 `[.783,.948]` | .679 `[.438,.879]` |
| SEGPRESERVE_DET_TRIM_NUM | 1.000 | .879 `[.789,.960]` | .708 `[.448,.914]` |
| SCALE_SAFE_VIEWEX_DET_TRIM_NUM | 1.000 | .903 `[.846,.960]` | .761 `[.608,.914]` |
| SCALE_SAFE_VIEWEX_CP_SEGMENT_NUM | 1.000 | .896 `[.835,.957]` | .757 `[.600,.912]` |
| OR_VIEWEX_DET_TRIM_NUM | 1.000 | .858 `[.748,.952]` | .679 `[.401,.899]` |

完整每條件 tau、實際事件外 FAR 與所有臂的 matched-FP 數字見 `matched_fp_conditions.csv`、`matched_fp_targets.csv`、`matched_fp_summary.csv`。

## 5. Encode pilot 的凍結融合建議與外遮罩上限參照

### 建議凍結規則

若主模型仍要做小型、明確只驗證「影像修補是否超過 score-only routing」的 pilot，建議唯一 primary fusion 凍結為 **`SCALE_SAFE_VIEWEX_DET_TRIM_NUM`**：

1. 用 other-five N0/N1 凍結 DET_TRIM gate；mask±16 query-view exclusion 作 score-only routing 對照。
2. LMP robust-z 尺度只用不在 `mask ∪ context_reachable(mask±16)` 的原始 LMP points估計；local NUM 分支仍用其 full-series robust-z；兩支固定等權融合。
3. Pilot 需同時報 candidate `SCALE_SAFE_VIEWEX_DET_TRIM_NUM`、`ZFUSE_NUM`、R1 修正後 `VIEW_EXCLUDE_DET_TRIM_NUM`、`SEGPRESERVE_DET_TRIM_NUM`、同 view-pair 成本 sham；`ORACLE_CT_OLDCONTRACT`／`ORACLE_GOLD` 僅是 label-aware 上下文。BEN_LVL、BEN_AMP、N0/N1 必須同批評估。

理由是該臂在 NUM 候選中給出最高 WS VUS、weak AP，且比普通 VIEW_EXCLUDE NUM 多保留長 SHIFT inner64；相對 ZFUSE_NUM 的 VUS CI 仍跨零，FAR/episodes 也未確立改善，所以這是待驗證的凍結規則，不是 encode pass 或擴大 sweep 的充分理由。若 pilot 目標是最大 mask recall 而非整體操作點，可另將嚴格 `[a,b)` CP_SEGMENT 作預先聲明的 sensitivity mask；它的 BEN_LVL 假觸發與較高 view 成本不可隱去。

### c̃ 參照：修補誤差與 mask-zone 兩部分

為了把「只改 mask 外分數」與 mask 覆蓋不足分開，採同一 SCALE_SAFE fusion、同一 candidate 的合法 outer-LOBO tau、同一 frozen robust-z scale：

- `same-mask c̃`：固定 DET_TRIM mask，遮罩內保持 LMP，mask 外以 c̃ 取代；candidate→same-mask c̃ 是修補誤差參照。
- `gold-mask c̃ same-rule`：只把 mask 換成 gold strong±8，仍用同一 candidate tau／尺度；same-mask→gold-mask 是 mask-zone 參照。
- 標準 `ORACLE_GOLD_NUM` 另列為舊 gold oracle 參照（其 own LOBO tau／標準 robust-z），不與固定 tau 的兩個差值混算。

| WS 指標 | Candidate | Same-mask c̃ | Gold-mask c̃ same-rule | 修補差 (same−candidate) | Mask-zone 差 (gold−same) | Gold-mask 總差 |
|---|---:|---:|---:|---:|---:|---:|
| 弱 AP | .940 | .960 | .968 | +.021 | +.008 | +.029 |
| 強覆蓋 | .927 | .910 | .974 | −.017 | +.064 | +.047 |
| SHIFT inner64 | .837 | .801 | .930 | −.036 | +.129 | +.093 |
| FAR（低為好） | .0206 | .0242 | .0195 | +.0036 | −.0048 | −.0012 |
| Episodes/1k（低為好） | 1.215 | 1.109 | 1.157 | −.106 | +.048 | −.058 |
| VUS-PR | .798 | .800 | .837 | +.002 | +.037 | +.039 |

因此按本次 c̃ 參照，若只保留同一 mask、只修補 mask 外，**長事件覆蓋並未得到正向增益**（強覆蓋 −.017、inner64 −.036）；若再把 mask 擴至 gold，額外 mask-zone 參照為 +.064／+.129，gold-mask 總差 +.047／+.093。這不是任意修補器的數學保證上界：c̃ 本身可能有修補誤差；`ORACLE_GOLD_NUM` 的 own-tau WS 參照 VUS=.827、強覆蓋=.926、inner64=.785，亦不支配所有同規則分數。這些數字只量化本資料、凍結融合與 c̃/gold-mask 假設下的可見 headroom，不能宣稱實際 encode 能取得。

## 6. 產物

- `PREREG_FOLLOWUP1.md`、`PREREG_FOLLOWUP1.sha256`、`PREREG_FOLLOWUP1_R1_ADDENDUM.md`、`PREREG_FOLLOWUP1_R1_ADDENDUM.sha256`
- `run_followup1.py`、`followup1_manifest.json`、`run_stdout.json`
- `condition_metrics.csv`、`metric_summary.csv`、`paired_deltas.csv`、`score_hashes.csv`
- `oracle_2x2_conditions.csv`、`oracle_2x2_factor_decomposition.csv`、`oracle_2x2_metric_summary.csv`
- `mad_ratio_conditions.csv`、`mad_ratio_summary.csv`、`oracle_same_mask_headroom.csv`
- `matched_fp_conditions.csv`、`matched_fp_targets.csv`、`matched_fp_summary.csv`
- `mask_diagnostics.csv`、`strong_pm8_mask_diagnostics.csv`
- `pre_r1/` 保留首次未套用 Sol R1 修正版的中間輸出；僅作歷史留存，**不應作為本報告結果**。

## Erratum 2 — Sol R2 score-splice、尺度診斷與 matched-FP 限定（追加，不改原文）

本節依 Sol R2 獨立審查補充解讀與可稽核性；上文原數字及產物均保留。

1. **`c̃` 是特定 score-splice 參照，不是影像修補上界。** I1 的 `c̃` 只在原 DET_TRIM mask 外替換 LMP，遮罩內保留原 LMP；這不是實際影像重編，也不等同「保留事件、只移除 halo」的完美修補。六個 outer folds 中，`SCALE_SAFE_VIEWEX_DET_TRIM_NUM` 與 `ORACLE_REPAIR_SAME_MASK_SAFE_DET_NUM` 的 tau 是分別計算、未由程式強制共用，但逐 fold 數值完全相等：AR2-001/002=`3.9576982/3.8964133`、SEAS-001/002=`4.3476596/4.3476596`、RWS-001/002=`3.8955791/4.2388232`。弱 AP 與 VUS 不使用 tau；等 tau 僅驗證本次其餘操作點比較的數值相等。

   WS 的 same-mask c̃ − SCALE_SAFE 路由配對差（六 base、探索性 95% CI）為：VUS `+.00209 [−.01700,+.01882]`、弱局部 AP `+.02080 [+.00668,+.03579]`、強覆蓋 `−.01693 [−.04970,0]`、SHIFT inner64 `−.03559 [−.10417,0]`、FAR `+.00360 [−.00125,+.01016]`、episodes/1k `−.10610 [−.26042,+.06752]`。Gold-mask − same-mask 的 VUS/inner64 差為 `+.03726/+.12891`，但會把更多真事件點切回原 c 分數，不能解讀為其他遮罩或影像修補可得增益。另以全序列 robust-z 重算 same-mask c̃ 時，相對路由 VUS/inner64/FAR 為 `−.00513/−.16710/−.00386`；這說明尺度契約會改變操作取捨，不支持把本 score splice 稱為任何實際修補的上限。

2. **Matched-FP 是 held-label 診斷，且 ties 令實際計數可少於目標。** 目標為各 held base 上 ZFUSE_NUM 合法 LOBO tau 的 WS 事件±8 外側 FP 整數數；其他臂再以相同 held-label 外側點選 strict-`>` order-statistic 門檻。六個目標分別為 `301/15888`、`471/15888`、`275/15888`、`447/15888`、`379/15888`、`334/15888`。14 個 held-base×arm 格因 ties 少於目標 1–3 點；無超額格，故「匹配」應理解為不超出同一 FP 預算，不保證精確配平。重點 same-mask c̃ 與 SCALE_SAFE 路由在六個 base 的實際 FP 數仍完全相等；此 held-label matched-FP 診斷下，弱 AP 為 `.88487 vs .90267`、inner64 為 `.72005 vs .76085`。這仍非合法 LOBO 結果。未來若重做，應直接傳整數 FP 預算，避免浮點 `floor((k/n)*n)` 邊界。

3. **安全 MAD fallback 與 AP 排名的文字更正。** `scale_stats` 在呼叫端檢查前已把零 MAD 換成標準差，因此 safe slice「MAD=0、std>0」時不會觸發 prereg 所述退回 full series；玩具反例 safe 960 點、raw scaled-MAD 為 0，實際 `fallback=False`、scale `.003226`。本次六 DEV 的四種 mask×branch 沒有出現此退化，故是實作缺口而非本批結果改變。上文第 3 節「最高 AP」應更精確為：DET_NUM 弱 AP `.940`，CP_NUM `.946`（最高）；DET_NUM 的 VUS `.798` 才高於 CP_NUM `.785`。上文第 5 節的 c̃ 數字限於所述固定尺度、固定遮罩 score-splice，不是修補 headroom 上界。

## Erratum 3 — Sol R3 指標標籤更正（追加，不改原文）

Erratum 2 第 2 點的 matched-FP 數字 `.88487 vs .90267` 是**強覆蓋**，不是弱 AP；該句中的指標名稱更正為「強覆蓋」。`inner64` 的 `.72005 vs .76085` 標籤正確。原列數值均保留，且這項文字更正不構成新的分析或判定。
