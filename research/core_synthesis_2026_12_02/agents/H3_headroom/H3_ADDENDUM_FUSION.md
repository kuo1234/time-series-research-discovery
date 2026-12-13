# H3 Addendum｜固定 robust-z 融合短支援通道（DEV-only）

**日期：2026-12-02｜狀態：探索性分析；非確認性結論**

## 摘要與閘門 (b)

本追加分析固定沿用 #97／#103 的 ZFUSE 算術，只將其中 LMP 分支換成 `DET_TRIM × NUM_knn1_m4, m=0` 去耦合後的 LMP 分數，另測同規則與 `TILE_P` 或數值臂融合。所有臂均在同一批 6 個 DEV base 上，以該臂自己的 LOBO N0/N1 1% 門檻評估。

**對主模型閘門 (b) 的結果：在這批 DEV 上兩個 `FZ_TRIM` 臂的 WS 弱召回均為 1.000，與重新校準後的 ZFUSE 相同（逐 base 差都為 0）。** 它們同時有較低 WS far 與較高 VUS：

- `FZ_TRIM_TILE − ZFUSE`：弱召回差 `.000`（0 正／0 負）；far 差 **−.032** `[−.044,−.019]`（0／6）；VUS-PR 差 **+.132** `[+.072,+.195]`（6／0）。
- `FZ_TRIM_NUM − ZFUSE`：弱召回差 `.000`（0／0）；far 差 **−.040** `[−.058,−.023]`（0／6）；VUS-PR 差 **+.123** `[+.048,+.199]`（5／1）。

因此，依「弱召回不低於 ZFUSE，且 WS far 與 VUS 不退」的描述性判準，兩個 `FZ_TRIM` 融合臂都通過閘門 (b)。這不是確認性通過：只有 6 個 base、沒有多重比較校正；而且遮罩外使用 I1 `c̃` 的完美修補，故結果仍是**label-free 偵測＋oracle 修補**，不是可部署方法。`FZ_TRIM_NUM` 另有 benign／W-only false-episode 增幅，需一併看待。

## 預先固定的融合規則

核對 #97／#103 實作後，ZFUSE 並非 max，而是兩條 stitched score 各自逐條件 robust-z 後的固定等權算術平均：

1. 對同一條件的 1440 點 stitched 分數序列 `x`，逐序列計算
   `rz(x) = (x − median(x)) / (1.4826 × median(|x − median(x)|))`。
2. 若 scaled MAD `≤ 1e−12`，分母改用 `std(x) + 1e−12`。
3. 融合為 `0.5 × (rz(left) + rz(right))`。統計量來自該條件自身的整條序列；不是用事件標籤、N0/N1、跨 base 統計量或學習權重來做 robust-z。

依據：#97 `code/i96_core.py:209–213`（robust-z）、`code/stageA_run.py:54`（`0.5*(rz(BASE_LMP)+rz(TILE_P))`）、`reviews/p1/code/p1_score.py:111–112`（等權融合）；#97 `RESULTS.md` §0 將 ZFUSE 定義為 BASE_LMP 與 TILE_P 各自 robust-z 後平均。#103 的 H3 `analyze_headroom.py:88–93, 502–509` 使用相同 robust-z 與相同 ZFUSE 算式。

固定臂如下，未依結果改權重或掃描參數：

- `FZ_TRIM_TILE`：`0.5 × (rz(DET_TRIM_NUM_knn1_m4_m0 LMP) + rz(TILE_P))`。
- `FZ_TRIM_NUM`：`0.5 × (rz(DET_TRIM_NUM_knn1_m4_m0 LMP) + rz(NUM_knn1_m4))`。
- `FZ_OR_TILE`：`0.5 × (rz(OR_FULL_LMP_m8_refc) + rz(TILE_P))`，label-aware 上界參照。
- 對照：同批資料重算的 `ZFUSE`、`BASE_LMP`、`JOINT_P`、`TILE_P`、`NUM_knn1_m4`。

`DET_TRIM_NUM` gate 完全沿用局部邊界 addendum：BASE_LMP 超過其他五個 base 的 LOBO 99.9% 門檻形成連續段；每段只保留其中 NUM 超標點第一至最後一點，m=0。若有 LMP gate 觸發，遮罩內留原始 LMP、外側換成既有 I1 `c̃` LMP（ref=`c`）；若沒有 gate 觸發，保留原始 LMP。`FZ_OR_TILE` 僅在 S/WS 使用真實強事件 span ±8 做 label-aware 修補。

N0/N1、BEN、W-only 沒有可用的 `c̃` 修補，所有候選都保留原始 LMP，再照固定公式融合。這些條件仍重新計算融合分數與 FAR；不把缺失的 `c̃` 假設成可用。因而 no-`c̃` 下 `FZ_TRIM_TILE`、`FZ_OR_TILE` 與 ZFUSE 完全相同；`FZ_TRIM_NUM` 仍因第二分支改成 NUM 而不同。

## 資料與門檻

- 6 個已曝光 DEV base：108 個 S/WS 事件條件，以及 36 個無 `c̃` 的 N0/N1/W/BEN 條件，共 144 條件。
- 0 新 encode、0 訓練；未讀取、生成或解封 CONFIRM 資料、token 或標籤。只重用已存在分數／I1 `c̃` 快取，並用既有 deterministic numeric scorer 重算數值分數。
- `DET_TRIM` 的 BASE_LMP 與 NUM gate 門檻各以其他五個 base 的 N0/N1 計算 LOBO 99.9 百分位、strict `>`。
- **八個評估臂各自獨立校準 1% 門檻**：對每個 held-out base，將其他五個 DEV base 的 N0/N1 score points pooled 後計算該臂門檻。每一 fold 為 10 條正常序列、14,400 點。所有對照亦重校準，未混用不同臂門檻。
- #97 的 `eval_all.csv.gz` 含 30 個 base；其中已發布門檻不是本分析「其餘五個已曝光 base」的門檻，所以本分析不直接沿用。`fusion_threshold_parity.csv` 僅記錄舊門檻差異供稽核，不作為新門檻的 parity 失敗。新門檻明細見 `fusion_thresholds.csv`。
- 因校準集合不同，本表的 ZFUSE 弱召回 1.000 不應和舊 H3 表使用 #97 已發布門檻的 .986 混為同一操作點；W-only `BASE_LMP` 也從前一 addendum 的 .500（已發布門檻）變為本次對六個 DEV base 重校準後的 .333。新比較對所有臂一致使用題定的六 base、other-five LOBO。
- 彙總先在每個 base 內對條件等權平均，再以 6 bases bootstrap 10,000 次（seed=`202612021003`）。表中絕對值為跨 base 平均；完整 95% CI 見 `fusion_metric_summary.csv`。配對差為 treatment − ZFUSE，附 95% base-bootstrap CI 及正／負 base 數。

## WS 絕對指標

`far` 為所有事件 ±8 外的超門檻點比例；`SHIFT inner64` 是 SHIFT128 強事件中央 64 點覆蓋。表列平均值，完整 CI 在 summary CSV。

| 方法 | 弱局部 AP | 弱召回@1% | 強覆蓋@1% | SHIFT inner64 | far | 聯合召回@1% | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| FZ_TRIM_TILE | .952 | 1.000 | .891 | .735 | .025 | 1.000 | .801 |
| FZ_TRIM_NUM | .957 | 1.000 | .864 | .670 | .017 | 1.000 | .793 |
| FZ_OR_TILE（label-aware 上界） | .968 | 1.000 | .999 | .995 | .022 | 1.000 | .798 |
| ZFUSE | .837 | 1.000 | .940 | .800 | .056 | 1.000 | .669 |
| BASE_LMP | .624 | .625 | 1.000 | 1.000 | .055 | .625 | .574 |
| JOINT_P | .892 | .889 | .761 | .269 | .019 | .889 | .702 |
| TILE_P | .858 | .889 | .638 | .053 | .010 | .889 | .689 |
| NUM_knn1_m4 | .815 | 1.000 | .659 | .277 | .013 | 1.000 | .681 |

## S 絕對指標

S 沒有弱事件，因此弱局部 AP、弱召回、聯合召回及 VUS 不適用。

| 方法 | 強局部 AP | 強覆蓋@1% | SHIFT inner64 | far |
|---|---:|---:|---:|---:|
| FZ_TRIM_TILE | .941 | .906 | .780 | .015 |
| FZ_TRIM_NUM | .931 | .911 | .786 | .014 |
| FZ_OR_TILE（label-aware 上界） | 1.000 | 1.000 | 1.000 | .013 |
| ZFUSE | .930 | .969 | .899 | .059 |
| BASE_LMP | .953 | 1.000 | 1.000 | .044 |
| JOINT_P | .920 | .759 | .257 | .014 |
| TILE_P | .883 | .640 | .058 | .008 |
| NUM_knn1_m4 | .862 | .660 | .277 | .014 |

## 配對差：候選融合 − ZFUSE

下表每格為「平均差 `[95% CI]`（正／負 base 數）」。零差不列入正／負計數。WS 的弱召回與聯合召回差在所有六個 base 均為 0，因此為 0／0。

| WS 指標 | FZ_TRIM_TILE − ZFUSE | FZ_TRIM_NUM − ZFUSE | FZ_OR_TILE − ZFUSE |
|---|---:|---:|---:|
| 弱局部 AP | +.115 `[+.040,+.198]`（6／0） | +.119 `[+.027,+.216]`（6／0） | +.130 `[+.061,+.203]`（6／0） |
| 弱召回@1% | .000 `[.000,.000]`（0／0） | .000 `[.000,.000]`（0／0） | .000 `[.000,.000]`（0／0） |
| 強覆蓋@1% | −.049 `[−.180,+.051]`（2／3） | −.076 `[−.146,−.022]`（0／5） | +.059 `[+.017,+.105]`（4／0） |
| SHIFT inner64 | −.065 `[−.445,+.246]`（3／1） | −.131 `[−.294,+.002]`（1／4） | +.194 `[+.057,+.355]`（4／0） |
| far | −.032 `[−.044,−.019]`（0／6） | −.040 `[−.058,−.023]`（0／6） | −.034 `[−.046,−.023]`（0／6） |
| 聯合召回@1% | .000 `[.000,.000]`（0／0） | .000 `[.000,.000]`（0／0） | .000 `[.000,.000]`（0／0） |
| VUS-PR | +.132 `[+.072,+.195]`（6／0） | +.123 `[+.048,+.199]`（5／1） | +.129 `[+.096,+.159]`（6／0） |

S 的主要配對差：

| S 指標 | FZ_TRIM_TILE − ZFUSE | FZ_TRIM_NUM − ZFUSE | FZ_OR_TILE − ZFUSE |
|---|---:|---:|---:|
| 強覆蓋@1% | −.062 `[−.151,+.010]`（1／3） | −.058 `[−.113,−.013]`（0／4） | +.031 `[+.004,+.066]`（3／0） |
| SHIFT inner64 | −.119 `[−.368,+.065]`（1／3） | −.113 `[−.237,−.018]`（0／4） | +.101 `[+.013,+.208]`（3／0） |
| far | −.044 `[−.060,−.029]`（0／6） | −.045 `[−.064,−.027]`（0／6） | −.046 `[−.061,−.031]`（0／6） |

## 無 `c̃` 條件的 FAR 與 W-only 弱召回

以下為各組的平均 point FAR；各 base-bootstrap CI 和 false-alarm episodes/1k 點另見 summary CSV。N0、N1 各 6 條件；BEN、W 各 12 條件。

| 方法 | N0 FAR | N1 FAR | BEN FAR | W-only FAR | W-only 弱召回@1% |
|---|---:|---:|---:|---:|---:|
| FZ_TRIM_TILE | .005 | .015 | .021 | .009 | 1.000 |
| FZ_TRIM_NUM | .011 | .011 | .028 | .011 | 1.000 |
| FZ_OR_TILE | .005 | .015 | .021 | .009 | 1.000 |
| ZFUSE | .005 | .015 | .021 | .009 | 1.000 |
| BASE_LMP | .063 | .000 | .078 | .073 | .333 |
| JOINT_P | .014 | .010 | .029 | .018 | .917 |
| TILE_P | .010 | .014 | .034 | .018 | 1.000 |
| NUM_knn1_m4 | .014 | .015 | .031 | .013 | 1.000 |

no-`c̃` 下 `FZ_TRIM_TILE` 與 `FZ_OR_TILE` 的分數及結果逐條件等於 ZFUSE；這不是遮罩修補效果。`FZ_TRIM_NUM` 的 FAR 點差相對 ZFUSE 為：N0 +.006 `[−.001,+.015]`（3／2）、N1 −.004 `[−.014,+.006]`（2／3）、BEN +.007 `[−.001,+.015]`（5／1）、W +.001 `[−.007,+.011]`（2／3）。W-only 弱召回差為 0；但 false-alarm episodes/1k 點在 W 增加 +.752 `[+.058,+1.910]`（3／0），BEN 增加 +1.100 `[+.289,+1.852]`（5／1）。這顯示點 FAR 與 episode FAR 的取捨不能互相替代。

## 限制、產物

- 對照與候選均以同一六-base LOBO 門檻重新校準；因此本 addendum 的對照操作點可能不同於舊報告使用的 #97 30-base 門檻。所有絕對數字只解讀於本次同規則評估。
- `FZ_OR_TILE` 使用真實強事件標籤遮罩，是 label-aware 上界，不是候選。
- `FZ_TRIM_*` 的遮罩偵測不使用事件標籤；但遮罩外分數使用既有 I1 `c̃`（完美移除強事件的 counterfactual）。所以這裡測到的是「label-free 偵測＋oracle 修補」，沒有測出可部署去耦合分數，也沒有測修補誤差。
- 僅 6 個已曝光 DEV base、bootstrap 無法補足 base 數，且沒有多重比較校正；閘門結果不代表獨立測試或部署效能。
- 本 addendum 追加於 H3 目錄；既有主報告與局部邊界 addendum 未修改。

重現產物：

- `analyze_fusion.py`：固定 robust-z fusion 的 0-encode 重算程式。
- `fusion_condition_metrics.csv`、`fusion_metric_summary.csv`：逐條件／base-bootstrap 指標。
- `fusion_paired_deltas.csv`：各融合臂相對 ZFUSE 的 base 配對差。
- `fusion_thresholds.csv`、`fusion_gate_thresholds.csv`、`fusion_threshold_parity.csv`：評估門檻、偵測 gate 門檻與舊 archive 門檻診斷。
- `fusion_repair_diagnostics.csv`、`fusion_score_hashes.csv`、`fusion_input_hashes.csv`：修補診斷、分數及輸入 hash。
- `fusion_manifest.json`：執行設定、限制與輸入／輸出 hash。
