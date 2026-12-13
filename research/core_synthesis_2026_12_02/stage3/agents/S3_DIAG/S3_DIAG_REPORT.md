# Stage 3 失效診斷：S3_DIAG

實際模型：`openai/gpt-6-luna`；variant 遙測無法獨立核驗（任務指定 xhigh）。
資料：DEV6（6 bases）與 CONF2（9 bases；ARMA21_T／DUALDRIFT／SMOOTH_SV），全為已曝光資料。
性質：事後診斷、不是新確認；只用既有 DEV6／CONF2 快取，encode 0、訓練 0。
合法操作點：held base 的門檻只由其他 bases 的 N0/N1 經完整 pipeline 校準至 1% FAR。
Matched-FP 與 `ORACLE_` 另列為 label-aware 診斷，不是合法門檻或可部署結果。
統計以 base 為單位、base 內條件等權；10,000 次 paired bootstrap、95% percentile CI，並列正／負 base 數。
- CONF2 長事件：LMP-only → robust-z 等權融合＋保留遮罩＋ViewEx，WS inner64 Δ −.325 [−.438,−.218]（0+/9−）；Shapley 為 numeric −.229、ViewEx −.104、preserve +.008。
- CONF2 遮罩：真實 event ±8 recall 僅 .223；合法 ViewEx inner64 .355，label-aware oracle ViewEx .660（不構成可部署上界）。
- 同 point FAR 1% 時，CONF2 PRESERVE_VIEWEX 弱 AP .646 vs BASE_LMP .361；同 episodes/1k 時，inner64 .355 vs 1.000，取捨未消失。
- CONF2 NEAR 弱事件：ViewEx-only AP −.063；NUM fallback +.253；重估 scale 再 +.022；隨機 sham +.019（CI 跨 0）。
- CONF2 單一 view：grid top-4 event-column 對非事件欄差 +.025 至 +.042（長事件）、+.003 至 +.011（弱事件）；只是結構關聯。

## 分析契約與重現

Stage 2 原始主張及限制見 [`STAGE2_REPORT.md`](../../../stage2/STAGE2_REPORT.md) §3.3、§3.5、§3.6 與 [`CONFIRM_RESULTS.md`](../../../stage2/confirm_results/CONFIRM_RESULTS.md)。候選使用 [`s3_eval.py`](../../harness/s3_eval.py) 與 Stage 2 的 `make_mask`、`view_excluded_lmp`、`factor_score`、`candidate_score`。`dev6_score_parity.csv`（288 列）及 `conf2_score_parity.csv`（486 列）中，因子分支對應 Stage 2 分數最大絕對差皆為 0.0；共同 harness 的 CONF2 parity 測試最大記錄差為 4.4e−16。長 mask/oracle 表在主跑後由 `recompute_long_mask.py` 重算，NUM fallback 先對齊 LMP robust location/scale；執行來源與後處理雜湊見 `run_manifest.json`。

由 repository root 重播（僅讀既有快取；不 encode／訓練）：

```bash
python3 research/core_synthesis_2026_12_02/stage3/agents/S3_DIAG/run_s3_diag.py
python3 research/core_synthesis_2026_12_02/stage3/agents/S3_DIAG/grid_view_structure.py
python3 research/core_synthesis_2026_12_02/stage3/agents/S3_DIAG/recompute_long_mask.py
python3 research/core_synthesis_2026_12_02/stage3/agents/S3_DIAG/factor_effects_all_bases.py
python3 research/core_synthesis_2026_12_02/stage3/agents/S3_DIAG/finalize_diagnostics.py
```

合法 outer-LOBO 結果、base bootstrap 與 paired contrasts 分別見 `legal_outer_lobo_summary.csv`、`legal_outer_lobo_bootstrap_summary.csv`、`legal_outer_lobo_per_base.csv`、`legal_outer_lobo_paired.csv`。比較方法 `BASE_LMP`、`BASE_P`、`NUM_knn1_m4`、`ZFUSE_NUM`、`STITCHED_PRESERVE_DET_TRIM_NUM`、`PRESERVE_VIEWEX_DET_TRIM_NUM` 共用 evaluator。下文 legal 表中的 FAR／episodes 是各自合法 N0/N1 門檻下實測值。

Matched-FP 以 held-base WS 標籤排除事件 ±8，逐 base、逐方法選門檻；point-FAR 曲線目標為 .002、.005、.01、.02、.04、.06，episode 曲線目標為 .10、.25、.50、1、1.5、2、3 episodes/1k。`matched_fp_curves.csv`、`matched_fp_per_base.csv`、`matched_fp_paired.csv` 保存曲線、base 值及配對差；因看過 held labels，只能回答診斷性的同誤報預算問題。

因子格為 {robust-z／pooled-tail} × {等權平均／max／LMP 分支} × {遮罩內保留／不保留} × {ViewEx／不 ViewEx}。pooled-tail reference 只用其他 bases 的 N0/N1 全點 pooled 經驗右尾；沒有存活 view 時，ViewEx 依 Stage 2 `D_VIEWEX` 使用先對齊到 LMP robust location/scale 的 NUM fallback。「LMP 分支」在全排除點也可能落入此 fallback，純 fallback 效果另見 §C。完整格與 base-level factorial/Shapley 輸出見 `factorial_and_paired_contrasts.csv`、`factorial_main_effects.csv`、`factorial_main_effects_all_bases.csv`、`long_factor_shapley.csv` 及 `long_factor_shapley_all_bases.csv`。

全部資料、遮罩／oracle、matched-FP、逐 view/grid 分析都已曝光；CI 僅描述這批合成資料及有限 base 數，不提供跨生成機制的確認性保證。DEV6 與 CONF2 同時改變過程族、樣本數、事件位置，不能把兩批差異單獨歸因於過程族。

## A. SHIFT128 長異常退步來源

### 合法門檻下的表現與因子拆解

下表為 WS 的 base 平均；所有方法依各自訓練 bases N0/N1 校準至 1% FAR，非 matched-FP。`S` 純長事件 strong coverage／inner64 另列其後。

| 資料 | 方法 | 弱 AP | 弱召回 | 強覆蓋 | inner64 | 外部 point FAR | episodes/1k |
|---|---|---:|---:|---:|---:|---:|---:|
| DEV6 | BASE_LMP | .624 | .625 | 1.000 | 1.000 | .055 | .068 |
|  | ZFUSE_NUM | .888 | 1.000 | .830 | .560 | .023 | 1.100 |
|  | STITCHED_PRESERVE | .891 | 1.000 | .907 | .741 | .025 | 1.080 |
|  | PRESERVE_VIEWEX | .936 | 1.000 | .906 | .751 | .020 | 1.418 |
| CONF2 | BASE_LMP | .361 | .361 | .987 | .946 | .048 | .154 |
|  | ZFUSE_NUM | .544 | .472 | .733 | .323 | .014 | .740 |
|  | STITCHED_PRESERVE | .544 | .472 | .751 | .368 | .014 | .740 |
|  | PRESERVE_VIEWEX | .646 | .491 | .708 | .342 | .007 | .939 |

`S` 組 strong coverage／inner64：DEV6 的 BASE_LMP 1.000/1.000、ZFUSE .864/.617、STITCHED .938/.827、PRESERVE_VIEWEX .930/.830；CONF2 分別為 .987/.946、.755/.364、.771/.403、.714/.355。原候選的弱定位增益仍伴隨長事件損失與 episode 代價；完整方法、scope 指標及 CI 見上述 CSV。

以 CONF2／DEV6 的 WS 為主，平衡其他因子後的 factorial marginal Δ（paired 95% CI；`+/−` 為正／負 base 數，其餘平手）：

| 對照 | DEV6 inner64 Δ [95% CI]（+/−） | CONF2 inner64 Δ [95% CI]（+/−） |
|---|---:|---:|
| equal mean − LMP-only | −.093 [−.153,−.049]（0/6） | −.291 [−.376,−.208]（0/9） |
| 保留遮罩 P1 − P0 | +.018 [+.008,+.029]（5/0） | +.005 [+.0002,+.0119]（3/0） |
| ViewEx V1 − V0 | −.025 [−.144,+.086]（3/3） | −.185 [−.280,−.084]（2/7） |
| pooled-tail − robust-z | +.186 [+.038,+.378]（5/1） | +.155 [+.052,+.262]（8/1） |
| max − mean | −.046 [−.066,−.027]（0/6） | +.120 [+.040,+.213]（7/2） |

固定 robust-z 的 Shapley 分解，從 LMP-only 到等權融合＋保留遮罩＋ViewEx；交互作用以 Shapley 平均分配：

| 資料／群組 | 總 Δ inner64 [95% CI]（+/−） | Numeric fusion | 遮罩保留 | ViewEx |
|---|---:|---:|---:|---:|
| DEV6 WS（n=6） | −.097 [−.183,−.010]（0/4） | −.188 [−.305,−.094]（0/6） | +.041 [+.018,+.064]（5/0） | +.050 [−.054,+.182]（4/2） |
| CONF2 WS（n=9） | −.325 [−.438,−.218]（0/9） | −.229 [−.297,−.167]（0/9） | +.008 [+.001,+.019]（3/0） | −.104 [−.173,−.036]（3/6） |

CONF2 的 net loss 中，numeric fusion 約占 70%、ViewEx 約 32%，遮罩保留則略有抵銷（約 −2%）；份額以 net Δ 為分母，故可超過 100% 或為負，也不是因果比例。DEV6 的遮罩與 ViewEx 反而部分抵銷 numeric fusion 損失，顯示機制依批次而變。pooled-tail 與 max/mean 的方向也不一致於短弱事件（CONF2 WS `MEAN−MAX` 弱 AP +.065 [+.036,+.098]，9/0），沒有一個融合規則同時支配長、短事件。

### 遮罩短度、被排除 context 與尺度

下表為純長事件 S，逐 base 平均後再 bootstrap。estimated mask 的 ±8 recall／precision、事件本體 recall，及 label-aware oracle 參照分開列：

| 資料 | Mask 點數 | event ±8 recall / precision | 本體 recall；mask 外本體點 | mask 外事件點無存活 view | 合法 ViewEx inner64 | ORACLE preserve / ViewEx inner64 |
|---|---:|---:|---:|---:|---:|---:|
| DEV6（n=6） | 115.3 | .761 / .976 | .807；24.7 | 1.000（3 bases 有值） | .830 | .892 / .899 |
| CONF2（n=9） | 32.1 | .223 / .889 | .229；98.7 | .815 | .355 | .648 / .660 |

CONF2 平均約排除 6.0 個 view，其中 4.6 個觸及 mask 外事件點；那些點的 LMP 平均變化 −.024 [−.030,−.016]。估計遮罩精確但短，並常使事件外點沒有存活 view。`ORACLE_MASK_PRESERVE`／`ORACLE_MASK_VIEWEX` 以真實事件 ±8 替代估計遮罩，是 label-aware 診斷；差額不能當作可部署預測或數學上界。

相對同 base N0 的 robust MAD 比值（base bootstrap）：DEV6 S 的 LMP 1.55 [1.31,1.78]、NUM 1.05 [.91,1.20]；CONF2 S 的 LMP 1.50 [1.36,1.63]、NUM .80 [.66,.92]。亦即長事件條件下 LMP 尺度普遍較 N0 大，而 CONF2 NUM 尺度多數較小；這與逐序列 robust-z 融合退步相容，但單憑比值不能證明因果。

## B. Matched-FP：相同誤報預算

下表展示 CONF2 六個主要方法的 WS 平均；point 操作點是事件 ±8 外 FAR=.01，episode 操作點是 1 episode/1k。最後兩欄列實測 FAR／episodes，避免把一種誤報預算當成另一種。完整 DEV6／CONF2 曲線與 paired base CI 見 `matched_fp_curves.csv`、`matched_fp_paired.csv`。

| 預算 | 方法 | 強覆蓋 | inner64 | 弱召回 | 弱 AP | 實測 point FAR | episodes/1k |
|---|---|---:|---:|---:|---:|---:|---:|
| Point .01 | BASE_LMP | .785 | .339 | .009 | .361 | .010 | .000 |
|  | BASE_P | .755 | .275 | .065 | .471 | .010 | .039 |
|  | NUM_knn1_m4 | .577 | .083 | .565 | .546 | .010 | 1.408 |
|  | ZFUSE_NUM | .692 | .245 | .444 | .544 | .010 | .637 |
|  | STITCHED_PRESERVE | .724 | .324 | .444 | .544 | .010 | .637 |
|  | PRESERVE_VIEWEX | .722 | .376 | .574 | .646 | .010 | 1.382 |
| Episodes 1/1k | BASE_LMP | 1.000 | 1.000 | .731 | .361 | .133 | .984 |
|  | BASE_P | .988 | .953 | .648 | .471 | .068 | .984 |
|  | NUM_knn1_m4 | .574 | .078 | .519 | .546 | .007 | .984 |
|  | ZFUSE_NUM | .752 | .353 | .509 | .544 | .020 | .984 |
|  | STITCHED_PRESERVE | .770 | .402 | .509 | .544 | .020 | .984 |
|  | PRESERVE_VIEWEX | .710 | .355 | .463 | .646 | .007 | .984 |

`PRESERVE_VIEWEX − BASE_LMP` 的 paired 差（每格 Δ [95% CI]；括號為正／負 base；未列的 base 為平手）：

| 資料／預算 | 弱 AP | 弱召回 | 強覆蓋 | inner64 |
|---|---:|---:|---:|---:|
| DEV6／point .01（n=6） | +.313 [+.106,+.519]（5/1） | +.764 [+.486,+.958]（6/0） | +.062 [−.026,+.143]（3/2） | +.296 [+.094,+.520]（5/0） |
| DEV6／1 episode（n=6） | +.313 [+.106,+.519]（5/1） | +.028 [+.000,+.083]（1/0） | −.156 [−.258,−.074]（0/5） | −.373 [−.633,−.171]（0/5） |
| CONF2／point .01（n=9） | +.284 [+.147,+.414]（8/1） | +.565 [+.324,+.815]（8/0） | −.062 [−.099,−.025]（2/7） | +.038 [−.059,+.142]（4/5） |
| CONF2／1 episode（n=9） | +.284 [+.147,+.414]（8/1） | −.269 [−.463,−.056]（2/6） | −.290 [−.373,−.186]（0/9） | −.645 [−.839,−.410]（0/9） |

**Stage 2 H2/H3 的改變：** CONF2 在合法門檻下，`PRESERVE_VIEWEX` 比 `BASE_LMP` 的 point FAR .007 vs .048、但 episodes .939 vs .154；同 held-label point FAR=.01 後弱 AP 差仍 +.284，而強覆蓋差縮至 −.062、inner64 差為 +.038（CI 跨 0）。可是改以相同 episodes 比較，強覆蓋 −.290、inner64 −.645，均 9/9 base 為負；因此不能概括成長事件問題已由匹配誤報解決。H2 的 `PRESERVE_VIEWEX−STITCHED_PRESERVE` 弱 AP +.102 [+.052,+.156]（9/0）仍存在；同 point FAR 下 episodes 多 .746 [+.502,+1.035]（9/0），同 episodes 下強覆蓋 −.060 [−.093,−.031]（0/9）。label-aware 門檻只改變取捨呈現，不推翻 Stage 2 的 H2「弱 AP 重現、守門未過」判定。

## C. 短弱異常增量從何而來？

每格為 WS weak-local-AP base paired Δ [95% CI]（正／負 base；n=DEV6 6、CONF2 9）。四個介入分別為：排除 view 並 restitch、補入無存活 view 時的 NUM fallback、重估而非凍結 robust scale、以及隨機移除同數 view 的 sham。重估 scale 欄方向為「重新估 scale − frozen scale」。

| 資料／位置 | ViewEx only − stitched | NUM fallback − no-fallback | 重估 scale − frozen | 隨機 sham − stitched |
|---|---:|---:|---:|---:|
| DEV6 FAR | +.045 [+.015,+.076]（5/0） | +.010 [+.004,+.017]（5/0） | +.024 [+.011,+.037]（5/0） | −.027 [−.051,−.007]（0/5） |
| DEV6 NEAR | −.014 [−.022,−.008]（0/6） | +.076 [+.031,+.120]（5/1） | +.019 [+.004,+.033]（4/1） | −.001 [−.013,+.007]（4/1） |
| DEV6 SAME | −.019 [−.046,+.006]（2/3） | +.038 [+.000,+.093]（4/1） | +.011 [+.003,+.019]（5/0） | −.006 [−.017,+.004]（1/5） |
| CONF2 FAR | +.041 [+.019,+.066]（8/1） | +.010 [+.005,+.017]（8/1） | +.022 [+.011,+.034]（8/1） | −.021 [−.041,−.006]（2/7） |
| CONF2 NEAR | −.063 [−.103,−.028]（1/8） | +.253 [+.138,+.381]（9/0） | +.022 [+.004,+.043]（7/2） | +.019 [−.033,+.071]（6/3） |
| CONF2 SAME | −.066 [−.112,−.018]（3/6） | +.130 [+.060,+.199]（8/1） | +.004 [−.005,+.015]（7/2） | +.013 [−.007,+.037]（4/5） |

CONF2 NEAR 的 fallback 相對 no-fallback 同時提高弱事件平均分數 +.255 [+.184,+.351]（9/0）、降低強事件 halo 負分數 −.645 [−.800,−.499]（0/9），但也提高乾淨負分數 +.041 [+.030,+.054]（9/0）；SAME 的相應差為弱事件 +1.612 [−.059,+3.944]（8/1）、halo −.652 [−.818,−.491]（0/9）、乾淨負分數 +.037 [+.029,+.045]（9/0）。所以 AP 改善並非只由「halo 降低」單獨解釋。

**判讀：** CONF2 的 SAME／NEAR ViewEx-only 會降低 AP，fallback 是主要補回項；FAR 則 ViewEx-only 小幅增加 AP。隨機 sham 在 CONF2 SAME／NEAR 的 CI 跨 0，FAR 為負，未重現實際 ViewEx 的定位增益。不同位置方向不同，且 sham 選點依賴已知事件標籤；這些介入只能分解已曝光分數，不能證明 attention contamination 是因果機制。

## D. 單一 view 中的 halo、長事件與弱事件

`per_view_structure_summary.csv` 在 240 個時間欄位上，以事件 ±240 halo／乾淨欄位作 view 內對照；`conf2_grid_view_columns.csv` 將 CONF2 的 15×15 patch-column grid 映射回每個 view 的 16 個時間點，分列 P／L／M／合併格欄均值與 top-4 row 均值。`conf2_grid_view_column_summary.csv` 依事件占比切分；下列 paired CI 均以 base 為單位。

| 結構 | CONF2 事件占比／對照 | view/grid 結果 [95% CI] | base 一致性 | 限制 |
|---|---|---|---|---|
| Strong SHIFT128 | LMP view；事件占比 ≤.10 | event−non-event：ARMA21_T +.057、DUALDRIFT +.062、SMOOTH_SV +.049；各 CI 下界 >0 | 各族 3/3 正 | 事件欄分數對比同 view 非事件欄；非因果 |
| Strong SHIFT128 | patch grid top-4；event column−free | ARMA21_T +.025 [+.023,+.027]；DUALDRIFT +.042 [+.041,+.044]；SMOOTH_SV +.033 [+.029,+.036] | 各族 3/3 正 | top-4 row statistic 不是 attention 因果介入 |
| Halo | patch grid top-4；halo column−clean | ARMA21_T −.009 [−.010,−.008]；DUALDRIFT −.019 [−.021,−.017]；SMOOTH_SV −.012 [−.015,−.009] | 各族 0/3 正 | 不支持「halo 欄普遍抬高」的簡單描述 |
| Weak | patch grid top-4；event column−free | ARMA21_T +.003 [+.002,+.004]；DUALDRIFT +.011 [+.008,+.014]；SMOOTH_SV +.004 [+.000,+.009] | 各族 3/3 正 | 效果較長事件小；各族僅 3 bases |

低占比 weak 的 LMP view event−non-event 另呈異質性：ARMA21_T −.001 [−.006,+.002]、DUALDRIFT +.015 [+.012,+.017]、SMOOTH_SV +.005 [+.000,+.009]（各族 n=3）。因此單一 view/grid 觀察到事件定位結構，卻不是所有表示、過程族或事件占比都一致；分數升高本身不能歸因於 attention 污染。

## 對方法設計的含意

- **【事實】** CONF2 的長事件損失由數值融合與 ViewEx 分支共同構成；估計 mask 的 event ±8 recall 僅 .223，mask 外長事件點常無存活 view。保留 mask 只能小幅回補，label-aware ±8 oracle 明顯較好，但不是可部署方案。
- **【事實】** robust-z 等權融合及 pooled-tail/max 的長短取捨因 DEV6／CONF2 而異；PRESERVE_VIEWEX 的弱 AP 優勢在 matched point-FAR 下保留，但 episode 成本或 equal-episode 長覆蓋損失仍在。
- **【推論】** 長、短事件不宜只靠固定全域平均與單一校準尺度。可考慮保留 LMP 長事件路徑，另設由訓練 N0/N1 校準的 numeric/短事件讀出；以多尺度邊界或 hysteresis 擴張事件範圍後再 routing，避免短 mask 把含事件的 view 全數排除。
- **【推論】** ViewEx 應帶有無存活 view 的明確 fallback、跨 base 尺度校準及 episode-aware operating point；同時報合法 outer-LOBO 與 label-aware matched-FP，不以後者替代部署閾值。
- **【假說／下一步】** 在未曝光 seed 上預先凍結 mask 邊界、scale、fusion 及 point-FAR／episode 雙守門，保存逐 view 分數並按過程族分層確認；本報告所有結果均是事後診斷，不能當作該確認的替代。
