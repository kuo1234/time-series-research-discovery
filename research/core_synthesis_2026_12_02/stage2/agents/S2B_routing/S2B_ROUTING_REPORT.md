# S2B｜共同評估 Harness 與 0-encode routing

**執行模型：** `openai/gpt-6-luna`，variant `xhigh`。  
**狀態：** DEV 探索；0 新 ViT forward、0 訓練；未讀取／生成／解封 CONFIRM。全程僅寫入本 S2B 目錄。

## 摘要

- 【事實】固定 6 DEV base × 144 條件；10 個 label-free 分數候選臂（5 規則 × TILE／NUM）以相同 `candidate(cond_inputs)` 路徑重播，完整 other-five-base LOBO。
- 【事實】對 H3 既有表共 130 個方法×指標格，最大絕對差 **0.0**；NUM 分數 hash 144/144 一致。
- 【事實】舊 `DET_TRIM_NUM` 在 36 個無 c̃ 條件仍有 **6 個**觸發；條件列於 `contract_audit_no_ctilde.csv`。
- 【事實】最佳 0-encode 分支 `VIEW_EXCLUDE_DET_TRIM_NUM` 的 WS VUS=.787、弱 AP=.938、強覆蓋=.873、SHIFT inner64=.672；但 VUS 相對強基線 ZFUSE_NUM 僅 +.006、95% CI 跨 0。
- 【事實】普通 `GATE_DET_TRIM_NUM` WS VUS=.764，約回收 H3 舊 c̃ oracle VUS headroom 的 **72%**；同時 S-only 強覆蓋／inner64 分別損失 .110／.260。
- 【事實】H3 舊契約 DET_TRIM mask 平均只覆蓋 strong±8 目標點的 S .630、WS .635；其餘 **37%／37%** 會在 c̃ 替換時移除。
- 【推論】不應啟動大規模 encode；若只做辨識力 pilot，首選 **CP_SEGMENT_NUM** 遮罩，但 BEN_LVL 假觸發必須列為主要反例。
- 【建議】任何 encode 修補至少需勝過 `ZFUSE_NUM` 與 `VIEW_EXCLUDE_DET_TRIM_NUM`，並以同遮罩 score-gating、sham、BEN_LVL 作必要對照。
- 【限制】本機 raw 重建與歷史 raw hash **0/108** 精確相符；NUM 僅屬 local deterministic scorer parity，不是 raw/renderer parity 或部署證據。

## 1. Harness、介面與統計

`s2_harness.py` 可 import／CLI 執行。`make_candidate(rule, branch, scoring)` 產生符合 `candidate(cond_inputs) -> (final_score[1440], diagnostics)` 的函式；診斷包含 mask、mask/gate 觸發、可及點、及 mask ±16 點後重疊的 global view id 清單。測試將 `condition_type` 改成另一類型、加入 labels／c̃ 欄位與移除 type 欄位，11 次候選檢查皆不改變輸出。載入器逐一對 144 條件呼叫同一組綁定函式，candidate whitelist 不含條件 ID／類型、標籤或 c̃。

分數 cache 取自六個 I102 factorial NPZ，標籤／區域來自 H3 input metadata，c̃ 僅供 oracle 臂；NUM 以 H3 deterministic scorer 重算。每個方法的評估閾值均由 held-out base 以其餘五 base 的 N0/N1 **完整候選輸出** pooled 校準 1%；gate 與 change-point 閾值亦僅由 other-five N0/N1 校準 0.1%。每 base 內條件等權、六 base paired bootstrap 10,000 次、seed `202612021003`；CI 是 base-bootstrap percentile CI，正／負 base 數見 `paired_deltas.csv`。指標長表涵蓋 WS、S、N0、N1、BEN_LVL、BEN_AMP、W，及 SAME／NEAR／FAR；包括局部 AP、召回／覆蓋、inner64、far point、false-alarm episodes/1k、VUS、mask precision／recall 與觸發率。

候選及參數先寫入 `PREREG_0ENCODE.md`，SHA-256=`e0ef25ac2b5a48ef2f21d4318a4ca1c61b39f2d83e7d211acd34cbdfe3652fb6`（`PREREG_0ENCODE.sha256`）。五個 family：`GATE_DET_TRIM`、簡單 `DECAY_DET_TRIM`、`VIEW_EXCLUDE_DET_TRIM`、raw change-point segment、local-evidence hysteresis；各自報 TILE／NUM。所有 10 個候選臂都零 forward。

## 2. H3 Parity 與資料稽核

| H3 舊臂 | parity 格數 | 最大絕對差 |
|---|---:|---:|
| ZFUSE | 26 | 0.0 |
| BASE_LMP | 26 | 0.0 |
| TILE_P | 26 | 0.0 |
| JOINT_P | 26 | 0.0 |
| NUM_knn1_m4 | 26 | 0.0 |
| FZ_TRIM_TILE 舊分支契約（本 harness `ORACLE_CT_OLDCONTRACT`） | 26 | 0.0 |

合計 130 格全數 parity。相同來源 cache、robust-z 等權融合、六 base LOBO 門檻與 H3 指標定義重現；逐格差異及歸因見 `h3_parity.csv`。`ZFUSE_NUM` 是額外固定同式融合對照：`0.5*(rz(LMP)+rz(NUM_knn1_m4))`。

H3 `numeric_score_parity.csv` 指標最大差 `2.22e-16`；本次重算 NUM point-score hash 與 H3 local 重算 **144/144** 相符。這不解決 raw parity：H3 本機 raw parity 仍為 **0/108**，故 local NUM 結果僅探索。輸入、輸出、cache 與程式 SHA-256 及套件版本見 `s2_manifest.json`；本地 NumPy 2.5.3、pandas 3.1.1。

## 3. Reviewer 契約稽核與 c̃ 的覆蓋損失

- 【事實】`agents/H3_headroom/analyze_fusion.py:169-185` 先依 `kind in ("S","WS")` 才讀取 I1 c̃，且只在 `trim_repair` 時用 c̃ 覆蓋 mask 外分數；`:204-219` 對 N0/N1/BEN/W 明確保留原 LMP。這是**依事件類別／c̃ 存在性分支**，不是部署候選的 no-harm 證據。
- 【事實】`analyze_local_boundary.py:544-575` 對無 c̃ 條件另行記錄 DET_TRIM 觸發。按同一 held-base NUM 99.9% gate 重算，36 條件中有 mask 的 6 條為：`AR2_202612010001|BEN_LVL`、`SEAS_202612010002|W|SPIKE4_a0.4`、`RWS_202612010001|BEN_LVL`、`RWS_202612010002|BEN_LVL`、`RWS_202612010002|W|SHIFT32_a0.4`、`RWS_202612010002|W|SPIKE4_a0.4`。這些不是可按類型略過的部署觸發；候選對全部條件走同一路由。
- 【事實】舊 c̃ 分支的 S-only `FZ_TRIM_TILE − ZFUSE` 強覆蓋差 **−.0623** `[−.151,.010]`、SHIFT inner64 **−.1189** `[−.368,.065]`；同一數字見 H3 `fusion_paired_deltas.csv` 及本次 parity。
- 【事實】以 strong span±8 為目標、mask 取 NUM DET_TRIM：S 平均 mask recall **.630**，故目標點 **37.0%** 在 mask 外；WS recall **.635**，mask 外 **36.5%**。這些事件本體殘留會在舊契約 c̃ 替換時被移除。`mask_recall_coverage_relation.csv` 中，S 逐條件 mask recall 與舊 oracle−ZFUSE 強覆蓋差 Spearman **.639**、SHIFT inner64 **.711**；base-mean Spearman 均約 **.985**（n=6）。WS 對應逐條件 Spearman 為 **.730／.634**。這是重複 DEV 條件的描述關聯，不是獨立樣本或因果檢定。

## 4. 0-encode 結果

主表為跨 base 平均；完整 95% CI、SAME／NEAR／FAR、各基線與其他候選見 `metric_summary.csv`。`far` 是所有事件 ±8 外超門檻點率；episode 數為每 1k 點。

| WS 方法 | 弱 AP | 弱召回 | 強覆蓋 | SHIFT inner64 | far | episodes/1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZFUSE | .837 | 1.000 | .940 | .800 | .056 | .367 | .669 |
| ZFUSE_NUM | .888 | 1.000 | .830 | .559 | .023 | 1.100 | .781 |
| GATE_DET_TRIM_TILE | .813 | .986 | .930 | .809 | .069 | 2.286 | .668 |
| GATE_DET_TRIM_NUM | .881 | 1.000 | .795 | .507 | .017 | 1.408 | .764 |
| GATE_CP_SEGMENT_NUM | .881 | 1.000 | .796 | .511 | .017 | 1.389 | .763 |
| GATE_HYSTERESIS_NUM | .881 | 1.000 | .806 | .510 | .017 | 1.408 | .769 |
| VIEW_EXCLUDE_DET_TRIM_NUM | .938 | 1.000 | .873 | .672 | .017 | 1.138 | .787 |
| ORACLE_CT_OLDCONTRACT | .952 | 1.000 | .891 | .735 | .025 | .309 | .801 |
| ORACLE_GOLD | .968 | 1.000 | .999 | .995 | .022 | .289 | .798 |

【事實】View exclusion NUM 是最有辨識力的 0-encode 候選：相對 ZFUSE，WS 弱 AP **+.100** `[+.012,+.198]`（5/1）、VUS **+.118** `[+.047,+.184]`（5/1）、far **−.040** `[−.059,−.023]`（0/6），但強覆蓋 **−.067** `[−.108,−.031]`（0/5）、inner64 **−.128** `[−.243,−.024]`（1/4），episodes **+.772** `[+.135,+1.572]`（5/1）。相對較強的 ZFUSE_NUM，弱 AP +.050 `[+.018,+.085]`（6/0），但 VUS 僅 +.006 `[−.021,+.033]`（3/3）；強覆蓋 +.043 `[−.017,+.090]`、inner64 +.113 `[−.020,+.216]` 的 CI 皆含 0，episodes +.039 `[−.183,+.289]`。不能據此宣稱全面優越。

簡單 gating 回收的 oracle headroom（WS、相對 ZFUSE）：`GATE_DET_TRIM_NUM` VUS +.094，為 `ORACLE_CT_OLDCONTRACT` 可見 VUS 差距的 **71.7%**、`ORACLE_GOLD` 差距的 **73.3%**；弱 AP +.043，分別回收約 **37.6%／33.2%**。其弱召回仍為 1.000、far 降至 .017，但強覆蓋及 inner64 降至 .795／.507，false episodes 增至 1.408/1k；相對 ZFUSE_NUM 其 VUS 反而 −.018 `[−.044,+.007]`。Headroom 比率是點估計比例，非通過 gate 的判準。`VIEW_EXCLUDE_DET_TRIM_NUM` 的 WS VUS 點估計回收約 89% 舊 c̃ oracle 差距，但與 ZFUSE_NUM 差異極小。

【事實】View-exclusion NUM 的 WS SAME／NEAR／FAR 弱 AP 分別 `.947/.923/.944`、弱召回及 joint recall 均 1；VUS `.820/.793/.747`，強覆蓋 `.935/.857/.827`。各 strata 的 CI 與 episodes 已列 `metric_summary.csv`。W-only 弱召回在全部候選和 ZFUSE_NUM 均為 1；BEN_LVL／BEN_AMP、N0／N1 的 point FAR 與 episodes 亦逐組輸出。

### S-only 覆蓋代價（相對 ZFUSE 的配對 base 差 `[95% CI]`）

| 方法 | 強覆蓋差 | SHIFT inner64 差 |
|---|---:|---:|
| GATE_DET_TRIM_TILE | +.006 `[−.005,+.024]` | +.037 `[+.001,+.102]` |
| GATE_DET_TRIM_NUM | −.110 `[−.144,−.062]` | −.260 `[−.339,−.152]` |
| DECAY_DET_TRIM_TILE | +.028 `[+.004,+.066]` | +.087 `[+.013,+.190]` |
| DECAY_DET_TRIM_NUM | −.073 `[−.122,−.026]` | −.200 `[−.354,−.052]` |
| VIEW_EXCLUDE_DET_TRIM_TILE | +.015 `[+.003,+.030]` | +.056 `[+.008,+.115]` |
| VIEW_EXCLUDE_DET_TRIM_NUM | −.055 `[−.088,−.023]` | −.123 `[−.211,−.043]` |
| GATE_CP_SEGMENT_TILE | +.005 `[−.006,+.023]` | +.033 `[−.001,+.095]` |
| GATE_CP_SEGMENT_NUM | −.120 `[−.158,−.069]` | −.290 `[−.417,−.155]` |
| GATE_HYSTERESIS_TILE | +.006 `[−.005,+.024]` | +.037 `[+.001,+.102]` |
| GATE_HYSTERESIS_NUM | −.108 `[−.141,−.061]` | −.263 `[−.344,−.155]` |
| ORACLE_CT_OLDCONTRACT | −.062 `[−.151,+.010]` | −.119 `[−.368,+.065]` |
| ORACLE_GOLD | +.031 `[+.004,+.066]` | +.101 `[+.013,+.208]` |

此表顯示 NUM routing 對 S-only 尤其傷害長 SHIFT 內部；TILE 分支大多保留／改善操作點，但 far、episodes、弱定位等 trade-off 仍須一併看 `paired_deltas.csv`。這不是以 CI 含 0 作不劣推論。

## 5. 遮罩與未來 encode view 預算

數量為 `(條件, 240點 global view)` 重疊對；候選 mask 先加 ±16 點 patch-footprint 再測窗交集。Gold 是 S/WS strong span±8 再加 footprint；sham 同長度、固定 seed `202612031203`，只放在無 LMP gate 點位置。無 mask 或無可放位置者不產生 sham。完整 144 條件×mask branch 明細見 `forward_view_budget_condition_detail.csv`／`forward_view_budget.csv`。

| mask rule／branch | N0 | N1 | BEN_LVL | BEN_AMP | W | S | WS | 合計候選 pairs | 合計 sham pairs | gold S+WS pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DET_TRIM／NUM | 0 | 0 | 14 | 0 | 13 | 207 | 487 | 721 | 576 | 630 |
| CP_SEGMENT／NUM | 5 | 0 | 28 | 16 | 28 | 213 | 477 | 767 | 599 | 630 |
| HYSTERESIS／NUM | 0 | 0 | 16 | 0 | 13 | 207 | 487 | 723 | 586 | 630 |

CP_SEGMENT_NUM mask recall 是三者最高（S `.917`、WS `.897`），但觸發 BEN_LVL **3/6**、BEN_AMP **1/6**、N0 **1/6**、W **2/12**；相同變點機制會把良性永久 level step 當成 segment。HYSTERESIS_NUM recall 僅 S `.662`／WS `.681`，較 DET_TRIM_NUM `.630/.635` 有限提高。Tile 分支 budget 也逐列提供於 CSV。以上為未來預算估計，本輪實際 forward 數為 0。

## 6. 建議

【推論】**不建議直接進入大型 encode sweep。** 0-encode 的 `VIEW_EXCLUDE_DET_TRIM_NUM` 已接近 ORACLE_GOLD 的 WS VUS 點估計，且相對 ZFUSE_NUM 的主要提升只有弱 AP；目前沒有證據顯示 encode 修補必然值得成本。

【建議】若主模型仍要有限 pilot 以辨識「實際影像修補是否超越 score routing」，凍結 **CP_SEGMENT_NUM** 為唯一 primary mask（預計 767 condition-view pairs 覆蓋全部 144 條件），因 S/WS mask recall 約 .90，能降低 c̃ 移除強事件本體的風險；明確把 BEN_LVL 作 segment-rule 反例。必要對照凍結為：`ZFUSE_NUM`、最佳 0-encode `VIEW_EXCLUDE_DET_TRIM_NUM`、同規則 `GATE_CP_SEGMENT_NUM`（score-only）、同面積 sham；`DET_TRIM_NUM` 可作低預算／低 recall mask 對照，`ORACLE_GOLD` 與 `ORACLE_CT_OLDCONTRACT` 僅作 oracle 參照。比較必須完整涵蓋 N0/N1/BEN/W/S/WS，不得以 c̃ 是否存在決定 routing。

【限制】這只是 DEV 上 mask 對照建議，不是 encode pass。新 forward 前仍須依共用 brief 在正確環境驗證全批 raw 與 renderer pixel parity，重新登記 forward 配額／ledger；本代理沒有呼叫任何 ViT forward。

## 產物

- `s2_harness.py`、`s2_manifest.json`、`run_stdout.json`
- `PREREG_0ENCODE.md`、`PREREG_0ENCODE.sha256`
- `condition_metrics.csv`、`metric_summary.csv`、`paired_deltas.csv`、`thresholds.csv`
- `h3_parity.csv`、`score_hashes.csv`、`numeric_score_hashes.csv`、`numeric_score_metric_parity_reference.csv`、`raw_input_parity_reference.csv`
- `mask_diagnostics.csv`、`trigger_summary.csv`、`strong_mask_recall.csv`、`ctilde_mask_recall_summary.csv`、`mask_recall_coverage_relation.csv`
- `forward_view_requests.csv`、`forward_view_budget.csv`、`forward_view_budget_conditions.csv`、`forward_view_budget_condition_detail.csv`
- `contract_audit_no_ctilde.csv`、`contract_audit_summary.csv`、`oracle_headroom.csv`

## Erratum 1（Sol R1）

本節為追加更正；以上原文與舊輸出保留，不應再單獨作為 pilot 凍結依據。修正版主結果在 [`v2/`](v2/)，修正清單與前後數字見 [`v2/CHANGES.md`](v2/CHANGES.md)；Follow-up 1 已另以該版 harness 重跑。

### 外層 LOBO 校準更正（BLOCKER）

舊流程在為 held base H 校準 tau 時，校準側五個 base 各自使用自己的 gate，而那些 gate 可能由 H 的 N0/N1 影響。v2 改為：每個 H 僅用 other-five N0/N1 校準一組正常資料門檻；凍結後將同一組 gate 套用於五個校準 base 的 N0/N1 及 H 的全部條件；最終各臂 1% tau 僅從五個校準 base 在這個相同 gate 下的完整候選輸出取得。score fusion、NUM、兩個 oracle、全部 10 個預註冊臂與 6 個事後參照一律走相同外層流程。

【測試】`v2/test_routing_v2.py` 將 H 的 N0/N1 分數與 raw 輸入放大 100 倍，檢查 gate 及所有候選／oracle 最終 tau，逐值完全不變；另檢查 `[a,b)` CP 主版與 PM32 事後版分離。**2/2 通過**。這取代 Sol 對舊資料流所見的 5/60 tau 差異。

### 遮罩版本更正（MAJOR）

- 主 `VIEW_EXCLUDE` 現依預註冊排除與原 mask±16 相交的 **query views**，並以擴張 mask 定義可及點；沒有存活 view 覆蓋的可及點才用 local fallback。舊「原 mask、僅 query 端」版保留為 `VIEW_EXCLUDE_RAW0_*` 事後 DEV 對照。Sol 的獨立逐點比較顯示兩種 exclusion 有 126/288 條件×分支、35,400 個融合前分數點不同。
- 限制：OEWK cache 的 query embedding 仍可能參考與 mask 重疊、但不與 query window 相交的 reference view。v2 沒有重算 OEWK reference eligibility/kNN，因此只可稱 query-side exclusion，不能聲稱 query/reference 雙側隔離。
- 主 `CP_SEGMENT` 現只在每個 LMP gate run 半開區間 `[a,b)` 搜尋變點；舊 ±32 搜尋另名 `CP_SEGMENT_PM32`，僅作事後探索。兩版 NUM masks 在 144 條件中有 13 個不同；v2 重新估算 view budget：主版 NUM/TILE 各 **758** pairs，PM32 NUM/TILE 各 **767** pairs。此為預算，不是實際 forward。

| 修正後臂／組別 | 強覆蓋 | SHIFT inner64 | VUS-PR |
|---|---:|---:|---:|
| ZFUSE_NUM，WS | .830 | .559 | .781 |
| VIEW_EXCLUDE_DET_TRIM_NUM，WS（±16 主版） | .867 | .662 | .785 |
| VIEW_EXCLUDE_RAW0_DET_TRIM_NUM，WS（事後對照） | .873 | .672 | .787 |
| GATE_CP_SEGMENT_NUM，WS（`[a,b)` 主版） | .796 | .513 | .763 |
| GATE_CP_SEGMENT_PM32_NUM，WS（事後對照） | .796 | .511 | .763 |
| VIEW_EXCLUDE_DET_TRIM_NUM，S | .909 | .769 | — |
| VIEW_EXCLUDE_RAW0_DET_TRIM_NUM，S | .914 | .776 | — |

【事實】主版 VIEW NUM 相對 ZFUSE_NUM 的 WS VUS 差 +.004 `[−.024,+.033]`，弱 AP +.042 `[+.009,+.080]`；S-only 覆蓋／inner64 .909/.769，仍低於 ZFUSE TILE 的 .969/.899。區間是 DEV base-bootstrap、未校正多重比較；不據此宣稱整體優越。

### Parity 與 mask 指標名稱更正（MINOR）

`h3_parity.csv` 現以明確映射比較全部 8 個 legacy arms（`FZ_TRIM_TILE→ORACLE_CT_OLDCONTRACT`、`FZ_TRIM_NUM→ORACLE_CT_OLDCONTRACT_NUM`、`FZ_OR_TILE→ORACLE_GOLD`，另 5 個同名基線），並將 BEN_LVL/BEN_AMP 先在 base 內平均再與 legacy BEN 比較。**224 格（8×28），最大差 0.0**；應稱「共享 evaluator 的聚合平均重現」，不代表候選 parity、raw/render parity 或部署證據。NUM 分數 hash 仍 144/144 相同；本機 raw parity 仍 0/108。

舊「mask recall」37%/36.5% 的名稱與解讀不準確。新輸出分列 `strong_pm8_target_zone_outside_mask_fraction` 和 `strong_event_body_outside_mask_fraction`，且另列舊契約實際 gate 觸發後事件本體被 c̃ 替換的比例。DET_TRIM NUM 的 S/WS 強事件±8目標區外比例為 **.370/.365**，但事件本體外比例及 active 替換比例為 **.097/.112**；前一數字包含事件周圍正常點，不能說成事件本體有 37% 被移除。

`oracle_headroom.csv` 也改成先按指標方向檢查 oracle 是否優於 ZFUSE，才計「回收」比例；v2 共 1,536 列中 896 列有正向 oracle gap，640 列不報回收比例。比率仍是 DEV 點估計，不能當 pass gate。

本輪更新後的完整結果、SAME/NEAR/FAR、BEN_LVL/BEN_AMP、N0/N1 的 point FAR/episodes 及各臂 CI，以 `v2/metric_summary.csv`、`v2/paired_deltas.csv` 和 `v2/thresholds.csv` 為準。早先以 PM32 mask 提出的 pilot 建議尚未凍結；請一併閱讀 [`followup1/S2B_FOLLOWUP1.md`](followup1/S2B_FOLLOWUP1.md) 的修正版 0-encode 評估。沒有執行任何 ViT forward。
