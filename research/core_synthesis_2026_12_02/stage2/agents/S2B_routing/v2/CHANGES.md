# S2B v2：Sol R1 修正紀錄

本目錄是修正後重跑；S2B 根目錄既有輸出原封保留。零 encode、零 ViT forward。`s2_harness.py` 是本版共用 evaluator；follow-up1 亦以本版門檻／遮罩語義重跑。

## 修正項目與前後差異

| Sol R1 項目 | 修正前 | v2 修正／結果 |
|---|---|---|
| 外層 LOBO 門檻資料流（BLOCKER） | 對 held H 校準 tau 時，校準側五個 base 各用自己的 gate；其 gate 可由 H 的 N0/N1 決定。Sol 反事實改動 H 後，60 個候選×fold 有 5 個 tau 改變，皆為 `GATE_CP_SEGMENT_TILE`；該臂例：2.672336→2.646659。 | 每個 H 先只用 other-five N0/N1 建一組 gate，將它凍結並同時套在校準五 base 和 H 全條件；tau 只由這五 base 的完整候選輸出取得。`test_routing_v2.py` 將 H 的 N0/N1 分數與 raw 放大 100 倍，要求 H gate 與所有臂 tau 完全相等；回歸測試通過。 |
| `VIEW_EXCLUDE` ±16（MAJOR） | 舊分數重 stitch 排除只接觸原 mask 的 query views（`footprint=0`）；Sol 逐點重建：只換排除半徑後，126/288 條件×分支、35,400 分數點改變。 | 預註冊主臂改為排除與 mask±16 相交的 query views；以擴張 mask 定義可及點，無存活 query view 時採 local fallback。舊邏輯保留為事後對照 `VIEW_EXCLUDE_RAW0_*`。WS NUM：主臂 VUS/inner64/強覆蓋 `.7851/.6619/.8668`；RAW0 對照 `.7867/.6723/.8732`。 |
| OEWK reference eligibility 限制 | 原先容易把 query 排除誤解為 reference 也排除。 | 本版只排除 query view；OEWK cache 的存活 query embedding 仍可能使用與 mask 重疊、但不與 query window 相交的 reference view。本輪沒有重算 OEWK reference eligibility 或重跑 kNN，不能聲稱 query＋reference 都隔離。 |
| `CP_SEGMENT` 搜尋範圍（MAJOR） | 舊 `GATE_CP_SEGMENT_*` 在 LMP 閘段外 ±32 搜尋，且分段 mask／view 預算據此產生。 | 預註冊主臂只在每個 LMP 閘段半開區間 `[a,b)` 搜尋；舊版另名為事後 `CP_SEGMENT_PM32`，包括 `GATE_CP_SEGMENT_PM32_*` 與 `VIEW_EXCLUDE_RAW0_CP_SEGMENT_PM32_*`。NUM mask 在 144 條件中 13 個不同；±32 NUM/TILE view pairs 為 767/767，主版為 758/758。WS `GATE_CP_SEGMENT_NUM` 主版 VUS/inner64 `.7625/.5126`，PM32 `.7629/.5109`。 |
| view 預算 | 舊 CP_SEGMENT 主表 budget 用 ±32 mask；未分開主版與探索版。 | `forward_view_budget.csv`／`forward_view_budget_condition_detail.csv` 同時列兩版。DET_TRIM NUM/TILE 721/761 pairs；CP_SEGMENT NUM/TILE 758/758；CP_SEGMENT_PM32 767/767。這是預估 view pairs，實際 forward=0。 |
| H3 parity mapping（MINOR） | 130 格為五個舊臂×26；legacy→harness mapping 方向錯，因此舊契約 oracle 未被比對，也未合併 BEN。 | 修正映射：`FZ_TRIM_TILE→ORACLE_CT_OLDCONTRACT`、`FZ_TRIM_NUM→ORACLE_CT_OLDCONTRACT_NUM`、`FZ_OR_TILE→ORACLE_GOLD`；BEN_LVL/BEN_AMP 按 base 平均後比較。完整 224 格（八臂各 28），最大絕對差 0.0。用語限定為「共享 evaluator 的聚合平均重現」，不等同部署、raw/render parity。 |
| strong mask 與 headroom 用語（MINOR） | 將 strong±8 區域外比例簡稱 mask recall，未分事件本體；headroom 未確認 oracle 方向。 | 新欄位分開列 `strong_pm8_target_zone_outside_mask_fraction`、`strong_event_body_outside_mask_fraction`、及舊 oracle 實際觸發後的事件本體替換比例。DET_TRIM NUM：S target/body 外比例 `.370/.097`、WS `.365/.112`；因此先前 37% 是含 ±8 周圍正常點的 target-zone 比例，不是 37% 事件本體移除。`oracle_headroom.csv` 依指標方向判定正向 oracle gap；1536 列中 896 列有正向 gap，另 640 列不報「回收」比例。 |

## 主要操作點的前後參照

均為跨六 base 平均；舊值來自根目錄既有 `metric_summary.csv`，v2 值來自本目錄。基線 `ZFUSE`／`ZFUSE_NUM` 的數字未變；主要差異來自外層 gate 校準修正及預註冊遮罩定義修正。

| 臂／組別 | V1 weak AP | V2 weak AP | V1 強覆蓋 | V2 強覆蓋 | V1 inner64 | V2 inner64 | V1 VUS | V2 VUS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VIEW_EXCLUDE_DET_TRIM_NUM`, WS | .938 | .930 | .873 | .867 | .672 | .662 | .787 | .785 |
| `VIEW_EXCLUDE_DET_TRIM_NUM`, S | — | — | .914 | .909 | .776 | .769 | — | — |
| `GATE_CP_SEGMENT_NUM`, WS | .881 | .878 | .796 | .796 | .511 | .513 | .763 | .763 |
| `GATE_CP_SEGMENT_TILE`, WS | .837 | .839 | .942 | .945 | .841 | .849 | .669 | .670 |
| `VIEW_EXCLUDE_DET_TRIM_TILE`, WS | .715 | .736 | .975 | .971 | .930 | .916 | .616 | .623 |

「—」表示原表未在此列列出 weak AP/VUS，不表示 0。以上均是 DEV 探索；CI 與完整 SAME/NEAR/FAR、BEN、N0/N1 指標仍以各版 CSV 為準，沒有因點估計差異宣稱優越或非劣。

## 可重播檔案

- `s2_harness.py` 的 SHA-256 記於 `s2_manifest.json`；資料輸入、分數、輸出 SHA 亦在 manifest。
- `test_routing_v2.py` 與 `regression_test_stdout.txt`：held-normal ×100 gate/tau 不變及 primary/PM32 mask 規格回歸測試。
- 主要指標：`metric_summary.csv`、`condition_metrics.csv`、`paired_deltas.csv`、`thresholds.csv`。
- Parity／mask／成本：`h3_parity.csv`、`strong_pm8_mask_diagnostics.csv`、`strong_pm8_mask_summary.csv`、`forward_view_budget.csv`、`forward_view_budget_condition_detail.csv`。
