# NIGHT22｜視覺背景、警報與固定窗定位

先讀 `decision.md`，再以 `python3 -IB verify_public.py night22_results_v1.zip` 重算。驗收器只用標準庫與 NumPy，請使用 Python 3.12、NumPy 1.26.4，保留斷言。外部 `.zip.sha256` 鎖整個壓縮檔；包內 `SHA256SUMS` 與 `manifest.json` 鎖個別成員。鎖時刻為 UTC Unix 秒。

本輪限已曝光資料的離線開發。All870 含 Tuning48。Full822、U350 分開判定，New472 只有四來源。原作 ViT4TS 缺同協議收據，列 NOT_RUN。開標後計算的歷史庫、排除已知事件的背景與可達上限，只解釋失敗機制。沒有改動部署、論文、原有曲線、母框或定位。

## 讀表

每列有 `version,panel,arm,scope,units,missing,status`。`NA` 表示此列不適用或無支持；觀測為零時寫 0。各面板獨立按有資料的來源排序，`group` 只在同面板內連接。除另述外 `units` 是檔數；加總欄均先按列的分母解讀。公開表可核算彙總判決，個別真值、座標、影像、特徵、逐檔證明與原生評分收據留在原機。

| 表 | 分母與用途 |
|---|---|
| `join` | 全量盲端重播與兩線獨立重建交集。每檔五窗、每窗 61 個換入格乘原窗額度。 |
| `flow`、`reasons` | `positions` 是各檔不同提名位置數之和。`common`、`extra`、`absent` 依序為與 LC1 交集、該臂獨有、LC1 獨有。`offered`、`feasible`、`paid` 只算原窗可見漏單點；L0 按歷史提案與合法性回歸。`pair`、`point`、`windows`、`miss` 各按配對、格點、窗、原窗可見漏單點計；`flags` 可複選。`pool/` 描述候選域，未據此付款。 |
| `capacity`、`source` | `joint` 為逐檔完整解合併，`forced` 為逐目標可達聯集。`free`、`long`、`all`、`cost`、`strict` 依次增加保護，最後一層另限各檔窗內重複合計。`paid_subset` 僅作診斷。`source` 按匿名來源列上限及實付。 |
| `paid`、`guard`、`controls` | 每檔 25 點，分新增不同事件、正常及全域重複。`net` 是精確單點得減失；另報 ±1/2。`unsafe` 計至少一項保護或成本失敗的檔數。`equal_` 與 LC1 同窗同換數。任何事後選擇均不修改實付。 |
| `cache`、`strata` | 同檔舊分重用、重算及裝置差。長序列門檻 50,000，長事件門檻 61。`oracle48` 固定一條曲線通過四格；`separate_M2` 則把警報留給 M2。交集五位依序為保長、其餘保全、正常、空框、作者 F1 失敗。`match` 依來源、事件、陽點率匹配中長檔，`match_ratio` 再限評分窗比。 |
| `ranking`、`clusters`、`paired` | NONE 檔均。`clusters` 為來源檔數與和，`paired` 為整來源重抽、去來源與差。`contrast` 列強度、有號及兩種讀出的交互作用。`trim` 去總增量最大兩個正來源，`worst5` 是最差 5% 的均值。 |
| `reference`、`top` | 三寬 A/B 的 `n0`…`n64` 是幀數；`absent` 是空格網檔數。`same_long`、`contaminated` 以有足夠參考的欄為分母。`optimistic` 僅讓實際改分檔得 1。前 1% 另列同分先早、先晚、均分。`cost2` 以逆序二分、同分一分計，分母為兩倍點對數；`weighted` 按點對、`file_mean` 按有支持檔。 |
| `alarm`、`f1` | 每來源先由相交邊、空框、漏件算作者 F1，同列一對一與逐點。`absolute` 使用檔數，Full822 差值的 F1 區間以 23 個來源為單位。`boxes_points` 是額外等框等點回退。`gain_loss`、`dense`、`parent_edges` 對兩基準分列。 |
| `phase` | 42 檔首中末唯一幀；`first` 是第一最高點同位幀數，`intersect_frames` 是歷史最高平台有交集的幀數。`overlap`、`center`、`nearest`、`rank_mae` 是逐幀和，除以 `frames`。`axis` 與 `plain` 同裝置配對。CONTEXT 逐查詢先取三背景中位數，再加總；`support` 按查詢，其他按有支持幀。 |
| `dense`、`transfer` | 同窗先按窗、再按檔平均；`double_relaxed` 放寬至間距 1。合成分主組、延長、位置；`pay` 等額、`offer` 可棄權、`recognition` 放寬間距。`delta` 是同種子對照點差之和。`transfer` 分原窗與新窗精確、漏失、不可見轉移；失去原長邊即停。 |
| `jobs`、`cost` | 工單單位依序為檔、封存、窗、批、案例、正式紀錄或表。ZIP 行核 22 張結果表。成本列 CPU 秒、工作耗時、已記錄峰值、GPU 幀、補白及直傳位元組；重畫已含於批數，初始化及白圖參考另列。並行耗時不可相加當作牆鐘。未記錄的峰值為 NA。 |

## 判讀限制

R22 以原強度，S22 以種子 2207 的兩方向。`R22_REDRAW` 使用另一裝置的同圖強度，`S22_REDRAW` 重讀已核的主圖，每檔每寬首中末批有實際重畫。2209 只驗方向穩健性。合成組無 J14，僅能分析視覺讀出與壓分強度；延長組固定正規化前段和事件，沒有原生合成評分窗。上下文固定中央五欄；亮度、接縫或去軸敏感時不主張因果。以上控制與 W22 都不參與主排名選擇。
