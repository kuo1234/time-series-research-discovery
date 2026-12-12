# R5 獨立審查逐項回應

日期：2026-12-08  
審查來源：[`reviews/S5_REVIEW_R5.md`](reviews/S5_REVIEW_R5.md)，審查基準 commit `0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92`。  
Stage 4 修訂：[`../stage4/STAGE4_REPORT.md`](../stage4/STAGE4_REPORT.md)；E22 分解：[`../stage4/agents/S4_MAIN/E22B_REPORT.md`](../stage4/agents/S4_MAIN/E22B_REPORT.md)。

## 狀態摘要

- **P1–P3：**保留原登記判決；縮限可支持的主張。P3 的 NONUCR guard 仍為 FAIL。
- **P4：**修正案 A1 已寫入 [`PREREG_S5_P4.md`](PREREG_S5_P4.md)，commit `4619a73f365fae14d6d3dedfe6b8c0b884735d2c`。roster／hash audit、25 筆已曝光記錄的 converter parity、13 項 synthetic receipt/converter tests 均有 PASS 記錄（[`agents/S5_DATA/incart_s5_unseal_preparation_v1.md`](agents/S5_DATA/incart_s5_unseal_preparation_v1.md)）。但尚無真實 score receipt；receipt 的最終 freeze、commit/push 及其重驗仍是解封前閘門。未解封任何 S/P 標籤，未完成外部評估。
- **P1 的排除 UCR 訓練敏感度：**在 repo 與遠端 `~/core2612/S5_P1/` 未找到可核實的程式、結果或執行記錄。列為**未交付／無法核實**，不推論遠端絕未執行。
- **Stage 4：**E22 原 P2 對角比較撤回單因子因果解讀。E22B 只用既有 rows/grids、CPU-only、無新 encode；它不改 E22 的 `NEGATIVE` 主判決。

## 二、Stage 5 方法與證據：A1–A9

### A1｜P1–P3 的算術與可支持範圍

接受 R5 重算。統計單位為來源組；這些是已曝光 DEV 的開發分析，不是新的獨立驗證。

| 對比 | 組等權差 [95% CI] | 回應 |
|---|---:|---|
| P1 M4−PCW_x30，全體 | +.048594 [.024048,.072719] | 支持此開發集合中特定監督讀出較高，不外推為通用增益。 |
| P1 M4−PCW_x30，UCR | −.173220 [−.276405,−.080760] | 顯示明確分層代價；沒有完成「訓練排除 UCR」敏感度。 |
| P2 M5b−PCW_x30，全體 | +.045409 [.026864,.063421] | 全體點差為正，但 UCR guard −.08451 [−.15344,−.01770] 未達 −.05，依規則停止，不報 DEV-B。 |
| P2 M5−M4，全體 | +.017668 [.003152,.033196] | 是本次完整實作的探索性差異，不是單一 gate 的純介入。 |
| P2 M5b−M5，全體 | −.020853 [−.034647,−.007221] | 平衡取樣沒有改善。 |
| P3 R−PCW_x30，DEV-A | +.047939 [.026479,.069937] | 僅相對登記 anchor 通過開發篩選，仍受非巢狀 OOF 限制。 |
| P3 R−M5，DEV-A | −.018323 [−.035397,−.002342] | 未勝最佳固定 M5。 |

P3 DEV-B 全體 `R−PCW_x30` 為 +.084040 [.050352,.117095]（234 序列／169 組）；MULTI +.108407 [.070820,.145904]；UCR +.029679 [.013503,.047191]；NONUCR −.051921 [−.153947,+.026336]（21 組）。NONUCR 點估比 −.05 guard 低 .001921，按凍結規則必須 **FAIL**。這不是正式非劣性檢定；區間仍容許明顯損失，不以四捨五入或刪除組別改判。

### A2｜P3 FAIL 與非劣性界線

保留 P3 FAIL，不將「只差 .001921」改寫成安全或近似通過。後續研究應先定義每個分層可接受損失 δ，再用預先指定的組級不確定性界線評估；不以本輪小樣本和固定 −.05 guard 宣稱普遍非劣。

### A3｜兩階段 router 的 OOF 資訊依賴

接受審查對 P3 OOF 的限制：P3 在同一套 base OOF 分數上建 router 外折表，外折標籤可能經其他折的 base 分數／勝負目標間接進入 router 訓練。因此該表不是完整兩階段 pipeline 的乾淨外折估計。

這**不是** P3 DEV-B 直接洩漏的證據；DEV-B 結果仍是看過 Stage 4 歷史資料上的開發評估。P4 A1 將既有 OOF 篩選明確標為有偏的開發篩選，另加 nested group cross-fitting 作描述性偏差檢查；不回寫舊結果、不改已做的 go 決策，也不把 nested 分析稱為確認。P4 的效果判斷只由凍結後的一次外部評估承擔。

### A4｜「兩類證據」與 M5−M4 的解讀

保留為互補訊號的工作假說，不稱排他分類或必然機制。M1 的 UCR／PCW 差異也可能來自標註分布、模型容量、訓練目標或來源域。M5−M4 同時改變專家、輸出結構、context 與混合方式，不能歸因於單一 gate；gate 權重也不等於因果證據歸屬。Stage 5 敘述限於特定資料與實作的探索性結果。

### A5｜D1 專家轉換保真

接受保真轉換造成已測專家分數下降，但不把下降幅度稱為 EGR 的數學上限：

| 專家 | 全體 expert−lab | UCR expert−lab |
|---|---:|---:|
| RAW_k3 | −.086190 | −.106296 |
| RAW_x30 | −.068015 | −.083308 |
| PCW_k3 | −.071042 | −.102053 |
| PCW_x30 | −.048524 | −.067930 |

P4 A1 凍結現有轉換，不在看過篩選結果後改用另一轉換；另外要求舊／新轉換同資料消融。單獨專家損失不證明混合模型的性能上限，也不能分離 P4 的保真轉換與 A+B 訓練效應。

### A6｜適應性與決策帳本

在回應與報告中明列以下已知決策，不把逐輪 preregistration 說成 DEV 獨立：

- P1 guard 是分層 CI 上界不得低於 0；P2 改為點估至少 −.05。
- P2 primary 為 M5b；P3 看過 P2 後以 M5 作 router 專家。
- P3 失敗後，P4 改專家轉換、合併 A+B 訓練，並指定 INCART-S 為外部主要 cohort。
- 讀出、抽樣、cohort 篩選、指標契約、分層、停止與重啟都可能形成研究者自由度。
- DEV-B 有 Stage 4 歷史曝光；應稱「本輪凍結方法的一次性開發評估」，不是未曝光確認。
- 逐輪登記可限制該輪結果後改規則，不能讓同一 DEV 重新成為獨立驗證；多代理一致亦非多份獨立實驗。
- P1 的 UCR 排除敏感度目前無法核實，明列未交付，不宣稱已完成，也不聲稱遠端絕未執行。

### A7｜分組、fold 與洩漏界線

保留已有的分組防護證據：E20/E21 DEV-A 222 組與 DEV-B 169 組 ID 交集為 0；DEV-A folds 為 44/45/43/44/46 組。P4 prereg 的標籤盲 fold hash 可重現其 fold map。P1/P2 base 訓練 refs 與 `pos_weight` 排除外折；`event_count` 用於訓練取樣／權重，不是推論特徵；P3 的 21 維 router 特徵不含 event_count、stratum 或檔名。

組 ID 不等於病患／設備／訊號血緣證明；目前不能宣稱 ECG 病患互斥已完成。全序列 detrend/min-max 與同序列無標籤自參照符合離線轉導設定，本身不等於跨組標籤洩漏。

### A8｜P1/P2 操作點的標籤使用

更正名稱：P1/P2 的 q99.5 前綴操作點以真實標籤排除前綴內異常點，屬**有標註清理校準**，不是無標註部署校準。E20 清單 289 條中 93 條的前綴含異常（MULTI 91、NONUCR 2；共 89 組）。VUS/AP 排序比較不受此校準程序影響。INCART-S 首分鐘已知含異常，不沿用此方法；P4 A1 不以 INCART-S 操作點或 FAR 作確認主張，限排序驗證。

### A9｜P3 的 estimand 與 P4 對照

P3 DEV-B +.084040 比較的是整套 `R` pipeline 對指定 PCW_x30 anchor，不是 router 相對最佳固定專家 M5 的增量，也沒有定位／操作點佐證。FAIL 保留。P4 A1 預先列出 R4−EGR-v2、R4−PCW_k3、EGR-v2−PCW_x30、R4−RAW_k3、R4−FIXED 及固定融合 FUSE 等次要對比；皆由凍結分數計算，不取代主要判決。

## 三、P4 凍結與解封設計：P4-1–P4-5

### P4-1｜Score receipt 與完整性

修正案 A1 要求固定 schema receipt 綁定精確全集（INCART 75×8、MCM 55×8，共 1,040 筆 record-method）、分數檔 hash／長度／有限性、patient/domain、模型及程式、cohort 與 roster；在讀標籤前和解封流程中重驗。Hash 只證明位元一致，不單獨證明凍結時間；receipt 須先 commit 並 push 才能解封。custodian 工具已實作並有 13 項 synthetic tests 通過；但沒有真實 receipt 可驗證，也尚未完成要求的最終 receipt freeze 與 commit/push，因此不能 unseal。

### P4-2｜Roster、cohort 與 annotation converter

A1 固定由 cohort CSV 衍生兩欄 roster，要求全集 S+P（34 筆／15 人與 16 筆），驗證病人互斥與 roster SHA；解封／評估前再驗。roster/hash audit 已核對 50 筆 S+P annotation 檔及 75 筆 inventory，僅比對雜湊、未讀 S/P annotation 內容。新 converter 已在 25 筆已曝光 INCART 上與既有 mask 前 40,000 點逐點一致；13 項 synthetic tests 通過。細節見 `agents/S5_DATA/incart_s5_unseal_preparation_v1.md`。這些是已曝光資料上的流程檢查，不等於 S/P 標籤解封或外部評估。

### P4-3｜保真定義與訓練目標

A1 不在已看過開發篩選後改既有 clip 轉換。保真主張限於 one-hot 閘門下 lab VUS-PR 一致，不擴寫為逐點分數完全相同或一般排序保真；另要求報告 Spearman、新增 ties 比例及常數序列。凍結目標為每欄 16 點標籤平均、每欄點 logit 平均；`pos_weight=min(50,(1−p)/p)`，`p` 為訓練組等權欄目標盛行率；每視窗對 15 欄取平均，再依 P2 組等權取樣加權。推論時平均重疊窗 sigmoid，末端由最後一窗覆蓋。以此明確目標評估，不能把不同 target/loss reduction 視為同一方法。

### P4-4｜INCART-S 估計對象

主要 cohort 是「每筆記錄首 60 秒含 AAMI 異常拍、且病人過去未評分」的條件母體，不是完全 label-blind 或新 domain。A1 固定逐記錄計分、病人內平均、病人等權 bootstrap，報逐病人差及 leave-one-patient-out；病人數 15，區間與外推能力有限。病患血緣與 DEV ECG 的互斥尚未證明。該 cohort 不檢驗 P3 的 NONUCR 退步。

### P4-5｜判決與共同有效集合

A1 取代原 `WEAK_SUPPORT` 分類：`SUPPORTED`、`POSITIVE_SMALL`、`INCONCLUSIVE`、`HARMFUL` 依 CI 與 +.03 實質門檻判定。凍結 lab 的 vendored TSB-AD v1.5 `RangeAUC_volume_opt`（sw=100）、前 40,000 點 whole-record 範圍、逐記錄計分後病人內平均、病人等權 paired bootstrap 10,000 次（seed `202712080402`）。無正例或無負例記錄依規則排除並計數，所有方法共用有效集合；任何方法缺分或非有限即 fail-closed，不可靜默刪列。AP 為次要指標；沒有合法正常校準段時只作排序驗證。

## 四、Stage 4：B1–B8

### B1｜E22 是雙因子對角比較

接受。原 `(SELF, PCWs) → (PREF, PCWp)` 同時變動參考來源及白化統計量估計來源。E22B 從既有 rows/grids 匯出 12 臂逐序列資料，未新 encode；CPU-only、分 DEV-A/B、限合格 MULTI 組。固定統計量來源時，PREF−SELF rho 差 DEV-A RAW／PCWs／PCWp 為 −.420 [−.607,−.219]、−.950 [−1.103,−.779]、−.715 [−.901,−.505]；DEV-B 為 −.622 [−.836,−.390]、−.752 [−.950,−.535]、−.643 [−.865,−.399]。固定 reference 時 PCWs→PCWp 差較小，PREF 下兩 split CI 跨 0。這是事後描述性分解，不識別 reference 的獨立因果效應。

### B2｜短前綴改變 x30 的語意

MULTI 且 `n_pre<10` 時，DEV-A 126 序列／121 組、DEV-B 95／94。PREF 合法參考數 `c` 中位數皆為 5；`c=5` query 比例分別 91.9%（7,740/8,419）及 95.8%（6,429/6,714）。此時 `ceil(.30c)=2`，x30 平均兩個近鄰；實際 query 平均數為 2.006、1.972，不是比 k3 取更多鄰居。SELF 對照平均為 68.742、72.102。全序列 detrend/min-max 亦使前綴表示不完全獨立於後段。

### B3｜P1/P2/P3 與 trimming 結論

- P1 預測 `I_PREF_PCWp−I_SELF_PCWs<0`；實際 DEV-A +.119 [.077,.162]、DEV-B +.115 [.072,.160]，方向相反。
- P2 原對角相關為 DEV-A `+.517→−.512`、DEV-B `+.445→−.382`。固定來源後，相關下降方向在六格仍一致；這只補強描述性關聯，不證明異常副本機制。
- P3 預測 PREF+PCWp 的 PCW−RAW(k3) 高於 SELF+PCWs；實際跨條件均值差 DEV-A −.188、DEV-B −.158。這是既有組均值相減；原匯出未提供該跨條件差的 CI。
- S4_ROBUST 的預登記 Σ trimming 對比 `T-PCW(q10)−PCW-k3` 為 −.132 [−.167,−.098]；2×2 Σ trimming 主效應 −.098 [−.123,−.073]。reference trimming 主效應 +.116 [.084,.149]，但 UCR 代價明顯且 q20 為事後最佳。

因此只寫：「指定 Σ 去污未改善；指定 reference 清理在 MULTI k3 較有益。」不排除 Σ 污染，也不推論所有清潔 reference 都有效。

### B4｜E20 與 E21

E20 組級 factorial 對比為 RAW count×aggregation +.014205 [.005950,.022590]、PCW +.066629 [.044040,.089819]、三因子 +.052424 [.032618,.073131]；AUC 三因子 +.015361 [−.005404,.036820] 未確立。MULTI PCW `o30−k3` 勘誤為 **+.063303**，不是 +.065。此分解是近鄰數×聚合方式，不識別鄰居標籤。

E21-A2 的 15 個回歸測試及分片 log 核查通過，正式判決 `NEGATIVE_DEGENERATE_TAU`。DEV-A 曲線整體下降但有局部例外；結果否定此 RR 路由，不否定所有 label-free 路由。

### B5｜外部確認

630 筆有效對比重算一致；H1、H2、H4、H6–H8 未達，僅次要 H3 達標。H1 CI 跨 0 是未支持改善，不是等效證據；H3 是 PCW pipeline 對指定 MatrixProfile 的比較，不歸因於 PCW。INCART 75 筆經前綴／可定義性排除後為 12 筆／10 人；MCM 為 50 條／8 domain。病患來源互斥與 confirm evaluator 的 fail-closed 缺口仍須明列。

### B6｜CALIB 與 BENCH 操作點

S4_BENCH q99.5 使用指定 `_tr_` 前綴，程式不驗證其純度。可連到 audit 的 Eva 92 條中至少 20 條／16 組前綴含異常。故稱「指定前綴校準」，不稱「正常前綴校準」。

S4_CALIB 四種實測方法中，Conformal window-p 的平均 `|FAR−α|=.0178` 最小；相同 α 集合 `.01/.005` 下 no-alarm 對照 `.0075` 更低，但召回為 0。名目 α 相同也不表示實際 FAR 配平。保留四種方法間的描述性排序，不宣稱實用校準成功。

### B7｜R1–R4 與摘要勘誤

Stage 4 主報告改用逐輪驗收表，不稱 R1–R4「全部落實」：列出各輪已做事項與未解限制；補 H2、E20 `.063303` 勘誤、完成的 E21/BENCH 狀態、指定比較池估計量，以及操作點前綴純度。核心 README 已同步更新 Stage 4 摘要。H2 +.120 [−.026,+.290] 是未達，不代表等效；PCW_x30 .6508／.6282 分別限 Eva 350 series-mean／全 DEV 600 IDs group-macro，不能和 lab DEV-A .753 互換。

### B8｜代理結果與 S4_MUSC

圖像／文字／內部訊號／轉移等負結果只否定已測 proxy 或實作，不是否定相應論文方法家族。相近 proxy 的一致失敗也不是獨立外部驗證。S4_MUSC 已有探索性結果；最佳臂事後從 24 臂挑選，與 anchor 差 +.007 [−.013,+.028]，不宣稱增益。後續報告應限於已測 LNAMD／RsCIN 移植。

## 五、指標與文獻定位：C1–C3

### C1｜VUS／AP 契約

Stage 4 lab 使用 vendored TSB-AD v1.5 `RangeAUC_volume_opt`、固定 `sw=100`；官方 harness 使用同一 VUS 核心，但 window、whole/test 範圍、參考數與尾端處理不同，數字不可直接互換。Stage 5 P1/P2 `AUC_PR` 為 sklearn `average_precision_score`（AP）。R5 指出的 P1 MULTI_SHORT 結果亦需避免把 VUS 高解讀成精確定位；其 M4−PCW_x30 AP +.075307 [.052588,.097010] 說明增益不全是 VUS 現象。定位、延遲及 AP 仍應按各自契約報告。

### C2｜前例與新穎性

補列 WinCLIP+（語義與正常 reference）、Choose Wisely（監督式 TSAD 模型選擇）、Disk Aware Discord Discovery（鄰近異常群與 k-th neighbor）及一般 MoE/gating 先例。不能主張首次 sequence routing、兩類證據抽象、比例聚合或近鄰遮蔽。E21 精確統計量可能未見直接先例，不等於一般 gating 首創。可主張的差異仍需在同專家、同監督、同成本對照下證明。

### C3｜FIXED 與 OEWK

`FIXED` 是 ViT4TS median-reference 記憶讀出；`RAW_k3`／`RAW_x30` 是本研究 OEWK 跨視窗近鄰統計。不能把 OEWK 的 nearest-neighbor 說明套用到 FIXED，也不把本地實作與原文／作者程式不同的窗口契約混為一談。已在 Stage 4 §4、§8.9 分清方法名稱及比較範圍。

## 六、整體判斷與優先工作：D1–D3

### D1｜目前強弱項

最強證據是可重算的幾何×近鄰統計異質性、E20 分解、Stage 5 監督讀出的 MULTI 開發增益、公開的 P1/P2/P3 guard 失敗，以及預登記外部負結果。最弱的是把分數差直接提升為兩證據／gate／routing 因果機制，及狹窄外部母體的泛化。最可能的拒稿原因仍是已知元件組合、缺同專家／同監督對照、nested OOF／校準契約限制與外測母體有限。

### D2｜優先實驗

1. 固定 query、PCW、reference 數與 readout，只替換異常 reference；加入數量／時間匹配 sham，追蹤近鄰標籤。這才直接檢驗 E22 的因果缺口。
2. 固定 expert pool 做完整 nested cross-fitting；比較最佳固定臂、固定融合、靜態權重、普通 gate、retrieval router 與 R4。分離舊／新轉換、A／A+B 訓練與同監督普通 head，控制成本。
3. 修復凍結、receipt、roster、converter 與 evaluator 後，對 INCART-S 做一次排序外測；逐患者報告，並另規劃真正來源互斥的新 cohort。INCART-S 不代替新 domain。

### D3｜後續方法方向

未來可將路由目標改為預測收益／損失幅度或 decision regret，證據不足時回退固定 anchor；需把目標與風險界線放入 nested 訓練內，不能用 DEV-B 回救 P3。優先測 query-reference 條件式證據，再決定是否做 LoRA／PEFT；與 appearance-only、參數量匹配 head 及既有 PACTA/E-MEM 相鄰方法比較。這些是未來方向，不是本輪已證明的方法。

## 七、三份執行清單逐項驗收

### 清單（1）：P4 凍結與 INCART-S 解封前

| # | 審查要求 | 回應／狀態 |
|---:|---|---|
| 1 | 完整 pipeline 的 nested OOF，或明訂有偏開發篩選 | A1 已將原 OOF 限定為有偏開發篩選，另加 nested 描述分析；不當確認證據。 |
| 2 | 逐檔驗分數及 exact cohort×method，綁定 receipt | 工具與 schema 已實作，13 項 synthetic tests PASS；真實 receipt 尚不存在，freeze/commit/push 與真 receipt 重驗仍阻擋解封。 |
| 3 | 唯一 roster、fold map、cohort 衍生及 patient/record 全集 | S+P roster 34/16、S 為 15 人且與其他 cohort 病人互斥，hash audit 50/50、75/75 inventory 已 PASS；解封時仍須重驗。 |
| 4 | 凍結逐點 target/loss、重疊權重與保真定義 | A1 已明列實際 target、loss、權重與保真範圍；追加 point/rank/tie/tail/constant 診斷。 |
| 5 | 固定條件母體、patient 等權、primary metric、實質門檻與失敗處理 | A1 已凍結 INCART-S 條件母體、VUS、patient bootstrap、四分類與共同有效集合。 |
| 6 | 預列固定專家及 router 對照並凍結所有分數 | A1 已列 R4−EGR-v2、R4−PCW_k3、FUSE 等比較；receipt 要求完整分數全集。 |
| 7 | 禁止以 INCART-S 真標籤清理操作點前綴 | A1 不報 INCART-S FAR／操作點；無合法校準段時限排序。 |
| 8 | 已曝光或合成 annotation 驗證 converter | 25 筆逐點 parity 與 13 項 synthetic converter／receipt tests 已 PASS；測試結果見 preparation note，沒有讀取 S/P labels。 |

已曝光的 P4 開發結果保留並在 A1 說明；不重寫為事前未見。外部尚未解封，只有在所有閘門完成、凍結收據提交後才能開始一次性評估。

### 清單（2）：報告／PR 描述需修正

| # | 審查要求 | 回應／位置 |
|---:|---|---|
| 1 | 撤回 E22「只換參考」；完整呈現 P1/P2/P3 | 已修 Stage 4 §8.9、E22B 報告與 MAIN_LOG 末尾更正；P1/P3 反向結果、P2 限定語均列出。 |
| 2 | 限縮 Σ、UCR、自參照及「兩類證據」因果語句 | 已限於指定 cohort／已測實作，保留替代解釋；Stage 5 A4、Stage 4 §8.9。 |
| 3 | P1/P2 操作點標有標註清理；BENCH 指定前綴並補純度 | 已於本回應、Stage 4 §4 與 MAIN_LOG 更正；補 93/289 及 20/92 前綴異常數。 |
| 4 | P3 +.084 限為 pipeline 對 PCW_x30，保留 FAIL | 本回應 A1/A2/A9；Stage 5 README 摘要和 R5 回應均保留 NONUCR −.051921 guard FAIL。 |
| 5 | 揭露 guards、primary expert、資料用途變更及 P1 UCR 缺項 | 本回應 A1/A6；將 UCR 敏感度標為未交付／無法核實。 |
| 6 | 分清 lab／官方、series／group、FIXED／OEWK；縮限零樣本排名 | Stage 4 §4、§8.9；README Stage 4 摘要分開列 Eva series mean 與 DEV group macro。 |
| 7 | 補 H2、完成的 E21/BENCH、E20 勘誤及逐項審查 | Stage 4 §0、§4、§8.2b、§8.8、§11；README Stage 4 摘要同步。 |
| 8 | 補文獻並說明非首創元件 | Stage 4 §6 與本回應 C2 已列 WinCLIP+、Choose Wisely、Discord 與一般 MoE/gating。 |

### 清單（3）：可留待之後

| # | 後續項目 | 狀態 |
|---:|---|---|
| 1 | 跨骨幹／LoRA、多層條件式證據、regret-aware routing | 保留為後續；先做同專家／同監督／同成本消融，不在本次文件修訂中開跑。 |
| 2 | 多 seed、leave-one-family-out、更大且來源可核實的外部 cohort | 保留為後續；不以重複視窗充當獨立組。 |
| 3 | S4_MUSC 依固定契約完成評估 | 已有探索性移植結果；限於該實作，不據事後最佳臂宣稱增益。 |
| 4 | 公開大型 scores/checkpoints 與 E22 逐序列輸出 | 本輪已匯出 E22 逐序列 12 臂 CSV、指紋及 query-level 短前綴輸出；完整大型 scores/checkpoints 仍可留待公開重現，不重跑 GPU。 |

## 修改範圍與未執行事項

本回應所屬修訂只更新 Stage 4 報告、`MAIN_LOG.md` 末尾、core synthesis `README.md`，並新增本文件及 E22B 分析文件／輸出。未修改 Stage 5 log、preregistration、Stage 1–3 或 PR #99／#101／#103 檔案；未解封 INCART-S/P 標籤，未 commit／push。
