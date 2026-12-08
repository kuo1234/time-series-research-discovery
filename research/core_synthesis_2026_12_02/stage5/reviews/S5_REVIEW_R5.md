# PR #104 獨立審查

> 來源：Owner 以網頁版 GPT 對 commit `0b152cf` 所做的獨立審查（審查者事先未看過本專案），連同重算資料包（`S5_REVIEW_R5_bundle/`：重算腳本與輸出），Owner 於 2026-12-08 轉交主模型。原文未改。

審查日期：2026-12-08（Asia/Taipei）  
審查分支：`research/core-synthesis-2026-12-02`  
唯一審查版本：`0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92`

以下專案相對路徑均以 `research/core_synthesis_2026_12_02/` 為根。嚴重度表示對證據或下一步決策的影響；【事實】為本次核對到的內容，【推論】為據此形成的研究判斷。未修改 GitHub、未發布 review、未 merge，也未解封任何 INCART-S/P 標籤。P4 與 S4_MUSC 尚在執行，沒有因缺少結果而判定缺失。

## 一、總判斷

**P3 的主要數字和 FAIL 判定可以保留；目前不能把它寫成 EGR／路由器機制已確立。P4 值得繼續，但現有解封工具和 OOF 設計應先修正，再凍結與解封。Stage 4 最強的是可重算的異質效應與負結果，E22 的單因子因果敘述則需要撤回。**

最重要的四項問題：

1. 【嚴重】【事實】P3 router 的外折 OOF 沒有隔離整條兩階段訓練管線；P4 規格繼承相同問題。
2. 【嚴重】【事實】INCART-S 解封工具只核對 score manifest 檔案的 hash，沒有核對其聲稱的實際分數或完整 cohort。
3. 【嚴重】【事實】P1/P2 的「正常前綴操作點」使用外測真實標籤清理前綴；這些結果不能當作無標註部署校準。
4. 【嚴重】【事實】E22 所報相關反轉同時改 reference 與 PCW 統計量來源，不能稱「只換參考來源」的因果識別。

### 實際驗證範圍

- 從逐序列 CSV 獨立重算 P1、P2、P3 共 **236 筆對比及其 bootstrap CI**；與提交表最大差 **2.22×10⁻¹⁶**。
- 重算 P3 DEV-B 四分層、排除 PROTO4 敏感度及 D1 專家轉換。
- 重算 E20 核心 factorial contrasts。
- 從 `stage4/results/confirm_v1/confirm_per_series_metrics.csv.gz` 重算 Stage 4 的638筆匯出對比：630筆有效、8筆預期空項；有效數字最大差 **8.88×10⁻¹⁶**。
- 實跑 E21-A2 的15個回歸測試，全部通過。
- 讀取訓練、特徵、OOF、評估、解封程式；核對已交付的 freeze 檔案 hash、cohort/fold manifests、Git commit 順序。

**驗證限制：**這是從已提交「逐序列指標」重算統計，並非重新從原始點分數、標籤、checkpoint 跑完整推論。大型 points/checkpoints、E22逐序列12臂結果主要留在遠端；本次不能獨立核驗那些未交付本體。這項限制不等於結果錯誤。

## 二、Stage 5：方法與證據

### A1.【中】【事實】P1–P3 算術正確，但支持範圍應縮小

| 對比 | 重算組平均差 | 重算95% CI | 可以支持的敘述 |
|---|---:|---:|---|
| P1 M4−PCW_x30，全體 | +0.048594 | [0.024048,0.072719] | 特定監督讀出在此開發集合提高排序 |
| P1 M4−PCW_x30，UCR | −0.173220 | [−0.276405,−0.080760] | 明確存在分層代價 |
| P2 M5b−PCW_x30，全體 | +0.045409 | [0.026864,0.063421] | 全體改善但UCR守衛失敗 |
| P2 M5−M4，全體 | +0.017668 | [0.003152,0.033196] | 本次EGR實作有探索性增量 |
| P2 M5b−M5，全體 | −0.020853 | [−0.034647,−0.007221] | 本次平衡取樣沒有改善 |
| P3 R−PCW_x30，DEV-A | +0.047939 | [0.026479,0.069937] | 相對指定anchor通過探索篩選；另有OOF問題 |
| P3 R−M5，DEV-A | −0.018323 | [−0.035397,−0.002342] | 路由沒有提升最佳固定M5的整體均值 |

來源：`stage5/agents/S5_P1/results/S5_P1_PER_SERIES_OOF_METRICS.csv`、`stage5/agents/S5_P2/results/S5_P2_PER_SERIES_OOF_METRICS.csv` 的 `series,group,stratum,method,VUS_PR,AUC_PR`；`stage5/agents/S5_P3/results/D3_D4_PER_SERIES.csv` 的 `R_VUS_PR,M5_VUS_PR,PCW_k3_VUS_PR,PCW_x30_VUS_PR`。

#### P3 DEV-B 的重算

統計先在同一來源組內平均，再對來源組等權，paired bootstrap 10,000次，seed `202712080301`。

| 範圍 | 序列／組 | R | PCW_x30 | 差值 | 95% CI |
|---|---:|---:|---:|---:|---:|
| 全體 | 234／169 | 0.814908 | 0.730868 | **+0.084040** | [0.050352,0.117095] |
| MULTI | 137／136 | 0.849840 | 0.741434 | **+0.108407** | [0.070820,0.145904] |
| UCR | 76／13 | 0.595311 | 0.565632 | **+0.029679** | [0.013503,0.047191] |
| NONUCR | 21／21 | 0.725332 | 0.777253 | **−0.051921** | [−0.153947,0.026336] |
| 全體排除PROTO4 | 188／165 | 0.816970 | 0.731469 | **+0.085500** | [0.051003,0.118519] |

與報告沒有實質差異。若錯用逐序列等權，全體差會變成 **+0.069354**，較正確組等權值少0.014686，這是估計量差異而非原表算錯。分層組數加總170而全體169，是一個SMAP來源組同時含MULTI與NONUCR序列，不是多算全體獨立組。

來源：`stage5/agents/S5_P3/results/DEV_B_PER_SERIES_METRICS.csv` 的 `group,stratum,R_VUS_PR,PCW_x30_VUS_PR`；`stage5/agents/S5_P3/s5_p3.py:1306–1339`。

### A2.【中】【事實＋推論】P3 FAIL 正確；「只差.002」不代表已證明安全

NONUCR精確差值是−0.051921，比−0.05下限低 **0.001921**。按 `stage5/PREREG_S5_P3.md:24` 與 `stage5/agents/S5_P3/s5_p3.py:1333–1342` 必須FAIL。不能四捨五入成−.05、刪掉較差來源組、改CI規則或重訓後回改原判定。

現有守衛是可理解的「平均收益／平均可接受損失」篩選偏好，但不是統計非劣性。NONUCR區間仍允許約0.154的平均損失。21組中11正、9負、1平；最差組差−0.820516。逐一刪一組的描述性均值範圍為[−0.063617,−0.013491]。這說明小樣本與損失尾部重要，不能拿來事後剔除案例。

**未來設計：**先依實際需求決定各層容許損失δ；對每層檢驗 `H0: Δ≤−δ`，例如要求單側97.5%下界大於−δ；全體另外要求改善下界大於0及事前實質增益門檻。若要求所有層同時非劣，是交集–聯集檢定；不必機械地把α除以3。若要分別宣稱多個層或多個方法有效，再制定對應多重推論策略。樣本數須由組級差值變異及預期效應規劃，不能沿用任意40或61組作普遍門檻。

來源：上述DEV-B逐序列CSV及 `stage5/PREREG_S5_P3.md:17–24`。非劣性建議只適用未來，不改P3。

### A3.【嚴重】【事實】兩階段 router OOF 存在外折資訊依賴

P3先用P2全DEV-A固定OOF分數產生router特徵及「M5是否勝PCW_k3」目標，再按同一fold切router。當router外測fold k時，其訓練列屬fold j的M5分數由排除j、但**包含k標籤**的base model產生。因此外折k的標籤能經其他折的base分數／勝負目標，間接影響router。

來源：`stage5/agents/S5_P3/s5_p3.py:392–407,507–533`；`stage5/agents/S5_P2/s5_p2.py:269–287,602–617,835–846`。P4 `stage5/PREREG_S5_P4.md:20` 沿用此模式。

修正為nested group cross-fitting：每個外折k中，僅在其餘四折做內部OOF以訓練router，再以只在其餘四折fit的base model產生k的分數。或者明確切base-fit、router-fit、heldout三份資料。既有DEV-A數字保留為存在額外偏差的探索。

**這不是P3 DEV-B直接洩漏的證據。** 全DEV-A訓練後評估DEV-B仍可提供開發資料上的外測資訊；P3 FAIL也不改。真正獨立的外部測試仍能評估最終pipeline。標準OOF表可用來訓練最終stacking；有問題的是再對同一表交叉驗證而宣稱整條pipeline的乾淨外折表現。若不做nested驗證，應在解封前刪除這種證據主張，明訂其僅為有偏的開發篩選及外部判準。

### A4.【中】【推論】「兩種證據」是有用工作假說，尚非排他的分類或必然機制

M1在UCR弱、PCW_k3強，支持「此讀出與自參照有互補性」，不能推出「UCR異常只能靠自參照」。M1的y平均、標註分布、模型容量、訓練目標、跨來源分布差異都可能造成缺口。多尺度條件式模型、同域正常參考或query-reference聯合模型仍是替代解釋。

M5−M4的+0.017668也不是只加入一個gate的純介入：顯式專家、logit混合、序列context和不同輸出結構一起改。gate權重更不等同因果證據歸屬；專家尺度及相關性都影響權重。

來源：`stage5/STAGE5_LOG.md:6–18`；`stage5/PREREG_S5_P1.md:15–22`；`stage5/PREREG_S5_P2.md:13–18`；`stage5/agents/S5_P2/S5_P2_REPORT.md:43–56`。建議改寫為「兩類互補訊號的探索性證據」，保留反例與不確定性。

### A5.【中】【事實＋推論】D1保真損失真實，但不是EGR的數學上限

| 專家 | 全體expert−lab | UCR expert−lab |
|---|---:|---:|
| RAW_k3 | −0.086190 | −0.106296 |
| RAW_x30 | −0.068015 | −0.083308 |
| PCW_k3 | −0.071042 | −0.102053 |
| PCW_x30 | **−0.048524** | −0.067930 |

來源：`stage5/agents/S5_P3/results/D1_PER_SERIES.csv` 的 `lab_*_VUS_PR,expert_*_VUS_PR`，組等權重算。不能概括成「四個專家全體都損失.07–.12」。

這證明轉換傷害獨立專家表現；不能單獨證明它造成多少已訓練EGR損失。隨時間變動的gate可利用互補性，one-hot專家結果不是所有混合模型的性能上界。P4同時改保真轉換與A+B訓練，即使提高也不能僅歸因保真；需要固定資料的舊／新轉換消融。

### A6.【中】【事實＋推論】適應性已揭露，但尚需完整決策帳本

Git順序支持各輪prereg先於該輪結果commit；P1 A1也早於已記錄smoke。這是正面證據，不是獨立時戳證明所有結果從未被看過。

仍須明列：

- P1守衛是分層CI上界不得<0；P2改成點估計≥−.05。
- P2 primary=M5b，P3看過P2後選M5作路由專家。
- P3失敗後P4改轉換、合併A+B並改外部資料。
- 讀出、訓練抽樣、cohort篩選、指標契約、分層、停止分支與再啟動都屬研究者自由度。

每輪事前登記有助防止本輪結果後改規則，**不會讓同一DEV重新成為獨立驗證集**。DEV-B也是Stage4歷史已曝光資料，「一次性」應寫成「本輪凍結方法的一次性開發評估」。多代理一致亦不是多份獨立實驗。

另 `stage5/PREREG_S5_P1.md:12` 承諾排除UCR訓練敏感度；此版本只有20個5fold×4模型訓練任務，沒有其程式路徑、結果或未執行偏差說明。補結果或明列未執行即可，不能假稱遠端絕無做過。

來源：`stage5/PREREG_S5_P1.md:10–12,31–40`；`stage5/PREREG_S5_P2.md:8,28–38`；`stage5/PREREG_S5_P3.md:3,13`；`stage5/PREREG_S5_P4.md:6–8,18–28`；`stage5/agents/S5_P1/S5_P1_REPORT.md:23–25`；`stage5/STAGE5_BRIEF.md:22`。

### A7.【輕】【事實】基礎分組和P3 freeze有實質防護；不要誤判event_count洩漏

- E20/E21選定A222組與B169組ID交集為0，A各fold組數44/45/43/44/46。
- P4 prereg的B哈希公式可重現28/35/39/31/36組，合併fold為72/80/82/75/82；公式不使用標籤。
- P1/P2 base訓練refs與pos_weight排除外折；P2 event_count用於訓練取樣／權重，不是推論特徵。
- P3的21維特徵沒有event_count、stratum或檔名。名字含`_1st_`是分析者的暴露風險，不能據此指控數值模型讀取了異常起點。
- P3已交付code、router、unlabeled CSV、checksum表的實際SHA與freeze JSON吻合；936條score路徑唯一，程式確在讀label前逐檔驗hash。

來源：`stage5/agents/S5_DATA/build_dev_a_kfold.py:40–64`；`stage5/PREREG_S5_P4.md:18`；`stage5/agents/S5_P2/s5_p2.py:193–222,269–287,347–370`；`stage5/agents/S5_P3/s5_p3.py:56–78,910–931,1250–1279`；`stage5/agents/S5_P3/results/devb_frozen_model.json`、`stage5/agents/S5_P3/results/devb_scores_frozen.json`、`stage5/agents/S5_P3/results/DEV_B_SCORES_SHA256.txt`。

【中】【推論】group ID無交集不能替代未完成的patient/device血緣證明；全序列detrend/min-max及同序列無標籤自參照則符合離線轉導契約，本身不應誤判成跨組標籤洩漏。最終全A訓練與OOF特徵訓練量不同會造成分數分布移動，是泛化風險。

### A8.【嚴重】【事實】P1/P2操作點是用真實標籤清理的校準

兩支 `operation_point` 都以 `label[:train_end]==0` 篩選前綴分數再取q99.5。E20清單289條中93條前綴含異常（MULTI91、NONUCR2，共89組）；不是所有前綴本來就正常。

來源：`stage5/agents/S5_P1/s5_p1.py:830–845`；`stage5/agents/S5_P2/s5_p2.py:897–910`；`stage5/agents/S5_DATA/dev_a_prefix_summary_v1.csv` 的 `prefix_contains_anomaly_label,train_prefix_length`，與 `stage5/agents/S5_P2/inputs/e20_list.csv:name` 連接。`stage5/agents/S5_DATA/S5_DATA_REPORT.md:29–40` 也已提醒此問題。

應把FAR／recall改標「有標註清理校準」或重新以明確合法的無標註／已知正常資料契約評估；另分開校準區與測試區。這不影響已凍結分數的VUS/AP排序比較。INCART-S每條首分鐘已知有異常，尤其不能沿用這段程式宣稱無標註正常校準。

### A9.【中】【事實】DEV-B沒有識別路由器本身的增量，也缺定位與操作點佐證

P3凍結R、PCW_x30、M5、PCW_k3四套分數，正式評估只計R與PCW_x30的VUS。+.084驗證的是整套pipeline相對指定anchor，不是router超過固定M5。DEV-A已有R−M5全體−.018323、UCR R−PCW_k3−.025970。

來源：`stage5/agents/S5_P3/s5_p3.py:1156–1163,1183–1208,1280–1301`；`stage5/agents/S5_P3/results/D3_D4_PER_SERIES.csv`；`stage5/agents/S5_P3/results/DEV_B_PER_SERIES_METRICS.csv`欄位。

P3可用既有凍結分數補事後描述性消融，不回改FAIL，不稱新的驗證；P4則要事先列R4−EGR-v2、R4−PCW_k3、固定融合及必要的同監督普通head對照。

## 三、P4凍結與解封設計

### P4-1.【嚴重】【事實】score manifest hash不是score完整性驗證

`stage5/agents/S5_DATA/unseal_incart_s5_after_score_freeze.py:460–485` 只要求檔案存在、傳入SHA與其相同、confirm flag；沒有解析manifest或核對分數陣列。空檔與其正確hash也會通過這個分數閘門。這是在指出控制能力不足，並非聲稱有人繞過封存。

解封前需固定schema並驗：精確record×method全集、每筆patient/長度/finite、分數逐檔hash、模型/router/code及依賴、renderer、metric和cohort版本；以已提交freeze receipt綁定，解封前及評估前各重驗一次，失敗停止。hash只證明內容一致，不能單獨證明凍結早於解封。

### P4-2.【中】【事實】roster與dry-run尚不足以支持完整解封承諾

- `read_frozen_roster:152–173`要求恰兩欄`record_id,cohort`；repo cohort是六欄，直接使用失敗。需要提交正式衍生roster與hash。
- 34/16數量只在audit函式`:206–210`檢查，`command_unseal:488–505`沒有呼叫它，也不驗15病人及S的全病人未曝光條件。S-only或S+P釋放範圍應明訂，不能讓任意子集通過。
- dry-run `:353–406`把既有I03 mask裁切、序列化後與自己比較，沒有執行新的annotation→mask轉換。靜讀轉換公式與S4一致，未找到mapping bug；但應用已曝光I03或合成annotation測新舊轉換、邊界及未知symbol，不碰S/P標籤。

來源另見 `stage5/agents/S5_DATA/incart_s5_unseal_preparation_v1.md:20–33,39–54`；`stage5/incart_s5_cohorts_v1.csv`。

### P4-3.【中】【事實＋推論】「保真」不能只由10條VUS一致定義

P4的min-max後clip會把端點附近不同值合併為ties；VUS一致不代表所有點分數、排序、AP或操作點一致。可固定嚴格單調內縮 `eps+(1−2eps)*minmax`，再對one-hot輸出核對逐點重建、完整rank/ties、tail覆蓋和常數序列。若主張排序保真，允許的仿射變換需明寫；若主張分數保真則需還原到原尺度。

P4由15欄改成每窗240點，但訓練只寫「沿用soft-BCE」：逐點binary target、每欄soft target重複16次、或先平均預測後對column算loss，不是同一目標。必須凍結target、loss reduction、pos_weight、window/group權重、重疊處理與tail規則。

來源：`stage5/PREREG_S5_P4.md:11–21,30–31`；`stage5/PREREG_S5_P1.md:13,22`。指定commit沒有P4實作，本項是可修正的設計缺口，不是已執行錯誤。

### P4-4.【中】【事實＋推論】INCART-S可以是有條件病人外測，不能承擔通用確認

cohort重算為S34筆／15人，P16筆／9人，E_or_S4noPos25筆／17人；S患者與其餘兩群無交集，S全部標記`positive_train_prefix`。選樣條件實際是「其每筆記錄首60秒皆陽性，而且以往未評分的病人」，會改變負荷／病情分布。這不是完全label-blind；可以準確寫成「已知首分鐘陽性，但逐點標籤與方法效能尚未解封」。

事前固定label-informed條件不會使該條件母體上的檢驗自動無效；15人也不是自動無效。應先record內計分、patient內平均、patient等權bootstrap，報每人差與leave-one-patient-out，承認小樣本區間與單一ECG子群限制。未能證明與DEV ECG patient互斥不是已證明重疊，需以source/record/signal血緣稽核支持或限制宣稱。

來源：`stage5/PREREG_S5_P4.md:24–28`；`stage5/incart_s5_cohorts_v1.csv`。它不測P3 heterogeneous NONUCR退步是否已修復，也不是新domain。

### P4-5.【中】【推論】外部判準應分辨支持、證據不足與有害

現行`:27`的「CI下界>0→SUPPORTED；點估>0→WEAK_SUPPORT；否則NEGATIVE」會讓近零效應下約半數正點估得到弱支持標籤。建議保持主要對比及一次性評估，事前改為：改善達預定統計／實質條件才SUPPORTED；CI跨0為INCONCLUSIVE；若CI完整低於0或越過事前傷害界，才稱有害證據。若仍保留原三分類，WEAK_SUPPORT必須明說只是方向性描述，不能進入確認性結論。

在解封前凍結：primary VUS是哪個實作與window、whole/test scope、40k裁切、patient權重、無正／無負樣本、constant、missing／失敗處理；全方法用共同有效集合，失敗不得靜默drop。AUC/AP與定位／合法操作點是次要，不能解封後挑勝出的指標換主結論。沒有可靠正常校準段時可以明確只做排序驗證。

來源：`stage5/PREREG_S5_P4.md:23–28`；`stage5/STAGE5_BRIEF.md:25`；lab／官方契約見下一節。

## 四、Stage 4：哪些結論成立

### B1.【嚴重】【事實】E22關鍵相關是雙因子對角比較

`stage4/agents/S4_MAIN/e22_analyze.py:145–147`用 `(SELF,PCWs)` 對 `(PREF,PCWp)`。PCWs與PCWp的置中和ZCA估計來源不同（`stage4/agents/S4_MAIN/e22_prefix.py:53–58,104–112`）。因此 `stage4/STAGE4_REPORT.md:237–238`、`stage4/agents/S4_MAIN/MAIN_LOG.md:325` 的「只換參考來源」不符合程式。

已存結果確是DEV-A rho .517032→−.511942、DEV-B .445192→−.382162。應保留「預定比較的P2方向成功」；撤回「純reference介入識別異常副本」的敘述。補固定PCWs、PCWp、RAW各自的SELF/PREF比較及paired rho差CI。現有repo缺逐序列12臂rows，不能從彙整CSV假算這些相關；匯出既有rows即可，不需新encode。

### B2.【中】【事實＋推論】短前綴直接改變k3/x30對比的意思

MULTI前綴中位5窗。當合法reference數c=5，x30平均最小ceil(.3c)=2個，k3取第3個；它不再代表增加近鄰數。SELF/PREF同時差參考數、時段、正常模式覆蓋與可能污染。全段detrend/min-max也使前綴表示不是嚴格獨立於後段。

來源：`e20_equal_count.py:64–77`；`stage4/agents/S4_MAIN/e22_prefix.py:61–65,91–118`；`stage4/agents/S4_MAIN/MAIN_LOG.md:306–311`。toy在固定PCWs下換reference的救回有價值，但仍不足以把真實資料的關聯反轉唯一歸因於異常副本。

### B3.【中】【事實＋推論】P1/P3失敗應進主報告；Σ污染不能被排除

MAIN_LOG `:327–329`如實寫P1/P3失敗，主報告§8.9只突出P2。從E22彙整means重算P3預定差分：DEV-A **−0.187766**、DEV-B **−0.158484**，均與改善預測相反。P1的interaction差約+.119／+.115，與預測<0相反。

S4_ROBUST的MULTI Σ-trimming −.098、reference trimming +.116支持「所測清理策略效果不同」；不能推論Σ未受污染或被刪掉的參考一定是異常副本。trim也可能刪罕見正常樣態；prefix估計噪聲同時改變。

來源：`stage4/agents/S4_MAIN/e22_eval/run_2ef27ebb97aa/results.csv:kind=means/P1_I_PREF_PCWp_minus_I_SELF_PCWs`；`stage4/agents/S4_ROBUST/S4_ROBUST_REPORT.md:94–115,131`。正確句子是「指定Σ去污未改善；指定reference清理在MULTI較有益」，不是「Σ污染不是原因」。

### B4.【輕】【事實】E20與E21核心結果可靠

E20重算VUS count×aggregation：RAW +.014205 [.005950,.022590]；PCW +.066629 [.044040,.089819]；三因子 **+.052424 [.032618,.073131]**。AUC三因子+.015361 [−.005404,.036820]未確立。它拆解近鄰統計，不識別鄰居標籤身分。

E21所有τ候選都低於固定x30，正式`NEGATIVE_DEGENERATE_TAU`與route−x30=0合理；15測試全過。A1/A2的fail-closed、共享距離、組加權τ、主次判決隔離有實質落實。只能否定此RR政策，不能否定所有label-free選模。曲線「單調下降」有局部例外，改「整體下降」即可。

來源：`stage4/agents/S4_MAIN/e20_all.csv`；`stage4/agents/S4_MAIN/e20_analyze.py:30–65`；`e21a_router.py:47–54,138–151`；`stage4/agents/S4_MAIN/e21a2_analyze.py:77–197,215–274,330–368`；`stage4/agents/S4_MAIN/e21a2_eval/`。輕微數字勘誤：`stage4/STAGE4_REPORT.md:151,158`的MULTI PCW o30−k3應為+.063303，非+.065。

### B5.【輕】【事實】外部確認判決可保留，仍須限定估計對象

630筆有效對比重算一致，只有次要H3通過，H1/H2/H4/H6–H8未過。H1 CI跨0是未支持改善，不是證明等效；H3是整套管線勝指定MP，不是PCW本身的歸因。INCART75→12筆／10人及MCM50條／8domain的限制，CONF4大致如實記錄。

來源：`stage4/results/confirm_v1/confirm_per_series_metrics.csv.gz,confirm_contrasts.csv`；`stage4/STAGE4_REPORT.md:243–282`；`stage4/CONF4_DEVIATIONS.md:5–12`。現有evaluator仍有dropna／跳過異常輸入的路徑（`stage4/agents/S4_MAIN/s4_confirm_eval.py:33–57,75–108,119–121`）；未發現此輪因此改判，但P4應fail-closed。

### B6.【中】【事實＋推論】操作點與CALIB的摘要比原報告更樂觀

S4_BENCH稱正常前綴q99.5，程式只取指定前綴、不驗純度。與CALIB已知audit連接的92條中，至少20條／16組Eva前綴含異常。排序不受影響，但應稱指定`_tr_`前綴校準。來源：`stage4/agents/S4_BENCH/S4_BENCH_DEV_TABLE.md:10,43`；`stage4/harness/s4_metrics.py:182–199`；`stage4/agents/S4_CALIB/results/full_eligibility_audit.csv:n_train_anomaly_points`。

S4_CALIB同名目α下PCW−raw recall +.0715不是相同實際FAR。四法中最佳平均|FAR−α|=.0178，但「從不報警」在α=.01/.005等權下誤差=.0075，更小。因此四法內排名可保留，不能等同實用校準成功；未來加入最低召回、可達p值與no-alarm對照。來源：`stage4/agents/S4_CALIB/S4_CALIB_REPORT.md:44–89`。

### B7.【中】【事實】R1–R4修正有落實，但不能寫「全部落實」

PROTO4、完整隨機ViT、E19限定、M3觸發範圍、外部選樣等已修正。仍殘留：H2未進§0/§10摘要；E20誇稱完整fail-closed；主報告§13/§14仍把完成的E21/BENCH列進行中；README:437保留「只在裁切+m4下成立」，而主報告已較正確地改「不能外推」。

來源：`stage4/STAGE4_REPORT.md:12,145,294,304–320,348,355–356`；`stage4/reviews/S4_REVIEW_R4.md:172–195`；`README.md:437–442`。

「PCW_x30最強零樣本」應限於此比較池、cohort與契約：Eva350逐序列等權官方VUS .6508，全DEV組宏平均.6282，lab E21 DEV-A約.753是另一估計量，不可互換。來源：`stage4/agents/S4_BENCH/S4_BENCH_DEV_TABLE.md:8,12–16,43,58`。

### B8.【中】【推論】負結果矩陣與S4_MUSC的界線

圖方法、轉移意外度、直接文字投影、族群參考等proxy負結果有診斷價值，不是原論文方法家族的否證。兩個代理試相近失配proxy也不構成兩份獨立外部驗證。來源：`stage4/agents/S4_WHY/S4_WHY_REPORT.md:48–57,102–134,159–167`；`stage4/agents/S4_WINCLIP/S4_WINCLIP_REPORT.md:13,19`；`stage4/agents/S4_MAIN/MAIN_LOG.md:294`。

指定commit只有MuSc LNAMD/RsCIN移植的高層描述，無可讀實作／prereg；因此對S4_MUSC只能提出設計要求：獨立開關LNAMD與RsCIN，固定geometry、近鄰、reference、readout與預算，評估平滑／時間支援改變，別把重疊窗等同獨立影像。這不是因未完成而判缺失。來源：`stage4/STAGE4_REPORT.md:85`、`stage4/agents/EXPLORE_BRIEF.md:9`。

## 五、指標與文獻定位

### C1.【中】【事實】lab與官方使用相同VUS核心，但評估契約不同

lab使用vendored TSB-AD v1.5 `RangeAUC_volume_opt`、固定sw=100；官方harness用signal導出的`find_length_rank`，另有whole/test差異。不能把lab描述成完全不同自創公式，也不能直接和官方表數值比較。P1/P2的AUC_PR實際呼叫sklearn average precision，宜明記AP實作。

來源：`stage4/agents/S4_MAIN/lab.py:214–220`；`stage4/agents/S4_BENCH/S4_BENCH_DEV_TABLE.md:8`；`stage5/agents/S5_P1/s5_p1.py:814–827`；`stage5/agents/S5_P2/s5_p2.py:890–894`。

P1 MULTI_SHORT中位事件長度切點為3；16點欄與sw100下，VUS高不等於精確定位。不過重算M4−PCW_x30的AP也有+.075307 [.052588,.097010]，不能說增益全是VUS假象。應並列AP、固定容差事件命中與延遲。來源：P1逐序列CSV、`results/event_length_split.json`。

### C2.【中】【事實】前例查證與可主張範圍

| 前例 | 已核實內容 | 本案不能直接主張的首創 |
|---|---|---|
| RAMSAD，NeurIPS2026 | 由相似序列的歷史detector performance profiles選模型；optional alignment MLP有訓練 | 首次依序列特性選異常偵測器 |
| Choose Wisely，PVLDB2023 | 已用TS分類器做監督式AD模型選擇 | 首次supervised sequence routing |
| VisualAD，CVPR2026 | frozen ViT內normal/anomaly tokens、多層SCA/SAF及token-guided gating | 首次不用文字的learnable abnormality/gating |
| AnomalyCLIP，ICLR2024；AdaCLIP，ECCV2024 | auxiliary anomaly labels、object-agnostic或dynamic prompts | 首次以外部監督學通用異常證據 |
| PatchCore，CVPR2022 | normal patch memory、NN、coreset及low-shot | 首次few-normal-shot patch記憶 |
| WinCLIP+，CVPR2023；PromptAD，CVPR2024 | 語義訊號與相對正常reference互補；視覺記憶與prompt score融合 | 首次「兩種異常證據」抽象分工 |
| Adaptive Mixtures of Local Experts，1991 | experts加輸入依賴gating | generic MoE/gating本身 |
| Disk Aware Discord Discovery | 已討論互相接近的異常群與第k近鄰 | 異常互為近鄰遮蔽的一般現象 |

原始來源：

1. RAMSAD官方slides，p.4–8、16–17：https://neurips.cc/media/neurips-2026/Slides/151927.pdf
2. Choose Wisely，abstract及OOD分析：https://www.paparrizos.org/papers/SylligardosVLDB23.pdf
3. VisualAD，§3.2–3.4：https://arxiv.org/html/2603.07952v1；CVPR2026正式索引：https://openaccess.thecvf.com/CVPR2026?day=2026-06-06
4. AnomalyCLIP：https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html
5. AdaCLIP：https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05096.pdf
6. PatchCore，§3與§4.5：https://arxiv.org/html/2106.08265v2
7. WinCLIP+，§4.3：https://arxiv.org/html/2303.14814v1
8. PromptAD，§4.4：https://openaccess.thecvf.com/content/CVPR2024/papers/Li_PromptAD_Learning_Prompts_with_only_Normal_Samples_for_Few-Shot_Anomaly_CVPR_2024_paper.pdf
9. MoE：https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf
10. Discord，p.2–3：https://www.cs.ucr.edu/~eamonn/DiskawareDiscords.pdf

【推論】仍可爭取的貢獻是：時間序列轉導自參照的具體失效條件、保留專家證據的時間讀出契約，以及在相同專家／監督／成本下有可靠外部增量的條件式修正。不能因有gating先例便直接否決本案；但需要實驗證明差異具有用處。

### C3.【中】【事實】請區分原始ViT4TS、FIXED與OEWK變體

VLM4TS原文主方法是median-reference；repo的FIXED也實作median記憶，RAW_k3/OEWK才是跨窗min後的kth近鄰。原文與作者程式的240設定另有差異需列契約表，不能把nearest-neighbor背景描述套用全部原始方法，也不能直接指控本repo沒有重現FIXED。

來源：`stage4/harness/s4_vit4ts.py:420–448`；VLM4TS原文§3.1及ablation：https://arxiv.org/html/2506.06836v2 。機制結論應明確限定所測memory variant。

## 六、整體研究判斷與優先實驗

### D1.【中】【推論】目前最強／最弱環節

最強是可重算的幾何×近鄰統計異質性、E20分解、真實監督讀出的MULTI探索性增益、公開保留P1/P2/P3守衛失敗，以及外部負結果與資料契約教訓。最弱是從整體分數跳到兩證據／gate／routing因果機制，及外部目標母體過窄。

最可能拒稿理由：核心元件已有先例；未在相同experts與監督預算下證明新設計增量；nested OOF及校準契約有漏洞；E22因果敘事過強；15病人的條件ECG外測不足支撐跨領域通用主張。對應來源：A3–A9、P4-4、B1–B3、C2。

### D2.【中】【推論】最值得補的三個實驗

1. **固定幾何、等量記憶的異常副本介入。** 固定query、PCW、reference數、readout；只替換異常reference，加入數量／時間匹配sham並追蹤鄰居標籤身分。比較k3/x30/median-reference。這直接處理E22因果缺口；oracle標籤只用機制分析，不能冒稱部署方法。
2. **完整nested、固定expert pool的消融。** 比較best fixed、固定融合、learned static weights、普通gate、RAMSAD式retrieval及R4；同標籤、同資料、同成本。將舊／新保真轉換與A／A+B訓練分開，必要加同監督numeric/1D head，識別視覺骨幹和routing價值。
3. **修復流程後的一次性INCART-S外測，另規劃真正不同來源／領域的驗證。** S僅回答條件ECG patient holdout；保留逐患者差、AP、可行操作點及失敗案例。不要用MCM／INCART-E/P的再評分替代新確認。

### D3.【中】【推論】更值得考慮的方向

**把路由目標改成預測收益與損失幅度。** P3用`1{M5 VUS>PCW_k3 VUS}`及balanced classification，贏.001與輸.8都只是一個二元例子，與平均效益／非劣性目標不一致。未來可直接學組加權Δ或decision regret，在證據不足時回退固定anchor；所有閾值與校準限nested訓練內。這是未來新設計，不是用DEV-B回救P3。

**優先測條件式query-reference證據，再決定是否PEFT。** 不只從單窗外觀判異常，而是輸入「query、正常模式摘要、參考可信度」學相對偏離；用同形狀在不同正常背景下應改變判斷的測試，與appearance-only直接比較。可從frozen multi-layer tokens的小head起，再對最後層Q/K/V加LoRA，保留原始anchor及參數量匹配對照。這與既有PACTA/E-MEM有相鄰構想，不能說專案完全沒想到；差別是先驗證條件性與風險目標，而非繼續堆疊一般gate。來源：`stage5/agents/S5_P3/s5_p3.py:404–407,527–531`；`stage5/agents/S5_IDEA_A/S5_IDEA_A_REPORT.md:19–23`；`stage5/agents/S5_IDEA_B/S5_IDEA_B_REPORT.md:49–69`。

## 七、三份執行清單

### （1）P4凍結與INCART-S解封前必須修正

1. 【嚴重】【事實】若保留完整pipeline的OOF表現主張，改為nested OOF；否則事前明訂目前僅為有偏開發篩選，讓獨立外部檢驗承擔效果判斷。最終用OOF表訓練stacking本身不必禁止。（A3）
2. 【嚴重】【事實】解封程式逐檔驗分數及exact cohort×method覆蓋，綁定事前freeze receipt。（P4-1）
3. 【中】【事實】提交唯一正式roster、實際fold map、完整cohort衍生關係；解封本身重驗patient/record全集。（A7、P4-2）
4. 【中】【事實＋推論】凍結逐點target/loss、重疊權重及保真定義；增加不讀外部標籤的點級、rank/tie、tail與常數檢查。（P4-3）
5. 【中】【推論】固定條件母體、患者等權估計、primary metric、實質門檻／INCONCLUSIVE規則、失敗處理及共同有效集合。（P4-4、P4-5）
6. 【中】【事實＋推論】預列固定EGR-v2、PCW_k3等關鍵對照，才能判斷router是否有增量；固定所有要解封評估的score arrays。（A9）
7. 【嚴重】【事實】禁止用INCART-S真實label清理校準前綴；沒有合法校準資料就只宣稱排序外測。（A8）
8. 【中】【事實】用已曝光record或合成annotation完成新舊label converter parity；不以NPZ自我roundtrip代替。（P4-2）

若這些修正發生時已看過P4開發數字，將其明列新修正案及已曝光資訊；只要外部尚未解封，仍可事前固定外部檢驗。不要抹去舊的篩選結果。

### （2）報告／PR描述需修正

1. 【嚴重】【事實】改掉E22「只換參考」；完整呈現P1/P2/P3預測與結果。（B1–B3）
2. 【中】【推論】把「Σ不是原因」「UCR只能靠自參照」「兩類證據已證明」改為實作與cohort限定的推論。（A4、B3）
3. 【嚴重】【事實】P1/P2操作點改標有標註清理；S4_BENCH改為指定前綴校準，補純度。（A8、B6）
4. 【中】【事實】P3+.084標為整套pipeline對PCW_x30；保留FAIL與完整CI，不用「只差.002」暗示安全。（A2、A9）
5. 【中】【事實】完整揭露guard／primary expert／資料用途變更與P1未交付UCR排除敏感度。（A6）
6. 【中】【事實】分清lab／官方、series／group加權、FIXED／OEWK；縮限「最強零樣本」。（B7、C1、C3）
7. 【輕】【事實】補H2、更新已完成E21/BENCH狀態、E20+.063勘誤；以逐項驗收代替「R1–R4全部採用」。（B4、B7）
8. 【中】【事實＋推論】文獻補WinCLIP+、Choose Wisely與discord；明確說哪些元件非首創、哪些差異待實驗支持。（C2）

### （3）可留到之後

1. 【中】【推論】跨骨幹／內部LoRA、multi-layer條件式證據與regret-aware routing；先完成關鍵消融。（D2、D3）
2. 【中】【推論】多seed、leave-one-family-out、更大且來源可核實的外部cohort；不能靠重複窗口補獨立組數。（D1、D2）
3. 【中】【推論】S4_MUSC完成後依固定契約評估，限制於已測移植實作。（B8）
4. 【輕】【事實＋推論】補完整大型scores/checkpoints及E22逐序列輸出供公開重現；不用為此重做已足夠驗證的GPU實驗。（驗證範圍、B1）


