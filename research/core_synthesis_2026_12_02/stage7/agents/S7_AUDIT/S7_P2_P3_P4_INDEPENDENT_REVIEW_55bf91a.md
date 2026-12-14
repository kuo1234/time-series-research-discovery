# Stage 7 獨立審查與重算

2026-12-14 · [審查入口](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/REVIEW_ENTRY_S7_P2_P3_P4.md) · [研究留言](https://github.com/kuo1234/time-series-research-discovery/issues/115#issuecomment-7703685467) · [固定版本 55bf91a](https://github.com/kuo1234/time-series-research-discovery/tree/55bf91a0f51e7bb31734c19dbf98648dfcf9f098)

**建議保留 P4，EDB 繼續封存。** 最值得驗證的是「局部權重何時和當下的證據對得上」。目前有證據支持已曝光 DEV 上 P4 相對 P2 的系統增量，也看見凍結同一個模型後，局部變動在不同來源可能幫忙或造成損失。下一輪先查來源與路由機制。暫緩擴充專家和額外訓練。

本次以獨立程式重新聚合已提交的折外逐序列數字，另讀預登記、執行程式、收據和決策表。全程使用獨立 CPU 空間。沒有存取訓練主機、外部測試訊號或事件標籤。未重訓、未從原始點分數重算官方 VUS-PR，亦未對 PT、A5 或 ALIGN 的結果下結論。

## 一、哪些結果可以保留

以每條序列的配對差先取組內平均，286 組等權。依原 seed 重新抽組 10,000 次，取百分位 95% 區間。主比較、次要比較、推論對照共 13 項，連同三個分層共 52 組，點估計與區間端點均與提交檔相差小於 10⁻¹²。區間反映固定折外預測下的來源組抽樣變動，未包括重訓、挑選研究方向及跨資料庫移轉的不確定性。

| Δ VUS-PR | 重算 | 95% 區間 | 判讀 |
|---|---:|---:|---|
| P2 − P1 | +.00732 | [−.01789, +.03112] | READOUT_NO_GAIN。UCR −.05294 [−.09377, −.01367] 有退化，未觸發預設 HARMFUL |
| P3-RANK − P2 | −.00806 | [−.02202, +.00550] | Holm p=.25437，P3_NO_GAIN |
| P3-PATH − P2 | +.01396 | [+.00038, +.02760] | 原始 p=.04500，Holm p=.08999，P3_NO_GAIN。亦未達 +.02 |
| P4-ROUTE − P2 | **+.04031** | **[+.02565, +.05611]** | P4_EFFECTIVE。172 組正、93 組負、21 組近零，組差中位數 +.00695 |
| P4-ROUTE − SERIES | +.03356 | [+.01677, +.05029] | 支持這兩個實作的效能有差 |
| P4-ROUTE − LEN | +.02301 | [−.00116, +.04759] | 尚無法確認優於長度樹 |
| P4-ROUTE − B0 | +.04800 | [+.02218, +.07510] | 對資料族及分組選擇敏感 |
| P4-ROUTE − 同模型平均權重 M | +.06811 | [+.04558, +.09133] | 局部權重在全體有貢獻，UCR 反向 |

ROUTE − P2 五折依序為 +.0207、+.0301、+.0383、+.0631、+.0506。折間訓練集共用，不能當成五個獨立重現。P2 三個固定／可訓練輸出槽含 P1、B0、APP，只有第 3 折的 P1 選 T7。P4 加入更多路徑，也把脈絡從 38 維擴到 50 維，參數從 530,212 增到 531,240。主比較無法把改善全歸給逐欄切換。階段一的硬選 oracle 只界定逐條硬選六路分數的上限，不能當成含 APP 的軟路由上限。

比較依據見 [P2](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P2.md)、[P3](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P3.md)、[P4](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P4.md) 與 [正式決策表](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/S7_DECISION_P2_P3_P4.md#L45-L77)。

## 二、同一個模型在 UCR 上發生什麼事

定義 M 為每折每種子各自載入已訓練的 ROUTE，把所有視窗與欄的 softmax 權重平均，再套回同一組專家輸出。SERIES 是另外訓練的序列閘門。兩個「一條序列一組權重」的作法有不同的模型與運算順序。

| 比較 | 全體 | UCR | UCR 的 95% 區間 |
|---|---:|---:|---:|
| P2 − B0 | +.0077 | −.0511 | [−.0907, −.0107] |
| ROUTE − P2 | +.0403 | +.0323 | [+.0075, +.0572] |
| ROUTE − B0 | +.0480 | −.0188 | [−.0540, +.0124] |
| M − B0 † | −.0201 | **+.0347** | [+.0180, +.0521] |
| ROUTE − M | +.0681 | **−.0535** | [−.0889, −.0213] |
| M − SERIES † | −.0346 | **+.0727** | [+.0343, +.1170] |
| ROUTE − SERIES | +.0336 | +.0192 | [−.0090, +.0491] |

† 為本次事後對照。以未四捨五入的點估計計算，ROUTE − SERIES 等於 ROUTE − M 加上 M − SERIES。各區間分別從配對資料重算。UCR 有 32/47 組的 ROUTE 低於 M，AP 也低 .0701。ROUTE 相對 P2 在 UCR 的正差，只能說彌補了部分 P2 對 B0 的損失。M 與 SERIES 的差含共同訓練後的 APP、閘門參數及非線性池化方式，還不能斷言是訓練造成的。

**A3、A6 修到哪裡。** [前向運算](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L50-L78)的路由臂逐欄讀取當下 hidden。SERIES 的前向值來自每個 epoch 起點的整序列快取，反向由當批該序列平均近似。兩者參數量相同，梯度皆能抵達 APP，SERIES 仍有額外的快取延遲和替代梯度。[推論對照](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L169-L205)的 +.00168 測量「先平均特徵才算權重」和「先按視窗算權重才平均」的差，兩者都用訓練完的模型。應修正[日誌](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/STAGE7_LOG.md#L205)對訓練／推論落差的解釋。若要量化訓練快取誤差，須在相同參數下對照快取與重新計算的全序列平均。

**標籤與時間資訊。** [切分檢查](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L123-L165)在外層檢查所有標籤並建立 targets。正類權重只用訓練 ID，[實際 fit](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py#L269-L287)只收到訓練折標籤，scaler 也是訓練折擬合。閘門直接看 token 特徵、同序列平均的投影和六路統計。固定分數的欄 logits 在加權時使用。沒有發現測試折真值、事件數或資料集名稱作為閘門特徵。模型仍有訓練標籤監督，且序列內排名、脈絡會看完整序列，所支持的是離線偵測。零事件移除及分層有用到標籤，不能推論全正常設備的誤報。建議把外層 targets 也延後到各折訓練子集才計算，並在已固定的評估名單上做換標籤不變性測試。

## 三、來源分組需要先查

以下均為事後診斷，只更動已固定預測的聚合與計分。沒有以這些結果替換預登記判定。

1. [來源組](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage4/data_manifests/groups_v1.csv)與 [OOF](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase1_formal/s7_a4_oof.csv) 的 586 個 ID 及組雜湊折號完全吻合。同一 raw SHA 沒有跨組。UCR 和 TSB-SINGLE 有 69 對 raw SHA 相同，五個比較方法的 VUS-PR 逐對一致。只去掉 TSB 側的這 69 筆，ROUTE − P2 為 +.0400 [+.0252, +.0559]。
2. OPPORTUNITY 的 27 條分到 27 組，其中 22 條形成五批跨折的相同摘要。摘要包括長度、train_end、首事件位置、事件數、異常點數和事件長度統計。例子是 9 條長 9,057 的序列，首事件位置 908、長度 1,142，落在四折。Exathlon 和 SMD 亦有可疑摘要重複。相同摘要可源自同一設備的不同通道或標註規則，單憑這點不能認定同源。應查錄製 ID、受試者、工作階段和原始通道。
3. OPPORTUNITY 有一條與其他家族共組，所以移除 27 條剩 260 組，整組移除剩 259 組。下表合併摘要時保留所有原分組連結。若確認同源跨折，修復方式須重新分組並重跑依賴的選擇和訓練。只改 bootstrap 不會消除已學到的共源訊息。

| 計分方式 | 條／組 | ROUTE − P2 | ROUTE − B0 |
|---|---:|---:|---:|
| 原計分 | 586／286 | +.0403 [+.0257, +.0561] | +.0480 [+.0222, +.0751] |
| 按原 A4 去掉 OPPORTUNITY | 559／260 | +.0304 [+.0175, +.0446] | +.0166 [−.0056, +.0374] |
| 移除所有含 OPPORTUNITY 的來源組 | 548／259 | +.0305 [+.0175, +.0445] | +.0166 [−.0046, +.0374] |
| 只把 OPPORTUNITY 按八類摘要合併 | 586／267 | +.0315 [+.0181, +.0456] | +.0229 [−.0001, +.0445] |
| 只把 OPPORTUNITY 當作一個來源 | 586／260 | +.0308 [+.0177, +.0449] | +.0175 [−.0043, +.0387] |

**兩邊都是單事件，路由效果仍反向。** TSB-SINGLE 去掉所有與 UCR 或 OPPORTUNITY 共組的來源後，剩 71 條／70 組，ROUTE − M 為 +.0475 [+.0146, +.0834]。UCR 去掉所有含 OPPORTUNITY 的組後是 −.0546 [−.0913, −.0219]。另在事後選出的 61–240 點事件長度帶，兩者分別為 +.1080 和 −.0814。這只能提示來源異質性，無法識別原因。不可依真實事件長度、事件數或資料庫名稱選權重。

## 四、P2 平行影子是否等價

**可接受為同一個計分程序。現有紀錄不足以宣稱正式資料逐位元雙跑驗證。**

- [影子還原](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_shadow.py#L47-L123)依 SHA 和折別還原外折分數、基準、gate 及種子資料。[平行包裝](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/s7_parallel_metrics.py#L54-L108)把每條序列送回原本的序列版函式，收集時恢復原順序，組平均和 bootstrap 在主行程做。合成測試含 JSON 及 CSV 位元組核對。
- [正式監看器](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_shadow_watch.py#L88-L116)走 [resume](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_shadow_resume.py#L15-L66)，原 supervisor 仍負責訓練和資源限制。收據中五折 × 三模式 × 三種子的 45 組訓練 ID、測試 ID 和 scaler fit ID 全部吻合。全池三個 P2 種子均為 CUDA。正式結果未採用舊 CPU 範例分支。
- 2,930 列 CSV 的 VUS-PR 和 AP 均與 P2 JSON 一致。P1、B0 對 Phase 1 逐序列最大差為 1.11×10⁻¹⁶。跨 P2、P3、P4 重複出現的方法，逐序列兩個指標完全一致。P3、P4 開跑前的 20 條檢查亦走已安裝的平行函式，支持輸入一致，不能當作獨立序列版。後續若需更強證據，可離線抽取預先固定的不同長度及各折個案，以原 serial 函式對同一輸入逐方法比對，保存輸入雜湊與最大誤差。
- P2 缺 P5 EGR 的 novelty8，不能把歷史 P5 效應直接搬過來。P2、P3 未走數值重試包裝，日誌未記錄實際失敗。P4 有重試分支。此次未取得正式逐點檔與全部模型，不能獨立證實逐欄運算、原始輸入位元組或每份 checkpoint 完全一致。

## 五、對候選交換與漏報調查的含義

[候選政策](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/s7_p1.py#L1536-L1585)以 240 點視窗、60 點步長取點分數平均，按分數排序，同分先取較早視窗。起點相距小於 120 點則抑制。名義 K 為完整視窗數的 1% 向上取整、至少一個。任一窗碰到事件即算命中。全體組等權召回由 B0 的 62.64% 到 ROUTE 的 65.79%，配對差 +3.16 個百分點，描述性區間 [+0.10, +6.24]。去 OPPORTUNITY 後只剩 +1.72 [−1.17, +4.62]。這沒有控制正常時間的誤報或總覆蓋時長。

每條只有一個事件時，該條召回必為 0 或 1，因此能由逐序列結果確定是否命中同一事件。UCR 243 條及 TSB-SINGLE 161 條去除 TSB 側 69 筆重複訊號後，共 335 條、132 組。以下為事件數，非組等權增益。

| 比較範圍 | ROUTE 漏報 | B0 能命中 | B0 或 SERIES 能命中 | 八個替代方法任一能命中 | 九個都漏 |
|---|---:|---:|---:|---:|---:|
| UCR | 68 | 14 | 16 | 19 | 49 |
| 去重單事件全體（含 UCR） | 78 | 18 | 21 | 26 | 52 |

替代方法為 B0、P1、P2、APP、gate-only、P3-RANK、P3-PATH、P4-SERIES。MEAN 和 LEN 缺相同候選政策的逐序列結果，不在此表。26 是事後知道答案才可取到的聯集上限，占 19 組，不能當成無標籤交換的預期收益。全部改用 B0 可拿回 18 件，也會丟掉 ROUTE 命中的 24 件。多事件序列缺少事件 ID 級命中表，不做同一事件的推論。

**下一次重播可分三步進行。**

1. 先無標籤輸出每種方法的候選位置、分數、序列內百分位、NMS 前後名次、跨窗一致性與覆蓋聯集，封存後才能對標籤。維持 K 不變，先跑 #111 已固定的交換規則。按新增、流失、正常告警、總時長分開評分。
2. 對 26 件查既有候選能否在同預算下被保留。另對 52 件查同一批方法的 2K、5K 名次與 NMS 前結果。擴池僅診斷提名能力，回到 K 後才能評實用性。若擴池前有、抑制後消失，優先處理重複抑制。若根本沒有候選進入擴池，再評估新證據路徑。這 52 件不代表所有點分數都缺訊號。
3. 對多事件資料另存每個事件的命中位元與正常告警數。前兩批「26／52」只做錯誤分析，不能成為實際路由條件。等 PT 正式輸出後，以同一套凍結政策核對它是否已經補到相同事件。

## 六、下一輪研究設計

### 先排除局部權重錯位

在固定 OOF checkpoint 上以同一個 seed、視窗、專家輸出及拼接，執行三個推論版本。原 ROUTE、同模型平均 M，以及把整個視窗的 15×7 權重矩陣沿視窗軸循環平移。平移量和種子事先固定，避開重疊鄰窗，序列過短的處理也先寫定。保留每窗內的欄位置、權重分布和跨專家關係，打亂它對應的訊號時間。比較原版與平移版，另用 M 量化失去整體變異的影響。邊界效應和長期自相關仍會影響解釋。

- 原版穩定勝過平移版及 M，才有較強證據支持局部對應。若平移仍接近原版，應先解釋權重分布、位置和拼接的作用。
- [A4 第 3 項](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/PREREG_S7_P4.md#L88-L94)缺逐欄權重的序列內變異。[輸出端](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_model.py#L377-L389)已壓成序列平均。每一折、序列、種子與專家只需記錄權重個數、總和、平方和及各窗平均的平方和，即可拆成視窗間、窗內變異。先按種子算變異，再按組彙整。全流程可離線重播，不必更改現有訓練。
- 若 UCR 反向仍在，可另立假說，讓重疊視窗在同一時間位置的權重一致程度決定局部權重向序列平均收縮的幅度。需要對照固定收縮係數與只看長度的規則。這屬新方法，須在開發集定案且獨立確認，不得把 M 事後指定給 UCR。

### 多重比較與 EDB

P2 一個主要對比，P3 兩臂使用 Holm，P4 另列一臂，PT 和 A5 另列。既有揭露可支持探索性報告。它們重複使用同一批 DEV，分開登記沒有提供整個計畫的家族錯誤率控制。應列出每個問題在設計時已見哪些結果、主要對比、次要對比、啟動條件與實際執行數。P4 看過 Phase 1，M 的重播受主效果觸發。A5 要同時達到對 Vote 及 local 的門檻才能作原定聯合主張。OE 另判。區間跨零時寫「未證實優越」，等效需另定界值及檢定。

依 [EDB A8／A9](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/PREREG_S7_EDB.md#L407-L425)，P4 已過 (a) 與 (b)。(c) 相對 B0 的 UCR 點估計 −.01883 符合 ≥−.02，但下界 −.05395 未過嚴格的 >−.05。(d) INCART 要求全池三種子、同批合格記錄、病人等權，P4 − P2 ≥−.020。狀態為 NOT_MET_UNAVAILABLE，未測，無法視為通過。(c) 已足以攔下，所以沒有必要為此次選擇補做 (d)。不更換門檻、不改順序、不解封。

### 真正的新資料怎麼選

首選是合作方在模型凍結後提供的新設備或新受試者連續記錄，來源須與前面各階段互斥。新時間段若來自同一設備，只能回答時間轉移。要驗證 UCR 型單事件弱點，應另收跨來源、單一自然事件、長正常背景的資料，並另留完整正常記錄。要求保管方保留所有候選的來源和排除紀錄。

| 候選 | 目前支持的用途 | 才能進入正式確認的條件 |
|---|---|---|
| [Petrobras 3W 結構](https://github.com/petrobras/3W/blob/main/3W_DATASET_STRUCTURE.md)與[變數定義](https://github.com/petrobras/3W/blob/main/dataset/dataset.ini) | 優先做新來源資格稽核。專案預設分支關鍵字查詢未見明確使用證據，未獲未曝光認證 | 只用真實井，排除模擬及手繪案例。核實跨檔井 ID、場域與時間重疊。先指定一個物理通道，例如 P-PDG，固定缺值及暫態標註規則。隔離 class、state、目錄名和檔名。若事件對齊裁切洩露位置，僅能做事件片段測試 |
| [CARE to Compare](https://zenodo.org/records/14854959) | 第二順位的能源領域壓力測試，先前已做文件偵察 | [既有稽核](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage5/agents/S5_DATA/S5_EXTERNAL_V2_SCOUT.md#L52-L74)指出 36 部風機只來自 3 個風場，須核對來源重疊、跨場同一物理量及故障前區間定義。不能把檔案數視為設備數 |
| SKAB、ESA-ADB、INCART 或再切 DEV | 敏感度與機制診斷 | 既有稽核有曝光或獨立單位限制。不能透過重切取得新的外部確認身分 |

**建議另立一次性確認方案，與 EDB 分開。** 先凍結原三種子模型與前處理、裝置分組、排除、失敗及缺值規則。按保管方確認的獨立單位估算檢定力，樣本數不足則標示可行性測試。用來源等權配對差，按資料來源分層重抽。第一關重現 ROUTE − P2，第二關檢驗 ROUTE − B0，若要主張方法優於簡單選擇，第三關對預先固定的 LEN、OE 做 Holm 比較。先寫定最小有意義的改善與單事件退化上限，不在解盲後調整。把正常告警量、候選覆蓋時間與延遲列成獨立終點。若連續記錄無法取得，勿把事件片段的結果外推為長時間正常誤報率。

## 七、重算範圍

配套壓縮包提供獨立程式、固定 Git blob 雜湊、1,050 筆比較及各種分組、單事件診斷結果。資料來源包括 [P2](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase2_formal/s7_p2_oof_evaluation.json)、[P3](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase3_formal/s7_p3_oof_evaluation.json)、[P4](https://github.com/kuo1234/time-series-research-discovery/blob/55bf91a0f51e7bb31734c19dbf98648dfcf9f098/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/phase4_formal/s7_p4_oof_evaluation.json)。所有延伸分層、條件式候選聯集及額外 p 值均只供探索，無額外多重校正。應以首節的正式比較作原判定依據。
