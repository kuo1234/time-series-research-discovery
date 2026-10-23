# P1c：固定 Kaggle SWaT 檔案的完整 data-only preflight

依 [owner review 5628389916](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5628389916)，於2026-10-23對既有 `yeeeaten/swat-a1` v1兩個指定XLSX執行CPU資料檢查；無重新下載、模型／GPU／訓練／paid API。舊P0/P1/P1b gate及PR #11歷史不變。

## 執行前規則與順序

版本化規則在 [protocol.json](../experiments/swat_p1c/protocol.json)，實作在 [swat_stream.py](../tools/swat_stream.py) / [swat_p1c.py](../tools/swat_p1c.py)。先重驗兩個raw SHA-256再解析；只接受唯一visible worksheet與其relationship映射、固定53欄tag順序，header外圍空白可剝除。支援有明確規則的日期字串、ISO datetime及1900/1904 Excel serial，其他格式／缺失timestamp即停止。source-clock採秒座標作時間差，不宣稱來源時區已知。每列保留原次序與 `Excel row = raw index + 3` 映射，缺少內部Excel row不得壓縮或猜補。

共享字串XML上限64MiB、600000項、估計Python cache上限256MiB；worksheet採iterparse逐列清除，51欄numeric、timestamp及未解析label refs寫入ignored memmap，不將~GB XML或全部cell物件載入RAM。只對Normal解析label token；Attack在prepare階段的label cells僅保存shared-string reference，不解析成事件。共享字串dictionary本身會解碼字串，不等於已做逐列Attack標籤對齊。

Normal_v1固定80/20 fit/cal、FIT101/LIT101、R32/Q20、W224/S56、q01/q99+tanh。近重複|r|≥.995、非finite pair、無效quantile寬度等不重選pair。duplicate/backwards timestamps阻擋、不排序去重；gap拆段，窗口不得跨gap/split/block。cal saturation>5%或attack>20%觸發representation STOP。物理flow/level名稱沿用已登記提案，原件未附unit dictionary時精確units保持 `NOT_VERIFIED`，不據此作質量守恆或純關係因果宣稱。Actuator/categorical tags只保留獨立分類／資料稽核，不混入pair測量值或tanh臂。

prepare將Normal scaler/reference與完整Attack timestamp horizon的四個等時區塊、各24個均勻窗口、完整評估規則、source/code/protocol/scratch hashes封存到manifest。**先commit封存，再執行一次audit解析Attack label值。** audit前重驗manifest/code/protocol、parse-summary、scratch及raw bytes，marker用exclusive create；任何變更或重試均遭拒。Label只允許strip外圍空白與casefold後的normal/attack，不事後修internal whitespace。未知tokens保留並阻擋，不暗中猜異常。

每半段需≥3 distinct sampled-eligible events與至少一個zero-overlap normal窗口；事件IoU用完整原事件不截短。覆蓋不足只報inconclusive，不增加96窗或移到攻擊附近。數值與視覺detector均不執行，沒有AP/F1/推論latency數字。資源上限2GiB peak process working set／new scratch disk、30分鐘累積CLI execution、零network／模型呼叫、零diagnostic signal圖；watchdog每100ms查memory/time、每1秒查disk，屬偵測後停止而非OS硬性限制。

## 結果

**唯一 terminal status：`P1C_DATA_PREFLIGHT_BLOCKED`**。prepare與audit均正常結束（exit0是工程執行狀態，不代表gate PASS）。Attack_v0有37筆 `A ttack` token，不能通過凍結的strip/casefold-only標籤規則；本次不修字、不猜標籤、不重跑audit，事件數／區間／duration／eligible coverage保持 `NOT_OBSERVABLE_INVALID_LABEL_TOKENS`。

### 資料完整性與標籤

| 檢查 | 實際結果 |
|---|---|
| raw integrity | 兩檔逐一在解析前重驗SHA，且label audit前再次重驗；與先前Kaggle ledger相同，非官方等價認證 |
| Normal_v1 | **495,000**實際data rows，Excel row3..495002；2015-12-22 16:30:00 → 2015-12-28 09:59:59（source wall clock，時區未提供） |
| Attack_v0 | **449,919**實際data rows，Excel row3..449921；2015-12-28 10:00:00 → 2016-01-02 14:59:59。實際timestamp跨度大於官方概述「4天」，不裁成4個24h來對齊敘述 |
| schema | 各53欄：Timestamp、同次序51 process tags、Normal/Attack；25 measurement /26 actuator，後者按tag類型獨立稽核，不作連續pair測量 |
| finite/missing | 所有51欄兩檔均finite；missing=0、inf=0。constant tags逐一保存在parse JSON，Normal有11、Attack有7；常數actuator不當作parser錯誤 |
| Normal label counts | 495,000筆Normal、0筆Attack；未濾掉正常模式切換或挑reference |
| Attack exact tokens | `Normal`:395,298；`Attack`:54,584；**`A ttack`:37**。這只是原token計數，未將37筆補入任一類；有效二元標籤比例／事件數未認證 |
| timestamp | 兩檔duplicates=0、backwards=0。Normal步距全1s；Attack一處82s跳躍（缺81秒），raw index `[0,298837)` / `[298837,449919)`分段，未插值或補label |
| scenario list | 本地未提供獨立attack-list／units字典，不能把原件tag推成attack affected-channel GT；與41 launched attacks的event-count一致性 `NOT_OBSERVABLE` |

gap與日期序列是資料事實；不為符合「4天／41次」而改時間、刪列或強制事件分段。由於token契約失敗，不報認證的正／負事件數、duration、general-attack recall或每半≥3事件通過。這是label schema阻擋，**不是模型或關係異常陰性成績**。

### Normal-only設定與表示

fit/cal=`[0,396000)` / `[396000,495000)`，R32/Q20。Pair仍FIT101/LIT101（raw process index0/1），fit Pearson r=`-0.6397913718`，沒有近重複或normal-side無效設定。FIT101 q01/q99=`0 / 2.668545`，LIT101=`291.6873 / 814.22`；c=`[1.3342725,552.95365]`，h=`[1.3342725,261.26635]`。

| 表示稽核 | FIT101 | LIT101 |
|---|---:|---:|
| normal fit/cal `abs(tanh(z))>.99` | 0% / 0% | 0% / 0% |
| Attack超fit q01/q99 | 1.1475% | 2.3784% |
| Attack `abs(z)>2` / `>4` | 0% / 0% | 0% / 0% |
| Attack saturation `abs(y)>.99` | 0% | 0% |
| Attack原始distinct values | 2,788 | 9,843 |
| Attack 112px可用垂直bins | 87 | 100 |
| Attack 224px可用垂直bins | 173 | 199 |
| 相鄰raw值不同但112px位置相同占全部相鄰pairs | 37.4666% | 86.8694% |

上述0%飽和不代表lossless。derivative最小值、median、全部split overflow與pixel collisions在manifest及 [representation_summary.json](../experiments/swat_p1c/representation_summary.json)。112px雙列會大量量化小變化；224px獨立圖仍會量化。這是待未來matched controls測量的表示代價，不是CLIP已可／不可辨識關係。精確physical units未獨立證明，不作跨unit距離或守恆量解釋。

### 預先選窗與覆蓋限制

完整連續grid：Normal8,836窗、Attack8,027窗。四個等時間block各自不跨block／gap的grid為`[2005,2005,2000,2005]`（總8,015；與8,027是淨差12窗，因各block重起stride，起點集合也改變，不能說只是全局grid刪了12窗），各均勻選24，共96窗，全部在Attack標籤解碼前封存。sampling支持域聯集21,504點，**95.2205%**原始Attack data rows不在這96窗支持域內。

標籤有效性失敗後，不另挑事件、加窗或擴大期間。sampled/full事件coverage、sampled normal/positive/ambiguous window數與normal affected-time分母都保持未知；不能以物理支持域覆蓋率代替事件coverage。幾何上的96窗／21,504點僅是待評估集合，不能稱可靠的全序列benchmark或held-out效果證明。

## 封存、驗證與成本

- GT前commit：`2806985`；frozen manifest SHA-256：`14feb3478ee6c3327725a8b1c75c1e3e803a669b5d5b1969ffea6b1899be39fc`。 [prelabel_seal.json](../experiments/swat_p1c/prelabel_seal.json)另將renderer mapping、protocol及manifest的精確bytes綁定，於第一次audit前讀回核對。
- prepare:175.004s；單次audit:2.264s；獨立label-free representation summary:1.088s。三階段合計**178.356s**；監控peak working set **372,883,456 bytes（355.61MiB）**，new disk peak **397,068,482 bytes（378.67MiB）**。原始235.16MiB檔案是既有inputs，沒有新network bytes。上限全未觸及；輪詢監控仍不保證無法觀測的瞬間硬性上限。
- CPU parser／protocol／tamper／date／grid測試共**12項通過**。涵蓋SHA先於ZIP解析、shared-string date/numeric、Excel1900/1904與explicit datetime、sparse missing值、unknown token拒絕、label-blind refs、gap不跨窗、完整event不截短、summary/raw tamper拒絕、audit marker拒絕重試。
- 獨立review的hash綁定、assert可被optimize停用與one-shot競爭問題均於實際prepare前修正。解碼Attack後未修改已封存的parser/audit code、protocol、scaler、grid或label規則，沒有重跑；新增的label-free summary只重讀已封存numeric memmap與配置，不解析label、不提升gate。
- memmap及其parse-summary原件留ignored scratch；Git只保存aggregate稽核、manifest／reference與窗口index、錯誤原因與資源帳，不含XLSX、numeric samples或signal圖。0圖／0 CLIP/ViT/VLM／0 GPU／0 training／0 paid API。

重現入口是 `./tools/run_swat_p1c.ps1 -Phase prepare` 然後（封存確認後）`-Phase audit`；既有scratch／audit marker不得覆寫。可另用`-Phase summary`做一次label-free表示摘要。新執行需另建新的run設計，而非刪掉失敗原件重來。

**停止位置：** 本輪資料gate已完成並受阻。若owner要繼續，下一件應是對37筆非標準token提出來源可追溯的明確label契約，再審查新protocol；不能直接把內部空白當作可忽略或啟動CLIP。來源採用決定不等於官方binary parity，Kaggle/iTrust等價與再散布資格仍 `UNVERIFIED`。PR #14保持Draft，PR #11及Issue #9歷史未改。
