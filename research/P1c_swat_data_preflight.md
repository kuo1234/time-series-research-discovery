# P1c：固定 Kaggle SWaT 檔案的完整 data-only preflight

依 [owner review 5628389916](https://github.com/kuo1234/time-series-research-discovery/pull/14#pullrequestreview-5628389916)，於2026-10-23對既有 `yeeeaten/swat-a1` v1兩個指定XLSX執行CPU資料檢查；無重新下載、模型／GPU／訓練／paid API。舊P0/P1/P1b gate及PR #11歷史不變。

## 執行前規則與順序

版本化規則在 [protocol.json](../experiments/swat_p1c/protocol.json)，實作在 [swat_stream.py](../tools/swat_stream.py) / [swat_p1c.py](../tools/swat_p1c.py)。先重驗兩個raw SHA-256再解析；只接受唯一visible worksheet與其relationship映射、固定53欄tag順序，header外圍空白可剝除。支援有明確規則的日期字串、ISO datetime及1900/1904 Excel serial，其他格式／缺失timestamp即停止。source-clock採秒座標作時間差，不宣稱來源時區已知。每列保留原次序與 `Excel row = raw index + 3` 映射，缺少內部Excel row不得壓縮或猜補。

共享字串XML上限64MiB、600000項、估計Python cache上限256MiB；worksheet採iterparse逐列清除，51欄numeric、timestamp及未解析label refs寫入ignored memmap，不將~GB XML或全部cell物件載入RAM。只對Normal解析label token；Attack在prepare階段的label cells僅保存shared-string reference，不解析成事件。共享字串dictionary本身會解碼字串，不等於已做逐列Attack標籤對齊。

Normal_v1固定80/20 fit/cal、FIT101/LIT101、R32/Q20、W224/S56、q01/q99+tanh。近重複|r|≥.995、非finite pair、無效quantile寬度等不重選pair。duplicate/backwards timestamps阻擋、不排序去重；gap拆段，窗口不得跨gap/split/block。cal saturation>5%或attack>20%觸發representation STOP。物理flow/level名稱沿用已登記提案，原件未附unit dictionary時精確units保持 `NOT_VERIFIED`，不據此作質量守恆或純關係因果宣稱。Actuator/categorical tags只保留獨立分類／資料稽核，不混入pair測量值或tanh臂。

prepare將Normal scaler/reference與完整Attack timestamp horizon的四個等時區塊、各24個均勻窗口、完整評估規則、source/code/protocol/scratch hashes封存到manifest。**先commit封存，再執行一次audit解析Attack label值。** audit前重驗manifest/code/protocol、parse-summary、scratch及raw bytes，marker用exclusive create；任何變更或重試均遭拒。Label只允許strip外圍空白與casefold後的normal/attack，不事後修internal whitespace。未知tokens保留並阻擋，不暗中猜異常。

每半段需≥3 distinct sampled-eligible events與至少一個zero-overlap normal窗口；事件IoU用完整原事件不截短。覆蓋不足只報inconclusive，不增加96窗或移到攻擊附近。數值與視覺detector均不執行，沒有AP/F1/推論latency數字。資源上限2GiB peak process working set／new scratch disk、30分鐘累積CLI execution、零network／模型呼叫、零diagnostic signal圖；watchdog每100ms查memory/time、每1秒查disk，屬偵測後停止而非OS硬性限制。

## 結果

待固定流程完成後填寫；不得依結果修改上方protocol。
