# P0.6 結果：原模型凍結跨生成機制 transfer

2026-10-25。**TRANSFER_FAIL/REFRAME**。USEFUL_INCREMENT=true，但POINT_RETENTION、ALL_CONTROL_SAFETY、NORMAL_POINT_SAFETY均未通過。保留區段整合增量，不能將其當成方法驗收或完整安全。

## 執行與範圍

依[封存協定](P06_PROTOCOL.md)，協定4ee9e2e、實作與測試5c04e04已push並核對remote ref後才執行。原P0.5四個head使用同一份pickle，模型SHA256 **68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483**。沒有fit/retrain、Logistic訓練、bank更新或超參數搜尋。

12個固定episode、6類異常＋4個normal control、9方法，共**1,080組逐序列分數**。每組896有效點；reference2048、scale-cal1024、alarm-cal1024、test1024；四串流獨立phase／innovation。事件起點、長度、強度與period／noise／dwell／AR／振幅變動，參數／事件／串流SHA均保存。原head只用原7特徵，無regime ID或counterfactual特徵。

一次CPU執行 **125.38秒**，自動600秒hard cap、4 threads，status=COMPLETED。Prepare-only先通過12episode獨立串流／phase、模型hash、位置與896-point對齊檢查；沒有做推論。沒有GPU、真實benchmark、重跑或新資料救分。新協定把scale與alarm calibration分開，因此跨輪變化同時包含生成器與校準流程差異，不是單一原因的因果消融。

## 第二輪審查補充：訓練家族不平衡（僅來源核對）

P0.5的16個train seeds依六家族輪流選一類；point/level/inversion/frequency/repeated/omission序列數為3/3/3/3/2/2。各家族正標記點分別為 **3、144、144、192、144、64**，合計691；point僅占3/691≈0.434%。Binary balanced sample weights只平衡正負點，不平衡家族。這是原source與封存train_positive_rows的核對，沒有重新訓練或新實驗。

因此point退步同時可能涉及稀少spike監督、P0.6尖峰／背景與calibration難度改變，以及條件特徵／融合的泛化問題。不能由本輪結果直接推論時頻融合本質破壞尖峰。下一步只提出[P07_DESIGN_DECISION.md](P07_DESIGN_DECISION.md)，不新增計算或覆寫本結果／Stage B停止條件。

## 主要point AP（每家族12 episode平均）

| 家族 | full frozen head | continuous max | local+global frozen head | raw local |
|---|---:|---:|---:|---:|
| point | .03161 | .08582 | .01070 | .19962 |
| level | .49647 | .52143 | .44199 | .10081 |
| inversion | .62414 | .39593 | .41607 | .12069 |
| frequency | .70539 | .47375 | .51069 | .13670 |
| repeated | .45072 | .38302 | .38900 | .14364 |
| omission | .71913 | .54625 | .52751 | .05383 |
| **五類interval macro** | **.59917** | **.46407** | **.45705** | — |

Full vs continuous max interval macro **+.13510**，paired-episode bootstrap 95% CI **[+.05544,+.21807]**。Full vs相同P0.5監督資料的local+global head **+.14212**，CI **[+.08630,+.20313]**。統計單位為12個episode，先平均其五個interval家族，不以相關點獨立重抽。Level仍低於簡單max；repeated這輪高於max，也不能覆蓋之前P0.5的退步。

Point AP full比raw local低 **.16801**；原P0.5的AP=1.0天花板沒有保留。此次spike按noise sigma而非固定原始幅度5注入，且背景機制改變；不能把全部退步歸因於異常位置隨機化。

## 固定normal-alarm budget的品質

Alpha=.01，以獨立normal alarm-calibration的99th quantile（higher）為門檻，嚴格score>threshold。這是校準資料上的預算目標，不代表test FPR理論保證。表中precision為**逐點TP/(TP+FP)**；event recall是每個真實事件有任一alarm覆蓋即命中一次。額外的一對一alarm-event precision另存在metrics，不能和coverage recall混成event F1。Top1%為固定點預算的事件命中率，不是point adjustment。

| 家族 | event recall | point precision | 正常點FPR | top1% event hit |
|---|---:|---:|---:|---:|
| point | .2500 | .0127 | .0197 | .0000 |
| level | .9167 | .5004 | .0296 | .9167 |
| inversion | 1.0000 | .5090 | .0583 | .9167 |
| frequency | 1.0000 | .5900 | .0417 | 1.0000 |
| repeated | .6667 | .4368 | .0466 | .5278 |
| omission | 1.0000 | .6588 | .0307 | 1.0000 |

四個無異常control的alarm fraction：clean **.01739**、regime **.03823**、reference未見振幅 **.32971**、drift **.48977**。各自檢查<=.03，沒有用平均替代。Regime、reference未見振幅、drift均失敗。所有含異常家族的正常點FPR也各自檢查<=.03，其中inversion/frequency/repeated/omission未達成。定位距離（事件至最近alarm點，無alarm為null）逐事件記錄在metrics；這是離線定位，不是causal detection delay。

| 封存gate | 結果 |
|---|---|
| USEFUL_INCREMENT（vs max>=.03且vs local+global>=.02） | TRUE |
| POINT_RETENTION（spike AP比local下降<=.02） | FALSE |
| ALL_CONTROL_SAFETY（四control各自<=.03） | FALSE |
| NORMAL_POINT_SAFETY（六異常家族正常點各自<=.03） | FALSE |
| EVENT_UTILITY（五interval家族event recall各自>=.50） | TRUE |

最終 **TRANSFER_FAIL/REFRAME**，不將區段收益判成沒有，但也不能拿它蓋過尖峰與誤報失敗。

## Flank污染與matched oracle診斷

每個formal中心的三尺度flank／center overlap已逐家族保存，標籤僅在formal分數生成後用於描述；context排除中心不等於flank正常。

六個異常家族×12episode×32固定中心，**2,304對** observed/normal-counterfactual flanks。中心原始值與descriptor保持完全相同，使用同一bank及scale calibration，僅context檢索對象改變。471對有flank異常重疊；這些pair的平均scale-cal tail由observed **.31285**變成counterfactual **.36635**。這是事後label-aware的描述性診斷；tail變大只表示該數值評分相對校準更不極端，不等於偵測效能改善。沒有將oracle修補餵給full head，也沒有把它作為正式方法或gate。

原正常controls不是這個paired repair的對象，避免把不同正常實現或正常漂移替換成另一段背景、錯當成「清乾淨的context」。完整pair與overlap資料見oracle_context_diagnostic.json及metrics.json。

## 審查項目與下一步

- P0-A：新生成機制及完全frozen transfer已完成，結果先報出。
- P0-B：保留原四個同監督head，觀察到區段同資訊增量；**新Logistic及pairing訓練尚未做**。依封存條件，transfer整體失敗後不啟動Stage B，也不以重訓取代本輪結果。
- P0-C：已補固定預算的AP／event recall／point precision／normal-point FPR／定位；安全與point-retention失敗原樣保留。
- P1-D：已統計context overlap並作center不變的matched oracle診斷；尚不是deployable的抗污染機制。
- P1-E：原件驗證／空目錄runner／split calibration／source與output hash已提供；原始model/scores仍需可信本機原件，不宣稱checkout附齊全部原始artifacts。沒有conformal理論保證。

**本階段停在結果交付。** 不重訓、不調閾值、不擴資料；若owner決定針對point localization或reference-support另開機制提案，需先封存新假設、對照與成本。這不是把研究主線改成失敗分析論文，也不是宣稱其他整合方法無效。

[審查修正對照](REVIEW_RESPONSE.md)／[完整metrics與逐episode結果](simulation_results/p06_transfer/metrics.json)／[執行收據](simulation_results/p06_transfer/execution.json)／[原件與逐NPZ hash](simulation_results/p06_transfer/scores_manifest.json)。獨立重算紀錄會附同目錄independent_verification.json。
