# 人工模擬結果與設計決策

2026-10-25。**SIMULATION_REFRAME**。固定的「局部＋三尺度conditional tail聯集」未通過整合判準。這是方案篩選結果；本研究交付仍以提出有效新方法為目標，不改成失敗分析論文。

## 執行

- 12個固定seed、六類異常、四個正常control，另含reference污染／配對破壞的同尺度消融；共1,920筆衍生紀錄。
- 原版本達605秒（原600秒上限超過5秒）停止，無完整rows，記COST_CAP_INCOMPLETE，沒有效能判定。
- 純memoization修補後，獨立審查確認3尺度×4方法的原始score、cache hit與calibration p值均完全相等。修補版完整執行172.26秒（外層wall約180秒），自動timeout600秒；主執行合計約785秒。保留先前manifest-only中止與605秒成本。
- source SHA：2a21335476af54997d22f4ab93e70cf89535a14333c116fbd78fdbf5f1c00a51。協定、程式、測試與最終config可追溯，沒有GPU、模型下載、真實資料讀取或結果後調參重跑。

## 六類異常的point AP（12-seed平均）

| 家族 | local | global3NN | conditional時頻 | conditional時間only | random32 | local＋conditional聯集 | test-rank max |
|---|---:|---:|---:|---:|---:|---:|---:|
| 尖峰 | .6412 | .0133 | .0123 | .0190 | .0140 | .0121 | .3333 |
| level48 | .1443 | .3891 | .3838 | .2901 | .4058 | .3804 | .7723 |
| inversion48 | .1241 | .3891 | .3564 | .2635 | .3871 | .3532 | .3096 |
| frequency64 | .0943 | .5834 | .5560 | .4459 | .4101 | .5503 | .5871 |
| repeated3×24 | .1026 | .2581 | .2530 | .2291 | .2668 | .2518 | .5629 |
| periodic suppression32 | .0357 | .3489 | .3738 | .2597 | .3083 | .3651 | .3365 |

這些不是六個實際benchmark、也不是原論文方法的重現。test-rank max使用整段test分數的排名，是離線transductive對照；它在部分家族的收益不代表可串流或有有效誤報保證。所有arm的AP均來自相應經驗tail分數，有限calibration造成的ties也是結果的一部分。

## 固定判準

| 判準 | 結果 | 判定 |
|---|---|---|
| 至少兩個區段家族比local AP增加>=.05 | 五類都增加，+.149至+.456 | PASS |
| 尖峰AP下降不超過.02 | .6412→.0121，差−.6291 | FAIL |
| 四control平均alarm fraction<=.03 | 約.4482 | FAIL |
| conditional比random區段macro AP增加>=.02 | +.0290 | PASS |
| conditional比global區段macro AP增加>=.02 | −.0091 | FAIL |

最終SIMULATION_REFRAME符合固定規則。不能用五類區段增加蓋過尖峰與誤報失敗，也不能把conditional-vs-random的收益當成勝過global的證據。

## 正常control的alarm fraction

在獨立normal calibration alpha=.01下：

| control | local | conditional | 主聯集 |
|---|---:|---:|---:|
| clean | .0090 | .0248 | .0277 |
| 正常狀態切換的獨立實現 | .0104 | .0273 | .0306 |
| 未見正常振幅 | .3025 | .8326 | .8391 |
| 正常緩慢漂移 | .0090 | .8952 | .8955 |

clean與regime是同一正常過程的獨立實現，並非兩種完全不同的正常機制；依預先固定規則同樣進入四control平均。未見正常狀態缺少reference支持，calibration無法單靠變換分數消除分布改變。reference未知狀態究竟正常或異常也需要額外行為規則／資料，不能由此宣稱可無條件自動區分。

## 其他消融

- 時頻conditional在五個區段家族皆優於time-only代理，屬支持保留頻域訊號的人工證據；不是TFAD或CATCH的重現，更不是所有FFT表示都有效。
- conditional未勝global，故後續架構不能強制以context選參考為唯一主線。
- 污染並非一律同方向：例如frequency在w65，AP從.4662降至.0589；level在w1反而從.8358升至.8957。所有變化保留，不能以幾個改善例子宣稱抗污染。5%點污染會影響更多寬窗，不能解讀成僅5%bank descriptor污染。
- matched shuffle消融與逐seed／事件命中／recall/FPR見[rows.csv](simulation_results/final_cached/rows.csv)，不另挑最有利尺度當新主結果。

## 對設計的直接影響

1. 保留局部與區段的不同表示；目前的最大尾分數融合未保留尖峰定位，不能直接部署或提升到真實資料成功候選。
2. 後續設計改成完整解析度的point decoder與segment evidence head：區段證據以特徵進入判別，不把一個高區段分數直接廣播到所有點。這是新提案，尚未訓練／模擬驗證，不將本輪結果當作它的成功證據。
3. global reference與conditional reference以相同bank作競爭對照。conditional只有在新資料顯示獨立收益後才納入最終方法。
4. calibration與ranking分開設計；保留連續point logit作排序，獨立normal calibration作alarm。這是為下一版定義不同輸出用途，不會回頭重算或改判本輪AP。
5. 漂移版需要固定的reference更新／支持度處理，與SAND比較；若採unknown/abstain，必須同報coverage與被略過事件，不能把不回答當作無誤報。

詳細架構與後續計畫見[DESIGN_PLAN.md](DESIGN_PLAN.md)。

## 驗證

七項測試通過。獨立reviewer逐項比對CSV／JSON、12個seed與1,920個唯一key，重算所有gate並核對source SHA與兩份manifest；全部一致（容許誤差1e−12）。[獨立驗證紀錄](simulation_results/independent_verification.json)。沒有讀取真實benchmark，因此真實泛化與論文新穎性仍待後續驗證。
