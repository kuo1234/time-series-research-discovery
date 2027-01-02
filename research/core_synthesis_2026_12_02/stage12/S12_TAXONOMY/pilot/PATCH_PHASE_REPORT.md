# S12 T-A1：patch 層級相位感知比對（11 條＋合成交換＋20 條 SHAPE）

規格：[PREREG_S12_TAXONOMY.md](../../PREREG_S12_TAXONOMY.md) 修正案 T-A1（commit `2867508`）。全部是已曝光 DEV 與注入樣本上的描述，**沒有做顯著性檢定**。

## 結論

- 【事實】8 件 B0 漏報中，**PATCH-PHASE 救回 1/8**（UCR 048，SHORT，屬來源組補充樣本），**PATCH-SAMEPOS 0/8、PATCH-RAND 0/8**；嚴格族限的 4 件三臂都是 0/4。B0 原命中的 3 件中，PATCH-PHASE 漏掉 1 件（TSBADU 419，CYCLE），另兩臂 3/3 保留。
- 【事實】兩件 CYCLE 漏報（806、234）與唯一 LONG（081）都沒有被任何臂救回。081 的事件峰百分位在 PATCH-PHASE 由 14.6 升到 86.3，但仍遠低於 1% 預算命中所需。806（CYCLE）在 PATCH-PHASE 下 VUS-PR 由 0.916 降到 0.036。
- 【事實】SHAPE 20 條，事件峰相對正常段的平均 AUC：B0 **0.9731**、PATCH-SAMEPOS **0.9254**、PATCH-PHASE **0.9749**、PATCH-RAND **0.9667**。PATCH-PHASE 比 B0 高 11 條、低 6 條、持平 3 條。B0 在 17/20 條已 ≥ 0.95，接近天花板。
- 【事實】合成交換（第 9 週期前後半互換）的交換區最高分：B0 0.4137、PATCH-SAMEPOS 0.4618、**PATCH-PHASE 0.4675**、PATCH-RAND 0.4472。PATCH-PHASE 高於 B0 與 PATCH-RAND，合成檢查通過；交換區峰值對其餘點的 AUC 依序為 0.9974／0.9985／1.0000／0.9987。
- 【推論】只限同位置（SAMEPOS）在 SHAPE 與真實序列上都明顯變差，代表 B0 能跨位置比對本身有用。相位限制在比對數相同的條件下略優於隨機子集（SHAPE 平均 0.9749 對 0.9667；合成 0.4675 對 0.4472），所以多出的分數不全是「候選變少」造成，有一部分來自相位。不過相對 B0 的差距很小，B0 已接近天花板，而真實漏報只多救回一件 SHORT、同時丟掉一件 CYCLE。這次結果**不支持**「patch 層級相位限制能補上 B0 在 CYCLE／LONG 的缺口」。樣本只有 11＋20 條，結論只限描述。

## 偏離 T-A1 與補充規則（T-A1 沒寫清楚的地方，選保守做法）

1. **token 不是沿用的，而是重新編碼。** 小試驗的 225 位置 token 存在暫存目錄，跑完已清除，所以這次用同一條 S7 B0 管線重編（S4 `render_views`、0.1 marker、240/60、上游 0be0fc5、SHA 已驗證的權重、未遮罩 patch、`fit_pcw_official`、`reference_ids`、全序列參考）。11 條重算的 B0 點分數和 Stage 7 store **逐點最大差 0**；合成交換的 B0 峰值也與小試驗完全相同（0.41370415687561035）。
2. **參考窗的聚合方式。** 四臂都先在每個參考窗內取最大 cosine，再做 x30（逐 patch 取最近 ⌈有效窗數×0.30⌉ 個窗的平均距離）。PATCH-PHASE 中，若某參考窗沒有任何相位相符的欄，該窗就不計入這個 query patch 的 x30，分母只算有效窗。PATCH-RAND 的抽樣母體是「該 query 的合法參考窗 × 225 patch」攤平後的集合，抽出數量等於 PATCH-PHASE 對這個 query patch 允許的（窗, patch）對數（不放回）。窗內沒抽到任何 patch 的參考窗同樣不計入。若某 patch 的有效窗數為 0，就回退 B0；實際發生 **0 次**（全部 11＋1＋20 條，PHASE 與 RAND 都是 0）。
3. **RNG 串流。** 三個群組各用一個新的 `default_rng(202712161900)`：小試驗 11 條、合成交換、SHAPE 20 條。每個群組內依序列 ID、窗起點、patch 索引的順序抽，使用 `Generator.choice(N, k, replace=False, shuffle=False)`（numpy 1.26.4）。分開串流是因為 SHAPE 與小試驗的序列 ID 有重疊（如 UCR 001）。
4. **SHAPE 的來源與 B0 定義。** 注入序列唯讀取自 lab `~/explore_2612/S12_PROBES/design.json` 與 `cpu/<i>.npz` 的 `x`（P4 的 CPU 階段已完成），沒有讀 P4 的 GPU 輸出，也沒有碰正在跑的程序。在 kuo 以上述 S7 B0 管線自行編碼，所以這裡的「B0」是 S7 B0，不是 P4 的 V0-OFF（後者使用 `prefix_normalize` 的渲染）。前 20 條 SHAPE 全是 UCR（P4 design 只納入可靠週期的 UCR）。其中 2 條（#29、#117）因前綴空間不足，反轉長度短於一個週期（design 的 `short`）。AUC 的定義同 S12-PROBES `results.measure`：事件區 [a, a+target) 的最高分，對比 [c, n) 中事件區以外的所有點，同分計 1/2。
5. 相位判斷用半點單位的整數運算：圓距 = min(d, 2P₀ − d)，其中 d = (2(s_q − s_r) + 32(j − k)) mod 2P₀，允許條件為 5·圓距 ≤ P₀。這與 T-A1 的 |Δφ| ≤ 0.1 等價（欄中心偏移的 +7.5 會互相抵消）。ViT token 為列優先排列，欄 = patch 索引 mod 15 = 時間方向，與 `view_reduce` 按欄保留時間的做法一致。
6. GPU 記憶體上限設為 0.25（≤ 0.3）；kuo GB10。

## 方法核對

- 距離計算重現 `s7_p1.patch_distance_matrix` 的 CUDA 分塊方式（16 個 query、128 個參考窗、TF32 關閉）。B0 經由 `b0.x30_patch_reduce_many` 計算；自寫的逐 patch x30 在 B0 遮罩下與其差異 < 1e−6（每批都有 assert）。點分數經 `patch_grids_to_official_points` 還原。
- PATCH-PHASE 允許的比對對數約為 B0 的 16.8%–20.0%（P₀=24 時 16.8%，P₀ ≥ 98 時約 18–20%）；PATCH-RAND 比對對數相同。
- 測試段指標與小試驗相同：S7 240/60、NMS 120、1% 預算命中；TSB-AD `generate_curve(opt,250)` 的 VUS-PR 與 `metric_PR`；事件峰百分位 = 測試段中嚴格低於事件區峰值的點所佔比例。B0 的命中與 VUS 已在 `ta1_evaluate.py` 中對照小試驗 `events.csv` 做 assert。
- 耗時：最長的 190,100 點序列約 15–20 分鐘，主要花在 PATCH-RAND 的 CPU 抽樣；整批約 70 分鐘。

## 8 件漏報與 3 件命中（同小試驗 11 條）

每格依序為測試段 **VUS-PR / AUC-PR / 1% 命中 / 事件峰百分位**。層：漏＝嚴格族限漏報，補＝來源組補充漏報，中＝B0 命中對照。

|層|ID|族|P₀|分類|B0|PATCH-SAMEPOS|PATCH-PHASE|PATCH-RAND|
|---|---|---|---:|---|---|---|---|---|
|漏|TSBADU::496_UCR_id_194_Environment_tr_2046_1st_5391|UCR|24|SHORT|0.1650 / 0.0286 / **漏** / 99.43|0.0035 / 0.0020 / **漏** / 91.69|0.0199 / 0.0067 / **漏** / 97.57|0.0261 / 0.0069 / **漏** / 97.65|
|漏|TSBADU::387_UCR_id_85_Environment_tr_2046_1st_5549|UCR|24|SHORT|0.8923 / 0.9470 / **漏** / 99.98|0.6839 / 0.7030 / **漏** / 99.98|0.8462 / 0.8802 / **漏** / 99.98|0.9048 / 0.9563 / **漏** / 99.98|
|漏|TSBADU::797_YAHOO_id_247_Synthetic_tr_500_1st_893|YAHOO|156|SHORT|0.2327 / 0.0588 / **漏** / 98.15|0.0853 / 0.0417 / **漏** / 97.39|0.9331 / 0.1429 / **漏** / 99.24|0.7627 / 0.0133 / **漏** / 91.86|
|漏|TSBADU::806_YAHOO_id_256_Synthetic_tr_500_1st_893|YAHOO|117|CYCLE|0.9155 / 0.1429 / **漏** / 99.24|0.0099 / 0.0071 / **漏** / 84.69|0.0358 / 0.0167 / **漏** / 93.49|0.8761 / 0.1429 / **漏** / 99.24|
|補|UCR2021::048_UCR_Anomaly_DISTORTEDTkeepFifthMARS_3500_5988_6085|UCR|98|SHORT|0.0294 / 0.0224 / **漏** / 93.43|0.0299 / 0.0144 / **漏** / 97.51|0.3821 / 0.2219 / **中** / 99.99|0.0266 / 0.0226 / **漏** / 89.29|
|補|UCR2021::234_UCR_Anomaly_mit14157longtermecg_18913_24600_24601|UCR|115|CYCLE|0.0241 / 0.0025 / **漏** / 99.49|0.0097 / 0.0010 / **漏** / 98.74|0.0230 / 0.0030 / **漏** / 99.59|0.0241 / 0.0031 / **漏** / 99.60|
|補|UCR2021::081_UCR_Anomaly_DISTORTEDresperation3_45000_158250_158251|UCR|470|LONG|0.0000 / 0.0000 / **漏** / 14.60|0.0000 / 0.0000 / **漏** / 11.76|0.0009 / 0.0001 / **漏** / 86.26|0.0000 / 0.0000 / **漏** / 7.80|
|補|UCR2021::189_UCR_Anomaly_resperation3_45000_158250_158251|UCR|470|SHORT|0.0002 / 0.0000 / **漏** / 83.70|0.0000 / 0.0000 / **漏** / 20.35|0.0022 / 0.0002 / **漏** / 95.59|0.0000 / 0.0000 / **漏** / 59.20|
|中|UCR2021::001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620|UCR|209|CYCLE|0.7265 / 0.7250 / **中** / 100.00|0.3387 / 0.3870 / **中** / 100.00|0.5005 / 0.5394 / **中** / 100.00|0.7342 / 0.7340 / **中** / 100.00|
|中|TSBADU::419_UCR_id_117_Facility_tr_3000_1st_6168|UCR|217|CYCLE|0.9488 / 0.6889 / **中** / 99.99|0.4105 / 0.0159 / **中** / 94.58|0.6910 / 0.7273 / **漏** / 99.99|0.7815 / 0.3267 / **中** / 99.80|
|中|TSBADU::780_YAHOO_id_230_Synthetic_tr_500_1st_893|YAHOO|156|CYCLE|0.3198 / 0.1429 / **中** / 99.24|0.1276 / 0.0769 / **中** / 98.59|0.3748 / 0.1429 / **中** / 99.24|0.3198 / 0.1429 / **中** / 99.24|

|臂|8 件漏報中命中|其中嚴格 4 件|3 件原命中仍命中|
|---|---:|---:|---:|
|B0|0/8|0/4|3/3|
|PATCH-SAMEPOS|0/8|0/4|3/3|
|PATCH-PHASE|1/8|0/4|2/3|
|PATCH-RAND|0/8|0/4|3/3|

## SHAPE 注入（S12-PROBES P4 design 中 SHAPE 依 ID 前 20 條）

事件區最高分相對正常段（[c, n) 去除事件區）全部點的 AUC，同分計 1/2（同 S12-PROBES `results.measure`）。短＝反轉長度短於 P₀。

|design#|ID|P₀|反轉長|B0|PATCH-SAMEPOS|PATCH-PHASE|PATCH-RAND|
|---:|---|---:|---:|---:|---:|---:|---:|
|5|UCR2021::001_UCR_Anomaly_DISTORTED1sddb40_35000_52000_52620|209|209|1.0000|0.9371|0.9904|1.0000|
|13|UCR2021::002_UCR_Anomaly_DISTORTED2sddb40_35000_56600_56900|209|209|1.0000|0.9869|0.9832|1.0000|
|21|UCR2021::003_UCR_Anomaly_DISTORTED3sddb40_35000_46600_46900|209|209|1.0000|0.9610|0.9782|1.0000|
|29|UCR2021::004_UCR_Anomaly_DISTORTEDBIDMC1_2500_5400_5600|80|40（短）|1.0000|0.9906|1.0000|1.0000|
|37|UCR2021::005_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature1_4000_5391_5392|24|24|0.9683|0.8883|0.9898|0.9638|
|45|UCR2021::006_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature2_4000_5703_5727|24|24|1.0000|0.9702|1.0000|1.0000|
|53|UCR2021::007_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature3_4000_6520_6544|24|24|0.9727|0.8813|1.0000|0.9524|
|61|UCR2021::008_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature4_4000_5549_5597|24|24|0.9423|0.8909|0.9702|0.9473|
|69|UCR2021::009_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature5_4000_4852_4900|24|24|0.9702|0.9302|0.9810|0.9797|
|77|UCR2021::010_UCR_Anomaly_DISTORTEDCIMIS44AirTemperature6_4000_6006_6054|24|24|0.9543|0.9607|0.9886|0.8706|
|85|UCR2021::011_UCR_Anomaly_DISTORTEDECG1_10000_11800_12100|92|92|0.9606|0.9358|0.9483|0.9601|
|93|UCR2021::012_UCR_Anomaly_DISTORTEDECG2_15000_16000_16100|91|91|0.9264|0.9096|0.7912|0.9254|
|101|UCR2021::013_UCR_Anomaly_DISTORTEDECG3_15000_16000_16100|166|166|1.0000|1.0000|0.9945|1.0000|
|109|UCR2021::014_UCR_Anomaly_DISTORTEDECG3_8000_17000_17100|167|167|0.9548|0.9980|1.0000|0.8961|
|117|UCR2021::015_UCR_Anomaly_DISTORTEDECG4_5000_16800_17100|469|124（短）|0.8667|0.3076|0.8817|0.9227|
|125|UCR2021::016_UCR_Anomaly_DISTORTEDECG4_5000_16900_17100|167|167|1.0000|0.9842|1.0000|1.0000|
|133|UCR2021::017_UCR_Anomaly_DISTORTEDECG4_5000_17000_17100|167|167|0.9978|0.9973|1.0000|0.9978|
|141|UCR2021::018_UCR_Anomaly_DISTORTEDECG4_8000_17000_17100|167|167|0.9588|0.9875|1.0000|0.9285|
|149|UCR2021::019_UCR_Anomaly_DISTORTEDGP711MarkerLFM5z1_5000_6168_6212|217|217|0.9905|0.9950|1.0000|0.9916|
|157|UCR2021::020_UCR_Anomaly_DISTORTEDGP711MarkerLFM5z2_5000_7175_7388|217|217|0.9994|0.9955|1.0000|0.9989|
|**平均**||||**0.9731**|**0.9254**|**0.9749**|**0.9667**|
|高於／低於 B0 條數||||—|4／15|11／6|4／8|

## 合成交換

|臂|交換區最高分|交換區峰 vs 其餘點 AUC|
|---|---:|---:|
|B0|0.413704|0.9974|
|PATCH-SAMEPOS|0.461811|0.9985|
|PATCH-PHASE|0.467498|1.0000|
|PATCH-RAND|0.447222|0.9987|

## 重現

kuo 上，在 `S12_TAXONOMY` 工作目錄（與小試驗相同的 `env.sh`、`selected.csv`、`events.csv`、`s7_p1.py`、pinned 套件）：

```bash
source env.sh
# SHAPE 注入序列：從 lab 唯讀匯出前 20 條 SHAPE（design.json + cpu/<i>.npz 的 x）到 ta1/shape/injected.npz
nohup setsid "$py" ta1.py </dev/null >ta1.log 2>&1 &   # GPU，約 70 分鐘；RAND 依序抽樣，必須整批重跑
"$py" ta1_evaluate.py                                  # CPU：ta1_events.csv、ta1_shape.csv、ta1_toy.json
```

只用 CPU、幾秒內完成：在本目錄執行 `python3 ta1_report.py`，會從 [ta1_events.csv](ta1_events.csv)、[ta1_shape.csv](ta1_shape.csv)、[ta1_toy.json](ta1_toy.json) 重建上面所有表格（`ta1_tables.md`）與 `ta1_summary.json`。執行紀錄見 [ta1_run.log](ta1_run.log)。

SHA-256：`ta1_events.csv` 9327f579e0d7ff97de0c8b09e6b19604a6541911a6d53f187603cd7900b9e94e；`ta1_shape.csv` b928e00718b620411e34cea54bb6bd7f0c5995e1ecdb18987085adfc7ddb5f44；`ta1_toy.json` 141afc004e384887243c7244253f40c2253e8dc0487c67e18d3a12cde5e67fc0。
