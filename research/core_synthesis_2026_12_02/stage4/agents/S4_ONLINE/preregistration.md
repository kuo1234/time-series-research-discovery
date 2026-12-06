# S4_ONLINE 預先固定抽樣與分析計畫

本檔在本研究分數計算前建立；DEV-A 可用標註只用於既定資料資格與 single-event UCR 篩選，不參與漂移分層或超參數選擇。

## 抽樣
- 多事件真實序列：來源 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/e15_list.csv`（DEV-A、至少 3 個事件、T≤40,000；ECG 按清單裁前 40,000 點）。seed=202712070101；先按 group 去重且每組一條，再依 family 的候選 group 數比例分配到最多 60 條；每 family 上限 8。
- 單事件 UCR：來源 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN/e12_list.csv`，只保留 label 恰有一個事件且 T≤40,000；seed=202712070101 抽 20 條、每組最多 2 條。
- 凍結名單：`sample_manifest.csv`；正常段來源：`toy_sources.csv`。多事件分配、group 計數及估計 forward 數見 `selection_metadata.json`。

## 漂移子集（label-free、固定門檻）
- 對同一次 encode 的 layer-12 P tokens 逐 token 做 L2 normalize。
- 按視窗時間順序分前半與後半，分別取所有 normalized tokens 的 centroid；兩 centroid cosine distance `1 - cosine` 嚴格大於 0.05 判為 drift，否則 non-drift。
- 不看標註、不按方法分數調整門檻；最終分層只在以上 sample manifest 內報告。

## 固定線上與對照參數
- window=240、stride=60、marker=0.1、layer-12 P token；輸入照 Own 全序列 detrend + min-max（此為已知非因果成分，須在報告揭露）。
- 度量 cosine；PCW：記憶窗權重估每位置均值，再對中心化 token 的 pooled covariance 做 ZCA，λ=0.1；每 16 個新視窗更新一次。
- 稀有度 X=0.30：每 query patch 對每個可用參考窗取最小跨 patch cosine distance，按 distance 遞增，取累積參考權重達 30% 的距離加權平均（邊界窗允許部分權重）。
- M1：半衰期 H=200 windows、最多 400 個 memory windows；無 M1 時最近 200 個等權。
- M2：視窗 r 為 patch rarity 的 95th percentile；門檻為過去已評分 r 的滾動 99th percentile，歷史少於 20 個值時關閉閘門；超門檻隔離。
- M3：最近 8 個處理視窗至少 6 個被擋時，接納隔離區尚未過期視窗；超過 8 視窗未接納即丟棄。
- 暖機用 train_end 前完整涵蓋前綴的視窗。若不足 4 個，前 4 個視窗只寫入不評分；NaN 以該序列可用分數中位數填補。
- offline 上限使用整段 reference（排除重疊）；online 不用未來 reference。讀出使用 S4_MAIN lab `grid_to_window_vectors`（bilinear row resize、coarse-centre column interpolation、top 25% rows mean），按覆蓋窗平均 stitch。

## 主要分析
- 同一次 encode 比較 OFF_X_k3、OFF_PCW_k3、OFF_PCW_x30、ON_K0、ON_K1、ON_M1、ON_M23、ON_FULL、ON_K1_raw、ON_FULL_raw。
- 主要指標為 S4_MAIN lab VUS-PR（sw=100）、AUC-PR、top-1 ±100；另嘗試 TSB-AD 官方 VUS-PR。
- 主要 paired comparisons：FULL−K1、M1−K1、M23−K1、FULL−K0、以及 OFF_X_k3/OFF_PCW_k3/OFF_PCW_x30−FULL。
- 先算每個 group 內序列平均，再以 group 為單位 paired bootstrap 10,000 次；seed=202712070102，報 95% percentile CI。正負比較方向為左方法減右方法。
- toy 機制測試：從三個不同 DEV-A group 的 train prefix 取 10,000 點正常片段（來源詳 toy_sources.csv，seed namespace S4:TOY:ONLINE，自 202712070201 起）；每片段造「相同 60 點形態異常重複 5 次」及「中點永久 +1.5 SD 水準變化」兩種序列，toy 不列主要證據。
- Encode hard cap 150,000 forward；抽樣名單、參數、漂移門檻、bootstrap seed 均在分數前凍結，不根據結果改動。敏感度分析不在本輪執行。
