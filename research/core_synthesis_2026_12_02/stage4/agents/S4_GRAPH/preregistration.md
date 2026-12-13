# S4_GRAPH 預登記（DEV-A；2026-12-07）

## 問題與假說

【假說】同一異常的重複副本可能在 layer-12 視窗相似圖內聚成小群；它們彼此相似，但與序列主體之間缺少強連結。以主體為源的全域圖可達性分數，應比局部近鄰罕見度更能同時排序單次及重複異常。

## 固定圖與分數

- 每序列一個節點對應一個 240 點視窗，stride 60；只用 cached layer-12 tokens，不新增 encoder forward。RAW、PCW（`pw(tokens, .1)`）分開建圖。
- 兩窗距離採 OEWK 式 coarse patch-set 距離：每窗 15×15 patch token 先以不重疊 3×3 patch 平均池化成 5×5 token，逐 token L2 normalize。對每個方向，計算窗內每個 pooled patch 到另一窗所有 25 個 pooled patch 的最小 cosine distance `0.5*(1-cos)`，取該 25 個距離中最大的 3 個之平均；兩方向平均以對稱化。計算圖近鄰前排除時間重疊窗（`abs(start_i-start_j)<240`）。
- 圖固定為 mutual 10-NN（各節點在非重疊候選中取距離最小 10 個，樣本不足則取全部候選）；不依結果調 k、空間或閾值。邊權為自調 RBF `exp(-d_ij^2/(sigma_i*sigma_j))`，`sigma_i` 是節點 i 第 10 個可用非重疊鄰居距離（候選少於 10 則取最遠候選；下限 `1e-6`）。
- **唯一主臂：RAW-PPR**。主體是 mutual-kNN 圖最大連通分量（同大小時選加權度總和最高，再同分取含最早視窗者）；PPR teleport probability 固定 0.15，teleport mass 均勻置於主體節點。視窗異常分數 `-ln(PPR+1e-12)`。
- 另兩個事前候選（僅診斷、不改主臂）：(1) RAW/PCW 最大連通分量外之 component-size score `-ln(component_size/n)`；(2) RAW/PCW 從主體多源出發、以邊成本 `d^2/(sigma_i*sigma_j)` 的 minimax/bottleneck 路徑距離；無路徑分數固定為該圖最大有限分數加 1。PPR 的 PCW 版本也是空間診斷，不作選模。
- 視窗分數直接對該窗覆蓋的 240 個時間點常數填值，再對所有覆蓋窗取平均（不做 patch 級 readout，也不以標籤定義 patch 形狀）。窗口分數及 stitched 點分數留存遠端。

## Toy、資料與評估

- Toy 完全複製 `S4_MAIN/e21a_toy.py` 的三個來源、截點、種子、normal prefix、pattern 和 none/single/repeat5 介入；只更換為圖評分。以 image hash 查 layer-12 cache，miss 即跳過並記錄，不 forward。
- 僅 DEV-A；pilot 上限 40 條。以 seed `202712070401`，依 `MULTI/UCR/NONUCR` 配額 `27/10/3`，先不放回抽組，再從每個抽中組中等機率抽一條序列；抽樣結果在讀取該批 labels/計算指標前固定並保存。統計單位為 group。
- 評分契約沿用 lab：`VUS-PR`, `sw=100`, i96 P-only readout（此方法固定採上述 window stitch）、R≤400 均勻參考窗。圖臂不讀標籤、不擬合參數；同序列 self-reference，惟圖 kNN 與 OEWK 距離排除重疊窗。比較採組級 paired bootstrap 10,000 次。
- 預先列定三個報告對比：主要為 pilot/full MULTI 的 `RAW_PPR − RAW_x30`；次要為 UCR 的 `RAW_PPR − PCW_k3`；全體 DEV-A 的 `RAW_PPR − RAW_k3`。同時逐序列輸出 `RAW/PCW` 三種圖分數，以及 toy none/single/repeat5 VUS-PR。基線 CSV 只做 DEV-A 同名、同組配對。
- Pilot go 判準：主要對比點估計至少 `+0.015` VUS-PR、組級 95% bootstrap CI 下界大於 0，且正向組數多於負向組數；任一條不符即止於 pilot，不跑全量。若通過，才對固定 DEV-A 清單跑全量，仍不碰 DEV-B、INCART、MCM 或 Stage 1 CONFIRM。
- 不新增 forward；GPU 不可用時用遠端 CPU（最多 3 執行緒）。遇 cache miss、計算失敗或無效分數均明確記錄，不改成新的抽樣或調參。

## 主要判準

若完整 DEV-A 的主要對比平均增量 ≥ `+0.015` 且 95% 組級 paired-bootstrap CI 下界 > 0，視為值得後續主模型投入；否則不建議投入。這是探索性 DEV-A 決策，不作獨立確認結論。

## 預登記修訂 1（計算預算；pilot 前）

遠端 GPU 六個名額全滿時，完整 225×225 patch-set 距離的 CPU 預跑速度不足以支援 40 條 pilot。故在啟動任何 pilot 序列前，固定改用上列 5×5 coarse-token 公式；3×3 average pooling、每窗 25 token、最差 3 個 patch 的聚合均不再更改。未查看 pilot 任何指標後才作此修訂；原 full-resolution toy smoke/preflight 的部分輸出一律作廢，不併入正式 toy 或 pilot 結果。
