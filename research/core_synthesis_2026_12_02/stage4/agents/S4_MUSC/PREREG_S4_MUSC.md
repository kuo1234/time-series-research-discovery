# S4_MUSC 預登記：MuSc 局部鄰域聚合與影像級重評分之時序移植

凍結時點：在本代理新增方法的任何 DEV-A 指標計算前；下述評分 cohort 修訂亦在新增方法評分前完成。  
資料範圍：僅 DEV-A `e20_list.csv` 的 289 條／222 組候選序列；不讀取 DEV-B。待 E20 補算完成後，以完整 E20 `series` 結果列凍結實際評分 cohort；目前不排除任何候選序列。
主要問題：MuSc 的 LNAMD 與 RsCIN 分別、以及串接後，能否改善 ViT4TS-OEWK 的時序異常排序？

## 固定資料與共通協定

- zero-shot、單序列 self-reference；沿用主實驗台 `lab.py`：`Own` detrend/min-max、240 點視窗、stride 60、layer-12 patch tokens、15×15 patch grid、最多 400 個均勻參考窗、排除時間重疊（參考視窗起點距離至少 240）、i96 `readout`、TSB-AD mini-lab VUS-PR（滑窗 100）及 AUC-PR。
- `RAW` 直接使用快取 token；`PCW` 使用 `pw(tokens, shrinkage=.1)`。PCW 僅是特徵幾何轉換，不另行 encode。
- MSM/OEWK 的兩個既定統計量為 `k3`（可用參考數 m 的第 min(3,m) 小）與 `x30`（最小 ceil(0.30m) 個距離的平均；整數計算 ceil）。`x30` 是 interval average；本實驗不重新選比例。
- 統計單位是來源 `group`：先對組內序列指標取平均，再作 10,000 次 paired group bootstrap；固定 seed `202712071604`。主指標 VUS-PR，AUC-PR 次要。分層固定為 UCR、MULTI、NONUCR；亦報逐序列 CSV。

## 事先列明的實驗組合

以下組合全部執行；`g∈{RAW,PCW}`、`a∈{k3,x30}`：

1. anchors：`g-OEWK-a`（現有 E20 的 `g_k3`、`g_x30`）。
2. LNAMD-TS：`g-LNAMD-r1-a`、`g-LNAMD-r3-a`、`g-LNAMD-r5-a`，以及官方方式等權平均三尺度的 `g-LNAMD-mean135-a`。
3. RsCIN-TS：`g-RsCIN-a`，對 anchor 的逐窗 patch-grid 最大分數作重評分。
4. 串接消融：`g-LNAMD-mean135-RsCIN-a`，對 LNAMD 合併後的逐窗 patch-grid 最大分數作重評分。

總計每種幾何／統計量 6 個移植結果、24 個移植結果，加 4 個 E20 anchor。所有 r、統計量、幾何與單獨／串接組合均先列出，不依 pilot 或結果刪減。

### LNAMD-TS 定義

忠實保留官方 LNAMD 的核心處理（官方程式 `models/modules/_LNAMD.py`）：每個視窗的單層 token map 先作跨 channel、row、column 的 LayerNorm；r=1 不聚合；r=3、5 用 stride 1、零 padding 的局部 patch descriptor，展平後以 adaptive average pooling 映射回 D 維，再逐 token L2 normalize。對每個 r 各自跑相同 OEWK；MuSc Eq. (3) 的尺度融合以三張 patch score map 等權平均，再用既定 i96 readout/stitch。分層 r 輸出只作預先指定的診斷，不作主候選挑選以外的另設結論。

### RsCIN-TS 定義

每個視窗視為一張影像。以其 layer-12 patch token 的空間平均、再 L2 normalize，作為 image-level feature（原 ViT4TS cache 不含 class token，故不追加 encode）。輸入分數 `c_i` 是該視窗 OEWK patch map 的最大值，依官方 RsCIN 先在序列內 min-max 正規化。相似度 `W_ij` 為 feature cosine。對每個 query，先排除自身及與 query 時間重疊的 windows，再依 cosine 取前 k 個相似窗，k 固定 `{2,3}`（MuSc 論文 MVTec 的多窗設定）；每個 k 分別以 W 權重正規化鄰窗分數，最後依官方式

`c_hat_i = (c_i + Σ_{k∈{2,3}} Σ_{j∈N_k(i)} W_ij c_j / Σ_{j∈N_k(i)} W_ij) / 3`。

若有效鄰居不足 k，使用所有有效鄰居；若沒有有效鄰居，該項回退為 `c_i`。重評後的逐窗 scalar broadcast 到該 240 點 view，再用共通 stitch 平均重疊區。這是遵照「受限相似視窗鄰域」的時序適配；排除重疊窗是時序所需限制，不是原 MuSc 影像公式的一部分。

## 與官方實作的預先記錄差異

- MuSc 論文／官方 config 的 backbone 預設為 OpenAI ViT-L/14-336、輸入 518、feature layers `[5,11,17,23]`（對應第 6/12/18/24 blocks）、`r_list=[1,3,5]`；官方 MSM 為 `topmin_min=0, topmin_max=.3`。官方 `_MSM.py` 以 `int(.3*n)` 向下取整 interval 大小；本實驗沿用 Stage 4/E20 已凍結的 `ceil(.30m)`，確保與 `raw_x30`／`PCW_x30` 可比。官方單位是歐氏距離；對 L2-normalized descriptor，排序等價於 cosine，但對距離做平均不等價。本實驗沿用 OEWK 的 `0.5(1-cos)` 及 k3/x30 聚合。
- RsCIN 論文列出的多窗為 MVTec `{2,3}`、VisA `{8,9}`；官方 `MMO` 實作會在未提供時加上 `k=1`，主程式給 `[1,2,3]`／`[1,8,9]`。本實驗依 MVTec 論文設定採 `{2,3}`，並保留公式中的原分數 skip term；不採原程式的 `k=1` 自我鄰居，因時序版本明確排除自身及時間重疊窗。
- 官方 RsCIN 權重是 class-token cosine，本實驗使用空間平均 patch token 的 cosine；官方圖片評分只給 image-level 分數，本實驗將重評後的 view scalar broadcast 回該 view 以回投影至時間點。兩項是因 cache／輸出座標而必要的適配，故結果是忠實移植的受限版本而非逐行重現原 paper pipeline。

## 主要對比及判讀

- 預先定義「最佳移植臂」為上述 24 個移植結果中，全 DEV-A group-mean VUS-PR 最高者；完全相同時依序優先 `LNAMD-mean135-RsCIN`、`LNAMD-mean135`、`RsCIN`，再依 RAW、PCW，最後 x30、k3。這是同一開發清單上的探索性選擇，不是獨立確認。
- 主要對比為該臂分別減 `PCW_x30` 與 `RAW_x30`；同時完整報出兩個 anchor、每個預列臂及 UCR／MULTI／NONUCR 分層的組級平均差與 95% paired-bootstrap CI。CI 不校正 24 臂選擇，不能據此宣稱確認性顯著效果。
- 假說：LNAMD 提升局部形態辨識；RsCIN 以同類視窗的分數一致性抑制正常窗誤報，可能有利 MULTI／NONUCR；反例風險是稀有異常被鄰近正常窗稀釋、重複異常互相支持而被抹平。

## Pilot、完整跑表與留存

範圍修訂紀錄（2026-12-07，任何 S4_MUSC 指標計算前）：E20 初始四個輸出表只有 282/289 列，當時曾暫擬以結果列定義 cohort。收到主模型通知後確認其餘 7 條正在補算、將寫入 `e20_sc0.csv`；因此撤回 282 列暫定 cohort，不將這 7 條視為零正例或排除。待 `e20_sc0.csv` 完成後，依完整 E20 表的 `series` 欄凍結 `musc_eval_list.csv`（只讀列名，不讀分數）；預期覆蓋 289 條。此項只處理 E20 完成狀態，不依 S4_MUSC 結果選樣。  

Cache 範圍：主模型通知指出 39 條 token 僅有本機版本、尚未進入遠端共用 cache；S4_ROBUST 已獲授權補入。S4_MUSC 不執行 encoder，也不佔用該工作 GPU；在 cache 補齊並通過精確 image-hash audit 前，不啟動正式 pilot/full。若執行期間仍有 cache miss，記錄已完成覆蓋，待補齊後重跑未完成序列；最終表須與 289 條凍結 cohort 完整對齊。

截至 2026-12-07 的中途 preflight（`e20_sc0.csv` 尚未補入時）：E20 已列 282 條中有 243 條 cache hit、39 條 miss；另 7 條 E20 結果待補算。這份 interim audit 不作正式跑表或效果分析，見 `musc_cache_audit_interim_20261207.csv`；S4_MUSC 新增指標覆蓋仍為 0/289。

正式 preflight（2026-12-08）：E20 五個 shard 共 289 個唯一 `series`，與候選清單完全相同；精確 renderer-image hash 對應的遠端 layer-12 cache 289/289 存在、shape `[n_windows,225,896]` 且 token 全有限。評分 cohort 為 289 條／222 個 group；UCR 75/18、MULTI 194/185、NONUCR 20/20（stratum 內 series/group）。一個來源 group 同時出現在 UCR 與 MULTI，故 strata group 數相加為 223，而全體 group 聯集仍為 222。pilot 固定前 20 條／18 組。雜湊與詳細逐列結果見 `musc_preflight_metadata.json`、`musc_cache_audit.csv`。

先以不超過 20 條跑 CPU pilot（最多 4 執行緒、nice），只檢查數值穩定、shape、時間與 parity；除修正會阻止忠實執行的程式錯誤外，不以候選方法指標選擇／刪減 pilot。第一次嘗試名單前列序列時發現指定 layer-12 cache 尚未命中，在任何模型 forward／指標計算前即退出。故 pilot 清單修訂為：待 E20 與共用 cache 補齊後，按凍結 `musc_eval_list.csv` 順序取前 20 條**已有精確 cache 的序列**；cache 命中只以圖像 hash 判斷，不讀結果分數。20 條上限確保 pilot 不超過 40 組。此修訂不改實驗臂或主要對比。通過下列凍結門檻後，才對全部凍結 cohort 跑相同臂。只用已有 layer-12 cache（新增 forwards=0）；全部計算記遠端 ledger 的 S4_MUSC 記錄。程式、逐序列結果、輸入／輸出雜湊與套件版本均留存。

### Pilot 通過門檻（在重跑前凍結）

1. cache/E20 preflight 須確認 289/289 序列各有唯一 E20 anchor row，且精確 renderer-image hash 對應的 layer-12 cache 均存在、shape 為 `[n_windows,225,896]` 且全部有限。
2. 固定 pilot list 的所有 20 條（不超過 40 groups）都須成功產生完整逐序列列、28 種 score maps（24 個移植臂 + 4 個 anchor）、全部 VUS-PR/AUC-PR 有限，且 score array shape 為一維時間序列；不得有缺列、重複列或錯誤。
3. 同一 pilot 上的 4 個 OEWK anchors（RAW/PCW × k3/x30）對 E20 的 VUS-PR 與 AUC-PR，各自最大絕對差須 `≤1e-3`。
4. pilot 總 elapsed time `≤6900s`（CPU 執行器單工作 hard timeout）；run metadata 與每列 ledger 均須確認 CPU、`n_forward=0`，ledger 有 input/output SHA-256。

以上任一條不滿足即判 pilot fail，不啟動 full run；通過才開始 full。pilot candidate 分數不作選臂依據，亦不因分數好壞改動凍結臂。

### Pilot 判定（2026-12-08）

固定的 20 條／18 組 pilot（tag `pilot20261208c`）通過：20/20 完整列與 score arrays、28 arms 的 56 個 VUS-PR/AUC-PR 數值皆有限；array shape 與各序列長度一致；CPU elapsed 6,381.15 秒（門檻 6,900 秒）；20 筆 ledger 均為 CPU、`n_forward=0` 且有 input/output SHA-256。四個 anchor 的八項 parity 最大絕對差分別均低於 `1e-3`；全項最大為 PCW-OEWK-k3 VUS-PR 的 `9.53e-5`。因此依預登記允許啟動 full；pilot 候選臂分數不參與效果選臂或方法修改。

CPU pilot 固定由 `run_musc_cpu.sh` 執行（Torch/MKL/OMP 3 threads、單一 metric worker、OpenBLAS/Numba 1、距離 query batch 4、`nice -n 10`；分塊與執行緒只改執行方式、不改數學結果，已用 OEWK parity unit test 驗證）。首次啟動因 MKL 環境變數只允許 1 個核心、且尚未輸出任何序列列/指標，在候選指標計算前停止。第二次技術嘗試 (`pilot20261208b`) 因 `ProcessPoolExecutor.map` 未解包 `(score,label)` tuple 而在第一條序列指標 worker 入口報 `TypeError`；CSV/ledger 均為 0 列，沒有指標輸出。已加入與 E20 相同的 tuple-unpack worker 及 spawn-process 單元測試；pilot list、score 公式與 gate 不變，使用新 tag 重跑。這使峰值 active compute threads ≤3，符合 ≤4 上限。待 E20 補算及 S4_ROBUST cache 工作都完成、slot lock 釋放且 preflight 全數通過後，full 固定使用 `musc_eval_list.csv`，預定切成 index `[0,145)` 與 `[145,289)` 兩個不重疊 shard，各自只可持有 slot4 或 slot5；以 `merge_musc_runs.py` 合併並強制驗證 cohort 完整，分析器另驗證所有 anchor parity 行齊備。

Full technical rerun record（2026-12-08）：gate 通過後首次 GPU shards `full0` `[0,145)` 與 `full1` `[145,289)` 啟動。`full0` 在首條序列、`full1` 在 15 條後，均於 LNAMD r=5 的全序列 `unfold` 觸發 CUDA OOM；未合併或分析這兩個不完整輸出。為維持凍結數學，僅將逐視窗獨立的 LayerNorm／patchify／pool／normalize 分塊執行（CUDA chunk=16），並逐 tag 保存 score arrays，避免技術重跑覆寫既有 pilot／partial artifacts。已在合成輸入及正式 D=896 維上測試 CPU/CUDA chunked LNAMD（r=1,3,5）等價，所有既定方法、候選臂、DEV-A cohort、指標與 gate 均不變；以新 tag `full0b`／`full1b` 重新完整執行兩個原定 index shards。舊 tag 的 partial CSV、scores、ledger 保留作技術紀錄，不納入最終結果。

Full recovery record（2026-12-08）：`full1b` 完成其凍結 shard 144/144；`full0b` 依序完成 index `[0,86)` 86 條後達到 GPU runner 單進程 hard timeout 6,900 秒（log 無 CUDA OOM 或 Python exception）。已核對 `full0b` 僅且正好覆蓋凍結 list 前 86 條、`full1b` 僅且正好覆蓋 `[145,289)`，兩者均無重複。只補跑未完成的 `[86,145)` 59 條（新 tag `full0c`），最終以 `full0b + full0c + full1b` 三個 CSV 強制驗證 289/289 後才分析；舊 partial artifacts 均保留。

## 方法來源

- MuSc paper: https://arxiv.org/abs/2401.16753
- Official implementation: https://github.com/xrli-U/MuSc (`models/modules/_LNAMD.py`, `_MSM.py`, `_RsCIN.py`; `configs/musc.yaml`)
