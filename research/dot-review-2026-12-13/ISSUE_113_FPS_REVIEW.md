# Issue #113：S9-FPS 獨立審查（建議修改後做小試）

審查 [Issue #113](https://github.com/kuo1234/time-series-research-discovery/issues/113) 及草稿 `385e34a`。**方向可留，不建議按原案直接跑三個全量新臂。** 本輪只讀現有資料，未跑模型、未觸碰 EDB／封存標籤。

## 1. 改動機：原本引用的 −.085 不是這個實驗的基準

[Stage 4 E15](../core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md#L138-L156) 的 −.085 是 mini-lab 上 PCW-k3 − RAW-k3。改成同 x30 對同 x30，mini-lab 是 −.024 [−.041,−.008]；排除 Yahoo/WSD 後反轉至 +.031 [.007,.056]。這不是逐位置置中抹掉事件的因果證據。

從 [官方逐序列表](../core_synthesis_2026_12_02/stage4/agents/S4_BENCH/S4_BENCH_DEV_per_series_metrics.csv) 對接 [來源群](../core_synthesis_2026_12_02/stage4/data_manifests/groups_v1.csv) 和 [血緣排除](../core_synthesis_2026_12_02/stage5/p5_training_lineage_exclusion_v1.csv)，依 Stage 7 名冊取 TSB-MULTI（Eva、事件數 ≥2），同一序列、兩臂均可定義，組內平均後組等權：**182 條／158 組，PCW_x30 − RAW_x30 = +.03988**，組級重抽 10,000 次約 **[+.0164,+.0644]**（另行重算，非官方原 bootstrap seed；未凍結新臂共同有效集）。所以「修一個已知整體負增量」應改為「找出哪些高覆蓋、跨窗重複的自然事件仍可能被逐位置平均減弱」。事件個數不等於事件覆蓋或重複程度。

## 2. 最小可歸因對照

| | 不投影 | 固定投影 |
|---|---|---|
| 不做每序列逐位置置中 | **ZCA-only x30（新增）** | FP |
| 做每序列逐位置置中 | B0 | FPPC |

全部用同一 token、參考池、x30、讀出、官方評估。若只看 FP−B0，無法分辨是移除原置中、固定投影，還是其組合；**新增價值看 FP−ZCA-only**。FT 只需當匹配位置模板的診斷，不必先全量計分。另用同秩隨機投影區分「去位置」與一般降維；若需分辨投影與 ZCA 幾何，做同一 ZCA 轉換的補充敏感度。**λ 固定不代表 ZCA 轉換固定；共變異數仍逐序列重估。** 可稱固定投影、無監督重估，不能稱整個方法是序列無關。

## 3. 探針與統計

- `positional_basis` 逐張去均值後堆疊，任意打亂每張圖的 token 位置也不改 XᵀX；90% 指探針總變異，不是已識別的 90% 位置訊號。水平線帶有圖上筆跡與高度，且草稿自行固定 x 軸；要先比對官方 renderer 的像素幾何。用同一批 probe 拆「跨圖共享的位置均值」與「各圖相對該模板的殘差」，並用空白/噪聲探針及同秩隨機投影查核。有可能投影正好刪掉對異常有用的線形資訊。
- `pos_share_in_basis` 和事件數的相關只作描述；最好在同一序列固定評估 query 與 readout，等量替換**用來估逐位置均值**的視窗（正常來源／污染來源），且把 ZCA 固定，先隔離扣除均值的效應。真實 DEV 比較分層呈現 Yahoo/WSD、其他來源及事件覆蓋程度；不要看結果才定切片。
- 「上界 <0 且點估計 ≤−.03」是強傷害警示，不是安全證明。如果要主張損失小於 3 pp，單獨報各關鍵層下界、對照 −.03，不夠精確就寫未定；全池等價不代表各層等價。最終自然來源的同告警負擔召回另報，不替代 VUS-PR 主比較。
- [INSID3](https://openaccess.thecvf.com/content/CVPR2026/html/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.html) 與 [DPLM-AD](https://arxiv.org/html/2611.35541v1) 已有 probe/SVD/正交投影。可主張的研究問題是：在 ViT4TS 中避免每序列位置估計破壞事件證據、又不丟短事件定位；不是發明固定投影。

## 回覆 Duet 的決策

開發以 **589 名冊的現成官方基準**為準，先用已留存 token 做小批量判別再考慮全池；**90% 先保留為不調參的探針規則，不當作位置純度**。驗證來源先找互斥的自然資料，EDB 仍留 Stage 7；目前沒有對來源互斥做完成確認。建議先排成本最低的 ZCA-only／FP 對比，沒有超過 ZCA-only 就先停，不為了追逐 FP−B0 正值去調秩。

## 接線註記

尚未看到端到端入口。官方 `encode` 預設回傳 CUDA tensor 時，不可直接交給 NumPy helper；入口明確寫入 token 檔或轉 CPU，再核對資料型別及來源。`positional_basis` 需對零總能量、非有限值與 s 越界給明確錯誤。現行 ridge 可保留 `λ·tr(Σ)/D` 以相容 harness，但投影改變 trace 與有效秩；補空間的 `D−s` 分母是另一選項，不可混用。建議在官方 runner 先做 B0 parity，勿把這些接線檢查算作方法增益。
