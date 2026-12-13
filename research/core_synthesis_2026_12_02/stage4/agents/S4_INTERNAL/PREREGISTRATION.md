# S4_INTERNAL 預登記（2026-12-07）

## 問題與先例界線

ViT4TS 用 layer-12 patch token 的跨視窗相似度做異常圖；本實驗測試凍結 ViT 在單一視窗內的處理軌跡是否自帶異常訊號。近期 OOD／視覺異常先例包括 X-Mahalanobis（融合多層特徵後做 Mahalanobis OOD）、BLOOD（Transformer 層間平滑度，主要是 NLP）、ADTR／DADF（訓練 Transformer 重建特徵或學正常性密度）、視覺 attention OOD（對 attention map 訓練重建器），及 Darcet et al.（高範數 artifact token／register 的表徵分析）。它們不是本實驗的直接重現：任務通常是影像 OOD／工業瑕疵，使用正常資料分布擬合、額外訓練，或只將 attention 作為可視化／模型分析；未確認有同設定的凍結 ViT 單窗內層軌跡 TSAD 先例。ViT4TS 的跨 patch 比對則直接依賴序列內其他視窗，和本實驗的窗內處理訊號不同。

## 事前固定的訊號（最多三項）

1. **主訊號：跨層軌跡曲率（trajectory curvature）**。對每個 window/patch，取 layer 4、8、12 的 token（皆為 frozen encoder residual stream 經共享 `ln_post`），各自 L2 normalize；令 `d1=z8-z4`、`d2=z12-z8`，raw patch 值為 `1-cos(d1,d2)`。以同序列最多 400 個均勻抽取的其他視窗作參照，在同一 patch 座標做 leave-one-out empirical mid-rank；分數為 `2*abs(midrank-0.5)`。不查相似 patch、不做 kNN。
2. **次訊號：layer-12 patch-to-patch attention entropy**。對每個 patch query 的 layer-12 attention，在 patch keys（不含 CLS）上重正規化，跨 heads 平均 Shannon entropy 並除以 `log(225)`；用同一 leave-one-out、同座標雙尾 mid-rank 轉窗內異常圖。
3. **次訊號：layer-12 高範數 patch**。對 patch embedding L2 norm 取 log，以同一參照、同座標 leave-one-out empirical CDF mid-rank（越高表示範數越高）作上尾分數。絕對閾值不搬用 Darcet et al. 的數字，因模型與層級不同。

所有訊號皆採同一 i96 P-only `15×15 → 240 點 → 視窗長度 240` readout，視窗長 240、stride 60、`Own` 與 renderer 沿用 lab，逐點覆蓋平均；指標沿用 lab 的 TSB-AD VUS-PR（`sw=100`）及 AUC-PR。參照窗上限 400 並均勻抽樣；序列內參照只校準 scalar 訊號，不做近鄰搜尋。分數較高代表偏離典型（範數只看高尾）。

## Pilot、統計與判準

- 只抽 DEV-A 的 40 條、依 `e20_list.csv` 的分層比例四捨五入為 MULTI=27、UCR=10、NONUCR=3；以 group 為抽樣單位，每組至多一條。Seed=`202712070401`。先凍結名單後才讀取序列／標註及 encode。
- 唯一主要對比：全體主訊號 − `RAW_k3|VUS_PR`；最小有意義增量 `+0.02` VUS-PR。若組級 paired bootstrap 95% CI 下界大於 0 且平均增量至少 +0.02，才擴大到剩餘 DEV-A；否則停止於 pilot。
- 次要預定對比：MULTI 主訊號 − `RAW_x30|VUS_PR`；UCR 主訊號 − `PCW_k3|VUS_PR`。另報主訊號與 RAW_x30 的平均 VUS-PR rank；rank pool 固定為 `{主訊號, RAW_k3, RAW_x30, PCW_k3}`，每條序列內由高 VUS-PR 排名、同分取平均名次，再先在 group 內平均。全部差值以 group 為統計單位做 paired bootstrap 10,000 次、固定 CI percentile 95%；另按 MULTI/UCR/NONUCR 分層列出差值。
- 機制 toy 使用 `e21a_toy.py` 的相同三個正常來源、前綴、pattern 種子與 none/single/repeat5 注入位置；主訊號重算，不以 toy 決定真實資料是否擴大。預期 repeat5 不崩潰：三來源平均 `VUS_PR(repeat5)-VUS_PR(single) ≥ -0.05`，且至少兩個來源差值 ≥ -0.05。
- Encode 上限 25,000 forwards（含 smoke/retry）；預期只跑 pilot 與 toy。候選結果、成功與否皆完整報告；不接觸 DEV-B、INCART、MCM 或 Stage 1 CONFIRM。

## 文獻補充（2026-12-07；方法與判準未變）

在 1 條 pilot smoke 後、其餘 pilot 尚未執行前，補入完整先例核對：Mysteries of the Deep（NeurIPS 2025）以 training-free 的中間層 CLIP/ViT OOD 分數及 entropy-guided layer selection 作方法；X-Mahalanobis（NeurIPS 2025）將多層 Transformer 表徵融合後建 Mahalanobis OOD 分數，摘要報告 zero-shot 與 fine-tuning 設定（其 zero-shot 估計所需資料未由摘要釐清）；BLOOD（ICLR 2024）直接測層間轉換平滑度，但以文字 Transformer 為主。以上使「跨層特徵／變化」的廣義新穎性不成立，故仍只把預先定義的 patch 軌跡曲率作主訊號，不改評分或對比。

同一查核也找到 Costanzino et al.（arXiv 2024／IEEE Access 2025）用 nominal-only 訓練 shallow students 模仿 frozen ViT attention 導出的 patch mapping；VisualAD（2026）將可學 normal/anomaly tokens 插入 frozen ViT 並做多層 patch scoring；DVT-AD（Wong et al., ICASSP 2026）的題名與 Crossref 紀錄確認其為以 simple self-distillation 做視覺 UAD，但本輪未取得全文，不推斷更細的特徵機制。這些方向與此處無訓練、時序窗內自校準設定不同。使用者提到的「DVT」縮寫未能唯一確認；DVT-AD 是目前可核實的同名候選，若指另一篇應另補全名。
