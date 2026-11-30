# I96 P1｜共同 reference 最小辨識：凍結規格

授權：[PR #97 二審](https://github.com/kuo1234/time-series-research-discovery/pull/97#issuecomment-7268962104)，基準 `539aa75`。這是已曝光 DEV 的機制 pilot。固定樣本、運算臂與 parity 規則後才執行。

## 樣本與預算

- `fx.bases("DEV", n_per_gen=2)` 原順序（兩個 seed × AR2/SEAS/RWS，phase 0–3）；從原 53 條件取 `SPIKE4_a0.4`／`SHIFT32_a0.4` × `SPIKE4_a5`／`SHIFT128_a3` × SAME／NEAR／FAR，以及對應 W/S、N0/N1/BEN_LVL/BEN_AMP。每 base 24 條，合計 144。逐條核對 sealed Stage A metadata/labels，並記錄重建 raw 雜湊。
- Stage A 的 OWN、W240/stride60、240×240 renderer、原權重與 layer 12。每條 21 張 global + 84 張（60 欄 crop 水平 nearest ×4）tile。首條 `AR2_202612010001/N0` 同時計入 smoke 與正式批次。上限 **15,120 images**，0 training，不以 teacher cache 替代 inference。若中斷，保留 ledger 與現有 cache；預設拒絕重編已送出的條件。
- 固定 CUDA GB10，float32 token，batch size 64，保持原 window-major、tile-major 與 row-major 格點。每條保存 P `(21,15,15,896)`、T `(21,15,60,896)`；以 manifest 記錄 raw、label/meta、render、tokens、NPZ、checkpoint 及執行環境 SHA/版本。
- 每條對 sealed `BASE_P/TINT_P/TILE_P/JOINT_P` 重放；預先採 max point |Δ| ≤ **1e−5**、mean |Δ| ≤ **1e−6**、Spearman ≥ **0.9999**（逐值相同的常數序列視為 1），有事件時 point AP/VUS-PR |Δ| 各 ≤ **0.01**。理由：容許 cuda kernel / batch rounding（歷史整批平價約 2e−7）、但拒絕格點／排序偏差。先過 smoke，再完成全部 144 條；任一不合格不做機制解讀，容差不作事後調整。

## 比較

輸入為同一份細化 global G 與 tile T，分別 L2 normalize；使用 FP32 cosine distance `0.5*(1−cos)`。只在兩窗不相交（`abs(i-j)>3`）的 reference view 上，row-major 900 個 candidate，k=3，兩支各半：

| 臂 | 順序 |
|---|---|
| V `INDEP_VIEW` | 兩分支各自做 token min、view kth，再平均 |
| I `SHARED_VIEW` | 同 view 內各自 token min，平均後做 view kth |
| J `SHARED_TOKEN` | 同 view／同 token pair 先平均距離，再取 token min 及 view kth |

三臂同樣使用 `grid_to_window_vectors`、`stitch`。J 應與原 normalized concatenation OEWK 等價；直接核對 grid 及 stitched score（max |Δ| ≤ **3e−6**）。拒絕 zero/nonfinite 特徵。`D_J−D_I` 與 `S_J−S_I` 數學上非負，`S_I−S_V` 沒有固定符號。所選第 k view 可改變；projected score 差不等於投影前 gap 的 readout。主動略過 argmin 身分診斷，以免 ties 的任意索引誤判。

主要比較 J−I、I−V、J−V、J−ZFUSE_P/TINT；後兩者用隔離於機制比較的既有 `robust_z` 等權分數控制，另列 BASE_P／TILE。原 evaluator 報 WS/W/S、weak/strong/position slices，逐 base 配對及 2,000 次 base bootstrap。名目 1% FAR 由同臂其他 5 bases 的 N0/N1 設定，同報 N0/N1/benign 實測 FAR、recall/coverage/joint recall，不以 72 WS 條件或 tokens 為獨立樣本。不混用舊 30-base threshold。

Gap 對每條件報 per-view gap、post-k gap、projected score 差的描述統計。token 時間歸屬使用 view start + tile centre 附近四點的名義時間支援，按 weak/strong event、其 ±240 halo、其餘背景；另列 N0/N1 及 benign。用每個事件原時間格點在同條件 WS/W/S 與同 base N0 對照，固定 query windows／phase、時間欄、rows、eligible refs 及 coverage。此診斷不以標籤改搜尋。報告先判排序及固定操作點，再解讀 gap。

未另外加入 real、R2/B6/R4、decoder、multiscale、JBU 掃描或 CONFIRM。先由六個 base 判 `scoped hypothesis`／`inconclusive`／停止現有 shared-token 候選；不依結果擴大樣本。
