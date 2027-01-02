## 實作、規格取捨與重現

- `groups_v2.csv` 的 559 個 retained_id；group_id 依 UTF-8 SHA-256 排序，各半 113 組。分層沿用 B0 資料集及整條事件數；指標只用測試段，無事件不入配對。先對同條取差，再組內平均、組等權。每項用 S7 `paired_group_bootstrap` 10,000 次，seed 202712161000，百分位 95% CI；門檻套用全體及三層未四捨五入的 VUS-PR。
- 線性 detrend、FFT 自相關除以 lag 0，不作樣本數修正；先找含兩側鄰居的局部峰再篩閉區間，同高取短，round 半整取偶。漂移從測試第 60 點起每 60 點，用截至該點的完整 L 點（可跨前綴），不足 L 跳過，沿用 detrend；連三輪均離現值 >5% 且三候選最大不超過最小的 1.05 倍，採第三輪值並重置。以決策點標籤分正常／事件，每萬點分母為可靠序列測試點總數。決策落盤後才讀 label。
- FIX240 直接讀 lab 的 S7 B0 分數副本。**與原執行構想不同**：P2 快取 `[N,15,896]` 已做欄平均，S7 串流沒有持久化的 225 位置 token；全序列正規化的 token 也無法還原前綴正規化。故依 §3 重編 FIX240-PREF，前綴擬合線性趨勢與殘差 min-max，套用全段，超界由固定 y 軸裁切。前綴代價同時包含正規化、PCW、參考庫改變。
- `encode_s7_tokens.load_encoder`、上游 0be0fc5、ViT-B-16-plus-240 laion400m_e31、FP32、batch 32；`encode_image` 只略過不使用的額外池化。S4 `render_views` 沒有重取樣，但 W 同時控制畫布和資料長度。改為固定 Agg 240×240、直接連 W 個點，線寬 1、星號 .1；`test_visual.py` 在 W=240 比較 12 個視窗逐像素相等，並檢驗 W=868 單點尖峰。每條相同 W、同正規化的臂共用結果。
- S=60，完整窗起點從 0 開始。離線 `fit_pcw_official`；PREF 依 `center_positions`、`fit_zca` 拆開擬合和套用，225 位置均值及共用 896 維 ZCA（收縮 .1）只從前綴完整窗估計。S7 `reference_ids` 最多均勻 1,500 窗，`score_patch_grid_variants` B0 x30，起點距 ≥W；只查詢覆蓋測試的窗，最早查詢若不足 3 個合法前綴參考，整條該臂排除，不補值。
- 15×15 分數雙線性展開至高 240、寬 W，欄中心在原始座標 `start + (j+.5)W/15 − .5`；沿用 S4 上方四分之一高分列平均、重疊平均及尾端斜率外推。S7 平行 harness 對已切段的原始值、標籤和分數呼叫 `s4_metrics.evaluate_one`；候選自測試段起 W/60、NMS 間距 ≥W/2、1% 向上取整。
- lab `~/explore_2612/S12_PERIOD/` 使用同層唯讀 `S7_SRC_RERUN` 的 code、core、venv。另放 groups_v2.csv、上游 src 與 UPSTREAM_COMMIT、model.pt（SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`），pinned 使用 open_clip_torch 3.2.0、matplotlib 3.10.7。先 `source env.sh`、`"$py" period.py`；再 `nohup setsid bash run.sh >run.log 2>&1 </dev/null &`。`results.json` 含兩半交叉分層、可用數與所有配對；`series.csv` 為逐序列結果。
