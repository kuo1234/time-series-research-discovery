# tail_preserve 軌交接筆記（#94 第二階段）— 提前收尾

> 狀態：**未完成，無任何實驗結果**。Owner 要求額度限制下立即停止；本軌沒有啟動任何 kuo／lab 作業、沒有任何 CLIP encode，也沒有任何 geometry 表。以下所有「數值」只有 smoke 檢查，標 provisional。

## 1. 已完成
1. 讀完共用背景、第一階段文獻備忘／真實適用性報告、設計說明、i94_pipeline／fixture／geometry／semisyn 程式。
2. 解開第一階段分數 tar（`i94_scores_meta.tar.gz` → out_inj／out_nat／out_fix，含 42 序列 OWN／D1／FIX0 的 M0／OEWK 分數與 meta）。**計畫重用**這些分數當真實 semi-syn 的 OWN／D1／FIX0 基線，只需 encode 候選方法（需先核對 NPZ digest 與 run_summary.scores_manifest）。
3. 實作尾端保留正規化器 `tp_norms.py`（只依賴 numpy/scipy 與 i94_pipeline.Normalizer）：
   - 共用契約：先 scipy linear detrend（與 OWN／D1_SAFE 同；非 robust，長 shift 會移動趨勢線，是已知混淆）。
   - 尺度估計：σ = 1.4826·MAD(y)（不用 min/max/分位數，不受 ≤9% 的長事件污染）；MAD=0 時依序回退 IQR/1.349 → (q95−q5)/3.29 → range/6 → 常數畫布，並記錄 `mode`。
   - 映射：`AsinhMM(a)`（asinh(u/a) 後對轉換後序列做 min–max 至 [0,1]）、`PwlMM(b,rho)`（核心線性、尾端斜率 rho 的連續單調分段線性）、`ClipMM(k)`（ViTST 式 MAD 截斷，僅作對照）、`AsinhFixed(a,U)`（固定畫布 ±U σ，超出裁切）。`tp_norms.make('ASINH_a0.5')` 等字串工廠。
   - 設計論點（尚未驗證）：asinh 之後 min–max，畫布對強事件幅度只剩對數敏感（強事件由 10σ 變 100σ，核心斜率只縮約 38%；OWN 是線性縮 10 倍），且不裁切，因此預期對長強事件（D1 失效處）仍有回收、guard 不掉；代價是強事件形狀被壓縮。
   - smoke（provisional，僅一條 DEV base 的 WS|SPIKE4_a0.4|SHIFT128_a3|FAR）：OWN、D1_SAFE、ASINH_a0.5、PWL_b2_r0.125、CLIPMAD_k3、ASINHFIX_a0.5_U20 皆輸出有限值，範圍分別 [0,1]、[0.093,0.906]、[0,1]、[0,1]、[0,1]、[0.117,0.743]。這只代表「能跑」，不代表任何效果。
4. 撰寫 `tp_geometry.py`（不 encode 的像素預算分析：weak_px、渲染版 weak_px_render、strong_excess_px、strong_sat_frac、strong_px、normal_band_px、band_shrink、drift_px；12 個映射 × DEV 30 base × 4 弱 × 7 強 × FAR/SAME）。**尚未成功執行**：唯一一次嘗試因為和寫檔同一個並行區塊而 import 失敗（race），並非程式錯誤，但程式本身也沒有被跑過，可能有 bug。

## 2. 尚未完成（依序）
1. 跑 `tp_geometry.py`（本機，spawn Pool；先 `python -c "import tp_geometry as g, i94_fixture as fx; print(len(g.one_base((fx.bases('DEV')[0],1))))"` 確認能跑，再 `python tp_geometry.py geometry_tp.csv 6`）。依 weak_px、strong_excess_px、strong_sat_frac、drift_px 挑 1–3 個映射（預期 ASINH_a0.5 與 PWL_b2_r0.125 為主；ASINHFIX 用來看固定畫布是否優於資料決定的畫布）。
2. 實作等 compute 基線與分數層融合：D1+OWN 平均（兩者本來就會 encode，不需額外成本）、OWN(x) 與 OWN(−x) 的翻轉平均（需額外 encode，可只做 10 base 並宣告）、候選＋OWN 的雙視角。分數需先做每條序列的 robust 標準化（median/MAD）再平均／取 max；此步驟尚未設計成程式。
3. 數值 kNN 基線（detrend＋MAD 標準化後的子序列 kNN，m 對齊事件長度；點分數取覆蓋該點的子序列分數）尚未實作。
4. kuo 上 DEV 30 base 的 encode：每個 normalizer 約 1,470 次/（base，未去重）× 30 ≈ 44k；建議 job ≤60k，一個 normalizer 一個 job；run root 預定 `~/i94_p2_tailpreserve/`；執行前先 `ps -eo pid=,args= | grep python3`。**目前 kuo 上沒有本軌的檔案、job 或 run root**（我只做了一次 `ps`/`ls`/`nvidia-smi` 唯讀檢查，當時 GPU 閒置、無 python3 作業、`~/i94*` 不存在）。lab（RTX A6000）完全未接觸。
5. 真實 42 序列 semi-syn：需把 `i94_semisyn_run.py` 的 `build_series`／`place`／`select` 邏輯搬到 `i94_pipeline.ViT4TSScorer`（其 `score_images` 對 T=1440 有 assert，需 subclass 成變長視窗；stitch 已泛化），只 encode 候選；再用 `i94_semisyn_eval.py` 評估，並檢查自然序列 ratio_q≥4 子集（n=32；D1 在那裡 −0.12）。
6. 評估：`i94_eval.evaluate`（local／halo weak AP、guard、held-out FAR、recall@FAR、VUS-PR），校準用 ≥4 條正常序列池化（fixture 的 N0–N3），base 為單位配對 bootstrap。
7. 報告 `tail_preserve_report_i94.md`、凍結候選建議。

## 3. 檔案位置
- 本軌新增程式：`tp_norms.py`、`tp_geometry.py`（已存為 artifact）。
- 其餘依賴程式為第一階段 artifact（i94_pipeline／i94_fixture／i94_eval／i94_semisyn_*／i94_common；artifact id 見任務說明）。
- kuo／lab：無本軌 job id、無 run root、無已完成部分。

## 4. 下一位接手者的第一步
把 `tp_norms.py`、`tp_geometry.py` 與第一階段 i94_*.py 放在同一資料夾，先確認 `python -c "import tp_norms"` 與 `tp_geometry.one_base` 可執行，再依 2.1 跑 geometry（純本機、不 encode），看表再決定是否值得花 kuo 額度；如果 ASINH 在長強事件（SHIFT128_a3、BUMP64_a3）的 weak_px 與 strong_excess_px 沒有同時優於 D1_SAFE，建議直接記錄 no gain 並停止本軌。
