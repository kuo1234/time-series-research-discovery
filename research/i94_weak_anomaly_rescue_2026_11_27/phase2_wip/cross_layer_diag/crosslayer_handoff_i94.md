# 跨層互補軌（Raw guide 與匹配診斷）交接筆記 — #94 第二階段

> 狀態：**依主代理指示提前收尾，實質研究大多未完成**。以下所有內容皆為 provisional；尚無任何 ViT4TS 結果，也沒有數值基線的評估結果（只產生了分數）。

## 1. 已完成
1. 讀完共用背景、fixture_design 說明、i94_pipeline／fixture／eval／semisyn_run／common 原始碼、文獻備忘錄中 C4（raw guide／跨層）條目。
2. 設計（尚未實作 encode 部分）匹配診斷：query ∈ {OWN, FIX0}，memory ∈ {OWN(自序列)、FIX0(自序列)、CLEAN(同 base 的 N0 渲染)} 共 6 格；只需 OWN(x)、FIX0(x) 兩組影像的 token（與 FULLFIX 相同，無額外 encode），在 token 層實作 cross-arm（M0x：memory = Pm 全 21 view 的 median；OEWK-x：query view i 對 memory view j，|i−j|>3 取 k=3）。Pm=Pq 時必須與現有 M0／OEWK 逐位相同（待做平價測試）。Halo 分析：同一 memory 下比較 Q_own vs Q_fix 的 halo 點（強事件 ±16 外、±240 內）分數相對 N0 的升幅。
3. 實作 0-encode 數值基線 `p2x_numeric.py`：detrend + MAD 尺度；subsequence kNN（m∈{4,16,32,64}；k=1、k=3、z-norm k=1；排除區 |i−j|<m；點分數＝覆蓋子序列的最大值）、diff1、local z（33/129）、volatility（8/32）、level（16/32/64）、range（16/64，「PAI 式幅度旁路代理」——**不是**對 PAI 2606.08935 的重現，未讀其原始碼）、以及 label-free 的 `knn_ens`／`knn3_ens`／`num_ens`（跨尺度 robust-z 取 max）。注意：m 對齊事件長度的 kNN 使用事件長度的 oracle 資訊。
4. 通用評估框架 `p2x_eval.py`（沿用 i94_eval 與 smoke_eval 的校準／配對邏輯；校準：pooled_other_bases_normal 為主、pure_normal 為輔；oracle 方法可用 SPEC 指定以 OWN 的正常序列校準）。
5. **已執行**：`p2x_numeric_run.py DEV ../num_dev CORE`——DEV 30 base × 68 條件（POS_CORE，STRONG_CORE，WEAK_CORE；共 2,040 條序列）× 25 種數值分數，本機 12 process，76.8 s，0 次 CLIP encode。分數與標籤已打包為 `crosslayer_num_dev_scores_meta.tar.gz`（內含 `num_dev/scores/<base>.npz`，鍵 `num:<name>|<cond>`；`num_dev/meta/<base>.json`）。**尚未評估**（下一步見 §4）。
6. 僅在極小範例（1 條 W|SPIKE4_a0.4，AR2 seed 202612010001）上看過 ap_all：knn1_m4 0.511、vol8 0.893、knn_ens 0.511、num_ens 0.417、knn1_m16 0.25——單一序列、僅為 sanity check，**不可當作結果**。

## 2. 遠端工作與路徑
- **未啟動任何 kuo／lab 的 encode 或 job。** 僅用 `call_command` 做唯讀檢查：kuo 上當時沒有 python3 工作在跑；GPU 閒置；沒有找到第一階段的 i94 run 目錄或 sha1 快取（job workdir 可能已清掉），本軌尚未建立 ~/i94_p2_crosslayer/。
- kuo 資源：CLIP 權重 ~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt；VLM4TS src ~/vlm4ts_phase_r/VLM4TS/src；venv `source ~/vlm4ts_phase_r/venv/bin/activate`。
- lab：未碰。

## 3. 檔案
- 程式：p2x_numeric.py、p2x_numeric_run.py、p2x_eval.py（本軌新增）；其餘沿用第一階段 i94_*.py（artifact 見共用背景）。
- 資料：crosslayer_num_dev_scores_meta.tar.gz。

## 4. 尚未做（依序）
1. （本機，0 encode）解壓後以 `p2x_eval.eval_all(S, M)`（S[base][method][cond]，M[base][cond]）評估 DEV 30 的數值基線：local weak AP、halo AP、SHIFT128_a3／BUMP64_a3 長強事件條件、強事件 guard、N0/N1/benign 的 held-out FAR、event recall@FAR、ap_all/VUS-PR；以 base 為單位的 paired bootstrap（ev.paired_bootstrap）。注意：eval_all 目前預期的 conds 含 POS_CORE；與 ViT 方法比較時需限制在 SAME/FAR（POS_LITE）或補跑 ViT 的 NEAR。
2. 回答核心問題：長強事件＋弱事件共存下，數值基線（尤其 knn_ens／num_ens，不依賴事件長度）是否已解決問題？若是，記為 ViT4TS 改進 novelty insufficient。
3. （kuo）建 ~/i94_p2_crosslayer/，上傳 code，寫 cross-arm 打分器（建議在 GPU 上算 pairdist，否則 CPU 打分每序列約 1 s×6 格太慢）；先在 SMOKE 6 base 做平價（Pm=Pq 與 M0／OEWK 逐位相同），再 DEV 30：OWN 與 FIX0 影像，POS_LITE×STRONG_CORE 約 45k encodes（單 job ≤60k）；D1_SAFE 另一個 job。
4. view 層級 halo 分析、真實 42 序列 semi-syn（需在 kuo 重建注入序列：沿用 i94_semisyn_run.build_series／place）。
5. 僅在診斷顯示 renderer 丟失資訊且數值基線不足時，再試 ViT4TS 分數 + robust 數值殘差的 rank 融合，並以等 compute 融合基線（OWN+D1 rank 融合，2× encodes）比較。

## 5. 下一個接手者的第一步
解壓 tar、跑 §4-1（本機約數分鐘，完全不需 GPU），先看 `knn_ens`／`num_ens` 在 SHIFT128_a3／BUMP64_a3 + 弱事件的 local weak AP 與強事件 AP，決定是否還有繼續 encode 診斷的價值。

## 6. 對外限制聲明
- 本軌沒有 CLIP 結果；對 1–5 項任務要求，只完成「數值基線分數生成」與設計，其餘皆未完成。
- CONFIRM 種子未生成或使用（僅 DEV）。
