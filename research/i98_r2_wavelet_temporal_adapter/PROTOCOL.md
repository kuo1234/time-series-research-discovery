# #98 R2｜預先固定的探索契約

起點 `006768f3a4755e1f73277e050c13c026c4649181`（main，不疊加 Draft）。#97 固定 `652cd67175e926cc6da7867aba9afd71e0940b5a`；#95 固定 `7affc7d8f179b61f20b0818812f8fb4d30b0a83f`。只讀已曝光 DEV／REAL，R2 頻率夾具也只作探索；不生成 #94／#96 CONFIRM。

## 要辨別的三件事

1. 不改 CLIP 的完整 `BASE_LMP` 路徑，獨立數值分支能否改善它不擅長的端點？
2. 時頻效應能否超過**相同輸入、時間支援、特徵維度、尺度、參考集合與讀出**的 ordinary filters？含 recursive undecimated Haar、endpoint dilated differences 和普通 FIR。另報不等支援的固定 diff、raw/zn、#95 kNN 對照；其目的是檢查簡單的實用解釋。
3. 固定等權的分數融合已能解釋多少？只有若 Haar 相對匹配 FIR 有可歸因優勢，且真實或新頻率夾具出現與 LMP 互補的事件族，才值得再做 adapter。未過不追加訓練/超參數掃描，也不把負結果擴大至所有小波。

## 固定測試與對照

- 首輪：封存 #94/96 DEV 的 30×53 全條件（P1 六 base 納入）；完整原 `BASE_LMP` 和 `BASE_P`、TILE 與 #95 數值對照來自同條件、同 prefix 的 sealed scores。核對原資料、標籤與 score manifest。新數值分支不過 OWN，保留簽名與時間局部振幅。尺度由無標籤整條序列估計，不使用 pristine clean 或異常位置。
- 同一序列上點中心對點中心 profile：五 band，2／4／8／16／32 點 nominal support、同 padding 與對齊、相同 robust per-feature scaling；最近 3 個參考點的 L2 距離平均，排除時間距離 `<240` 的候選。各數值 filter bank 的候選集相同；ViT4TS 本身仍是 window-disjoint OEWK，兩種方法的候選幾何並不相同，不以融合結果做 feature-level 因果推論。離線使用雙向上下文及整條序列。
- Numerics 節制：另列一階 diff、32 點 rolling residual、標準化 raw 32 點 profile 及歷史固定 NUM 基線。融合按原 #96 `robust_z`，以固定 1/2 ＋ 1/2 規則組合完整 LMP 和各獨立分支；P+Haar 是讀出控制；Haar score 固定循環位移 120 點為分布不變的否證控制，存在 wrap 與非局部 regime shift，不能單獨做因果識別。沒有按事件寬度選 arm，沒有調權重。
- 另生成可重放、固定 seed 的局部頻率／相位／burst 合成 fixture，報實際 RMS/振幅/差分難度及 noise 對照。先跑獨立數值比較。若需要以相同 fixture 檢查 relative CLIP 讀出，僅建立 global W240/stride60 layer12 cache（每條 21 張，無 tile/B6/CONFIRM）；沿用原 renderer/weights/OEWK，不訓練任何路徑。
- REAL 只作已曝光的 0-encode 外部核對：若 DEV／新頻率 fixture 有相對固定 LMP 的實用線索，重用 Stage C 245 條；以 `T/Tc` 與 score prefix 一致，原 timestamp row order 與 event-ID 切片。即使其中某組得分大增，也不能稱有真實頻率事件驗證。沒有合法 REAL normal 庫，不事後造 FAR。
- DEV/新夾具按 base 配對（同條件才取差），REAL 按 series 配對；原 i94 evaluator tie-aware point AP、VUS-PR window=16（無 point adjustment），local/halo、校準 recall、coverage、實測 FAR/episodes。名目 1% calibration 使用其他 base 的 N0/N1、各臂分開，按 base 對 bootstrap，REAL 按 benchmark／series。報 guard 及事件族差異，CI 不等同全域等價檢定。

表中區分 ①相對 LMP 的實用改進 ② Haar 相對等支援普通 filter 的增益 ③相對簡單融合的額外交互增量 ④論文新穎性。若只證明 ①，記為探索性實證結果。

### 數值頻率探針後的分支決策

新頻率夾具三族的數值結果呈現「多尺度優於單 diff、Haar 未勝同支援普通控制」的線索。停止新 adapter／訓練；為區分這個負結果和相對完整 LMP 的實用互補，對**原 60 條、12 個 base**全數建立匹配的 LMP/P 參照；預算 **1,260 global image encodes**。同一批數值分數和原先固定的等權融合重新評估；不調 recipe、seed、寬度或權重。

30-base DEV 的固定 `LMP_HAAR` 相對 LMP 有 WS VUS／local 與 weak recall 增益、但有 point AP／halo／strong coverage 代價。這足以檢查**實用取捨**，故重放既有 Stage C 的 A3/A4/NAB，保留所有原固定臂、相同 timestamp/prefix、0 REAL encode；不按 benchmark 選融合或宣稱端點交互。

### 看到首輪 DEV／REAL 後，附加一次 score-only 反證

凍結一個**探索性、事後提出**的 LMP 情境交互：令 `l=robust_z(LMP)`、`h=max(robust_z(local),0)`，將 `l>1` 的指示值以 61 點均值（既有 stride 60 加中心，兩端 edge pad）估計視覺高分支援 `a∈[0,1]`。`GATED=l+(1−a)h`，在持續高分的內部退回 LMP、僅在短或不明顯區域讓 local 分支補分。對照 `POS=l+h` 以分離正半軸裁切、同函式 FIR guide、Haar 固定 120 點位移及原等權融合；不用標註選 `a`、權重或 window。可能壓抑與長強事件共存的弱異常，必須同報。DEV／REAL／頻率均用原分數重放，不再編碼、不訓練、無確認性資料；若沒有一致地改善實用取捨，不重試規則。

Reviewer 另指出新數值分支的全 T 參考與 LMP 的 Tc window bank 不同；附加固定 `--prefix-local` 敏感度，僅重算新數值分支，避免將未計分尾端加入其 filters、尺度或候選。另列不含 `art_` 的 NAB subset 作來源診斷，不改原主比較。
