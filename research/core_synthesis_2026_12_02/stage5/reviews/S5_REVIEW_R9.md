# S5 審查 R9：Stage 6 v1 與 P5 修正案複審

> 來源：Owner 以網頁版 GPT 對 HEAD `97bbdbaf` 所做的複審，2026-12-09 貼入對話。以下為條目摘錄；原文圖示省略。審查者唯讀，未執行模型、未讀 EDB 標籤；尚未提交的遠端轉換器、正式名冊與 P5 結果不在驗收範圍。

**判定：CONDITIONAL ACCEPT。** Stage 6 方向接受；W1a 基本接受；W1b 仍須修正；W2-Q／W2-R 補齊控制契約；W3-mini 接受；P5 開發維持既有設計；EDB 解封的實作尚未完成。R8 的條目已確認寫入。審查者表示：完成下列 v1.1 修訂後，除非研究問題或主要判準再改，不需要再做一輪全面審查。

## 回答作者的六個問題
1. **W1b【嚴重】**：同相位 vs 半週期 donor 的局部輸入本身可能不同（波峰變波谷）。改成**平衡 2×2**：兩種局部波形 u0、u1 × 兩種正常情境 c0、c1，同欄局部輸入完全相同，只改外部情境；C_ctx = [s(u0,c1) − s(u0,c0) + s(u1,c0) − s(u1,c1)] / 2。另：固定 ACF 峰值選擇、相位定位與 donor 搜尋範圍；驗證中央目標 patch 的局部像素在配對間相同；context 裁切臂用相同 240 點渲染尺度加固定遮罩，不把短視窗放大；一階差分偵測器太弱，加振幅、曲率、局部頻譜或小型 raw-patch probe；不能因 AUC CI 含 .5 就認定無局部偽影，應報告所有組與通過事前品質契約的子集，不依結果刪素材。regime 型來源列為未來擴展。
2. **錨點 IQR【中】**：11 個偏少，但改 MAD 也不能解決小樣本與重疊。保留 IQR 為主要尺度；MAD 為固定敏感度分析；有足夠長度時依事前規則擴充錨點；必報原始距離／logit 差。z = (s_arm − s_A) / max(IQR_A, ε_M)，ε_M 由獨立技術校準或訓練折事前確立；報告低 IQR 組數、各組尺度、leave-one-group-out。0.25 IQR 是 pilot 的操作化門檻，不稱普遍實質差異；z 不是傳統 z-score。
3. **λ = 1.0【中】**：接受固定 λ 與 margin，不搜尋。但要固定 reduction：各項先對有效位置平均、再依來源組等權；教師 Q1 用同一訓練折的固定 checkpoint、stop-grad；固定每種配對的取樣數、步數；記錄各項 loss 與梯度 norm（描述）。不建議讓 loss 在第一個 epoch 數值相等。**【嚴重】Q3 sham**：視窗外 nuisance 在固定 renderer 下不改變輸入，hinge 恆為 0、無梯度，不能排除「多一種正則化」。視窗外 sham 改作 W0 的技術負對照；W2 的 Q3 改為「相同規模、非特異性、標籤保留的配對約束」（有實際擾動的 benign context 變化）；各臂共用訓練素材（Q1 也看相同的介入資料與基本監督）。
4. **W1b 適用組太少【中】**：Q 判決拆開——W1a 支持＋W1b 支持→完整 W2-Q；W1a 支持＋W1b 樣本不足→可做**狹義 anti-halo pilot**（只用 nuisance 與 preserve loss，不宣稱學會保留有意義的 context）；W1a 支持＋W1b 有充分證據顯示無效→不做完整選擇性方法；W1a 不支持→不投入 W2-Q。備用分流須現在寫好。Q 路徑的複合檢定：W1a、W1b、context 裁切對比都必須成立，用最大 p 值作交集檢定，再與 R 路徑 Holm；不能從三個 Q 對比挑最顯著者。
5. **W3 只用 30 組【輕】**：作 pilot 足夠，不足以證明骨幹優越性（組級差值 SD .10／.15／.20／.30 時，95% CI 半寬約 ±.036／.054／.072／.107）。預先指定主要對比 CLIP−DINO、CLIP−Random ViT、CLIP−Raw；同 30 組；隨機 ViT 兩個 seed 先固定方式彙整，不當兩倍樣本。
6. **EDB【建議】**：P5 若通過開發閘門，照原計畫完成 EDB 轉移測試，不為 Stage 6 中途取消。EDB 的 ST／T 標籤未必適合 Stage 6 的機制問題。P5 STOP → 不評分，Owner 可重新分配；標籤契約或使用權未通過 → CONFIRM_BLOCKED；TRANSFER_SUPPORTED 不稱獨立確認；TRANSFER_HARMFUL 保留負結果、不再修補 P5。51 筆 × 45 段約 152 萬次 encoder forward；若 Owner 認為成本太高，可**現在**以資源決策取消並登記為確認受阻，不能等看過表現再決定。

## 額外發現
- **7.1【嚴重】【事實】** HEAD 的 `strict_convert_record()` 仍有 `if annotation.chan != 0 or annotation.symbol not in {'"', "NOTE"}: continue`（`unseal_edb_p5_after_score_freeze.py:418–461`）；codebook loader 主要用 aux 字串，不是完整的 symbol × aux × channel 契約（`:838–894`）。E1-E 的設計接受、實作未驗收。詞彙掃描只應輸出格式與白名單核對結果，避免原始 aux 字串含數值、位置或記錄資訊；要核實的是 EDB 實際使用的格式語意。
- **7.2【中】【事實】** 名冊生成器已固定 30 群／38 筆 QTDB 排除＋1 群曝光，剩 48 群／51 筆；但 GitHub 上 `edb_p5_roster_v1.csv` 仍是舊版（90 列全 INELIGIBLE），receipt 記 0；新生成器尚未輸出 E1-E 的兩個欄位。
- **7.3【中】【推論】** P-REF 改用 z 後，H5a 方向性檢驗容易轉換；但 H5c 的「正常重複誤報增量 .05」原是百分位單位，不能直接當 .05 IQR；H5b 的 TDR、ΔR3 是代理特徵本身的變化，不應和模型分數尺度混用。補原判準／新判準對照表、逐一指定單位；保留原版與修正後兩版結果，記錄修正當時是否已取得任何結果。

## Stage 6 的兩個判準修正
- **W1-R**：除了 z(DF) − z(R1) > 0，還要求 R1 相對 A 臂確實下降（預定幅度），以免只是 DF 抬高分數。
- **W2-R**：保留 C − B 作為額外 go 條件或實用性守衛；只有 C − C-shuffle 成立不足以證明完整配對特徵值得加入。

## 最後清單
Stage 6 開跑前：W1b 平衡配對；IQR 下限與敏感度；W1-R 實際遮蔽判準與 Q 分流。W2 訓練前：Q3 sham、loss reduction、相同資料監督；W2-R 保留 C−B 與 C−C-shuffle。EDB 準備前：Owner 確認使用權與分配。EDB 解封前：真實標籤 codebook、轉換器與測試。EDB 評分前：新名冊、兩個血緣欄位與 hash 收據。P-REF 判定前：逐項固定新舊尺度與門檻，保存兩版結果。
