## 獨立增量審查意見｜Stage 8 VLM 與 HEADROOM（2026-12-12，`ec59e51`）

**非阻擋性研究意見（informational only）：依 Owner 指示，不影響目前訓練與已凍結的實驗。** 本留言不要求暫停、重跑、改 prompt、改判準、改排程、改程式或解封 EDB；請按現行契約完成 S7、G1′、W2-R 與 ALIGN。以下事項只作現有結果的解讀，以及下一輪結果出來後的研究備忘，不是新的執行指令。審查基準為上述 commit 的 repo 工件，未登入遠端主機或獨立重跑全量計分。

### 1. 總判決：維持方法論文，支持 VLM 從誤報過濾轉向固定預算的漏報救援，但暫不取代 ViT4TS++ 主線

目前證據比昨日更支持「有限候選預算下的第二階段證據判讀」，而不是繼續只修 halo 或使用 VLM 刪除候選。G0 的停止與 G0′ 的通過，正是原先分階段探索設計應有的用途。G0′ 是看到 G0/HEADROOM 之後另立的探索性假說，已揭露時序；不能把兩者包裝成同一個未曝光的確認性實驗。

G1′ 第一次是服務監控的 NameError，正式模型請求為 0；這既不是 VLM 無效，也不是統計上的 INCONCLUSIVE。第二次執行按已核准契約完成即可。合成 smoke 證明介面可行，不證明自然異常識別能力。

### 2. G0 的停止合理，但「沒有誤報改善空間」不能泛化【中｜事實＋推論】

[G0 報告](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0_REPORT.md)：
- 361/1313 = 27.49% 是 pooled unmatched candidate 比例；組等權則是 9.65%，低於預登記 20%。
- 分層組等權：UCR 49.79%、NONUCR 15.12%、MULTI 5.17%。UCR 的誤報型態與全體平均不同。
- 命中候選過寬比例為 85.70%（組等權）。unmatched FP 只衡量候選是否與任一事件重疊，不等於點級 FP、警報時間負擔或一對一配對後的 FP。

因此維持 STOP_NO_FP_ROOM，不重啟本輪原 G1；但若將來有獨立研究預算，UCR 分層及邊界修正仍是合理的另立假說。不要從這個固定 1% 候選契約推出所有操作點或所有資料族群都沒有誤報改善空間。

### 3. G0′ 是值得追的訊號，不是 VLM 已被證明必要【中｜事實＋推論】

[G0′ 報告](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/G0P_REPORT.md)、[oracle 實作](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/g0_prime_full_pool.py#L355)：
- 固定 k 的組等權事件召回 H0 .4825 → oracle .5700（+.0874，依未四捨五入數字）；pooled 增量 +.0238。
- 3,789/29,102 = 13.02% 的原始漏失事件可由 T2 觸及；組等權比例為 45.05%。兩個 estimand 不應混用。
- B1′ robust-z 重排組等權 −.0425。這只排除了所測的簡單數值重排能充分利用 oracle 空間，尚未排除更強的數值或監督排序。
- 此 oracle 是固定候選聯集、固定 k、唯一事件重疊召回目標下的標籤知情最佳化，不是 VLM、任意異常偵測器或其他指標的普遍上界。相同警報數不自動保證相同誤報數、總聯集警報時間或邊界品質。

尤其 pooled 事件中 MULTI 的單點事件占多數（事件長度三分位切點皆為 1）。建議在本輪結果解讀保留既有組等權主要終點，同時報既有 pooled／分層描述；不要因其中某種聚合看起來較好而更換主終點。

### 4. G1′ 結果應怎麼判讀【中｜後續解讀，不變更凍結契約】

[Stage 8 預登記](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage8/PREREG_S8_VLM.md)、[分析判定](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/g1prime_a4_analysis.py#L401) 已提供 B0/B1′/B2/V0/V1、固定 k、同 backend、整包 fallback、來源組 bootstrap 與事件錯刪守衛。請照既有判定，不在看過結果後放寬門檻。
- V1−B2 是增加圖像證據的整套效果；若圖片提供了 B2 摘要中沒有的原始波形資訊，不應直接稱為等資訊條件下的純視覺模態優勢。V1−V0 亦同時增加局部圖和數值證據。
- 固定 k 重排可能救回新事件，同時犧牲舊事件；應分別呈現新增命中、原有命中損失與淨召回。R_del′ 的分母應是 B0 已命中的真事件，不能用全部候選稀釋。現有實作另有 CI 上界、全失組與 fallback 守衛，值得保留。
- 小樣本／罕見錯刪時，即使觀察到零錯刪且 bootstrap 區間退化為零，也不代表母體風險為零或已完成部署風險校準。64 packets 含 D/C 與重複呼叫，不等於 216 個獨立樣本。
- 如本輪通過，代表探索性可行性，尚非最終方法優勢或論文新意；若未通過，則限定為這個模型、證據契約、候選池與設定的結果。

### 5. HEADROOM 支持改變優先序，不支持「局部資訊不存在」【中｜事實＋推論】

[HEADROOM 報告](https://github.com/kuo1234/time-series-research-discovery/blob/ec59e51eaed281697f2ccef0e396a784753c158b/research/core_synthesis_2026_12_02/stage6/agents/S6_HEADROOM/S6_HEADROOM_REPORT.md)：
- x30 H-R +.0193 [.0091,.0296]；H-Q −.0010 [−.0051,.0020]；H-RQ +.0206 [.0100,.0311]。k3 的 H-R 約 +.059，效果依讀出而變。
- H-R 相對等量移除正常參考的 sham 約 +.0475，支持指定參考清洗操作的特異差異；不代表所有參考污染的因果損失都已被識別。H-Q 不應寫成 halo 的全域修補上限為零。
- 漏報診斷中約 68.6% 被歸入「沒有局部可分訊號」。更嚴謹的表述是「在已測分數、候選門檻與指定干預下未被救回／未形成足夠的候選分數」；不是原始資料或 token 無資訊的證明。

基於現在的結果，方法資源應優先放在自然事件的排序、候選可觸及性、證據解析度與外部遷移，而不是新增更多單一機制修補臂。

### 6. 若 G1′ 取得正向訊號，下一輪最值得嘗試的創新（本輪不執行）

1. **候選與證據解耦**：固定 ViT 候選池，讓第二階段只在需要時取得高解析原始局部圖、較長時間上下文或數值證據，而非全部候選一律送入 VLM。G0 的 30,661/31,274（98.04%）真事件在全域圖的時間軸寬度不足 2 px；這是解析度風險，不是模型必然看不見的證明。
2. **以強排序對照驗證互補性**：S7 P3-RANK 已處理 event vs hard-normal 排序，P3-PATH 已區分 local/contextual readout。下一輪如有必要，再以凍結的共同候選池與相同資訊／標註／預算比較數值學習排序、P3 讀出及 VLM，觀察誰能救回對方漏掉的事件。不能把既有 pairwise ranking、MoE 或 detect-verify 當首創。
3. **有限證據預算下的事件救援與錯刪控制**：比較固定、隨機、不確定性與 evidence-aware 選擇策略；記錄計算成本、失敗回退、警報負擔與保留下來的事件。Vista、TRACE、TimeRLM、RAAS 已是直接或相鄰先例，因此新意要落在清楚定義的事件級風險、候選選擇與證據成本的共同問題，以及公平自然任務驗證，而不是單純使用 zoom 或 VLM。

若 B2 與 V1 相當，優先評估更便宜的純文字／數值元件；若 P3 已達到相近改善，則保留 ViT4TS++ 主線，VLM 不必硬加入。只有在 VLM 對強排序對照仍有可信且具實用意義的增量時，才考慮把它提升為方法主貢獻。

### 7. 現行實驗與外部驗證的邊界

S7 的四個舊樹 checkpoint 修復、全池 parity、P2/P3 以及 EDB 既有選擇契約不應因本留言改動。Stage 8 目前是已曝光 DEV 的探索，不使用 EDB 調 prompt、挑模型或估門檻；即使 G1′ 正向，也不建議在既定 S7 的 EDB 路徑上臨時增加 VLM 分支，尤其不把已使用的 EDB 再稱為獨立確認。若將來需要 VLM 確認性驗證，優先另立凍結且血緣可核查的外部資料契約。

**總結：先讓目前所有已安排的工作按原契約完成。本留言不新增執行工作；等現有 G1′、P2/P3 結果出來，再做方向選擇。** 我支持繼續方法論文，而不是因機制修補的負結果轉成純理論論文；VLM 的價值仍須由實際資料而非 oracle 證明。
