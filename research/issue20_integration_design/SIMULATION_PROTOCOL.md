# 文獻整合候選：模擬前固定協定

日期：2026-10-25（Asia/Taipei）。狀態：SIMULATION_ONLY。Owner 授權搜尋可結合的方法、先模擬並提交設計計畫。本輪只使用人工資料；不讀任何真實 benchmark、既有分數或 A4，不做 CLIP forward、模型下載或新 GPU 訓練。

## 目的

提出可改善偵測的整合方法，目標不是負結果／失敗機制論文。先以小型數值代理驗證「脈絡選參考＋時頻中心差異＋局部證據校準融合」的整合是否有能力訊號。代理不是 NCAD、TFAD、CMP、PatchCore、Anlu 原模型的重現；未測視覺特徵。

既有 P1C_GATE_FAIL、FC_PILOT_STOP、synthetic spike FEASIBILITY_STOP 均維持。本輪是新假設，不改判舊結果。

## 三個候選與本輪選擇

A. context/suspect 分開描述，以 suspect 以外的 context 選正常參考，再比 suspect 的時域與頻域特徵；與局部殘差保留成不同分支，再以正常 calibration 合併。本輪選 A，因可用數值代理直接作成對消融，算力低。

B. 頻域 patch encoder＋通道選擇（CATCH）＋局部分支。多通道有依據，但目前 #20 是單變量；第一輪不加通道與重建訓練。

C. frozen 時序／視覺 encoder＋reference adapters＋counterfactual supervision。Anlu 已直接覆蓋重要部分；先釐清不可替代的改進，再決定是否需要訓練。第一輪不載入模型。

## 固定模擬規格

- 種子：202610250..202610261，共12組。每組以同一組正常過程參數生成獨立 reference2048／normal calibration1024／test1024 實現；無樣本重用或測試標籤訓練。
- 正常過程：週期32/64、regime dwell128、振幅0.7/1.4、AR雜訊約0.1；regime ID不提供給模型。具體生成函式在 simulate.py、執行前封存 SHA。
- 測試六類：spike、level48、shape inversion48、actual periodic frequency replacement64、重複異常3×24、contextual omission32。共享同一組 test 正常背景，逐類介入。標籤只作指標，演算法只接值。
- 正常壓力測試：已見狀態切換、未見正常狀態、緩慢漂移。壓力測試分開報告，不能排除難例後重新計分。
- reference污染：額外固定5%點污染；用相同cal/test作乾淨 vs污染對照。隨機配對參考作消融。不得依結果調整污染、種子、資料家族或門檻。
- OFFLINE centered context：中心尺度1/17/65，左右各32點flank。以最大radius64的共同有效時間點評分，所有arm相同。使用未來flank，不能宣稱串流或低延遲。
- 正常bank：有效reference中心，每4點取一個、最多512筆，無coreset、神經encoder或異常資料更新。
- descriptor：中心與flank分離；各側最多8-bin平均＋平均／標準差；區段足夠長時加入非DC頻率三等分band的log power。中心1保留原值。具體維度以封存config記錄。
- 各descriptor以reference統計標準化，保留相對level與振幅差；不作每窗z-normalization。安全floor固定。
- conditional retrieval：只由flank descriptor取32個最近reference，中心分數為其中3個最近中心距離的平均。global3NN對所有reference；random32用固定種子抽同數量參考；time-only移除FFT。
- local：29點局部median殘差。所有分數之方向均為越大越異常。
- 每分支每尺度以獨立正常calibration之經驗右尾 p=(1+count(cal>=q))/(ncal+1)；尺度與分支聯集採p_union=min(1,B*min(p_b))，score=-log(p_union)。local＋三尺度時B=4。單調映射不改善單一分支排序；融合可改變排序。序列有相關性，只報經驗誤報，沒有任意時序的conformal理論保證。
- 比較arms至少：local residual、global center3NN、conditional time-frequency、random-context、conditional time-only、local＋conditional calibrated union；簡單未校準rank/max對照。每臂固定相同cal/test、bank預算。

## 固定判準

逐seed／family報point AP、前1%點預算event hit、calibration alpha=.01下異常點recall與正常點FPR。事件命中不得把整段改成全對。乾淨control無AP，報alarm fraction。所有核心／壓力測試分開，不能只留平均。

SIMULATION_MECHANISM_SIGNAL 需全部符合：
1. 整合相對local在至少兩個interval/context家族的macro AP增加>=.05。
2. spike AP相對local下降<=.02。
3. 正常control平均alarm fraction<=.03；逐control仍需呈現。
4. conditional相對random與global，在五個interval/context家族等權平均AP各增加>=.02。

這些只是可進一步設計實測的訊號，不是正式效能驗收或新穎性證明。失敗記SIMULATION_REFRAME，保留可用元件與限制；不調參重跑。

## 成本與驗證

純CPU，numpy/scipy/sklearn既有套件，最多4 threads、10分鐘。先測flank不含中心、tail tie、seed獨立、長度／finite、split不重用，再寫pre_run_manifest（config＋source SHA）才完整跑12 seeds。保存CSV、彙總JSON、時間、資源、來源hash。結果後獨立重算與review，再提交DESIGN_PLAN.md。機械錯誤若發生，在任何改動前保留attempt紀錄與原因。

## 執行前技術修補與成本修訂（2026-10-25）

1. 第一個manifest-only attempt因regime control之seed+1與相鄰replicate背景重複而中止；未輸出任何成績。保留simulation_results/aborted_attempt*.json，修正為獨立seed stream並新增測試。
2. 未最佳化的固定12-seed版本（f502962之simulate.py）執行至11:28:44 Taipei停止，共605秒；原上限600秒，人工監控造成5秒超時，照實記錄為COST_CAP_INCOMPLETE，沒有完整rows或效能判定。證據在simulation_results/final_run/；不能把未完成當作SIMULATION_REFRAME或模型負結果。
3. 允許一次純實作效率修補：相同數列內容、width與FFT設定的descriptor rows作memoization，每個seed清空cache。資料生成、種子、特徵數值、K、距離、calibration、gate均不改。先以cached／uncached原始分數與tail輸出逐項等值測試，再獨立review；執行前更新source hash。這不是觀察成績後調參，因尚無rows產生。
4. 修補版使用全新final_cached/輸出，外層subprocess timeout=600秒自動終止，最多4 threads。新attempt最多600秒；兩次完整main attempts總上限1205秒（另含先前manifest-only短暫中止）。原605秒成本保留，不用最佳化後時間改寫。只允許這一次修補版完整模擬；不以結果再調參重跑。
