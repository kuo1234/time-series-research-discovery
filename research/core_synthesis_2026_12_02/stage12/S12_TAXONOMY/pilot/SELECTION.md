# Pilot 選樣鎖定（先於選樣與結果）

僅取 groups_v2 retained_id，測試段恰一連續事件、periods.csv reliable=1。
僅在訓練前綴用 scipy.signal.welch（fs=1，Hann，50% 重疊，線性去趨勢，
nperseg=min(4096,train_end)），最大非零頻率功率對應週期 PW，無功率不入選。
只接受 0.9 ≤ PW/P₀ ≤ 1.1，排除諧波不一致。

用 S7 store B0 測試段 fixed_candidate_budget_recall(240,60,120,[.01]) 分層。
各層按完整 ID UTF-8 SHA256 升序，漏報先保留符合的 UCR2021 #134。
每層先按 groups_v2.family 每族至多兩條，取漏報 8、命中 3。
若 UCR 全標作單一 family 而不足額，另列來源族解讀的補充樣本：
只對 UCR 以 groups_v2.group_id 作來源族（同源變體合併），其餘仍用 family；
保留原入選者，按原排序補足，仍每來源族每層最多兩條。若仍不足，不放寬週期或命中條件。
揭露兩種口徑及不足。只用 B0 二元命中選樣，不看其餘表現、分類或既有分片。

分類以嚴格小於峰值的正常 NN 比例處理同分。PHASE 與 RAND 若無可用參考，
兩者同回退 B0 並記數。RAND 不放回，依完整 ID 字典序及窗起點遞增，單一 RNG seed 202712161700。
