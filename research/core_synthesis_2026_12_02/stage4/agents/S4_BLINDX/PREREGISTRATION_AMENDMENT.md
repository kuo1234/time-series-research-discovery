# 預登記操作性補充（2026-12-07，pilot 分數尚未計算）

原預登記的 8,981 是固定樣本的唯一視窗數，也是正常執行時的預期 vision forwards。首次 CPU 執行在第一序列首批 64 張圖完成 ViT forward 後，因輸出 tensor 未 detach 而於 NumPy 序列化失敗；該批特徵未寫入 cache、沒有任何 pilot 指標產生。首次錯誤與 ledger 原始紀錄均保留。

為不改樣本、不丟掉一個 group、不中途改動指標，修正序列化並重跑該批；因此預期總量為 8,981 + 64 = **9,045 次實際 vision forwards**。這是唯一操作性偏差，遠低於任務 15,000 上限。後續每批 forward（含失敗批次）逐批記入 ledger；執行前也檢查 S4_BLINDX 累計用量，絕不超過 15,000。提示、分數公式、視窗、樣本、對照、metric、bootstrap 及停止規則完全不變。本補充在查看任何 pilot 指標前寫入。

另為避免原停止規則中的「大幅為負」含糊，Pilot B 的負向分層門檻固定為某一 stratum 的 paired mean Δ VUS < −0.05；此數值在查看任何 pilot 指標前補明。
