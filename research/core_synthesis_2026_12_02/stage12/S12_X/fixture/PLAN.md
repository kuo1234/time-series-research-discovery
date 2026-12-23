探索設定（執行前）：ABCD→ACBD 段內形態固定，B/C 反向等面積、共用平坦護帶。
假設 ideal NN 失明而 fixed/roll 可見；以 S4 render_views 的接縫像素差及不連續正訊號驗證。
W240 S60 離線，P=120/240，低/高噪音、不同起點與振幅；每格同源正常對照。
凍結 CLIP L12 PCW B0 對同窗 column NN/fixed/roll/assignment，L6、未白化定位；
數值模板、lag、raw/z MP、分欄、相位與 oracle duration。正常點超標率上限 1%，
另看峰 AUC 及 240/60 NMS120 top1；不依結果挑 seed。jitter 只計負擔，rotation 作 phase-only。
swap 加 σ=.30/.45 做壓力診斷，與前四格分列。第一次執行在 seam 對照的 cache key
碰撞時被 x hash assertion 擋下；修正 seam/alternate 對照名稱後沿用核對通過的 token，重跑數值。
