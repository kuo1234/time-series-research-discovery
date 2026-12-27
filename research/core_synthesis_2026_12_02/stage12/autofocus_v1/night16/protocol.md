# NIGHT16.1 原機預註冊

採 [PR #128](https://github.com/kuo1234/time-series-research-discovery/pull/128#issuecomment-8125985220) 的三線設計及修訂 `b7cfe64dfa8b1144b01b6cceac4fe65a66493a21`，計畫包 `night16_plan_v1_1.zip` SHA-256 `054fca32d5ed21d680c017fc9bf22cb282c318fd014099f2867e6f7a03c2b6e9`。凍結 CLIP，無訓練。J14、M2-P0、PEAK、CTX、D0 保持原狀。相鄰單點可共窗，可見及原位分帳。U350 只作開發，CLEAN16 只驗正常成本。

1. R、B+C 分別原樣執行 `seal16.py`。X0 由 `controls.py` 獨立重建排名與供窗，核 NIGHT15 六個變體、PEAK 與 CTX 三種預算，M2 及 J14 取原父曲線。三程序均逐檔、正反序、同一批 396 盲鍵。公告三份正式摘要後才開標、驗 30 別名、母框及 D0。既有評分只按本輪逐檔輸入及協議相符時沿用，5,950 筆完整 NONE 與 opt-250 分帳。失敗留存，不以近似補缺。
2. X0 兩庫各用原投票及五種變化：首格長 30 後接 61 點格、代理循環右移 ⌊T/2⌋、只用 q、只用 f、均勻隨機（每檔重設 PCG64 16，舊新庫各抽一次）。另列固定 J14。投票平手按庫原順序。保長及保峰上限限於開標後。
3. B_CONTEXT 用 CTX 的殘差、窗群票及中心值在合法新起點提案。B_FIFTH 僅把第一個新窗插入第五位。B_NOINK 在固定原 CTX 池及禁區條件下，新增候選與全部標點只用雙圖 token，群孤交替；舊 CTX 池的生成仍含 ink。RANDOM、SHIFT 分別以兩臂實際能插入的較少數重建共同插槽，以 MATCH 對 CTRL。全臂 K=1/3/5 各自重算，每窗平均五枚、跨窗間距至少三。候選之外不補額。
4. 按 RETURN.md，seed 16、PCG64、23 來源整群配對 10,000 抽，雙尾中心化、加一、Holm。三主差為 R16−J14 的 VUS-PR、B16−CTX 的 K5 精確新單點、CTX_C16−CTX 的 K5 全域重複（越少越好）。缺項 p 以 1 佔位。穩定性另驗等權、逐刪、去兩大有利來源和區間。少事件層定義為 1–5 件，近鄰以單點距離 ≤60，高 g ≥.5。
5. 次族分開校正：R16 對 R_FLOOR、L8、L30、L60、R_NOF、R_SHIFT、R_SAFE16 的 VUS-PR（7）；兩庫各自盲選對上述五變化及固定 J14，加 R_PICK16 對 R16（合為 13）。R16、R_SAFE16 對 M2 的兩平滑、固定 .1 與同點、作者與一對一 F1（16）。K5 精確新單點 B16 對 B_CLUSTER、B_SOLO、B_TOKEN、B_CONTEXT、B_FIFTH、B_NOINK 及兩組配額匹配（8）；CTX、B16 下 C16 各對 ink、ridge、blend_safe、distance_safe 的 K5 全域重複（8）。其他拆解為探索。
6. G16 只做合成，獨立於 CPU，DEV 後、保留組前另鎖規則與校正族。真實 P3 停止。#129 尚無可驗的相同新題公開封卷，無授權共同新檔時 REL1 聯集及請求列 NOT_RUN，不讀未開標答卷。未見 CONF 亦須另封，禁止用開發檔替代。
