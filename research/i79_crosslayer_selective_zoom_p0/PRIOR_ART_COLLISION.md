# PRIOR_ART_COLLISION — 候選每個元件的先例

範圍：2026-11-16。外部文獻來自兩個子代理（`audits/PRIOR_ART_TS_SIDE.md`、`audits/PRIOR_ART_VISION_SIDE.md`），repo 內部先例來自 `audits/REPO_CONTRACT_AUDIT.md` §C 並由我在 main @ `ce7dcf7` 原始檔複核。**「未找到」只代表本次檢索範圍內未找到**：沒有使用 OpenAlex／Semantic Scholar 引用圖；多篇僅摘要層級（標於下表）。arXiv id 均經 arXiv API 核對（`audits/arxiv_id_verification.json`）。

## 1. 元件 × 先例

| 候選元件 | 外部先例（存取層級） | repo 內部先例 | 結論 |
|---|---|---|---|
| 兩階段：coarse 全掃 → 選 ROI → fine 重算 → 其餘保留 coarse | QueryDet 2103.09136（稀疏高解析＋coarse 保底，監督式）；ViCrop 2502.17422（training-free、內部訊號→裁切→重編碼→合併）；VLM4TS 2506.06836 Stage 2（對 ViT4TS 候選以較大時間尺度重繪、由 VLM 驗證或補增區間；不是更高 px/pt、也不是同一凍結 CLIP 重算）；Lu & Zhang 2026 doi 10.1038/s41598-026-66814-5（固定保留比例 ρ、量測 fine 工作量）；TriAD 2311.11235（視窗篩選→視窗內 discord 搜尋）；CARE 2608.01885（cheap→expensive cascade） — 以上 FULLTEXT 關鍵段 | **G2-D0/P0/P1/FC**（w240 top-K=10 → w28 重跑；`g2/G2_D0_FEASIBILITY.md` L96 自述「本身幾乎沒有方法貢獻」；P1 `P1C_GATE_FAIL`）；**H4/H5**（預算化 paid views，47 張＝1.88×；H5 `H5_NO_INCREMENT`）；**S2**（`S2_NOT_IDENTIFIABLE_STOP`，「停止選擇性細看這條路線」，`S2_RESULT.md` L56） | **已被覆蓋（內外皆是）** |
| 從原始數值把 ROI 重繪成更高 px/pt 並以同一凍結 CLIP 重編碼 | SAHI 2202.06934（均勻切片重推論）；ViCrop（裁切重編碼）；VisAnomReasoner 2605.30344 只有固定「zoom context 20%」渲染消融（SFT），非 router | PXD-1 `T60`、DX-2、E-CAUSE B/U（PR #78：`NOVELTY_INSUFFICIENT`） | **已被覆蓋** |
| 固定預算＋未選處 coarse fallback | QueryDet；CS3F 2606.18749 §3.5 只作**設定上的類比**（training-free、凍結、transductive、coarse 路由與融合、路由預算 L；但它是 3D 醫學影像、路由的是記憶搜尋、沒有像素重繪） | G2-P1 RANDK／MAXFUSE；H4 記帳 | **已被覆蓋** |
| 多深度凍結 ViT 異常分數 | AnomalyCLIP 2310.18961（各層 map 相加）、MuSc 2401.16753（LNAMD 聚合）、TimeRep 2509.12650（凍結 TSFM 中間層＋正常 memory，但層以標籤式準確度挑選）；AWAD、TunCLIP（**僅摘要**）、Qiu et al.（**未取得**） | E-LAYER、E-READ（10 種 token 變體同一 forward）、E-CAUSE B6 | **已被覆蓋（作為分數／融合）** |
| 跨層關係作為**異常分數** | STPM、RD4AD（背景知識，未重讀）；Costanzino 2407.04092；FATE（Wang）2611.08140（凍結 ViT 層間有向預測誤差＋train-only 校準，需訓練 MLP） | G1A NCE（NO-GO）、G2 masked-context B3（NO-GO） | **已被覆蓋** |
| 層間一致／分歧**決定是否追加計算** | PABEE 2006.04152（相鄰層分類一致→提早停止；控制的是深度、需訓練 head）；DoLa 2309.03883（training-free 層間 JSD，但用來改輸出不是路由） | 無 | **只有「深度方向」的先例** |
| 中間層訊號決定**空間** ROI 重編碼 | Q-Zoom 2604.06912（訓練輕量模組）、Thinking-Once 2607.27830（training-free，但刻意不重編碼）、ViCrop（單層 attention，需 query） | 無 | **只有 query-conditioned attention 的先例** |
| **各層以正常參考校準後的「淺層高／深層低」偏離差，作為空間 ROI 重繪 router（凍結、無訓練、渲染 1-D 序列）** | **none found within this search**（兩個子代理一致；TS 側亦未見） | **從未算過**（`REPO_CONTRACT_AUDIT.md` §B item 3） | **唯一未被佔據的元件** |

## 2. 反方最強論點（我採納）

1. 候選 = 「ViCrop／QueryDet 的骨架」＋「PABEE 式層間一致性換成 normal-memory 偏離」＋「套到渲染時間序列」。三者各自有先例，替換訊號屬於**訊號替換**，不是新框架。
2. 本 repo 已用 final 層 coarse 訊號把同一骨架做過四次（G2-D0/P1、H4、H5、S2）並全部停止（S2 只測已被 coarse 標出的候選，不涵蓋漏判救回）；#79 唯一的新變因就是 router 訊號。因此任何後續實驗**必須以 S2 的 `ccon`（final 層 coarse 置信）與 G2 的 coarse top-K 為必備對照**，否則就是重跑舊實驗。
3. 數值簡單基線本身就是「找候選再細化」（DAMP 前後向剪枝、MADRID 多長度；TS 側報告 §2 #4–5），而 E-CAUSE 已顯示數值子序列 kNN 在 14 類中的 13 類不輸 ViT tile。

## 3. 未被佔據元件的價值上限（我的判斷）

即使「跨層分歧 router」在文獻上空白，它的貢獻上限是**一個 router 訊號**；在 §1 的骨架都被佔據的情況下，只有在它**明顯勝過 final 層 coarse 置信、尺度差（P-only − LMP）與 |diff|** 時才有可寫的機制結論，而且這是機制／診斷層級的發現，不是新方法。ROUTER_SIGNAL_AUDIT §3.3 的 series 層級篩檢沒有顯示深度差比尺度差更專一（該比較有共用項，只作必要條件，不作否定）。

## 4. 未驗證清單（照錄子代理偏離）
- TS 側：CGAD 只有摘要；MADRID 官方 PDF 404（僅片段）；CrossAD、CAAD、TSA-Net、T-DAD、TS-Agent、TSB-AutoAD 僅片段；SCRIMP++、MERLIN 原文、TAMA 未取得；未檢查官方程式碼；Lu & Zhang Sec 4.3 的標籤使用未逐段核對。
- 視覺側：AWAD、TunCLIP 僅摘要；Qiu et al. 未取得；PatchCore／PaDiM／SPADE／APRIL-GAN／STPM／RD4AD 的層組合描述來自背景知識未重讀；全文採關鍵字定位閱讀；OOD／hallucination 的層分歧文獻僅一次通用搜尋。
- 兩側都沒用引用圖追蹤 VLM4TS 後續工作。
- 紅隊建議補查但本輪未讀全文、未作碰撞判定：VETime 的 adaptive windows 細節、以 CLIP 中間層融合做 OOD／分割的工作（如 FiSeCLIP）。
- 「已被覆蓋」欄只依 FULLTEXT 層級的作品；僅摘要或片段層級的作品（AWAD、TunCLIP、CGAD、CrossAD、CAAD 等）只作背景，不作為碰撞依據。
