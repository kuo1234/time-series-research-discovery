# ViT4TS / VLM4TS 2025–2026 先前技術全景（vlm4ts_landscape_notes.md）

日期：2026-10-24。範圍：只讀文獻與程式碼中繼資料，CPU only，沒有跑任何模型、沒有下載資料集、沒有 commit/comment。
所有數字都抄自論文全文或 API 回傳；**無法在全文中核對的項目一律標 UNVERIFIED**。表格完整記錄見 `vlm4ts_landscape.csv`（R01–R42 已驗證、U01–U04 未驗證）。

## 0. 先講結論（五點）

1. **真正「改動 VLM4TS 機制本身」的第三方工作很少**。全文確認有點名 VLM4TS 的 12 篇引用者中，只有 1 篇（R04 Ericsson 2608.07427）沿用其渲染與時間分段並加上多變量堆疊子圖；沒有任何一篇 fork/改寫 ViT4TS 的打分機制（A3/A4/A5/A6）。GitHub 上共 8 個 fork；我用 compare API 檢查了 4 個：`aliyassine26`（ahead 0／behind 6）、`ga13234624/VLM4TS_ORI`（0/0）、`1xxsdakca`（0/0）皆無自有 commit，`mehrdad-bhm`（2026-05 建立、有推送）比較 API 回 404 未能檢查；其餘 4 個 fork 未檢查（UNVERIFIED）。
2. **直接競爭者有兩條路線**：(a) 以「訓練」取代整條管線——R02 VETime（NeurIPS 2026）與 R03 VisAnomReasoner（Qwen2.5-VL-3B/7B SFT）；(b) 以「agent/多階段 VLM」取代 Stage 2——R05 DAST、R08 TSAD-Agents、R12 AnomSeer、R25 SAGE。這兩條路線都是**需要訓練或換掉 Stage 2**，沒有人在 training-free 的 ViT4TS 打分上做單一開關式改動。
3. **使用者先前的兩個假設需要更正**：(i) Lu & Zhang（Sci Rep 2026）**不是視覺／VLM 方法**，而是 PCA 粗篩＋細檢測器的數值式 coarse-to-fine（合成資料基準），全文沒有提到 VLM4TS（R27）。(ii) MLLM4TS（R09）**沒有引用也沒有比較 VLM4TS**（全文 0 次提及），它是「訓練式、重建型、多變量、數值＋圖像雙分支」的另一種範式；TMLR 2026 的狀態我在公開來源找不到（UNVERIFIED，同專案其他 sub-agent 也回報 OpenReview 被瀏覽器挑戰擋住）。
4. **覆蓋率警告**：OpenAlex 對 AAAI DOI 只有 2 筆引用、對 arXiv 版 0 筆，明顯低估；Semantic Scholar 給 18 筆（含 OpenAlex 那 2 筆）。18 筆中我能在全文確認點名 VLM4TS 的是 12 筆，其餘 6 筆（Chemolab 2026、Sensors 2026 綜述、VAN-AD、Crane/GraphRAG、Empowering TS 綜述、FAB）無法確認。因此下列「無人修改」都是 **provisional**。
5. VLM4TS 官方 repo 的 main 仍是釘選的 SHA（8ab8c16，2026-02-13，截至 2026-10-24）；維護者在 issue #2 回覆說已移除所有多變量程式碼、「未來會重新加入多變量支援」，也就是 A10 原作者自己有 roadmap。

## 1. 方法與覆蓋

- 檢索：OpenAlex cited_by（AAAI DOI W7138180034 與 arXiv W4417122012，合併去重）；Semantic Scholar `/citations`（arXiv:2506.06836，18 筆；AAAI DOI 查詢在 S2 回 404）；alphaXiv `discover_papers` 3 輪；arXiv API 約 30 組關鍵詞查詢；OpenAlex 主題搜尋（A2/A3/A6/A9/A11 各一到兩組）；S2 對 VETime/VisualTimeAnomaly/TAMA/MLLM4TS/ViTs/ITF-TAD/VisionTS 的後續引用；web search 4 次（結果多為 ResearchGate 聚合頁，**未當作證據**）。
- 驗證層級：全文（alphaXiv `get_paper_content`）逐篇 grep `ViT4TS|VLM4TS|Harnessing Vision-Language|Zelin He|He et al. 2025`；最接近的 10 篇另讀方法節或方法段落；其餘讀摘要。最接近 10 篇中 TAMA、VisualTimeAnomaly、ViTs、DAST 的方法是以定向 grep 加摘要讀取，不是完整逐節精讀。
- `VERIFIED` 的定義＝至少讀過摘要（42 筆，其中約 23 筆是視覺/VLM 時序異常偵測或密切相關，其餘為背景、相鄰領域、僅書目層級的引用者）。`UNVERIFIED`＝只有書目資料（4 筆）。
- 沒有找到同作者的 follow-up，也沒有 "ViT4TS++" 類工作：arXiv API 對 `ViT4TS OR VLM4TS` 只回原論文；GitHub repo 搜尋無；S2 的 18 筆引用中也沒有。Zelin He 另有 SenTSR-Bench（2602.19455）但那是時序推理、不是 VLM4TS 後續，已排除。

## 2. 引用／延伸／競爭者一覽（精簡版，細節見 CSV）

| ID | 工作 | 年/場域 | 訓練 | 單/多變量 | 動到的軸 | 與 VLM4TS 比較 |
|---|---|---|---|---|---|---|
| R02 | VETime | NeurIPS 2026 | 合成資料訓練，目標域 zero-shot | 兩者 | A1 A2 A4 A5 A7 A8 A10 A11 | 有；Aff-F1 NAB/YAHOO/SMAP/MSL 88.57/97.15/98.83/92.78 vs 70.37/64.25/94.76/66.15；runtime 0.02–0.04 s vs 6.78–9.27 s（TSB-AD 指標、作者自行重跑） |
| R03 | VisAnomReasoner (Tiny but Trusted) | arXiv 2026-05 | SFT 3B/7B | 單 | A7 A8 | 有；VisAnomBench F1 47.39 vs 72.17 |
| R04 | Ericsson 堆疊子圖 | ECRES 2026 | 零樣本＋LoRA | 多 | A1 A8 A10 | 以 VLM4TS 為管線；無正面 F1 對比 |
| R05 | DAST | arXiv 2026-06 | training-free | 多 | A1 A7 A10 | 有；F1 0.408 vs 0.910（自建 O-RAN，VLM4TS 為作者自行多變量擴充） |
| R06 | ITF-TAD | arXiv 2024 | training-free（需訓練段） | 兩者 | A1 A2 A3 A4 A11 | 被 VLM4TS 比較：平均 F1 0.518 vs ViT4TS 0.612 vs VLM4TS 0.659 |
| R07 | TAMA | arXiv 2024 | few-shot | 單 | A1 A2 A7 | 被 VLM4TS 比較：VLM4TS 高 13.3% |
| R08 | VisualTimeAnomaly / TSAD-Agents | WWW 2026 | zero-shot | 單/變量級 | A1 A7 A10 | VLM4TS 未比；VETime、DAST 有 |
| R09 | MLLM4TS | arXiv 2025-10 | 訓練 | 多 | A5 A10 A11 | 無（0 次提及） |
| R10 | PRISM | arXiv 2026-08 | 訓練（可凍結編碼器） | 多 | A1 A10 A11 | 無 |
| R11 | ViTs | The Web Conf. | 3 階段訓練 | 單 | A1 A2 A7 | 無 |
| R12 | AnomSeer | ICML 2026 | SFT＋RL | 單 | A7 | 無（僅相關工作提及） |
| R23 | AXIS | ICLR 2026 投稿 | LLM | 單 | A7 | 以 VLM4TS 風格影像 LLM 為解釋任務基線（數值未擷取） |
| R18 | VAN-AD | TDSC | 訓練 | 未確定 | A4 A11 | S2 說引用，**全文找不到** → UNVERIFIED |

其餘（R13–R17、R19–R22、R24–R26、R28–R42）為背景／相鄰／僅引用，見 CSV。

## 3. 軸 × 先前技術 飽和度

| 軸 | 飽和度 | 觸及的工作 | 理由（含「是否有人改動 VLM4TS 機制本身」） |
|---|---|---|---|
| A1 渲染/正規化 | **HIGH** | R02, R06, R10, R19, R20, R04, R11, R07, R08, R13, R14, R36, R37, R39 | 「用哪種影像表示」是被充分研究的主題（scalogram、MTF、RGB 折疊、15 種 TS2I、DPI 壓縮）。但在 training-free 的 ViT4TS 框架內，全域線性去趨勢＋全域 min-max＋1 px/欄 只有 VLM4TS 自己做過消融；第三方沒有隔離消融（provisional）。只換渲染屬前處理層級。 |
| A2 視窗/時間尺度 | MEDIUM | R02（週期折疊）, R11（整序列縮放到固定大小）, R09（不重疊 patch）, R06/R07（固定視窗）, R17（非視覺多尺度） | 「免滑窗／自適應折疊」只在**訓練式**模型出現。VLM4TS 的「多尺度」本來就只是空間 2×2/3×3 池化；training-free 的時間多尺度/自適應視窗：未找到。 |
| A3 參考記憶 | MEDIUM | R06（訓練段 coreset）, R16（訓練 patch memory bank，非視覺）, R25, R34, R41（影像域：參考庫受污染） | 參考庫設計在影像 AD 與非視覺 TSAD 都很成熟；R41 顯示 patch-memory 參考庫混入異常 patch 會明顯傷害表現（影像域）。**沒有任何視覺 TSAD 工作改動 VLM4TS 的轉導式（含測試視窗）中位數參考**。 |
| A4 patch 比對/距離 | MEDIUM | R06（PatchCore 最近 coreset）, R16, R02（學得的對比打分）, R18, R10 | 最近鄰/重建/學習式打分都有人做；跨 patch min-cosine 這個具體機制無人改。 |
| A5 圖聚合與時間對齊 | MEDIUM | R02（PTA：反折疊＋插值＋平均池化）, R09（temporal-aware visual patch alignment） | 時間對齊的想法只出現在**訓練式**架構。ViT4TS 的調和平均、雙線性上採樣、top-25% 列、重疊拼接：無人改。 |
| A6 門檻/區間抽取 | MEDIUM（視覺/VLM-TSAD 圈內 LOW；一般 TSAD HIGH） | R02（改用 POT 評估）, R39（EVT，非 VLM）, R07（PAT 評估） | 沒有工作把門檻機制當成視覺 TSAD 的貢獻。但一般 TSAD 的 POT/SPOT、動態門檻、threshold-free 指標（VUS-PR）極度飽和，只動門檻容易被視為超參數/外掛。 |
| A7 Stage-2 VLM 驗證 | **HIGH** | R03, R12, R11, R08, R05, R25, R22, R24, R15, R23, R26, R34 | 擁擠：SFT/RL 訓練小 VLM、agent 檢查、多階段 VLM→LLM→VLM、解釋生成、RAG。 |
| A8 成本/效率 | MEDIUM | R02（~100× 快）, R03（3B/7B）, R04（token/能耗/DPI）, R16, R27（通用 coarse-to-fine 閘門） | 管線層級已被「整個換掉」或「測量 token/能耗」處理；**「記憶 pass＋打分 pass 重複編碼」這個具體冗餘：未找到**。 |
| A9 串流/線上/因果 | **LOW** | 弱觸及：R19 MOON（量測 image-based 推論的 online testing time）；相鄰：R42（非視覺串流基準）, R39（EVT 串流門檻） | 對視覺/VLM 時序異常偵測，沒有任何工作定義線上或因果打分協定；VETime 只主張推論速度「real-time」，MOON 只量測推論時間（且為監督式）；Ericsson 把 streaming inference 列為 future work。我對 16 篇視覺 TSAD 全文（含 VLM4TS 自身）做 streaming/online/real-time/causal 關鍵詞稽核，命中皆為時間量測、模型描述或無關上下文。 |
| A10 多變量/跨通道 | **HIGH** | R04, R05（皆擴充 VLM4TS）, R09, R02（附錄）, R10, R19, R20, R21, R22, R35, R14 | 表示層與訓練式方法很擁擠。training-free、ViT4TS 式跨 patch 打分的多變量延伸：沒有已發表方法（R04 只套用 VLM、R05 是不同管線）；原作者 issue #2 說會重新加入多變量支援。 |
| A11 骨幹/特徵 | MEDIUM | R10（凍結 vs 微調 ResNet）, R18（MAE）, R06（WRN-50-2）, R36（4 個 LVM）, R02, R09, R13 | 骨幹比較多在訓練式或其他設定；DINOv2/SigLIP 換入 ViT4TS 的 training-free 打分：未找到（VLM4TS 自己做過 ViT-B/32、H/14 的消融）。 |

### 3.1 沒有任何工作改動 VLM4TS 機制本身（只有引用或旁系類比）的軸

**A3、A4、A5（training-free 版）、A6（圈內）、A9**；另有兩個「具體子機制」未見人動：A8 的雙重編碼冗餘、A2 的 training-free 時間多尺度。
限制：這是「在我檢索得到的範圍內未找到」，不是不存在的證明（OpenAlex 近乎無引用資料、S2 有 6 筆未讀全文）。

### 3.2 對先前歷史的提醒（不重新提案）
repo 已有四次 VLM4TS 多通道/關係感知嘗試停止。本次檢索顯示 A10 在表示層與訓練式方法上已 HIGH 飽和，且原作者自己有多變量 roadmap，這與先前停止的判斷方向一致。

## 4. 最接近的 10 篇摘要

1. **R02 VETime（NeurIPS 2026）**：把整條 ViT4TS+VLM4TS 換成「凍結 ViT＋時間編碼器＋雙向交叉注意力融合」。影像不是黑線圖，而是 {原序列、DLinear 趨勢、殘差} 映成 RGB，再依自相關估計的週期折疊成二維網格並縮放到 224×224（§3.1）；PTA 把視覺特徵反折疊回時間軸（§3.2）；AWCL 對比學習＋TMF 融合（§3.3–3.4）。以 0.5B 點合成語料訓練，目標域不微調（§4.1）。與 VLM4TS 在四個單變量集（NAB/YAHOO/SMAP/MSL，沿用 VLM4TS 協定）比較全面勝出，速度約 100×（Table 2、Table 11）。注意：指標是 TSB-AD 系（Affiliation-F1、F1_T、Standard-F1、VUS-PR），VLM4TS 結果是 VETime 作者重跑，非原論文 F1-max。多變量僅在附錄，實務上限約 10 個變量。程式碼 repo 存在（yyyangcoder/VETime，另有兩個同名 repo，何者為正本 UNVERIFIED）。
2. **R03 VisAnomReasoner（Tiny but Trusted，arXiv 2026-05）**：把偵測＋驗證併成一個 SFT 的 Qwen2.5-VL-3B/7B，直接輸出區間與有圖像依據的理由（§4）；訓練資料是 VisAnomBench（由多個大型 VLM 以獎勵挑選的解釋）。VLM4TS(GPT-4o) 是「最強的專用基線」：VisAnomBench 上 P/R/F1 40.39/57.31/47.39 vs 3B 版 70.15/74.30/72.17。TSB-AD-U 表欄位含義我未解碼（UNVERIFIED）。程式碼僅見專案頁，實際釋出 UNVERIFIED。
3. **R04 Ericsson（ECRES 2026）**：唯一明確「延伸 VLM4TS」的第三方：沿用其無軸標籤渲染與時間分段，改成垂直堆疊的逐 KPI 子圖（共用時間軸）；重新檢視 VLM4TS 的 ~30× token 縮減在圖像尺寸隨 KPI 數成長時是否仍成立，並量測 GPU 能耗（Zeus/NVML）與 DPI 壓縮（150→50 DPI，F1 變動約 2% 內）。屬應用/測量型，沒有正面對比 VLM4TS 的 F1 表，也沒有動 ViT4TS 打分。
4. **R05 DAST（O-RAN，arXiv 2026-06）**：VLM→LLM→VLM 三段 zero-shot；以 KPI 圖建檔、LLM 對照領域知識打分、再用高解析熱圖驗證。VLM4TS 是基線，作者自行擴充到多變量，F1 0.408 vs DAST 0.910（TAMA 0.429、TSAD-Agents 0.500），單一自建測試台。
5. **R06 ITF-TAD（Namura & Ichikawa，2024）**：訓練期之前的 training-free 視覺 TSAD：小波 scalogram 影像＋PatchCore（WRN-50-2、訓練段 coreset、最近 coreset 距離）、視窗 256/stride 128。**被 VLM4TS 當基線比較**（附錄 Table 12：0.518 vs ViT4TS 0.612 vs VLM4TS 0.659），但在 NAB 上 ITF-TAD 0.800 高於 VLM4TS 0.714 與 ViT4TS 0.545。它是 A3/A4/A11 最直接的先前技術，也是「參考來自訓練段」與 VLM4TS「轉導式參考」的對照。
6. **R07 TAMA（2024）**：影像化＋重疊固定寬滑窗＋few-shot in-context LMM，無篩選階段。被 VLM4TS 稱為 naive rolling-window VLM prompting 基線（VLM4TS 高 13.3%）。
7. **R08 VisualTimeAnomaly / TSAD-Agents（WWW 2026）**：早於 VLM4TS（2025-02）的 MLLM TSAD 基準與 agent 系統（Scanning/Planning/Detection/Checking，會切換文字/影像並呼叫傳統工具）。VLM4TS 只引用不比較；VETime 與 DAST 把它當基線（VETime Table 2：在 MSL Aff-F1 86.20 高於 VLM4TS 的 66.15，但 F1_T 只有 13.84 vs 37.50）。
8. **R09 MLLM4TS**：每通道一條顏色編碼折線，水平堆疊成單張複合圖；影像經凍結 VLM 編碼器＋線性 plot projection，與數值 patch token 融合後送進（選擇性微調的）語言模型；AD 是每資料集訓練的重建式，TSB-AD-M VUS-PR 0.349（對 OFA 0.296）。與 VLM4TS 的關係只在「圖像＋多通道」這一層概念重疊；機制上完全不同（訓練、重建、數值分支），沒有引用也沒有比較。
9. **R10 PRISM（2026-08）**：系統評估 15 種 TS2I 投影、2 種自編碼器、14 個 TSB-AD-M 資料集（>7,000 實驗）；提出 MSM 通道化（比 PCA 好 11–27%）；凍結 ImageNet 編碼器保留微調表現的 92% 且訓練快 1.8×。引用 ITF-TAD，不引用 VLM4TS。對 A1/A10/A11 是強先前技術。
10. **R11 ViTs（The Web Conference）**：以縮放時序影像支援任意長度（不需滑窗），用演化演算法生成圖文對、三階段 Chain-of-TS 微調 VLM；單變量 KPI。與 VLM4TS 無互相引用。

## 5. 更正與 UNVERIFIED 清單

- **更正**：Lu & Zhang（Sci Rep 2026，doi 10.1038/s41598-026-66814-5）非視覺方法（R27）；網路搜尋曾出現的 HCR-AdaAD 是 TKDE 2024（R39），不是 Lu & Zhang。
- **UNVERIFIED（內容）**：U01 ITISE 2025「Exploring Multi-Modal LLMs for TSAD」只在 S2 圖譜見標題；U02 塔吊 MLLM-GraphRAG、U03 Chemolab 批次蒸餾、U04 Empowering TS 綜述：無摘要/未讀。R32 Sensors 綜述、R33 FAB、R34 TSAD-RAG、R35 金融 VL 框架：僅讀摘要。
- **UNVERIFIED（屬性）**：R09 的 TMLR 2026；R18 VAN-AD 是否真的引用 VLM4TS；R02 哪個 repo 為正本；R03 程式碼是否釋出；R11 的會議屆次；R10 場域；R23 AXIS 最終場域與對比數值；R21 NeuroCanvas 程式碼 URL 回 404。
- **結果可比性**：VETime 與 DAST 對 VLM4TS 的數字是對方自行重跑／自行擴充，我沒有重現；各論文指標不同（F1-max vs Aff-F1/VUS-PR vs interval F1），不可直接跨表比較。

## 6. 排除（考慮過但未納入）

MindTS（2603.21612，文字模態而非影像）、MMTA（2610.17856，多模態基準，非 TSAD）、Detect-Explain-Interpret（2610.01168，基準，未讀）、SenTSR-Bench（2602.19455，時序推理）、VisionTS 的非異常偵測後續、一般影像異常偵測（僅 R41 作為 A3 的相鄰證據保留）、VISTA（2505.18570，股票分析）。

## 7. 重現資訊

- 全文快取：只存在分析工作區（alphaXiv 抽取文字，非官方 PDF）；因著作權**未提交**到本 repo，需要時依 arXiv id 重新取得。
- 取得方式：OpenAlex（帶金鑰）、Semantic Scholar 公共 API（有限流，S2 查詢曾因 429 重試耗時約 6 分鐘）、arXiv API、GitHub REST（帶 token，僅讀）、alphaXiv MCP。
