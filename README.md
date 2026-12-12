# Time-Series Research Discovery

> **目前優先研究主線（2026-10-27）：ViT4TS / VLM4TS 視覺式異常偵測**  
> Research status: **ACTIVE — Method discovery & mechanism validation**  
> 主題追蹤：[Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20) · [O1 研究目錄](research/vlm4ts_o1_temporal_scale/README.md) · [完整技術與外部審查文件](research/vlm4ts_o1_temporal_scale/O1_TECHNICAL_REVIEW_2026-10-26.md)

本 Repository 的**當前工作優先順序**是以 ViT4TS（VLM4TS 的 Stage 1、以預訓練視覺模型與 Normal Memory 進行異常評分）為主要研究對象，尋找可驗證、可重現、具方法增量的改善方向。這是**暫定主線，不是題目定稿**；我們會持續比較相關先例與反例，也不排除調整特徵抽取器、記憶體機制、推論策略，或在有證據時轉向原生影像異常偵測。

**研究目標不是打贏所有 SOTA**，而是辨識現有方法的一個真實限制，在公平的 baseline、資料與推論成本下，證明具體的優化價值。已完成的負向實驗將保留作為研究依據，但**特定方法的 STOP／REFRAME 不代表整個 ViT4TS 研究已結束**。

## 1. 目前研究架構

```text
                     原始時間序列
                           |
                去趨勢／全序列正規化
                           |
                     時序轉 2D 圖像
                    (Window / Geometry)
                           |
                 Frozen CLIP-based ViT
                           |
             Large / Mid / Patch features
                           |
      Normal Reference Memory ── Feature matching
                           |
                  原始 Anomaly Score
                           |
           時間對齊、融合／選窗與告警決策
                           |
                Point / Event Anomaly
```

這是 **ViT4TS Stage 1** 的研究示意，不代表已實作一個新型端到端 Detector；VLM4TS Stage 2 的 VLM 推理不等同於目前 GX 實驗的 scorer。當前主要調查**時序轉影像的表示、Query–Reference Memory 的一致性與可靠度，以及分數如何轉化為可信異常判斷**。

## 2. 已完成的實驗與可信結論

| 研究切片 | 已觀察到的結果 | 對後續研究的意義 |
|---|---|---|
| **Phase R / 原始重現** | 重現 paper-era ViT4TS `w240` 基準；論文附錄 `w28` 的特定數字仍有未解重現落差 | 確定比較基準與評估器語義，避免錯把不同設定當改進 |
| **G1 / 時間窗口** | Yahoo A3 80-series raw AUPRC：w28 對 w240 **+0.2451**；NAB Art **−0.0984**、AdEx **−0.1633** | 短窗口對部分點異常有益，但固定短窗並不普遍適用 |
| **G2 / H3–H5 / 覆蓋、Memory 與決策** | 探索 sparse fine、memory 子抽樣、overlap、驗證重查；H5 的特定 8+2 實驗為 **`H5_NO_INCREMENT`（pre-label）** | 需分離選窗覆蓋、參考庫品質、對齊及告警規則；**H5 沒有實測 AP/F1 改善或下降結論** |
| **S1／S2 / Score-to-Alert** | 已測後處理／候選規則未達預定門檻；S2 更正後 NAB exact pooled oracle 增益 **+0.080**（標籤知情的探索上界） | 否定的是已測規則，不是所有動態決策方法的可能性 |
| **GX / Rendering × Memory** | **198 次真實 ViT image forward、144 Query–M12 配對、288 native scoring calls**，Source–Adapter parity 最大差異 0；渲染和參考庫配置影響分數及部分排名 | matched Query/Memory 可以降低相對 canonical 的分數差異，**但不能保證異常排名，也沒有證明 PAD 可提升偵測品質** |
| **Core synthesis Stage 1–3 / 視窗情境與證據支撐（PR #104）** | Stage 1–2 確立 attention 為 halo 路徑；Stage 3 預先登記確認：融合候選在新半合成（6 base）與 29 條 UCR 真實異常上**未勝過原始 ViT4TS**（UCR VUS −.131），原始 ViT4TS 在 UCR 平均排序最好 | 合成基準高估數值融合；後續以真實資料為開發與確認主體，見 [Stage 3 報告](research/core_synthesis_2026_12_02/stage3/STAGE3_REPORT.md) |
| **Core synthesis Stage 4 / 真實資料驅動（PR #104）** | 每序列 token 幾何正規化（PCW）在 UCR-linked 開發資料大幅改善 ViT4TS-OEWK 排序（DEV-A +.226、DEV-B +.185），但在多事件序列有害；**預登記外部確認（INCART ECG、MCM 雲端 KPI）主假說未支持**（INCART −.043 [−.128,+.039]）；OEWK 相對原始 ViT4TS 在 INCART 子集同方向（描述性） | 方法排序依異常型態組成而反轉；定位為離線視覺 TSAD 的實證診斷，見 [Stage 4 報告](research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md) |

以上實驗**彼此有不同的資料、預算與評估契約**，不可把 G1 的 AUPRC 與 GX 的 label-free score consistency 當成同一種效果。所有原始判定、失敗紀錄、結果與固定 SHA 均保留；程式與研究證據已從 [PR #21](https://github.com/kuo1234/time-series-research-discovery/pull/21)、[#28](https://github.com/kuo1234/time-series-research-discovery/pull/28)、[#29](https://github.com/kuo1234/time-series-research-discovery/pull/29)、[#36](https://github.com/kuo1234/time-series-research-discovery/pull/36) 合併至 `main`。

## 3. 目前優先探索的研究問題

**A. Normal Memory 的可靠性，而不只是格式一致。**  
同一段 Query 的分數會受 Reference 表示影響；即使使用 matched renderer，排名仍可能不穩定。需要檢查 memory coverage、少樣本代表性、normal contamination、time/geometry shift 等因素，並比較普通 coreset、同轉換 reference 和 nearest-neighbor baseline。**Dynamic Cache／Adaptive Memory 是可研究的選項，不是已驗證的改良。**

**B. 時間尺度與視覺幾何能否保留異常證據。**  
長／短時間窗口在 A3 與 NAB 的效果不同，而 GX 顯示 Patch 佔用、位置和 Padding 會影響分數。要區分「真實時序形狀」和「renderer/normal-memory distribution mismatch」，不能預設 X 軸 Padding 就是正確修正。

**C. 分數穩定性如何對應到實際偵測品質。**  
降低分數偏差不等於提高 AUROC／AUPRC／F1，排名也可能反轉。下一個方法應明確說明改善的是點異常、事件覆蓋、誤報或計算效率，並在**相同成本及未參與方法選擇的資料**上與強 naive baseline 比較。

**D. 原生 Image Anomaly Detection 的轉移可能（探索方向，尚非實驗成果）。**  
將上面的問題映射到工業影像的 crop／resize／letterbox、ROI／position、patch memory 與 few-shot normal references，對照 PatchCore、WinCLIP、AnomalyDINO 等方法。**尚未在原生影像異常資料上驗證同一失效機制**；不把時序線圖結果直接當成影像檢測改善。

這些是**開放的假說集合，不預先鎖定最終方法，也不自動授權新的 GPU/GT 實驗**。下一步以先例查核與能推翻假說的最小對照為主，避免為了讓已測方法通過而反覆調整結果門檻。

## 4. 主要研究資料與程式入口

| 入口 | 內容 |
|---|---|
| [O1 研究 README](research/vlm4ts_o1_temporal_scale/README.md) | ViT4TS／VLM4TS 各階段、機制與技術索引 |
| [完整技術與外部審查手冊](research/vlm4ts_o1_temporal_scale/O1_TECHNICAL_REVIEW_2026-10-26.md) | 原始方法、H1–H5、S1／S2、GX、分數與幾何實驗、影像 AD 轉移審題 |
| [GX Geometry 研究](research/vlm4ts_o1_temporal_scale/gx_geometry/README.md) | 三種 renderer、source-time mapping、Model Runner、real pilot |
| [GX 3×3 對照結果](research/vlm4ts_o1_temporal_scale/gx_geometry/GX_P2_MATCHED_MEMORY_SUMMARY.md) | Native scores、共同時間差異、Query 排名、支援範圍 |
| [Issue #20](https://github.com/kuo1234/time-series-research-discovery/issues/20) | 目前主線、歷史演進與後續研究追蹤 |
| [Issue #35](https://github.com/kuo1234/time-series-research-discovery/issues/35) | GX 的實作、真實 Pilot 與獨立複審 |
| [Core synthesis（PR #104）](research/core_synthesis_2026_12_02/README.md) | 視窗情境洩漏、Stage 2 路由、Stage 3 預先登記確認、Stage 4 真實資料研究與外部確認（含負結果） |
| [完整研究狀態索引](research/RESEARCH_STATUS_2026-10-24.md) | 其他已探索方法的實驗範圍、舊 PR 與限制 |

## 5. 其他研究方向（目前非優先主線）

原先的 [Umbrella #15](https://github.com/kuo1234/time-series-research-discovery/issues/15)、[#16](https://github.com/kuo1234/time-series-research-discovery/issues/16)、[#17](https://github.com/kuo1234/time-series-research-discovery/issues/17)、[#18](https://github.com/kuo1234/time-series-research-discovery/issues/18)，以及 Chronos-2、SPOT/DSPOT、DUET、MS-FLOW 等候選，**目前保留為備選與對照資料，不是 Repo 當前首要研究順序**。若 ViT4TS 主線的新穎性或實證增量不足，可再評估切換；不因本次 README 更新而關閉或撤回這些提案。

[查看 2026-10-21～10-24 的舊版首頁研究快照](https://github.com/kuo1234/time-series-research-discovery/blob/1713800a4a4ee0e2c935ee65ea22cefdb9aba9c7/README.md)。既有資料仍在 `research/`、`research/round2/`、`research/next_direction/` 中，未移除。

---

*研究原則：Source-backed、可複現、先驗證失效機制，再判斷方法改善；個別實驗結果與持續研究範圍明確分離。*
