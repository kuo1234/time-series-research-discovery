# Time-Series Research Discovery

> 本 Repository 延續以證據為本、可追溯與可重現的時間序列異常偵測研究；目前方法主線為 **ViT4TS++**，聚焦已發表 ViT4TS 元件組合與新讀出的自然任務效能。

ViT4TS++ 是一條以凍結視覺時間序列表徵為起點，依序研究零樣本組合、監督閘控讀出、創新讀出，並以 EDB 評估外部轉移的方法研究路線。

## 方法管線

```mermaid
flowchart LR
    X[時間序列] --> P1[Phase 1<br/>已發表元件的零樣本組合]
    P1 --> P2[Phase 2<br/>監督閘控讀出]
    P2 --> P3[Phase 3<br/>創新讀出]
    P1 --> SEL[依預登記選擇一個合格系統]
    P2 --> SEL
    P3 --> SEL
    SEL --> EDB[EDB 外部轉移評估]
```

Phase 2 以 Phase 1 為基礎，Phase 3 以 Phase 2 為比較對象；EDB 依凍結選擇表最多評估一個系統。機制分析提供研究動機與解釋，不取代自然任務方法效能作為主結果。

## 目前狀態

| 主結果 | 結果占位 | 執行狀態 |
|---|---|---|
| Phase 1 | **`NO_ZERO_SHOT_GAIN`**：外折組合 − B0 的 VUS-PR = +.0004 [−.0010, +.0017]（586 條／286 組）；5 折中 4 折選 B0、1 折選 T7；全池最終組合 = **B0**。單一元件（描述性）：R2（SP-REF）+.016 [.001, .033]，但 UCR −.069，未通過分層守衛；T7 +.009 [.004, .014]，未達 +.01 的接受門檻；H1、H2 為負。 | 2026-12-13 完成（`stage7/agents/S7_RUN/phase1_formal/`）。 |
| P2（監督閘控讀出） | `[PENDING: P2]` | 訓練中（kuo）。 |
| P3（創新讀出） | `[PENDING: P3]` | 等待 P2。 |

EDB 尚未產生模型分數或解封標籤；Phase 1 本身不符合 EDB 的 P1 資格（判定未達 `POSITIVE_SMALL`，最終組合為 B0），EDB 是否解封取決於 P2／P3 路徑（`stage7/PREREG_S7_EDB.md` A7）；依預登記選擇表與正式計分閘門處理。上列主結果在各階段完成前不預寫數字或方向。逐項實驗狀態與來源請見 [結果索引](research/core_synthesis_2026_12_02/RESULTS_INDEX.md)。

## 研究治理

- 主要實驗在相關結果出現前寫下預登記；任何後續修正以具名修正案保留，不覆寫原判定或舊輸出。
- [資訊狀態帳本](research/core_synthesis_2026_12_02/INFO_STATE_LEDGER.md) 記錄判準凍結、執行、首次產生輸出及可讀角色。此帳本是事後彙整，並非每個事件當時即時建立；分析時應同時閱讀原始預登記與日誌。
- Stage 5 的外部／反方審查與回應集中於 [`stage5/reviews/`](research/core_synthesis_2026_12_02/stage5/reviews/)。各份審查文件說明其審查範圍與限制。
- 研究流程可能包含跨輪適應性探索；單輪預登記或信賴區間不代表整條研究鏈是共同的確認性檢驗。

## 目錄地圖

| 路徑 | 用途與重要文件 |
|---|---|
| [`stage2/`](research/core_synthesis_2026_12_02/stage2/) | Stage 1 歷史紀錄的勘誤、方法介入與確認結果；從 [`STAGE2_REPORT.md`](research/core_synthesis_2026_12_02/stage2/STAGE2_REPORT.md) 與 [`ERRATA_STAGE1.md`](research/core_synthesis_2026_12_02/stage2/ERRATA_STAGE1.md) 開始。 |
| [`stage3/`](research/core_synthesis_2026_12_02/stage3/) | 視窗情境與證據支撐的預登記確認；[`STAGE3_REPORT.md`](research/core_synthesis_2026_12_02/stage3/STAGE3_REPORT.md)、[`PREREG_S3_CONF3.md`](research/core_synthesis_2026_12_02/stage3/PREREG_S3_CONF3.md)、偏差與審查文件。 |
| [`stage4/`](research/core_synthesis_2026_12_02/stage4/) | 真實資料驅動的幾何與讀出研究，以及 INCART／MCM 外部評估；[`STAGE4_REPORT.md`](research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md)、[`PREREG_S4.md`](research/core_synthesis_2026_12_02/stage4/PREREG_S4.md)、[`reviews/`](research/core_synthesis_2026_12_02/stage4/reviews/)。 |
| [`stage5/`](research/core_synthesis_2026_12_02/stage5/) | 監督讀出、閘控、路由、參考可信度與 EDB 資料資格；[`STAGE5_LOG.md`](research/core_synthesis_2026_12_02/stage5/STAGE5_LOG.md)、`PREREG_S5_P1.md`–`PREREG_S5_P5.md`、[`reviews/`](research/core_synthesis_2026_12_02/stage5/reviews/)。 |
| [`stage6/`](research/core_synthesis_2026_12_02/stage6/) | 表徵、halo、參考遮蔽、自然效用與可修補空間的機制探針；[`STAGE6_LOG.md`](research/core_synthesis_2026_12_02/stage6/STAGE6_LOG.md)、`PREREG_W2.md`、`PREREG_GEO.md`、`PREREG_HEADROOM.md`、`PREREG_ALIGN.md`。 |
| [`stage7/`](research/core_synthesis_2026_12_02/stage7/) | ViT4TS++ 主方法線：Phase 1–3 與 EDB 的凍結選擇／評估契約；[`STAGE7_LOG.md`](research/core_synthesis_2026_12_02/stage7/STAGE7_LOG.md)、`PREREG_S7*.md`、[`agents/S7_P1/`](research/core_synthesis_2026_12_02/stage7/agents/S7_P1/)、[`agents/S7_P2/`](research/core_synthesis_2026_12_02/stage7/agents/S7_P2/)、[`agents/S7_P3/`](research/core_synthesis_2026_12_02/stage7/agents/S7_P3/)、[`agents/S7_EDB/`](research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/)。 |
| [`stage8/`](research/core_synthesis_2026_12_02/stage8/) | 不改動 Phase 1–3 主契約的探索支線；[`STAGE8_LOG.md`](research/core_synthesis_2026_12_02/stage8/STAGE8_LOG.md)、[`agents/S8_VLM/`](research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/)、[`agents/S8_DIRA/`](research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/)。 |
| [`paper/`](research/core_synthesis_2026_12_02/paper/) | 內部方法、機制、限制與主張的工作文件；不是本 README 的主結果來源。 |
| [`INFO_STATE_LEDGER.md`](research/core_synthesis_2026_12_02/INFO_STATE_LEDGER.md) | 跨階段資訊狀態與資訊接觸紀錄。 |
| [`RESULTS_INDEX.md`](research/core_synthesis_2026_12_02/RESULTS_INDEX.md) | 各項實驗的目的、預登記、判定、數字、檔案與狀態索引。 |

Stage 1 的歷史背景亦保留於 `agents/` 與 Stage 2 的勘誤中；不存在獨立的 `stage1/` 目錄。

## 重現方式

重現前先依各階段預登記確認資料範圍、凍結收據、合法輸出與執行閘門。主要入口如下（均為 Repository 內實際存在的檔案）：

- **主機與環境**：Stage 7 Phase 1 主要在 `kuo` 執行；Phase 2 token 編碼使用 `lab2`；部分 Stage 6／Stage 8 工作依各自契約在 `kuo`、`lab2` 或 CPU 執行。環境版本與資源設定以各 run receipt、日誌及 [`stage7/PREREG_S7.md`](research/core_synthesis_2026_12_02/stage7/PREREG_S7.md) 為準，不假設所有階段共用單一環境。
- **Phase 1**：[`stage7/agents/S7_P1/run_s7_phase1.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P1/run_s7_phase1.py)、[`stage7/agents/S7_P1/encode_s7_stream.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P1/encode_s7_stream.py)。
- **Phase 2**：[`stage7/agents/S7_P2/run_p2_unattended.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P2/run_p2_unattended.py)、[`stage7/agents/S7_P2/p2_pipeline.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_pipeline.py)。
- **Phase 3**：[`stage7/agents/S7_P3/run_p3_unattended.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P3/run_p3_unattended.py)、[`stage7/agents/S7_P3/p3_pipeline.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_P3/p3_pipeline.py)。
- **EDB 契約入口**：[`stage7/agents/S7_EDB/s7_edb_score_entrypoint.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_score_entrypoint.py) 與 [`stage7/agents/S7_EDB/s7_edb_system_selector.py`](research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_system_selector.py)。目前尚未取得正式評分／解封授權；不得以重現為由繞過 gate。

資料、權重、token／分數快取及部分執行收據由各階段另行管理，並非全部隨 Repository 公開。實際可重現範圍及已知限制請以相應階段的報告、manifest 與 freeze receipt 為準。

## 授權與資料

EDB 指 PhysioNet European ST-T Database v1.0.0，資料庫列示授權為 **Open Data Commons Attribution License v1.0（ODC-By 1.0）**。引用資料集時請同時引用：

- Taddei et al. (1992), *European Heart Journal*, **13**, 1164–1172。
- Goldberger et al. (2000), *Circulation*, **101**, e215–e220。

公開內容限彙總研究結果；不公開 EDB 原始波形、原始標註、逐點標籤或可識別個別記錄的資料。資料庫授權不應被解讀為自動涵蓋每一筆內容的其他權利；依 EDB 預登記與保管規則處理。

---

完整實驗狀態請見 [ViT4TS++ 結果索引](research/core_synthesis_2026_12_02/RESULTS_INDEX.md)。
