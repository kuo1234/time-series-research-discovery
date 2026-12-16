# Time-Series Research Discovery

> 本 Repository 延續以證據為本、可追溯與可重現的時間序列異常偵測研究；目前方法主線為 **ViT4TS++**，聚焦已發表 ViT4TS 元件組合與新讀出的自然任務效能。

> 本 README 與研究分支 [`research/core-synthesis-2026-12-02`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02) 同步；main 只更新 README，文中的檔案連結都指向研究分支（最新的結果、程式與審查都在那裡）。

ViT4TS++ 是一條以凍結視覺時間序列表徵為起點的方法研究路線：依序研究零樣本組合、監督閘控讀出、創新讀出與逐欄路由，並以 EDB 評估外部轉移。

## 方法管線

```mermaid
flowchart LR
    X[時間序列] --> P1[Phase 1<br/>零樣本組合]
    P1 --> P2[Phase 2<br/>監督閘控讀出]
    P2 --> P3[Phase 3<br/>RANK／PATH]
    P2 --> P4[P4<br/>逐欄路由 ROUTE]
    P1 --> SEL[依預登記選擇表<br/>最多選一個系統]
    P2 --> SEL
    P3 --> SEL
    P4 --> SEL
    SEL --> EDB[EDB 外部轉移評估]
```

Phase 2 以 Phase 1 為基礎；Phase 3 與 P4 都以 Phase 2 為比較對象。EDB 依凍結的選擇表（順序 P3-RANK → P3-PATH → P4-ROUTE → P2 → P1）最多評估一個系統。

## 目前狀態（2026-12-16）

586 條序列／286 個來源組的巢狀外折估計，組等權、組級 bootstrap；全部在已曝光的 DEV 上。

| 階段 | 判定 | 主要數字（Δ VUS-PR [95% CI]） |
|---|---|---|
| Phase 1 零樣本組合 | `NO_ZERO_SHOT_GAIN`（最終組合 = B0） | 外折組合 − B0 `+.0004 [−.0010, +.0017]` |
| P2 監督閘控讀出 | `READOUT_NO_GAIN` | P2 − P1 `+.0073 [−.0179, +.0311]`；UCR `−.053` |
| P3-RANK／P3-PATH | 兩臂 `P3_NO_GAIN`（Holm） | RANK − P2 `−.0081`；PATH − P2 `+.0140`，Holm 調整後 p `.090` |
| **P4-ROUTE 逐欄路由** | **`P4_EFFECTIVE`** | ROUTE − P2 `+.0403 [+.0257, +.0561]`；− SERIES `+.0336 [+.0168, +.0503]` |
| P4-ROUTE+PT 逐點專家 | `P4_NO_GAIN` | ROUTE+PT − ROUTE `−.0035 [−.0119, +.0047]` |
| MSAD 公平復現（P4-A5） | `COMPARABLE_TO_MODEL_SELECTION` | ROUTE − MSAD-Vote `+.0166 [−.0084, +.0420]`；ROUTE − OE `+.0691` |
| **來源隔離重跑（P4-A8 B）** | **`P4_POSITIVE_SMALL`**（與原判定並列）；含 OPPORTUNITY 的代理分組版為 `P4_NO_GAIN`（ROUTE − P2 `+.0100 [−.0045, +.0250]`） | 559 條／226 組：ROUTE − P2 `+.0161 [+.0006, +.0320]`；ROUTE − SERIES `+.0057`、− MSAD-Vote `+.0061`、− B0 `+.0103`、− LEN `+.0037`（都跨零）；− OE `+.0327` |
| ALIGN 時間對齊配對（Stage 6） | `ALIGN_NO_GAIN` | C-align − C-full `+.0012 [−.0030, +.0059]`；C-align − C-misalign `+.0024` |
| **EDB** | **BLOCKED，保持封存** | 沒有路徑滿足 (a)–(c)；P4-ROUTE 只差 UCR 守衛（CI 下界 −.054，門檻 > −.05） |

**重要：原分組的結果被同源洩漏高估**

審查發現 SMD 與 Exathlon 的同源序列跨折。以來源隔離的 `groups_v2` 重跑後，所有學習式方法的增益都大幅縮小：
- ROUTE − P2：`+.040` → `+.016`，只剩「小幅正向」；
- ROUTE − SERIES：`+.034` → `+.006`（跨零），**「逐欄路由勝過整序列」的證據消失**；
- MSAD-Vote − B0：`+.031` → `+.004`（跨零）。

在來源隔離下，ROUTE 只小幅勝過 P2 與簡單平均 OE；相對 B0、MSAD-Vote、LEN、SERIES 都沒有可辨識的差異。原分組上的機制分析（拆解、等權、局部對應）都是在洩漏的折上做的，解讀時要一併打折。

## 目前方向：時間結構感知（Stage 12，issue #122）

ViT4TS++ 的學習式讀出在來源隔離後沒有穩健增益，因此研究問題改為：**如何讓視覺時序異常偵測模型，具備週期內與跨週期的時間結構感知？** 做法不是增加模型，而是把異常判斷拆成三種時間結構證據，看 ViT4TS 缺的是哪一種。完整計畫在 [issue #122](https://github.com/kuo1234/time-series-research-discovery/issues/122)，前身的自適應觀測窗計畫在 Draft PR #121。

```mermaid
flowchart TD
    X[原始時間序列] --> PT[Phase Tracker<br/>P₀、相位、時間偏移]
    X --> CLIP[凍結 CLIP<br/>patch token]
    PT --> I[Intra-cycle<br/>相位感知 Memory]
    CLIP --> I
    PT --> J[Inter-cycle<br/>Transition Memory]
    CLIP --> J
    PT --> K[Duration<br/>週期長度]
    X --> D[D 局部數值]
    I --> F[各分支獨立校準後融合]
    J --> F
    K --> F
    D --> F
    PT -. 無可靠週期 .-> B0[回退 B0]
    B0 --> F
```

**前置檢查（已曝光 DEV）**
| 檢查 | 結果 |
|---|---|
| S12-PERIOD：依週期定窗長 vs 固定 240 | `NO_PERIOD_ADVANTAGE`：PERk − FIX240 `+.0039 [−.0053, +.0144]` |
| S12-PERIOD：只用前綴當參考與統計量 | `PREFIX_PENALTY_LARGE`：`−.2070 [−.2502, −.1651]` |
| S12-PROBES P2：測試段超出前綴範圍 | 正常點 21%（TSB-MULTI 26%、UCR 4.5%） |
| S12-PROBES P3：週期切換規則 | 寬鬆規則的切換大多是估計抖動；收緊後切換少約 90% |

**進行中**：S12-PROBES 的 P1（線上逐點分數）與 P4（合成能力矩陣的視覺專家）；漏報分類小試驗（11 條，附相位感知比對 PHASE 與同候選數的隨機對照 RAND）。

逐項實驗的目的、預登記、判定與檔案請見 [結果索引](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/RESULTS_INDEX.md)。

## 研究治理

- 主要實驗在相關結果出現前寫下預登記；任何後續修正以具名修正案保留，不覆寫原判定或舊輸出。
- [資訊狀態帳本](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/INFO_STATE_LEDGER.md) 記錄判準凍結、執行、首次產生輸出及可讀角色。此帳本是事後彙整，並非每個事件當時即時建立；分析時應同時閱讀原始預登記與日誌。
- Stage 5 的外部／反方審查與回應集中於 [`stage5/reviews/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage5/reviews/)。各份審查文件說明其審查範圍與限制。
- 研究流程可能包含跨輪適應性探索；單輪預登記或信賴區間不代表整條研究鏈是共同的確認性檢驗。

## 目錄地圖

| 路徑 | 用途與重要文件 |
|---|---|
| [`stage2/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage2/) | Stage 1 歷史紀錄的勘誤、方法介入與確認結果；從 [`STAGE2_REPORT.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage2/STAGE2_REPORT.md) 與 [`ERRATA_STAGE1.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage2/ERRATA_STAGE1.md) 開始。 |
| [`stage3/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage3/) | 視窗情境與證據支撐的預登記確認；[`STAGE3_REPORT.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage3/STAGE3_REPORT.md)、[`PREREG_S3_CONF3.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage3/PREREG_S3_CONF3.md)、偏差與審查文件。 |
| [`stage4/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage4/) | 真實資料驅動的幾何與讀出研究，以及 INCART／MCM 外部評估；[`STAGE4_REPORT.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage4/STAGE4_REPORT.md)、[`PREREG_S4.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage4/PREREG_S4.md)、[`reviews/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage4/reviews/)。 |
| [`stage5/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage5/) | 監督讀出、閘控、路由、參考可信度與 EDB 資料資格；[`STAGE5_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage5/STAGE5_LOG.md)、`PREREG_S5_P1.md`–`PREREG_S5_P5.md`、[`reviews/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage5/reviews/)。 |
| [`stage6/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage6/) | 表徵、halo、參考遮蔽、自然效用與可修補空間的機制探針；[`STAGE6_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage6/STAGE6_LOG.md)、`PREREG_W2.md`、`PREREG_GEO.md`、`PREREG_HEADROOM.md`、`PREREG_ALIGN.md`。 |
| [`stage7/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/) | ViT4TS++ 主方法線：Phase 1–3、P4、EDB 選擇契約與所有審查；[`STAGE7_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/STAGE7_LOG.md)、`PREREG_S7*.md`、[`agents/S7_RUN/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_RUN/)（正式結果與決策總表）、[`agents/S7_AUDIT/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_AUDIT/)（審查與回覆）、[`agents/S7_DECIDE/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_DECIDE/)（判定重算工具）。 |
| [`stage8/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage8/) | 不改動 Phase 1–3 主契約的探索支線；[`STAGE8_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage8/STAGE8_LOG.md)、[`agents/S8_VLM/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage8/agents/S8_VLM/)、[`agents/S8_DIRA/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage8/agents/S8_DIRA/)。 |
| [`stage9/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage9/)、[`stage10/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage10/) | 固定位置投影（#113）與 VLM 回寫參考庫（#114）的小試；都已停止。 |
| [`stage11/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage11/) | 2026-12-15 的探索方向：製程時鐘（#116）、多相位（#117）、時頻候選（#120）、開放構想；[`STAGE11_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage11/STAGE11_LOG.md)。 |
| [`stage12/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/) | 時間結構感知方向與 PR #121 的前置檢查：`PREREG_S12_*.md`、[`STAGE12_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/STAGE12_LOG.md)、[`S12_PERIOD/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/)（含 `reproduce_tables.py` 與逐點分數 release）、[`S12_PROBES/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_PROBES/)。 |
| [`paper/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/paper/) | 內部方法、機制、限制與主張的工作文件；不是本 README 的主結果來源。 |
| [`INFO_STATE_LEDGER.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/INFO_STATE_LEDGER.md) | 跨階段資訊狀態與資訊接觸紀錄。 |
| [`RESULTS_INDEX.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/RESULTS_INDEX.md) | 各項實驗的目的、預登記、判定、數字、檔案與狀態索引。 |

Stage 1 的歷史背景亦保留於 `agents/` 與 Stage 2 的勘誤中；不存在獨立的 `stage1/` 目錄。

## 重現方式

重現前先依各階段預登記確認資料範圍、凍結收據、合法輸出與執行閘門。主要入口如下（均為 Repository 內實際存在的檔案）：

- **主機與環境**：Stage 7 Phase 1–P4 主要在 `kuo` 執行，來源隔離重跑在 `lab`；Phase 2 token 編碼使用 `lab2`；部分 Stage 6／Stage 8 工作依各自契約在 `kuo`、`lab2` 或 CPU 執行。環境版本與資源設定以各 run receipt、日誌及 [`stage7/PREREG_S7.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/PREREG_S7.md) 為準，不假設所有階段共用單一環境。
- **Phase 1**：[`stage7/agents/S7_P1/run_s7_phase1.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/run_s7_phase1.py)、[`stage7/agents/S7_P1/encode_s7_stream.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P1/encode_s7_stream.py)。
- **Phase 2**：[`stage7/agents/S7_P2/run_p2_unattended.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/run_p2_unattended.py)、[`stage7/agents/S7_P2/p2_pipeline.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P2/p2_pipeline.py)。
- **Phase 3**：[`stage7/agents/S7_P3/run_p3_unattended.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/run_p3_unattended.py)、[`stage7/agents/S7_P3/p3_pipeline.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P3/p3_pipeline.py)。
- **P4**：[`stage7/agents/S7_P4/run_p4_unattended.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/run_p4_unattended.py)、[`stage7/agents/S7_P4/p4_route.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/p4_route.py)；PT 臂 [`run_pt.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P4/run_pt.py)；MSAD [`stage7/agents/S7_P4_MSAD/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_P4_MSAD/)。
- **判定重算**：[`stage7/agents/S7_DECIDE/decide.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_DECIDE/decide.py)（用法見同目錄 README）。
- **來源隔離重跑**：[`stage7/agents/S7_SRC_RERUN/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_SRC_RERUN/)。
- **S12-PERIOD**：`python3 research/core_synthesis_2026_12_02/stage12/S12_PERIOD/reproduce_tables.py --check`（只用 CPU，從逐序列結果重算全部 72 格）；逐點分數見 [release `s12-period-scores-3c9007a`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-period-scores-3c9007a)。
- **EDB 契約入口**：[`stage7/agents/S7_EDB/s7_edb_score_entrypoint.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_score_entrypoint.py) 與 [`stage7/agents/S7_EDB/s7_edb_system_selector.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_system_selector.py)。選擇表判定為 BLOCKED，EDB 保持封存；不得以重現為由繞過 gate。

資料、權重、token／分數快取及部分執行收據由各階段另行管理，並非全部隨 Repository 公開。實際可重現範圍及已知限制請以相應階段的報告、manifest 與 freeze receipt 為準。

## 授權與資料

EDB 指 PhysioNet European ST-T Database v1.0.0，資料庫列示授權為 **Open Data Commons Attribution License v1.0（ODC-By 1.0）**。引用資料集時請同時引用：

- Taddei et al. (1992), *European Heart Journal*, **13**, 1164–1172。
- Goldberger et al. (2000), *Circulation*, **101**, e215–e220。

公開內容限彙總研究結果；不公開 EDB 原始波形、原始標註、逐點標籤或可識別個別記錄的資料。資料庫授權不應被解讀為自動涵蓋每一筆內容的其他權利；依 EDB 預登記與保管規則處理。

---

完整實驗狀態請見 [ViT4TS++ 結果索引](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/RESULTS_INDEX.md)。
