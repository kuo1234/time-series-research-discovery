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

審查（[`LUNA_ARCHITECTURE.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/reviews/LUNA_ARCHITECTURE.md)）指出 B0 應是永遠保留的底座，新分支以附加方式接上；S12-FUSE 的融合都以 B0 為底座。12-17 第五次外審後，核心問題收斂為「純 ViT」：固定一個凍結編碼器、一個視圖、一次前向傳遞，能否用不同層或讀出改善影像式時序異常檢索。

### 已完成的檢查與判定（2026-12-16 至 12-21）

性質欄：**預登記**＝有 `PREREG_S12_*.md`；**事先固定**＝計畫、名冊、盲包或封存在開標前提交；**探索**＝已曝光資料上的探索或事後分析，不作確認證據。真實資料除 LUDB、MGH 與 either_empty 的外部六來源外，都是已曝光 DEV 或 PAPER11。

| 檢查 | 性質 | 判定 | 主要數字 |
|---|---|---|---|
| **S12-PERIOD** 依週期定窗長；只用前綴 | 預登記 | `NO_PERIOD_ADVANTAGE`；`PREFIX_PENALTY_LARGE` | PERk − FIX240 `+.0039 [−.0053, +.0144]`；FIX240-PREF − FIX240 `−.2070 [−.2502, −.1651]` |
| **S12-PROBES** P1–P4（線上逐點、超出前綴、切換、合成能力矩陣） | 預登記 | 描述 | 只用右邊緣 EDGE − OFF VUS-PR `−.120 [−.138, −.103]`，延遲 180 點補回 `+.126`；正常點 21% 超出前綴範圍 |
| **S12-TAXONOMY** 全量（391 件單事件） | 預登記 | `MIDDLE`（解讀已收窄） | B0 漏報中 LONG＋CYCLE 26.8%（組等權 24.9% [10.7%, 40.6%]），不高於命中中的 30.4%；SHORT 60.6% |
| **S12-X 機制**（fixture v1–v3、A／B／C、T-A2） | 探索（11 條、合成） | — | 相對 B0 的增量大多來自共同選參考＋欄池化，不是順序；T-A2 的 max／top-k／分位數匯總在 559 條全部淨減（max −2.51 pp） |
| **S12-FUSE Part L**（B0＋週期窗，450 條） | 預登記 | `FUSE_NO_GAIN` | 1% 事件召回 `−0.538 pp [−1.416, +0.073]`；AP、VUS-PR 只小幅改善 |
| **S12-FUSE Part E**（11 條） | 探索 | — | 最佳 B0＋C15 L12 OM-FIX 6/11，只有 #189 是融合才中，且依配重而定 |
| **S12-FUSE Part V**（B0＋W6 平均，450 條未參與候選選法的驗證池） | 預登記 | `V_NO_GAIN` | `+0.48 pp [−1.70, +2.54]`；W6 單用 −2.69 pp（未調整次要）；E1 上的 +16.07 pp 沒有外推 |
| **S12-PREFIX** 前綴代價拆解與免訓練修正 | 預登記（探索） | F1 達預定 +.10；其餘修正未達 | F1 − ppp VUS-PR `+.113 [+.079, +.151]`；仍比離線 fff 低 `−.094` |
| **線上 ONLINE v3／ONLINE7**（E1 109 條，因果發布） | 探索 | 未定 | F1 − ppp 事件內召回 `−0.0243, [−0.0729, 0]`；結構上限 71/109（組等權 46.08%），最大損失來自發布時刻 |
| **S12_R R01**（R0 底座＋R1 窗級分配，559 條 LOGO） | 探索（外審事前界限） | R1 可續 | `+1.859 pp [+0.557, +3.291]`；閱讀點與段數不增加時 `+0.996 [−0.075, +2.192]` |
| **S12_R BUDGET**（閱讀點數不超過原 B0） | 探索 | Q1 可續；Q2 低優先 | 間距 480 `+2.18 pp`，同時 95% `[+0.41, +3.94]`；第二種讀出 `+1.19 pp [−0.61, +2.99]` |
| **S12_R K1**（K=1 首席修正） | 探索 | 低優先 | `+1.41 pp [+0.00, +3.91]`，但 E0 `+0.00`（5 救 5 失） |
| **S12_R R2** 細尺度重繪（E0 450 條） | 探索（主讀數事先寫定） | 低優先 | G120/mean − B0 `−0.475 pp [−2.051, +1.036]`；G60/mean `−1.603 pp [−3.889, +0.537]` |
| **S12_R LUNA8** 粗尺度視野 W480／S120 | 探索（凍結 PLAN） | 低優先 | W480/S120 − B0 `−2.862 pp [−5.312, −0.431]` |
| **PERIOD8／PERIOD9** 只由 token 估週期（合成） | 事先固定（PERIOD9 盲驗） | 未通過；週期路由低優先 | PERIOD8 穩定例 134/180（74.4%，門檻 80%）；PERIOD9 harmonic 182/300（門檻 ≥240） |
| **PERIOD10** LUDB 1.0.1（200 人） | 事先固定（盲包） | `domain_signal` | stable 組 harmonic 150/152（Wilson [95.3, 99.6]），但首峰對照 first.dip 同為 150/152，配對差 0 |
| **PERIOD11／PERIOD12** 換層讀週期（合成） | 事先固定 | P11 未達；P12 `pass`、`advance` 皆 false | P11 淨增 +23/800（`+2.875 pp`，[+1.75, +4.00]），門檻 ≥24；P12 N6.new − N12.new `+7.125 pp`，[+5.75, +8.50]，但負例 7/1,024 高於參照 4/1,024 |
| **MGH A1** R1 的睡眠 EEG 覺醒轉移（300 人） | 預登記（`PREREG_S12_R1_MGH.md`＋修訂 A1） | 不確定 | R1 − B0 `+0.408 pp [−0.644, +1.435]`；有事件 219 人 < 規劃 252，檢定力不足 |
| **RANK** 只改 B0 窗排名（559 條） | 探索 | 零項推薦 | excess `+4.51 pp [+1.86, +7.16]`，但閱讀點 U、段數 R 增加，依事前規則不推薦 |
| **V4** 全景＋局部布局 | 探索（正式收分中止） | 無正式判定 | 隨機 40 條試跑：V3 − B0 −1.98 pp、V4 − B0 −8.79 pp |
| **PAPER11** B0 對釋出版 ViT4TS（論文 11 組、492 條） | 探索 | — | VUS-PR `+11.42 [8.88, 13.98]`（10/11 組）；論文 F1-max `+2.63 [−0.54, 8.59]`；B0 − 舊 OEWK 只有 VUS `+2.26 [0.55, 4.08]` |
| **V3 讀出** L／G／H／S 與 HL 篩選（PAPER11） | 探索 | HL 低優先 | H − L F1-max `+4.39 [+1.93, +7.62]`，但 H − B0 `−5.31 [−9.50, −2.39]`；HL − H `−1.63 pp [−5.55, +0.43]` |
| **either_empty** 外部六來源 42 條 | 事先固定（封存後開標） | 未通過 | 對釋出版 ORIG F1-max `−7.91 pp [−21.12, +2.65]`，2 勝 1 平 3 負 |
| **A＋D 驗證** v1（合成）／v1.2（R_P11） | 事先固定；R_P11 已曝光 | PASS；R_P11 剛過 | 合成 A＋D − A `+5.83 pp`，背景重抽 `[+1.94, +11.44]`；R_P11 `+1.94 pp`，`[+0.02, +3.85]`；只能稱合成範圍重現 |
| **tri-v1** 雙向 A＋B 三路定位（合成 S4–S6） | 事先固定 | 主假說 PASS；跨域 `INSUFFICIENT` | AB3P_Bi − ORIG_Bi `+10.69 pp`，背景重抽 `[+6.88, +15.91]` |
| **tri-v2** FULL（新合成 S7–S9） | 事先固定（開標前未外部公開登記） | 主比較 PASS；不建議替換 | FULL_Bi − ORIG_Bi `+6.05 pp`，`[+2.10, +8.58]`；FULL_Bi − X_Bi（原樣 A＋B 雙向）`−5.47 pp [−7.11, −4.01]` |
| **神經融合 v1** N0–N7，主候選 N6（新合成 S10–S12） | 事先固定（開標前未外部公開登記） | 主判決 `FAIL`；統計訂正 R1 後不變 | N6 − N0 `+11.75 pp [+7.00, +16.26]`；N6 − V2 `+6.20 [−1.50, +12.23]`；R1 後 N6 − V2 成對區間 `[+3.60, +8.65]`，背景區間仍跨 0，162 項判決逐列相同 |
| **TSB-AD 補測 v1**（神經融合合成五批＋PAPER11） | 解封後補測，不改判 | 與原判決一致 | VUS-PR N6 − N0：合成 S `+9.94 pp [+7.20, +12.54]`、PAPER11 `+2.04 [−2.20, +5.98]`；固定 α＝0.1 的 VUS-F N6 − V2（S）`−10.99 [−17.75, −4.23]` |
| **TSB-AD-U Eva 350 最後一輪**（N0／N1／N2／N4／N6＋FULL；U350 與排除 PAPER11 重疊的 U279） | 事先固定（`freeze.json` 封存於任何 U 輸出前） | `STOP_VIT`：D 兩表通過、C 兩表未過 | N2 Bi VUS-PR `56.670`／`53.577`，N0 `52.015`／`49.561`；N2 − N0 `+4.655 [+0.499, +7.757]`、U279 `+4.015 [−1.224, +7.866]`；VLM 可增空間 `0.469`／`0.434` pp（門檻 2） |

### 目前的結論

- **證據支持**：在 ViT4TS 論文的 11 組（已曝光），B0 的排序指標穩定優於釋出版 ViT4TS，論文 F1 則沒有一致優勢；這個優勢大多來自 OEWK 先前已做的「把中位數參考改成跨窗近鄰」，PCW＋x30 的額外增益很小。在事先固定的合成批次，雙向 A＋B 勝過釋出版 ViT4TS；tri-v2 FULL 也勝過釋出版但不如原樣 A＋B 雙向，神經融合勝過釋出版但未勝過 tri-v2 FULL 或 A＋B，兩者都不建議替換。穩定 ECG 有個人週期訊號，但 harmonic 沒有比首峰對照更有優勢。
- **證據不支持**：預登記的大樣本比較（Part L、Part V）都沒有召回增益，E1 小池上的增益沒有外推；559 條的探索中 R1 固定交替與間距 480 判為「可續」，但 R1 在 MGH 的預登記轉移判為不確定（檢定力不足，不能解讀為沒有效果）。CYCLE＋LONG 是「可能改善的事件池」，不是「B0 特別弱在時間結構」；最大一塊漏報是短尺度。週期路由維持低優先、長記憶維持暫停；PERIOD8–12 的週期估計還沒有接上異常偵測、F1 或與原版 ViT4TS 的比較。沒有未見真實資料的確認：either_empty 在外部六來源未通過，tri 與 A＋D 跨域為 `INSUFFICIENT`，R_NEW、R_NF 都是 `NOT_RUN`。

### TSB-AD-U 最後一輪偵測比較與 CPU 定位上限（2026-12-21）：`STOP_VIT`

- **基準規則**（日誌 12-21）：之後任何候選方法，都先以官方 `Run_Detector_U.py` 流程跑完 `TSB-AD-U-Eva.csv` 350 條，報檔案等權平均 VUS-PR；同時報全部 350 條與排除 PAPER11 重疊（71 條：YAHOO 30、NAB 18、SMAP 16、MSL 7）的 279 條。全量（Eva-Full 822、U 全部 870、M）另行確認後才跑。
- **計畫**：計畫提交 `8ba1cead` 的 `reviews/visual_encoding/…/mp/tsb_ad/u_final/`（在 PR #123 審查分支，未匯入本分支）。只決定一件事：固定 N2 雙向警報後，是否值得讓 VLM 在段內選一個更精確的位置。比較臂為 N0（原 ViT4TS，主要對照）、N1（A＋B）、N2（全域五路加權，唯一事先指定的定位母體）、N6（原神經融合主模型）；本輪另附 N4，tri-v2 FULL 無連續分數，只比固定檔警報。p7 不納入，送審段數不設上限。
- **判準**：只用 Bi、α＝0.1 的警報與 Bi 的檔案等權 VUS-PR，在 U350、U279 各自判 **D**（N2 的 VUS-PR、單點與 2–60 點覆蓋件數都不低於 N0）與 **C**（同一批 N2 段上 `100 × (K_cand − P_best) ≥ 2 × N`）。總決定依序為 `INCOMPLETE`、`STOP_DETECTOR`（任一 D 退步）、`INSUFFICIENT`、`STOP_VIT`（D 過但任一 C 未達 2 個百分點）、`ENTER_VLM`（兩表 D、C 都過）。只有 `ENTER_VLM` 才另做一次固定區間的 VLM 選峰，本輪不呼叫 VLM。規則在看到 U 成績前封存；看過成績才採用的要標為事後分析，VLM 的模型、提示與渲染也要在開標前鎖定，不得依 U 錯例調整。
- **重疊名冊更正**：逐條核對後，可驗證的重疊是 69 條；MSL 的 2 條只和 PAPER11 共有一段常數值。主表仍照凍結定義排除 71 條（U279），另報只排除 69 條的補充範圍 U281，只作描述。更正在任何 U 預測前寫入封存。
- **結果 `STOP_VIT`**：D 在兩表都通過：N2 的 VUS-PR、單點與 2–60 點覆蓋都不低於 N0（U350 單點 1,121 → 1,192／11,536、2–60 點 488 → 554／2,104）。C 在兩表都未過：即使每段都選對，短事件精確標中率最多只比最強的純 ViT 對照（三路 U 峰）多 `0.469`／`0.434` 個百分點，分別差 209、213 件。瓶頸在偵測：U350 有 87% 的短事件（11,894／13,640）沒被任何警報碰到，被碰到的也受「一段一點」限制。U350 另有 `LONG_CONFLICT`。
- **穩定性**：N2 − N0 的 VUS-PR 在 U279 區間跨 0，作者 F1-max 在兩表都跨 0，不能稱穩定領先；N2 與 N1 沒有可辨識差異；N2 在兩表都穩定勝過 N6。
- **VLM**：下一階段用的設定（本機 Qwen4-35B-A3B-FP8、不開思考、只用合成資料定版）已在任何 U 輸出前封存，但因 `STOP_VIT` 未執行（`vlm_calls=0`）。依決策表，本輪偵測研究到此結束，停在純 ViT 定位。結果包：pre-release [`s12-tsb-u-detector-v1-8ba1cea`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-u-detector-v1-8ba1cea)。

Stage 12 在 12-16 之後的逐項紀錄、更正與審查以 [`STAGE12_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/STAGE12_LOG.md) 為準；[結果索引](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/RESULTS_INDEX.md) 的 Stage 12 部分只更新到 12-16。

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
| [`stage12/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/) | 時間結構感知與之後的純 ViT 偵測驗證：`PREREG_S12_*.md`、[`STAGE12_LOG.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/STAGE12_LOG.md)；前置檢查 [`S12_PERIOD/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_PERIOD/)、[`S12_PROBES/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_PROBES/)、[`S12_TAXONOMY/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_TAXONOMY/)；機制與 E1 探索 [`S12_X/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_X/)；融合 [`S12_FUSE/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_FUSE/)（Part L／E／V）；前綴與線上 [`S12_PREFIX/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_PREFIX/)；[`S12_R/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_R/)（R01、BUDGET、K1、R2、LUNA8、PERIOD8／9、SCOUT9、R1PRE／MGH A1）；外審、內審與 period11／12 在 [`reviews/`](https://github.com/kuo1234/time-series-research-discovery/tree/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/reviews/)。V3 讀出、either_empty、A＋D、tri、神經融合與 TSB-AD 的計畫樹 `reviews/visual_encoding/…/mp/` 在 PR #123 審查分支，未匯入本分支。 |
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
- **S12-FUSE Part V 與 S12_R 重算**：Part V 正式評估器 [`stage12/S12_FUSE/V/eval_part_v.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/eval_part_v.py)，結果見 [`RESULTS.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_FUSE/V/RESULTS.md)；重算資料包 [release `s12-recompute-pack-v1-b31de296`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-recompute-pack-v1-b31de296)（附 numpy 版 `recompute_recall.py`；v2–v5 依序加入 R01、R2 G120、G60、LUNA8 分數）。
- **MGH A1**：[`stage12/S12_R/R1PRE/A1/pooled.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_R/R1PRE/A1/pooled.py) 依 B1、B2、B3 順序合併三批並輸出唯一判定；結果與重算紀錄見 [`pooled/README.md`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage12/S12_R/R1PRE/A1/pooled/README.md)。
- **合成驗證、PAPER11 與 TSB-AD 補測**：驅動程式在 `exec/s12-*` 實作分支，不在本分支；結果包與點分包見 pre-release [`s12-explore-20261219-af5fbf82`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-explore-20261219-af5fbf82)（PAPER11、V3 讀出、either_empty）、[`s12-ad-v1-0d9dfef`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-ad-v1-0d9dfef)、[`s12-tri-v1-4841f6e`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v1-4841f6e)、[`s12-tri-v2-f2f8862`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tri-v2-f2f8862)、[`s12-nf-v1-results-9423e4f`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-results-9423e4f)、[`s12-nf-v1-stats-r1-545eb75`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-nf-v1-stats-r1-545eb75)、[`s12-tsb-ad-v1-9e34dc0`](https://github.com/kuo1234/time-series-research-discovery/releases/tag/s12-tsb-ad-v1-9e34dc0)。
- **EDB 契約入口**：[`stage7/agents/S7_EDB/s7_edb_score_entrypoint.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_score_entrypoint.py) 與 [`stage7/agents/S7_EDB/s7_edb_system_selector.py`](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/stage7/agents/S7_EDB/s7_edb_system_selector.py)。選擇表判定為 BLOCKED，EDB 保持封存；不得以重現為由繞過 gate。

資料、權重、token／分數快取及部分執行收據由各階段另行管理，並非全部隨 Repository 公開。實際可重現範圍及已知限制請以相應階段的報告、manifest 與 freeze receipt 為準。

## 授權與資料

EDB 指 PhysioNet European ST-T Database v1.0.0，資料庫列示授權為 **Open Data Commons Attribution License v1.0（ODC-By 1.0）**。引用資料集時請同時引用：

- Taddei et al. (1992), *European Heart Journal*, **13**, 1164–1172。
- Goldberger et al. (2000), *Circulation*, **101**, e215–e220。

公開內容限彙總研究結果；不公開 EDB 原始波形、原始標註、逐點標籤或可識別個別記錄的資料。資料庫授權不應被解讀為自動涵蓋每一筆內容的其他權利；依 EDB 預登記與保管規則處理。

---

完整實驗狀態請見 [ViT4TS++ 結果索引](https://github.com/kuo1234/time-series-research-discovery/blob/research/core-synthesis-2026-12-02/research/core_synthesis_2026_12_02/RESULTS_INDEX.md)。
