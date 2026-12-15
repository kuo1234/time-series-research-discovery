# S11_IDEAS：視覺表示弱點與候選排序

## 摘要

本目錄是已曝光 DEV 上的適應性探索，不是確認性研究。當前 ViT4TS 使用全序列 detrend／min–max 預處理、240 點線圖視窗與凍結 patch 表示；現有診斷已顯示短事件與視覺候選漏失很多，但 Stage 6 也已測過 overlap stitching、4 點相位格及多種幾何修正。故本輪不重做解析度／分數路由，也不把「短事件難」當新發現。

## 候選排序

| 排名 | 候選與可否證問題 | 預期價值 | 新意邊界、成本與風險 | 本輪 |
|---|---|---|---|---|
| **1（既有假說診斷，非新方法）** | **全序列縱軸尺度污染**：當同一序列同時出現強、弱事件，global min–max 是否把弱事件壓到少數垂直像素？用 train-prefix robust y 範圍，能否增加弱事件可見高度且不大量截斷正常背景？ | 可用 CPU 量化 S7 renderer 已有的強尖峰尺度風險，不改 backbone；若幾何效應很小，可停止後續 encoder 成本。 | Stage 7 `COMPONENT_CATALOG.md` §T10 已明列強尖峰壓縮及分位裁切，並判高風險／不建議；因此假說本身也非新。本輪窄化為 prefix-only 3-MAD 與既定像素門檻的幾何稽核，不能視為 T10 的新方法或 ViT 效益證據。DEV 若無法精確配對就停止，不改成方便子集。 | **僅診斷；配對失敗則阻擋** |
| 2 | **缺測／不連續的線圖語意**：若缺測點被前處理填補或繪圖連線，模型是否把資料缺口當成平滑轉折或假尖峰？ | 可能暴露非數值性資料品質事件在視覺轉換中消失的盲點。 | 需先查 S4 renderer 的缺值契約與 P5 缺值率；若前處理已排除非有限資料，或沒有可靠缺值標籤，研究價值低。缺值感知圖表本身也屬成熟工程方向。暫不跑。 | 排後 |
| 3 | **局部視角間的語意不一致**：同一時間點在不同 240 點視窗／patch 相位下，patch score 是否不穩？ | 若可量化，可能用作視覺表示的可信度診斷。 | S6-RESOLUTION 已測最大／平均池化與欄位相位格；S11 issue #117 另提出以 R3 遮蔽預測欄差。任何新試驗必須轉向 token/embedding 層級，否則屬重複；需要新 encode 或既有 token cache。暫不跑。 | 擱置 |
| 4 | **局部時頻 cue**：局部頻率或小波證據能否在固定候選預算下救回視覺線圖漏失事件？ | 頻率異常可能與形狀異常互補。 | #120 已提出在等提名數／覆蓋／誤報下比較 CWT/STFT 與分數局部峰，並需要獨立來源組；本輪不再做同方向 CPU 變體。S6 與 #99 也已探索頻率／adapter 相關路徑。 | 排除 |
| 5 | **跨通道關係或物理約束**：以共通製程時鐘或合法狀態不變量抓出單通道看似正常的違規。 | 在多感測器／有工程規格的任務可能有高價值。 | #116 已提出共同製程時鐘／單調 DTW 格上的跨感測器失同步；因果多變量 TSAD 與 ICS invariant monitoring 也有成熟先例。此線不適合本輪單變量 ViT4TS 視覺表示小試。 | 排除 |

## 明確避開的既有提案／結果

- **Issue #116**：共用製程時鐘，用同一正常批次模板及單調路徑辨識跨感測器不同步。本輪不做跨通道對齊、DTW 或同步故障診斷。
- **Issue #117**：對 Stage 6 R3 欄差做四相位遮蔽預測。本輪不讀 R3 分數，不預測遮蔽欄、不改 temporal phase/pooling。
- **Issue #120**：局部 CWT/STFT cue 與原分數／等權融合的固定提名預算比較。本輪不算時頻係數、不換候選窗、不測召回或告警選擇。
- **Stage 7 T10**（`COMPONENT_CATALOG.md:241–243`）：渲染前穩健縮放／分位裁切已是內部工程候選，並因可能削掉尖峰而不建議。本輪不是首次提出或重新推薦它；若無法在既有 cohort 完成配對幾何稽核，就不進一步追做。
- Stage 6 `S6_RESOLUTION` 已報告：在已曝光 P5 上移除跨欄插值（R3−R0）VUS-PR `+.01527 [.01074,.02010]`，但 AP `−.01397 [−.01918,−.00890]`；不把該方向重包裝成新方法。
- Stage 8 已測 robust-z 數值重排與 VLM 候選重選；本輪只度量 renderer 的 y-axis 幾何，不融合原始數值分數或提案候選。

## 文獻核查與主張限制

1. He, Alnegheimish & Reimherr, **Harnessing Vision-Language Models for Time Series Anomaly Detection**, AAAI 2026, DOI [10.1609/aaai.v40i26.39319](https://doi.org/10.1609/aaai.v40i26.39319)。公開方法以線圖、滑動視窗及 patch-level feature map 做候選定位；因此不能主張「將時序畫成圖」或「patch 表示」新穎。
2. Jugel, Jerzak, Hackenbroich & Markl, **M4: A Visualization-Oriented Time Series Data Aggregation**, PVLDB 7(10), 2014, DOI [10.14778/2732951.2732953](https://doi.org/10.14778/2732951.2732953)。像素欄位的 first/last/min/max 聚合及線圖 rasterization 已有直接先例；本輪不把極值保留或抗下採樣當新意。
3. Liu & Paparrizos, **The Elephant in the Room: Towards a Reliable Time-Series Anomaly Detection Benchmark**, NeurIPS 2024 D&B, DOI [10.52202/079017-3437](https://doi.org/10.52202/079017-3437)。支持使用嚴謹 benchmark 指標與保守的解讀；不能因已曝光 DEV 的一個幾何代理結果宣稱一般方法增益。
4. Yang et al., **A Unified Framework for Multivariate Time-Series Anomaly Detection**, ICLR 2023, <https://openreview.net/forum?id=f25VGPzATcn>；Feng et al., **A Systematic Framework to Generate Invariants for Distributed Systems**, NDSS 2019, DOI [10.14722/ndss.2019.23265](https://doi.org/10.14722/ndss.2019.23265)。分別作為跨變量依賴／系統不變量方向已存在的例證，非本輪所提方法。

## 當前結論狀態

第 1 名為既有 S7 工程假說的幾何診斷，不主張新意。即便合成和 DEV 條件都通過，當前結論仍只限像素尺度代理；任何固定 encoder、雙 renderer 檢驗須另經新 cohort 預登記及明確授權。DEV 事件比例、組 bootstrap 及每層方向在結果報告完成前一律不預判。
