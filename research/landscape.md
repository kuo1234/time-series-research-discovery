# 研究版圖（Landscape）

查核日期：2026-10-21。
搜尋方式：先以 alphaXiv 主題探索，每個方向限 2024-01 之後，取前 10–16 篇。再用 web search 做定點查核。可疑的重疊論文會讀全文的方法、實驗與限制段落。
各方向列出的論文都是代表作，不是完整清單。arXiv 編號見 [../references/bibliography.md](../references/bibliography.md)。

> 整體觀察：2026 年時間序列論文數量非常大。只要是「通用」的改良點，例如 test-time adaptation、context 選擇、週期建模、conformal、不規則採樣，幾乎都已有多篇 2026 年論文。
> 因此較可行的切入點是：**某個熱門方法中某個被文件化、但被明確排除在既有研究之外的處理流程。**

## 方向總表

| # | 方向 | 2025–2026 擁擠度 | 代表性近作 | 判斷 |
|---|---|---|---|---|
| D1 | TSFM 推論期穩健性（感測器故障、缺值、context 污染） | 中 | SensorFault-Bench (2605.10822)、t0 report 缺值實驗 (2609.24559)、GITCO (2606.05332)、能源 TSFM 缺值穩健性 (2602.10848) | **保留**，產生候選 C1 |
| D2 | TSFM 效率與 context（context 長度、block skipping、串流推論） | 高 | Instance-Adaptive Prompts (2609.34786)、Structured Block Skipping (2610.13208)、Break-Even Analysis (2607.04919)、TiRex-2 串流 (2607.01204)、TempoPFN (2510.25502) | 淘汰（C5、C6） |
| D3 | 預測的 Test-Time Adaptation 與 online adaptation | 很高 | 2605.17250、2609.34638、2610.12232（delay-aware audit）、2605.08005、2601.12893、2610.00405、2606.14222、2609.01126、2610.22872 | 淘汰（C4） |
| D4 | 不確定性與 conformal 區間 | 很高 | 2610.26987、2608.10553、2605.08857、2610.02777、2601.18509（benchmark）、2609.33866 | 淘汰（C8） |
| D5 | 週期性或輕量預測（CycleNet、SparseTSF 類） | 高 | CycleNet (2409.18479)、SparseTSF (2405.00946)；後續 POEM (2608.03630)、PAMod (2605.00466)、Paloma (2610.25392)、CAMP (2608.04051)、CARNet (2607.21681) | 淘汰（C7） |
| D6 | 不規則採樣與補值 | 高，且評估規範仍在變 | APN baseline (2505.11250)、BITS (2609.33303)、Beyond MSE (2608.17293)、基函數觀點 (2608.17284)；補值 2608.21207、2607.23503 | 淘汰（C9、C10） |
| D7 | TSAD 後處理流程（門檻、inference windowing、通道聚合） | 中；**門檻部分偏少** | Inference windowing (2606.09874)、Mostly Univariate (2606.02670)、SPOT (KDD 2017) 系譜：FluxEV (WSDM 2021)、Adaptive EVT (2609.10017)、SCS/MACS (2508.06638) | **保留門檻部分**，產生候選 C2；windowing 已有人做（C11）；聚合的新穎性低（C12） |
| D8 | 以 TSFM 做異常偵測 | 高 | Uray et al. (2607.12454)、ChronosAD (2606.01300)、NCL (2610.06453)、Anlu (2610.06180)、IBM adaptive conformal (2604.20122)、TimeRCD (2509.21190)、StrAD 串流 benchmark (2609.39215) | 附條件保留，產生候選 C3 |

## 各方向重點

### D1 TSFM 推論期穩健性 → 保留
- SensorFault-Bench（2026-05，程式碼 Apache-2.0）用四個真實資料集和八種感測器故障情境做壓力測試。結果顯示 Chronos-2 在 ETTh1 與 Traffic 的最差情境退化最大。
- 該 benchmark 把 StuckSensor 與 MissingData 都以 forward-fill 呈現，並說明其他補值方式不在其範圍內。所有 robustness-improvement 方法也只套用在五個需訓練的架構上，Chronos-2 只作為參考模型。換句話說，**「如何讓 zero-shot TSFM 在可用性故障下更穩健」被明確留白。**
- 另一份 2026 技術報告（t0）的實驗顯示，缺值若以「未觀測」交給模型，Chronos-2 是三個受測模型中退化最少的。這是候選 C1 的間接支持證據。
- 最接近的方法是 GITCO：它在推論期以 Gate/Router/Critic 抑制有害 patch，測於 TimesFM 2.5 單變量的 GIFT-Eval。它處理的是一般 context poisoning，不是可用性故障，也不處理跨通道傳播。

### D2 TSFM 效率與 context → 淘汰
- 「更短或更精簡的 context」「推論期跳層」「break-even 分析」「regime change 下的 ICL」在 2026 年都已有專文。
- 串流推論方面，TiRex-2 已主張以 xLSTM 遞迴狀態達到每 patch 常數成本。剩下的是開放 API 尚未暴露狀態等工程問題，不足以構成研究問題。

### D3 Test-Time Adaptation → 淘汰
- 2026 年單是 TSF-TTA 就有十篇以上。其中 2610.12232 專門審查 TTA 方法是否用到「尚未揭露的未來標籤」。另有 Proceed（arXiv 2412.08435）處理 online forecasting 的延遲回饋，但本輪未重新核對其內容。
- 單一改良很難避開既有工作。

### D4 Conformal → 淘汰
- 2025–2026 年已有 benchmark、入門綜述，以及 retrieval、regime-aware、PID-expert、localized 等多種變體。
- 單一機制改良的空間被切得很細，而且彼此重疊。

### D5 週期性輕量預測 → 淘汰
- CycleNet 自承需要預先給定週期長度。但 2026 年已有多篇處理「週期漂移 / 相位偏移」的方法（POEM、PAMod、Paloma、CAMP、CARNet），直接重疊。

### D6 不規則採樣與補值 → 淘汰
- 不規則預測方法很多，2026 年又出現兩篇重新檢討評估方式的論文（BITS、Beyond MSE），基準本身仍在變動。
- 「訓練遮罩與真實缺值樣式不符」也已有針對真實缺值的研究。

### D7 TSAD 後處理流程 → 保留門檻部分
- TSB-AD（NeurIPS 2024 D&B）以 threshold-free 的 VUS-PR 作為主要指標，所以**門檻選擇本身在主流 benchmark 中幾乎不被評估**。但部署時一定要設門檻。
- SPOT 仍是許多 TSAD 程式碼內建的門檻方法：TranAD 與 OmniAnomaly 的 repo 都內附 `spot.py`。
- 2606.09874 已完成「推論 stride（重疊或不重疊視窗）」研究，相對增益可達約 28%，故 windowing 不再列入。
- 2606.02670 顯示八個常用 MTSAD benchmark 的異常幾乎都伴隨單變量偏離。這支持「逐通道校準後再聚合」，但這是很常見的工程作法，新穎性低。

### D8 TSFM 異常偵測 → 附條件保留
- Uray et al. (2026) 以 TimesFM 在 SWaT 做 zero-shot 偵測。作者指出持續型異常會在同一個 sliding window 內被模型適應，誤差維持很低，F1 接近 0，這是 `DOCUMENTED` 的失效。
- 但 2026 年 10 月已出現 NCL（以 normality constraint 調整 TSFM 做 TSAD）、Anlu（in-context TSAD）等，重疊風險高。

## 未涵蓋或僅淺掃的方向

- Time-series compression / tokenization、representation learning、classification（ROCKET 系列）、RUL（C-MAPSS）、hierarchical forecasting：本輪未投入搜尋額度，不做判斷。
- GIFT-Eval、Monash 只作為候選資料的背景，沒有獨立分析。
