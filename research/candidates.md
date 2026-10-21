# 全部候選與初步淘汰理由

格式：**原始方法 → 限制 → 單一改良**。
狀態分為 `SHORTLIST`（主推）、`BACKUP`（附條件備選）、`ELIMINATED`（淘汰）。
「問題證據」指限制本身的證據等級，不是改良效果的證據等級。改良效果目前一律是 `SPECULATIVE`。

| ID | 原始方法 → 限制 → 單一改良 | 問題證據 | 狀態 | 主要理由 |
|---|---|---|---|---|
| **C1** | Chronos-2 → 可用性故障被 forward-fill 成平線後，被當成真實觀測，造成大幅退化 → 偵測重複值連續段並轉為缺值，交給原生 mask | `DOCUMENTED`（SensorFault-Bench 官方 artifact 的數值） | **SHORTLIST #1** | 失效有數字；benchmark 明確把 Chronos-2 排除在穩健性方法之外，也把其他補值方式列為範圍外；改良不需訓練；資料與程式都公開 |
| **C2** | SPOT/DSPOT → peak set 收進所有超越點，相依分數成串進入，可能抬高門檻，也讓 `q` 不再對應告警事件率 → declustered peak update（只收叢集最大值） | 承諾與例子 `DOCUMENTED`，成因 `PLAUSIBLE` | **SHORTLIST #2** | 部署上需要告警預算；主流 benchmark 不評估門檻；CPU 即可完成；EVT 理論可解釋機制 |
| **C3** | TSFM 預測殘差式 AD → 持續型異常進入 context 後，誤差下降 → 依分數將可疑點遮罩為缺值，並設定釋放上限 | `DOCUMENTED`（Uray et al. 2026） | **BACKUP** | 失效有文件；但 2026 年 TSFM-AD 工作密集，重疊風險高；並受「良性 regime change 與持續故障無法只靠歷史區分」的可識別性限制 |
| C4 | TAFAS/PETSA 類 TSF-TTA → 依賴當下揭露的真值，或延遲處理不當 → 延遲一致的調整 | `DOCUMENTED`（2610.12232 的 audit） | ELIMINATED | 2026 年 TSF-TTA 超過十篇，且已有專門的延遲審查 |
| C5 | Zero-shot TSFM → 長 context 成本高、舊 regime 干擾 → 依變點裁切 context | `PLAUSIBLE` | ELIMINATED | GITCO、Instance-Adaptive Prompts、ICL under Regime Change、Block Skipping 已覆蓋 |
| C6 | TiRex（xLSTM TSFM）→ 每次預測都重算整段 context → 串流狀態延續 | `DOCUMENTED` | ELIMINATED | TiRex-2 已主張常數成本串流推論；剩下的是工程問題 |
| C7 | CycleNet → 週期長度 W 需預先給定，無法處理週期漂移 → 自適應週期或相位 | `DOCUMENTED`（CycleNet 自述） | ELIMINATED | POEM、PAMod、Paloma、CAMP、CARNet 等 2026 年後續工作直接重疊 |
| C8 | ACI / Conformal PID 類 → 步長或分數器選擇 → 單一校準策略 | `DOCUMENTED` | ELIMINATED | 2025–2026 年變體極多，另有 benchmark |
| C9 | t-PatchGNN 類不規則預測 → 固定時間跨度 patch → 自適應 patch | `PLAUSIBLE` | ELIMINATED | 2025–2026 年不規則預測方法密集，例如 2505.11250 的 simple baseline（其 patch 設計本輪未核對全文）；評估規範（BITS、Beyond MSE）仍在變 |
| C10 | SAITS 類補值 → 訓練時隨機遮罩，與真實區塊缺值不符 → 依真實缺值樣式遮罩 | `PLAUSIBLE` | ELIMINATED | 已有針對真實缺值的 2026 年工作，例如 2608.21207 |
| C11 | 重建式 TSAD → 推論時用不重疊視窗 → 改用重疊視窗 | `DOCUMENTED` | ELIMINATED | 2606.09874 已在 TSB-AD 與 UCR 完成系統研究 |
| C12 | 多變量重建或預測 detector → 跨通道以平均聚合誤差，稀釋單通道異常 → 逐通道校準後取 max 或 top-k | `PLAUSIBLE`（2606.02670 的資料結構發現） | ELIMINATED | 屬常見工程作法，新穎性低；也已有 rank-calibrated 的多串流方法（2608.21251） |
| C13 | TSFM → 缺值下的穩健性 → 改進缺值處理 | 已被量測 | ELIMINATED（併入 C1 當證據） | t0 report 與能源 TSFM benchmark 顯示，缺值以遮罩交給模型時退化有限；真正的缺口是「缺值被偽裝成觀測值」，也就是 C1 |

## 保留候選的一句話說明

- **C1**：模型本來就會處理缺值，問題是資料管線把「沒有資訊」偽裝成「平穩的真實值」。只要把這段資訊還原為缺值，可能就能大幅回收退化。需要研究的是：沒有標籤時如何偵測，誤判真實平台值的代價多大，以及退化有多少是經 group attention 傳到其他通道。
- **C2**：SPOT 的 risk `q` 是每點超越機率。異常分數成串超越時，同一個事件會貢獻許多相依的 peak。這可能改變 GPD 尾部估計，使門檻在事件後被抬高，也讓「`q` 控制誤報數」對告警事件不成立。改良只動 peak set 的收錄規則。
- **C3**：與 C1 用的是同一種「缺值遮罩」工具，但目的不同：C3 用在偵測，C1 用在預測。只有在確認 NCL、Anlu、GITCO 不含此作法後才值得投入。另外提醒：這與使用者先前在其他 repo 探索過的「記憶或 context 自我遮蔽」議題概念相近，Reviewer 可判斷是否算重複投入。

## 淘汰原則說明

- 淘汰的依據是「已有直接重疊的近作」或「改良只是常見工程作法」，不是因為方法年代較早。
- C4–C10 的淘汰只基於摘要層級的重疊掃描，代表在本輪額度下的判斷，不代表這些方向完全沒有空間。
