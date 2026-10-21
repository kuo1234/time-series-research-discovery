# 可用資料與取得方式

本輪**未下載**任何資料，下表的來源、授權與規模取自官方 README 或資料說明。標註「待確認」的項目需在下載後核對。
每列最後一欄回答一個關鍵問題：這份資料能否**真正**驗證該研究問題，而不只是形式上有時序欄位？

## C1 使用的資料（SensorFault-Bench 的四個任務）

資料說明來源：SensorFault-Bench 的 `README.md` 與 `data/README.md`。

| 資料 | 內容 | 官方來源 | 授權（依 benchmark 說明） | 規模（benchmark 設定） | 能否驗證 C1 |
|---|---|---|---|---|---|
| ETTh1 | 電力變壓器遙測，每小時 | github.com/zhouhaoyi/ETDataset（ETT-small） | CC BY-ND 4.0 | 7 個輸入通道，全部是預測目標；輸入窗 96，預測 96 | **能**。Chronos-2 在此 StuckSensor 退化 D=1.448；7 個通道全在同一個 group，可測跨通道傳播 |
| Traffic | 高速公路車道佔有率，每小時 | THUML 的 Time-Series-Library HF CSV；benchmark 說明其集合存檔於 doi 10.5281/zenodo.4656132 | 依上游來源 | 862 個通道，全部是目標；輸入 96，預測 96 | **能**，且是最強的訊號（D=1.911）。但 862 個通道在 CPU 上推論較重 |
| Beijing Air Tiantan | PM2.5 與氣象，單一測站 | 上游 UCI Beijing Multi-Site Air Quality（doi 10.24432/C5RK5G）；benchmark 處理後的版本放在 Kaggle | 處理版 CC BY-SA 4.0 | 24,038 列；12 個輸入通道，1 個目標 | 部分。Chronos-2 的退化較小（StuckSensor 1.230），可用來檢查改良是否在單目標加共變數的情境下沒有傷害 |
| Penmanshiel WT08 | 風機 SCADA（工業），每小時 | 上游 Zenodo v3（doi 10.5281/zenodo.16807304）；處理版放在 Kaggle | 處理版 CC BY-SA 4.0；上游授權待確認 | 25,867 列；65 個輸入通道，1 個目標（power） | 部分。退化較小（StuckSensor 1.095），但屬真實工業資料，可用來檢查真實平台值（如停機時功率為 0）造成的誤遮罩代價 |

補充：
- benchmark 的故障是在**輸入歷史**上注入，評估目標仍是真實的未來值。所以「故障位置」是已知的，可以做 oracle 上界比較。這是 C1 能做到公平驗證的關鍵。
- 注入故障屬於受控的半合成情境，但底層序列都是真實觀測，符合「真實觀測時序為主」的要求。真實現場的 stuck 段應另找佐證（見 C1 的風險）。
- Kaggle 處理版需要 Kaggle API。也可依 data guide，從 UCI 與 Zenodo 的原始檔用官方前處理腳本重建。

## C2 使用的資料

| 資料 | 內容 | 官方來源 | 授權 | 規模 | 能否驗證 C2 |
|---|---|---|---|---|---|
| TSB-AD-U / TSB-AD-M | 經人工與模型雙重檢查的 TSAD 資料集合 | www.thedatum.org/datasets/TSB-AD-U.zip、TSB-AD-M.zip；repo：TheDatumOrg/TSB-AD | 前處理 Apache-2.0；各原始資料依其授權 | 共 1070 條序列、40 個資料集。M 的 File_List：Eva 180 條加 Tuning 20 條 | **能**。檔名內含訓練段長度 `tr_` 與第一個異常位置 `1st_`，例如 `057_SMD_id_1_Facility_tr_4529_1st_4629.csv`，可直接取得乾淨的校準前段。需要篩出「含多個異常事件」的序列，才能觀察事件後門檻是否被抬高（待統計） |
| SMD（Server Machine Dataset） | 28 台伺服器，38 維 | github.com/NetManAIOps/OmniAnomaly（ServerMachineDataset） | repo 為 MIT | 各機台長度不同，為數萬點等級（下載後確認） | 能。TSB-AD-M 已收錄部分 SMD；機台多、事件多，適合看門檻軌跡 |

注意：
- 不建議用 SMAP/MSL 當主要證據。已有文獻質疑這類 benchmark 的標註品質，例如 Wu & Keogh 對 TSAD benchmark 的批評，本輪未重新核對；2606.02670 也觀察到 MSL/SMAP 的單變量偏離比例（0.42、0.23）明顯低於其他資料集。
- C2 不需要 VUS-PR，因為它是 threshold-free 指標。評估改用事件層級的誤報率與召回率，見 experiment_proposals。

## C3 使用的資料

| 資料 | 官方來源 | 取得方式 | 能否驗證 C3 |
|---|---|---|---|
| SWaT | 新加坡 SUTD iTrust | 需填申請表（本輪未核對最新流程） | 能。Uray et al. 的失效就是在 SWaT 上觀察到的，有大量長時間攻擊段 |
| TSB-AD-M | 同上 | 直接下載 | 部分。需先統計異常長度分佈，確認有足夠多的持續型異常（待確認） |

## 不採用的資料與理由
- 自行生成的 synthetic data：不作為主要證據，只在 C1、C2 的機制驗證中當單元測試（可選）。
- GIFT-Eval / Monash：與三個候選要回答的問題沒有直接關係，本輪不列入。
