# Stage 4 確認（INCART／MCM）偏差、例外與限制紀錄

| 代號 | 內容 | 影響 |
|---|---|---|
| D1 | **INCART 有效樣本遠小於預期**：75 筆中 50 筆因「前 60 秒含異常拍」被凍結協定的 eligibility 規則排除（規則原本是為了讓 train 前綴可作操作點校準），另 13 筆評估段無正標籤（VUS 無定義，機械排除）；實際評估 **12 筆、10 位病患**。 | 統計檢定力大幅降低；H1／H6 的 CI 很寬。這是主模型在協定設計上的失誤（排除規則未事先估計可能的排除比例）。不得事後改變排除規則。 |
| D2 | **修正案 A1 的時間點**：A1 commit `a7b7908`（2026-12-06T17:37:25Z）晚於包含 x 臂的 label-free 確認 runner 啟動（17:25:39Z），也晚於 prereg-only 臂的部分 label-free 分數。A1 是在**解封與任何確認指標計算之前**登記；沒有使用任何確認分數或標籤選擇 X。X 的規則寫下時已看過 E15 前 28 條、E16 前 54 條的 DEV 中間結果（S4_REVIEW R1 §3）。 | A1 的 H6–H8 屬於「看過開發結果後、解封前登記的次要假說」。 |
| D3 | **確認評分重跑**：為加入比例稀有度臂，停止 prereg-only run，以 `prereg_plus_rarity` 重跑 131 條；3 條舊序列的 PREREG 臂與新 run 逐點最大差 0（容差 1e-6）。程式 sha：confirm runner `1086e147…f337`（manifest 記錄）。 | 不影響 PREREG 臂數值。 |
| D4 | **INCART 凍結前 metadata 曝光**：S4_DATA 核對病患對照時，工作輸出意外包含部分診斷 metadata；未用於挑選記錄，beat 註記在凍結後才由隔離程式轉換。病患層級與 DEV（UCR ECG）互斥無法正式證明。 | 不能稱為已驗證的獨立確認集；稱為「外部、label-blind 取得的確認來源」。 |
| D5 | **MCM 局部相似警示**：`purchase-01`、`unavail-01` 與 DEV 有局部相似連結；兩條在評估段皆無正標籤而被機械排除，所以 MCM 主結果即為排除後的敏感度結果。 | 無。 |
| D6 | **MCM 無 train 前綴**：`train_end=0`，合法操作點指標為 NA；MCM 只報排序指標。 | 次要指標缺。 |
| D7 | **基線缺項（S4_REVIEW R2 更正）**：確認 run 沒有 KShapeAD（資源；它本來就不在 PREREG 列出的基線中）。INCART 其實有 `train_AB_join`（12/12，VUS .258，test-only .248），但前綴自我匹配會讓操作點失真；MCM 無前綴，不適用。 | 強基線完整度的差距，不影響 H3。 |
| D9 | **確認 runner 的 manifest**：`freeze.commit=null`、`push_confirmed=false`（執行器沒有綁定 commit）；一致性檢查只涵蓋 3 筆 × 3 個 PREREG 分數鍵（逐點差 0），不代表 131 筆所有臂都驗過 parity。遠端 `s4_metrics.py`（`506ea696…`）與本機（`f2665ca1…`）的差異只在未使用的 CLI 路徑與 UCR top-1 條件，評估核心相同（R2 §2）。 | 無判定影響。 |
| D8 | **評估連線中斷**：遠端評估在 SSH 斷線前已完成並寫出檔案（08:47–08:48 本地時間）；結果檔取回後以 CPU 重算主要對比，數值一致。 | 無。 |
