# Stage 12 夜間交接｜2026-12-17

## 截至 02:40 CST

- **事實｜結果收集**：`S12_X/SHORT/`、`S12_X/LAYER/` 目前只見 `ARMS.md`，尚無 `REPORT.md`；指定的 kuo repo 路徑也未見這兩個輸出目錄或相符執行程序。沒有重啟任何程序。既有工作狀態可能在其他 session，繼續等報告。
- **事實｜PREFIX**：lab 上 `S12_PREFIX/run.sh` 與 `prefix.py` 仍在跑（PID 225129/225608）；最新可見 `run.log` 為 P2 第 261 條，`run_f2pref.log` 的合成測試通過後仍等待 GPU 主計分完成。GPU 有工作佔用，未干預；尚無 `REPORT.md` 或完成狀態檔。
- **事實｜Part V**：尚未計算任何 V 指標；SHORT／LAYER 未完成且尚未到 10:00 截止，因此未寫追加候選條款，也未啟動 GPU 試跑。
- **事實｜Git**：工作樹在 `research/stage4-2026-12-06`，HEAD `c9b3d04` 同時等於遠端 core 與 stage4 refs。本地 `research/core-synthesis-2026-12-02` 落後 349 筆；已切回同步分支，未改動或清除任何未追蹤檔，後續從同步 HEAD 按指定 refspec 推送。
- **事實｜能力限制**：此 session 沒有 spawn-agent 工具；未另派 luna。既有 SHORT／LAYER／PREFIX 工作不重做。
- **事實｜新探索設計**：建立 `S12_X/CALIBRATION/PLAN.md`；先只鎖定既有 11 條探索樣本上的 median/IQR、prefix-rank 與固定 split-prefix KS 可靠度權重對照。L6 快取為 FP16，結果不得外推到 Part V FP32 W6。計畫已寫定；尚未算新指標。

## 判讀與下一步

- **推論**：校準與配重值得在已曝光 E 樣本上做小型機制探索，但 11 條及 FP16 W6 的範圍不足以改寫 V 主臂或宣稱泛化。
- 等 SHORT／LAYER／PREFIX 報告後先核對附帶重建腳本、樣本池與標籤邊界；完成一項即更新本報告、日誌、PR #123 與審查快照。
- 若 12-17 10:00 CST 前 SHORT／LAYER 仍無報告，Part V 只跑預登記主要與既定次要比較；追加候選不納入。先做不看標籤的 5 條成本試跑並提交 `S12_FUSE/V/COST.md`，再依 PREREG 全量。
- CALIBRATION 只有在 PLAN 提交後才可計新指標；Part V 驗證池 `E == 0` 不得被任何探索臂讀標籤。

## 02:54 CST 補記

- **事實｜實作**：`S12_X/CALIBRATION/` 已有前綴校準、rank、可靠度權重、逐點融合與封存分數重建腳本；6 個純函式測試通過，`py_compile` 通過。`Z50`／B0 選窗與 Part E 精確對照設為執行時硬檢查。
- **事實｜邊界**：尚未執行 `run.py`，沒有新增標籤指標；接下來是既有 11 條的 CPU-only 探索，不用 GPU。
- **推論**：執行前仍需確認腳本的來源、雜湊與 Part E 對照；任何 Z50 不一致即停止，不讀 E==0。

## 02:57 CST 補記

- **事實｜啟動錯誤**：首次 GB10 CPU 重播立即因 `EDIR` 相對路徑錯置而終止，尚未開啟任何事件或序列標籤、未算指標，也未使用 GPU。已將資料目錄修正為 `S12_X` 的同層 `S12_FUSE/E`；修正後尚未重跑。
- **事實｜資源**：GB10 上 SHORT 的 GPU 程序可見且仍在跑；未觸碰該程序。校準工作僅 CPU。
- **推論**：此為路徑 bug，非設計偏離；只有在完整分數 SHA 和既有 B0/Z50 對照通過後才接受重播結果。
