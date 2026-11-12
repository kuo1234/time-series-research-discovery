# PAPER11-C v1 Amendment 1（封存；在任何標籤開啟之前）

> **owner 決定：** 2026-11-09 在對話中選擇「套用 Amendment 1 並重跑一次」。
> **起因：** 第一次執行在標籤前 `TECH_STOP G3`（`SMAP_G-2` 為 4.78e-6 > 1e-6），見 `PAPER11_RUN1_TECH_STOP.md`。
> **Reviewer：** 尚未審查本修正；此為 owner 決定，依規則揭露。

- **A1-1：** `p11_score.py` 只改 G3 的容差，由 1e-6 改為 **1e-5**；docstring 同步。其他程式碼逐行不變。
  - 每條序列的 G3 值寫入 `gate.json`（`detail.G3`）。
  - G2（1e-6）、G4（1e-6）與其餘閘門不變。
- **A1-2：**
  - kuo 上第一次執行的保留物改名保存，不刪除：claim 檔 → `p11_score.claim.attempt1_G3`；輸出目錄 → `p11_20261109_attempt1`；token 目錄 → `p11_tokens_w240_attempt1`。
  - 從頭重新執行一次，重新 encode。
- **A1-3：**
  - `run_p11.sh` 改為核對 `SHA256SUMS_SEAL_A1`；
  - 原 `SHA256SUMS_SEAL` 保留，作為 v1 原始封存的紀錄。
- **A1-4：** 重跑若再出現任何 TECH_STOP 或 INVALID，交 Reviewer 審查，不再自行重跑。
- **A1-5：** 結果文件必須揭露第一次的停止與本修正，並註明本修正只放寬 G3，且發生在標籤開啟之前。
