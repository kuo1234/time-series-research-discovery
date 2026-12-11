# Stage 8：VLM 驗證分支（探索性）

## 2026-12-11 開題
- **依據**：Owner 提供的策略文件 `VLM4TS_RESEARCH_STRATEGY_2026-12-11.md`；luna 的對照閱讀在 `STRATEGY_READING_luna.md`。
- **Owner 決定**：
  - 現在開始，與 Stage 7 平行進行。
  - 後端是**本地開源 VLM，架在 kuo 上**，開內網端口給 lab 與 lab2 連線。
- **範圍**：獨立的探索性分支，路線為 G0（錯誤台帳，不呼叫 VLM）→ G1（凍結候選的可行性試驗，最多 216 次呼叫）。
  - **不修改** S7 的 P1–P3 預登記；**不作為** P3 的閘門；**不加入** EDB 的選擇表。
  - 若 G1 在 EDB 解封之前就有正面結果，主模型會在解封前決定是否寫 S7-EDB-A8；否則照 A7 執行。
- **新意界線**：「事件對難正常排序」已由 S7 的 P3-RANK 涵蓋。本分支的新意只放在「有限預算下的證據選擇」與「事件錯刪風險 R_del 的控制」；Vista、TRACE、TimeRLM、RAAS 等是直接先例。
- **既有材料**：主 repo `experiments/vlm4ts_g0/`（早期 G0 判定 `G0_PROTOCOL_INVALID`，沒有跑任何 VLM 推論；另有 P0 的雙階段設計與文獻評估）。

## 2026-12-11 Owner 決定：服務方式與啟動時機
- kuo 上的 VLM 服務**可以使用 vLLM**。這只是為 Stage 8 開的例外，「vLLM 保持關閉」對其他用途仍然有效。
- 服務要設記憶體上限，並納入 kuo 的資源守衛：可用 RAM ≥ 6 GiB、GPU 比例總和 ≤ 0.95。
- **啟動時機**：等 Stage 7 Phase 1 的全池 encode 結束之後。在那之前完成 G0、預登記與 packet 產生器。
- 內網端口：只綁定內網介面，使用 API key，限制來源 IP 為 lab 與 lab2。
