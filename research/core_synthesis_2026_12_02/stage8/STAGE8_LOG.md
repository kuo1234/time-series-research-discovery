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

## 2026-12-11 G0 結果：`STOP_NO_FP_ROOM`（依 PREREG_S8_VLM 定稿修改第 3 點；`agents/S8_VLM/G0_REPORT.md`）
- P5 全池 511 條／381 組；現任偵測器是 H0（PCW_x30），候選為 1% 預算加 NMS。64 個 manifest packet 的候選雜湊全部相符。
- **unmatched FP 候選只占所有候選的 9.65%**（組等權），低於 20%，觸發停止條件。
- 第二個條件：oracle 可移除的 FP，換算到 D 集 48 個 packet 是 19.23 個，沒有低於 6，所以只有第一個條件觸發。
- **判讀**：在 1% 預算下，PCW_x30 的候選約 90% 都落在真事件上，問題不在誤報，而在**漏失**（H0 的事件命中率約 48%；HEADROOM 顯示 69% 的漏失「沒有局部可分訊號」）。純粹 keep／reject 的 VLM 驗證器沒有空間可以發揮。
- **依預登記，G1 不執行**；kuo 上的 vLLM 服務也不啟動。這是方向性的負結果，不代表 VLM 在其他角色上無效。

## 2026-12-11 G0′ 結果：**通過**，三個停止條件都沒有觸發（S8-A1；`agents/S8_VLM/G0P_REPORT.md`）
- **oracle 重排的召回增量**（固定 k，組等權）：**+.0874**，門檻是 +.03。
- **第二層可觸及的漏失事件**：3,789 個，換算到 D 集約 466.5 個，門檻是 6 個。
- **B1′ 數值重排的增量**：**−.0425**。簡單的 robust-z 重排反而降低召回，遠低於 oracle 增量的 80%，所以 VLM 不是多餘的。
- 下一步：在任何呼叫之前凍結 G1′ 的執行細節，包括 token 處理、prompt 與 schema，寫成 S8-A2；kuo 上的服務等 Stage 7 encode 完成後才啟動。

## 2026-12-11 晚間：模型候選改評估 Qwen4-35B-A3B-FP8（尚未寫修正案，**沒有任何 G1′ 呼叫**）
- Owner 決定服務放在 kuo、主程式在 lab2 透過內網呼叫，並想評估改用 Qwen4-35B-A3B；原則是「先確認可以執行，正常後再考慮」。
- 因此 **S8-A3（改在 lab2 本機執行）沒有實施**：lab2 上的串接在發出任何呼叫之前就停止了（0 次呼叫）。S8-A3 視為作廢。
- **kuo 現況**（主模型只讀查核）：
  - Owner 先前已下載 `Qwen/Qwen4-35B-A3B-FP8`，revision `4d35041fcd017a5608bd83bb65388757919d029c`，60.2 GB，`Qwen4MoeForConditionalGeneration`，有 `vision_config`，可以看圖；
  - `Qwen3-30B-A3B-Instruct-2507` 是純文字模型，不適用；
  - BF16 版有 113.7 GB，kuo 放不下。
  - kuo 上既有的 vLLM 映像已確認支援 Qwen4 架構，沒有另外安裝。
- **lab2 的 processor profile**（Qwen4，只用 CPU）：64 個 packet 都放得下，最大請求 9,222 token；局部圖可維持 512×256；圖片雜湊全部吻合。收據在 lab2 `~/geo_pilot/s8_vlm_processor_profile_20261211/output/QWEN4_G1P_PROCESSOR_PROFILE.json`。
- **下一步**（Owner 回來後）：在 kuo 上載入一次、用合成圖做 smoke，量記憶體用量與速度。正常的話，再決定是否寫 S8-A4（改用 Qwen4）以及 G1′ 的時機。
