# VLM4TS G0 v4：CPU preflight 停止結果

這是 [PR #11 最新 review](https://github.com/kuo1234/time-series-research-discovery/pull/11#pullrequestreview-5616311644) 要求的 **CPU-only protocol-v4/preflight**。沒有執行新 GPU 推論、VLM API、模型變更或 G1。PR #11 的唯一研究 gate 仍是 `G0_PROTOCOL_INVALID`；本報告不把 v4 的局部統計變化重新包裝成正面效果。

## 凍結的候選與執行範圍

[protocol_v4.json](protocol_v4.json) 在本次 CPU preflight 前固定新 seeds `401/503/607`、同步/lagged 正常機制、phase surrogate/channel roll 兩種關係注入、三個事件位置、1024 點事件長度、224/56 window grid、16-slot 預算、train-only lag 候選 `0..8`、四個 gate 標籤與未來最多 36 次官方第一階段推論（估計 ≤30 分鐘）。**這個推論上限只是將來另案審核的資源上限，本次執行量為零。** 舊 smoke 的 `101/211` 與先前 proposal 的 `307` 都不列為新確認性樣本。

## CPU 實測與停止理由

[preflight_v4_results.json](preflight_v4_results.json) 保存 **36/36** 個預定關係事件的 event-level 證據。全事件數學控制均通過：排序值最大差 ≤`1e-9`、PSD 相對 L2 最大 `0.00421`（門檻 `0.05`）、指定正常 lag Pearson correlation 前後差最小 `0.84086`（門檻 `0.20`）、其他通道逐值未變。

但這些全事件控制**不足以**證明每張 224 點單通道圖像只含關係變化。每個事件均有至少 7 個 raw-image-support 完整落在事件內的候選窗；比較注入前後，第 2 通道的局部 mean 最大絕對變化 `0.4473`、std `0.2203`、PSD 平均值 `84.44`。這些是描述性最大值，未事先定義「無害」門檻，不能事後挑一個數字把局部變化判成無影響。即使邊界排除後，官方單通道 ViT 仍可能看到局部形狀或幅度差。

**證據解讀修正：** `84.44` 是未正規化的 FFT power 差，沒有尺度獨立的效果量意義；有限正常樣本之間也會有非零局部 mean/std/PSD 差。上述局部變化**不等於已證明單通道偵測器能辨識事件**。本輪停止的理由是歸因尚未被驗證，而不是宣稱單通道方法已足夠。未來如要判讀局部變化，應先固定正常對正常的參照變異分布，不能在本批已觀察資料上事後設門檻。

結果檔保留歷史 `valid` 欄以避免破壞既有讀者；新增 `event_invariants_valid=true`、`attribution_identifiability_valid=false`、`confirmatory_run_authorized=false` 與 top-level `gate=G0_PROTOCOL_INVALID`。任何後續自動流程不得以 `valid=true` 解讀成研究協定通過。

**停止決策：** 在目前的注入方式和 v4 候選資料上，純關係歸因不可成立；依 review 的「indispensable control 不能滿足就停 `G0_PROTOCOL_INVALID`」維持原 gate，不執行確認性 GPU sweep。這不是 B0、B2 或 VLM 的負面性能結論。若要再試不同的合成構造，必須另寫全新協定與 seeds，先凍結局部單通道等價性判準，再跑 CPU preflight；不能在這批已看過資料上迭代調到 PASS。

## 新增的可審查元件與測試

- [preflight_v4.py](preflight_v4.py) 給每個事件輸出 lag correlation、排序值、PSD、未改其他通道、支援有效局部窗的 mean/std/PSD 差；包含會拒絕未破壞關係與擅改其他通道的負測試。
- [numeric_v4.py](numeric_v4.py) 僅以 train 在 lag `0..8` 中選 channel-0→1 預測 lag；測試驗證同步與 lag4 兩機制，並驗證 test 值不會改變選定 lag 或 calibration 參數。B1 是單通道數值對照，B4 是 shuffled-train relation 對照，`B0+B4` 已在 protocol 明列為配對的 union control。
- [metrics_v4.py](metrics_v4.py) 在純 CPU fixture 上保存每事件得失、sham、正常段 false proposal 分母、未計入的邊界候選，以及原生 intervals 的原始與 test-clipped 版本。原生表不受 16-slot 限制，自訂預算表的 `B0/B1/B2/B3/B4/B0+B4` 同用 16 slots。**尚未以新 ViT 輸出驗證這些 metrics。**

## Reviewer-facing checklist

- [x] 新 seeds、event geometry、全部 gate 判準與推論上限已寫入 v4 JSON；沒有新 GPU run。
- [x] 36 個事件的關係變化、邊際/PSD、其他通道不變量有逐事件數字與負測試。
- [x] 局部單通道 shift 已量測，發現 attribution confound，沒有事後調門檻。
- [x] numeric lag 使用 train-only；B1/B4 與 B0+B4 falsification control 已定義。
- [x] 事件得失、sham、正常 false-proposal 分母與 native/test-clipped interval 有 CPU 測試。
- [ ] 若 reviewer 認為還可作確認性研究，需**另案**新資料構造與局部等價性門檻；先審查再允許 1–2 smoke，之後才討論完整 ≤36-call sweep。
