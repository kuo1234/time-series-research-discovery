# Stage 5 共用規則（2026-12-08 起）

所有路徑用絕對路徑；**不要寫入 `/Users/kuo/Desktop/code/time-series-research-discovery`**。Stage 5 目錄：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage5/`。Stage 1–4 的檔案不可修改（只讀）。

## Owner 的新方向（2026-12-08）
- 重新審視 R1–R6、Stage 1–4 的所有正負結果；**不再侷限於 kNN、白化、距離函式與記憶聚合的優化**。
- **解除「凍結 CLIP」與「完全免訓練」的硬限制**：允許修改 CLIP 內部架構、attention、token 表徵；可用 adapter、LoRA、其他 PEFT、局部或完整微調；可結合其他模型的優點。
- 仍以 **ViT4TS 為研究基礎**（折線圖 → 視覺 Transformer → 局部證據 → 異常分數），優先**有明確機制與研究貢獻**的改進，而不是單純換成另一套模型。
- 可推翻過去的研究假設，但要有依據。**不要求所有資料集都贏，可接受大贏小輸**；重點是實質增量、新穎性、可解釋性。不要過早收斂成純實證診斷論文；也不要因為過去某個訓練方案失敗（例如 P3 adapter 合成監督、S4_LEARN 跨序列對比投影）就排除所有可訓練方法。
- Owner 提示（只是提示）：few-shot 正常參考與記憶污染辨識；條件式異常偵測與時間情境建模；patch／window／event 層級的局部證據選擇；counterfactual token evidence；可訓練 temporal head、跨層特徵處理與其他新架構。

## Stage 4 已知事實（精簡；細節見 `stage4/STAGE4_REPORT.md`、`stage4/agents/S4_MAIN/MAIN_LOG.md`）
- ViT4TS 是無標註、轉導式自參照：正常記憶＝含異常的測試序列本身；視窗 240 點、stride 60，高度重疊。
- PCW（每序列每 patch 位置置中＋ZCA）對 UCR 類單一形態異常大幅有利（DEV-A +.226），在多事件序列有害（−.085）；外部 INCART／MCM 預登記主假說未過。
- 近鄰統計：k3→x30 的效應主要來自近鄰數 × 聚合方式的交互作用（E20），PCW 放大它；多事件層中與**異常事件長度**強相關（rho ≈ .54），與事件數無關（S4_WHY）。
- 負結果：NWP、部分白化、融合、截斷秩、光譜分割、跨序列對比投影、P3 adapter（合成監督）轉移、盲測候選、線上記憶 M1–M3、合成注入選擇、recurrence plot、x30/k3 路由（E21，正式負結果）、圖連通性、token 轉移意外度、CLIP 文字塔（兩個代理 −.36／−.37）、族群參考（S4_POP pilot −.027）。
- S4_WHY／S4_NIPS：被移植方法多依賴 ViT4TS 沒有的前提——監督訊號、獨立正常參考、獨立樣本單位、語意對齊或領域結構；多數移植不是忠實複現。
- 進行中：E22（以序列自己的訓練前綴當獨立正常參考，2×2 參考來源 × 白化統計量來源）。

## 資料與防洩漏（可訓練方法尤其重要）
- 統計單位一律是**來源組**（group）。資料 manifest：`stage4/data_manifests/`、`stage4/agents/S4_DATA/dev_split_v1.csv`（DEV-A 379 組、DEV-B 266 組，TSB-AD-U＋UCR）。
- **任何訓練、超參數選擇、早停只能用 DEV-A**（可再在 DEV-A 內做 group-wise CV）；DEV-B 只用來做一次性的開發驗證（已曝光、且有 4 組 PROTO 進過選模，不是確認）。INCART、MCM 已解封且參與過確認，**不能再當確認**。Stage 1 CONFIRM 保持封存。
- 任何聲稱「方法有效」都需要一份**來源互斥、未曝光**的確認資料，事前登記；S5_DATA 負責準備。
- 合成資料只能用於機制隔離、預訓練或資料增強的消融；**不能作為主要證據**，也不能只用合成監督決定方法（Stage 1–3 的教訓）。
- 評估：官方或 lab 契約 VUS-PR（說明用哪個）、AUC-PR；同時報合法操作點（以正常前綴校準）。分層：UCR 類單一形態、多事件、非 UCR。

## 計算（Owner 要求：計算在 kuo，不在本機）
- `ssh -o BatchMode=yes kuo`；python `~/vlm4ts_phase_r/venv/bin/python3`（torch cu130、open_clip）；CLIP 權重 `~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`；工作目錄 `~/core2612/<代理名>/`。
- 實驗台（唯讀，可複製）：`~/core2612/S4_MAIN/lab_remote/code/`（`lab.py`、`e20_equal_count.py`、`e21a_router.py`、`e22_prefix.py`、`run_e21a.sh`）；環境變數見 `stage4/agents/EXPLORE_BRIEF.md`。layer-12 token cache：`~/core2612/S4_MAIN/lab_remote/cache`（E20／E21 清單 523 條）。
- **GPU 名額（2026-12-08 更新：S4_BENCH 已完成）**：全體最多 6 個 GPU 程序；共用名額擴為 `~/core2612/S4_LEDGER/gpu_slot0.lock` … `gpu_slot5.lock` 共 6 個（依序嘗試 mkdir 取得）（mkdir 取得、寫 owner、trap 釋放；每次 ≤1 小時；計算程序 < 6、`free -g` available ≥ 20 GB）。每程序 `torch.cuda.set_per_process_memory_fraction(0.08)`。訓練若需要更多記憶體，先回報主模型，不要自行提高。OOM 立刻停止並回報。
- 每次 forward／訓練步都記 ledger（遠端 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`，欄位見 `stage4/STAGE4_BRIEF.md`），訓練另記 GPU 秒、epoch、資料、參數量。
- `pkill -f` 會比對到自己的 ssh 指令列，請用 PID。
- 交付：繁中報告（標【事實】【推論】【假說】，附出處）＋腳本＋CSV。不要 commit／push。網路請求不要附任何使用者個人資訊。
