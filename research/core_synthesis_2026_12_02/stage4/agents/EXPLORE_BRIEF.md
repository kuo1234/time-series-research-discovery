# Stage 4 創新探索代理共用規則（2026-12-07）

適用：S4_TRANS、S4_BLINDX 之後派出的探索代理（S4_GRAPH、S4_POP、S4_WINCLIP、S4_INTERNAL 等）。另見 `STAGE4_BRIEF.md`。所有路徑用絕對路徑；**不要寫入 `/Users/kuo/Desktop/code/time-series-research-discovery`**。

## 研究背景（一段話）
ViT4TS：整段 detrend＋min-max → 240 點視窗（stride 60）畫成 240×240 灰階折線圖 → 凍結 CLIP ViT-B-16-plus-240（open_clip，laion400m_e31）→ layer-12 的 15×15 patch token（896 維）→ 每 patch 在同序列不重疊視窗中找跨位置最相似 patch → 每參考視窗距離 → 近鄰統計（k3＝第 3 小；x30＝最小 30% 平均）→ readout 回時間點。PCW＝每序列每 patch 位置置中＋ZCA 白化。已知：PCW 對 UCR 類單一形態異常大幅有利、在多事件序列有害；外部 INCART（ECG）／MCM（雲端 KPI）的預登記主假說未過。最清楚的失效：**重複異常不再罕見，被自身副本遮蔽**；**最佳設定依資料族群互相矛盾**。本輪幾乎所有已測候選都是「這個視窗在序列中罕不罕見」的度量變體，請跳出這個框架。

## 不要重做（已測或已有代理在做）
白化／位置置中及其變體（部分、截斷秩、光譜分割、視圖干擾、Σ 插值）、近鄰數／比例稀有度／k 值變體、等近鄰數分解（E20）、x30/k3 比值路由（E21）、3×3 context、RGB 斜率曲率、recurrence plot、多視窗創新、相位殘差模板、rank 融合、跨序列對比學習投影、adapter、時間衰減記憶／稀有度閘門／隔離（S4_ONLINE）、合成注入選擇器、抗污染白化（S4_ROBUST）、conformal 校準（S4_CALIB）、MuSc LNAMD／RsCIN（S4_MUSC）、token 轉移／前文預測意外度（S4_TRANS）、盲測自由構想（S4_BLINDX）。

## 硬性限制
- **不換 backbone**（可用同一個 CLIP 模型的任何部分：各層 token、attention、CLS、文字塔）。不訓練大型模型；小型無標籤擬合可以，記 GPU 秒。
- **只用 DEV-A**。清單 `~/core2612/S4_MAIN/lab_remote/code/e20_list.csv`（289 條／222 組；stratum：MULTI 194、UCR 75、NONUCR 20；group 欄位為統計單位）。**不要讀 DEV-B 標籤**；INCART／MCM／Stage 1 CONFIRM 一律不碰。
- 對照臂：同目錄 `e20_s*.csv`（欄位 `RAW_k3|VUS_PR`、`RAW_x30|VUS_PR`、`PCW_k3|VUS_PR`、`PCW_x30|VUS_PR` 等；lab 契約：VUS-PR sw=100、P-only i96 readout、R ≤ 400 均勻參考）。新方法必須用同一 lab 契約評分，才可比較。
- 流程：先查先例 → 寫預登記短文（假說、主要對比、最小有意義增量、判準）→ **≤40 條事先隨機抽樣（seed 寫下、分層）的 pilot** → pilot 有訊號才跑全清單。組級 paired bootstrap 10,000，分層報告。保留逐序列 CSV；逐視窗陣列存遠端。負結果照實寫。

## 計算（Owner 要求：全部在 kuo，不在本機跑）
- `ssh -o BatchMode=yes kuo`；python `~/vlm4ts_phase_r/venv/bin/python3`；工作目錄 `~/core2612/<代理名>/`。
- 實驗台 `~/core2612/S4_MAIN/lab_remote/code/`（唯讀；複製到自己目錄，lab.py 的 ledger agent 名稱改成自己的代號）。環境變數：
  `S4LAB_SP=$HOME/core2612/S4_MAIN/lab_remote/sp S4LAB_DEVICE=cuda（或 cpu） S4LAB_CACHE=$HOME/core2612/S4_MAIN/lab_remote/cache S4LAB_LEDGER=$HOME/core2612/S4_LEDGER/stage4_ledger.jsonl S4LAB_WEIGHTS=$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`
- 可用：`lab.load_tsbad/own/starts_of/draw/tokens/readout/metrics`、`e8_pw_design.pw`、`e20_equal_count.dist_stats`；`run_e21a.sh`（等待 GPU 名額＋指標 worker pool）、`e21a_router.py`（固定分片＋原子寫入）是範本；ViT 前向：`~/core2612/S4_MAIN/lab_remote/sp/assets/remote/s2c/s2_fork_encoder.py`。VUS-PR 在多事件序列很慢（單次可達 26 秒），請用 spawn process pool 平行。
- token cache 只有 layer-12 patch token；需要其他層、attention、CLS、投影後 token 就要重新 encode，**每代理配額 ≤25,000 forwards**，每批記 ledger（遠端 `~/core2612/S4_LEDGER/stage4_ledger.jsonl`）。cache 缺的 39 條由 S4_ROBUST 補，遇 miss 先跳過並記錄。
- **GPU 名額**：全體最多 6 個 GPU 程序；S4_BENCH 占 4；其餘共用 `~/core2612/S4_LEDGER/gpu_slot4.lock`、`gpu_slot5.lock`（mkdir 取得；在鎖目錄寫 owner 檔；trap 釋放）。啟動前 `nvidia-smi` 計算程序 < 6 且 `free -g` available ≥ 20。每程序 `torch.cuda.set_per_process_memory_fraction(0.08)`。**每次持有 ≤1 小時**，階段之間釋放（很多代理在排隊）。名額被占時先用 CPU（`nice -n 10`，≤3 執行緒；遠端只有 20 核，請克制 worker 數 ≤3）。OOM 立即停止並回報。
- `pkill -f` 會比對到自己的 ssh 指令列，請用 PID 或 `[x]` 寫法。
- 交付：`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/<代理名>/`：繁中報告（標【事實】【推論】【假說】）、預登記、腳本、CSV。不要 commit／push。網路請求不要附任何使用者個人資訊。
