# Proposal C Phase 0 review

查核日：2026-10-24。本文只做文獻、官方程式與方法可行性審查。未讀取 HAI test rows、未訓練模型、未執行 GPU forward、未下載資料。

## 結論與 gate

普通的 patch representation、對比學習、跨通道關係學習或 LoRA 都已有直接先例。可供研究負責人判斷的最窄假說是：用正常同時配對作正例，用同一操作模式、不同 run/block 的另一個正常 donor 換一端作人工不相容負例；以完整 donor pair sham 檢查模型是否只讀模式、run、時間或單通道邊際。這個 donor swap 是合成的配對擾動，不是已知異常。

**目前建議 gate：C_RELATION_DATA_OR_NEGATIVES_INVALID，暫停訓練。** 根任務已取得官方 HAI train1/test2 的時間順序 metadata，但沒有讀 test row。需先確認 train1 中有可識別的 operating mode、可依程序文件挑選的 sensor pair/lag，以及可從正常資料抽取的同 mode、異 block donor。HAI 的事件／攻擊標籤是通用 anomaly labels，不能當作關係違反 ground truth。如果資料條件通過，仍須由研究負責人評估是否轉成 C_NEW_NORMAL_ONLY_MECHANISM_RESEARCHABLE；若簡單線性或數值基線已達同一品質／成本前緣，或 CATCH/P-ALIGN 已涵蓋實質機制，則 C_PRIOR_ART_OR_SIMPLE_BASELINE_STOP。

## 直接先例與具體差異

| 工作 | 學什麼、凍結／訓練部分、labels | anomaly score、compute 與本題重疊 |
|---|---|---|
| [VETime, arXiv 2602.16681 v2 (2026-10-13)](https://arxiv.org/abs/2602.16681), [方法](https://arxiv.org/html/2602.16681), [作者程式](https://github.com/yyyangcoder/VETime) | Patch-level 視覺／時間對齊、anomaly-window contrastive、adaptive fusion。凍結 MAE 視覺 encoder；訓練 temporal encoder、alignment/fusion/head。AWCL 使用合成資料的 point anomaly labels 建正負窗，並非 normal-only。 | 分類＋重建輸出異常分數。論文報告 Linux 1×H20 24GB、batch 32、最多 25 epochs、0.5B 合成點。直接說明 patch alignment 與可訓練模組本身不是空白。 |
| [P-ALIGN, Scientific Reports 16, 13165 (2026)](https://doi.org/10.1038/s41598-026-43236-x), [方法 PDF](https://www.nature.com/articles/s41598-026-43236-x.pdf) | EmbedPatch、spatio-temporal/graph relation、normal prototypes；端到端 joint loss：重建、prototype alignment、asymmetric contrastive。論文提及 positive/noisy/negative samples 與 fault-classification sensitivity；可取得材料不足以確認每種對比樣本都不使用異常標籤。未找到論文連結的官方 code。 | 重建殘差＋最近 prototype 距離。這是 patch＋跨通道＋原型／對比的近鄰。頁面在本次瀏覽有存取限制，僅依 DOI PDF 的索引方法文字，不過度推斷 labels。 |
| [CATCH, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2b25c39788e5cf11d3541de433ebf4c0-Abstract-Conference.html), [官方程式](https://github.com/decisionintelligence/CATCH) | Frequency patching，trainable channel mask generator、masked attention，以 bi-level multi-objective optimization 找 patch-wise channel relations，再做時域／頻域重建；公開方法未要求 anomaly labels。 | reconstruction errors 偵測。已覆蓋「normal data 上學跨通道關係」這個寬主張；應是首要 prior-art 對照。 |
| [PaAno, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5991785875cf5eee9c29e2ed7d26d1c0-Abstract-Conference.html), [paper](https://arxiv.org/html/2602.01359), [作者連結的程式](https://github.com/jinnnju/PaAno) | Trainable 1D-CNN patch encoder、MLP；triplet loss 加早期 temporal-consecutiveness pretext loss，無需 anomaly labels。 | Normal-patch memory-bank kNN distance。重要的低成本 normal-only 表徵基線；僅「小 MLP/patch encoder 有效」不夠構成新機制。 |
| [MoECLIP, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Park_MoECLIP_Patch-Specialized_Experts_for_Zero-shot_Anomaly_Detection_CVPR_2026_paper.html), [paper](https://arxiv.org/html/2603.03101), [官方程式](https://github.com/CoCoRessa/MoECLIP) | Frozen CLIP image backbone 加 patch-routed LoRA experts；作者官方 train.py 同時計算 image classification、pixel segmentation、expert losses，使用 image labels / masks，非 normal-only。 | CLIP image-text similarity maps 作 image/pixel score。是「LoRA 本身已常見」的間接視覺領域先例，不是 sensor relation 任務的直接等價物。 |

**碰撞判斷：** 以上工作已覆蓋 patch contrastive、normal prototype、跨通道學習、LoRA 和 normal-only representation learning。未找到與「normal co-occurrence 正例 + 同 mode 異 block 單端 donor swap + intact-pair sham」完全相同的工業 sensor-pair protocol；這只是定向搜尋未找到，不是 novelty proof。P-ALIGN label protocol、HAI mode metadata 與 relation-level truth 尚未解決。

## 單一 normal-only objective（設計，不是執行）

對程序文件預先指定的通道對 (i,j) 和固定 lag ℓ，凍結 encoder 產生兩端正常 patch embedding u、v。只訓練小型 compatibility head qθ(u,v)：

    L(θ) = -E[(u,v) from normal same-window pairs] log qθ(u,v)
           -E[(u,v') from mode-matched one-end donor swaps] log(1-qθ(u,v'))

正例來自同一正常窗口自然共現；v' 是同 mode、不同正常 train block/run 的同通道窗口。Donor swap 只表示人為配對破壞。完整 donor pair (u',v') 是 sham，僅供診斷；若完整 pair sham 也被當成不相容，表示 run/mode/window 捷徑，停止。推論分數固定為 sₜ = -log qθ(uₜ,vₜ)，以獨立正常 calibration block 凍結閾值；test labels 不可用於 pair/lag/mode/head/checkpoint/threshold 選擇。通用 attack label 只能評估一般 attack detection 關聯，不能支持 relation-only claim。

切分按完整 run/event 分組；同一 run 需切段時按時間切，邊界兩側留至少 patch width + |lag| embargo，滑窗不得跨組。Mode 只來自控制狀態文件或 fit-normal 凍結的規則，不能用 attack label 推導。找不到同 mode donor 時回報 invalid，不放寬成跨 mode 負例。另檢查 self-sham、pair shuffle 與兩個單通道分數；任一控制可用邊際／mode／時間身分區分，即不能稱 relation improvement。

## 預算與首要 controls

純參數／MAC 估算假設各端 embedding d=768、輸出 h=32；這只是比較用 shape，並非已確認 backbone 設定。

| Head / control | 設定 | Trainable parameters | 約 MACs/sample |
|---|---|---:|---:|
| 線性 joint | Linear(2d,32) | 49,184 | 49,152 |
| MLP joint | Linear(2d,31) → GELU → Linear(31,32) | 48,671 | 48,608 |
| Channel-independent | 兩個獨立 Linear(d,32)，之後固定相似度 | 49,216 | 49,152 |
| Numeric | Fit-normal 雙向 lagged ARX，固定 order p | 每 pair 2(p+1) 係數 | 每樣本 O(p) |

三個 trainable heads 參數差小於 1.2%；相同樣本、updates、optimizer、seed 比較，記錄真實參數、前後向 MAC、CPU 時間和峰值 RAM。Frozen backbone 特徵抽取另列成本。Channel-independent head 不得有跨通道 joint weights。若 linear/CI/ARX 同樣好且較便宜就停止。此處不是效能結果或訓練核准。

## CPU-only sampler 與目前限制

tools/route_c_sampling.py 只在呼叫端給定的 train indices 內抽樣；donor 必須異 episode、同 mode、且超過 patch-overlap embargo。沒有可用 donor 就明確失敗。回傳 anchor/donor rows 可形成 positive、單端 swap 和完整-pair sham；程式不讀資料、不做模型 forward、不訓練，也不賦予 donor anomaly label。tests/test_route_c_sampling.py 只使用合成 index arrays。

HAI 22.04 官方 [repository](https://github.com/icsdataset/hai) 與 [dataset record](https://doi.org/10.22711/idr/977) 僅供父任務後續核對。此 review 沒讀 HAI 原始資料、沒有確認 test2 的每一筆或 relation-specific ground truth，也沒有檢查 SWaT 舊 48-case。Phase 0 當前仍是 C_RELATION_DATA_OR_NEGATIVES_INVALID；不做真實資料 scoring、模型 training、GPU forward、下載或 test label inspection。

## 來源／版本限制

日期截至 2026-10-24；VETime 依 arXiv v2 2026-10-13。CATCH 架構交叉核對[官方 model code](https://github.com/decisionintelligence/CATCH/blob/master/ts_benchmark/baselines/catch/models/CATCH_model.py)；MoECLIP labels/loss 核對[官方 train.py](https://github.com/CoCoRessa/MoECLIP/blob/main/train.py)。P-ALIGN 的 Nature 頁面此次無法直接開啟，僅用 DOI PDF 搜尋索引內容。未做完整新穎性檢索。
