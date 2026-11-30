# I96 R1 — ViT4TS 時間特徵精緻化：原始時序引導的高解析度表徵（含 R2/R5 互補探索）

- Issue #96，承接 #91 R1；連結 #94、#95。分支 `research/i96-r1-temporal-refinement-2026-11-27`，起點 main `006768f3a4755e1f73277e050c13c026c4649181`。
- 本輪只新增這個目錄。#95 的 helper 逐字複製並記錄來源與平價（[code/PROVENANCE.md](code/PROVENANCE.md)）。
- 全部結果都是探索性的：DEV 夾具與 Yahoo/NAB 都已曝光。CONFIRM 種子（#94 與本輪 `i96:`）**未產生**，理由見 §5。
- 文件：[RESULTS.md](RESULTS.md)（逐條件結果與統計）、[LITERATURE.md](LITERATURE.md)（文獻與最近似控制）、[PLAN.md](PLAN.md)（計畫與實際偏離）。

## 0. 結論摘要

**研究問題**：凍結的 CLIP 特徵能否在 memory matching 之前，利用原始序列得到真正的時間／振幅表徵增量？本輪的答案是：**沒有建立可論文化的 CLIP-specific 增量**。具體分成五點：

1. **高時間解析度的 CLIP 證據確實存在，但只能靠重新 encode 取得。** 把 4 點跨度的 zoom tile 與全局 token 串接、放進同一個 kNN 記憶（`JOINT`，5× encode），在 DEV 相對 `BASE_P` 有以下增益：

   | 指標 | 增益 |
   |---|---|
   | weak local AP | +0.054 [+0.027, +0.080] |
   | point AP | +0.039 |
   | VUS-PR | +0.059 |

   Yahoo A3/A4 的 VUS-PR 也大幅提升（+0.27 / +0.23）。代價有兩處：
   - DEV 強事件覆蓋 −0.105；
   - NAB 長事件 VUS-PR −0.055（相對現行 `BASE_LMP` 是 −0.107）。

   在 Yahoo 上，它仍輸給固定的數值基線 diff 與 kNN m=4。這是 E-CAUSE（token 跨度）與 G1/PXD-1（短窗口）已知取捨的重現，加上特徵層的聯合記憶，不構成新機制。
2. **Training-free 的精緻化沒有用。**
   - token 線性插值（`TINT`）：weak local −0.014；
   - raw-guided joint bilateral upsampling：weak local −0.10，Yahoo VUS −0.10～−0.17；
   - 分數層平滑：無增益。

   凸組合不會產生 patch 內部的新證據。
3. **R1 decoder**（1× encode，用 tile teacher 對 coarse token 加 raw guide 做蒸餾）：
   - **只用正常序列訓練時會抹掉異常**：異常 cell 和 teacher 的 cosine 從 0.8 降到 0.45–0.77，全部臂都劣於 `BASE_P`。
   - 加入通用擾動資料後（`JSTU_FULL_AUG`），結果如下：

     | 資料 | VUS-PR 相對 `BASE_P` | 其他 |
     |---|---|---|
     | DEV | +0.038 | weak local +0.016（CI 含 0），halo −0.041，弱 recall −0.066 |
     | Yahoo A3 / A4 | +0.10 / +0.03 | — |
     | NAB | −0.010（CI 含 0） | — |

   - **增量來源不是 CLIP coarse token**。DEV 上 FULL 與 COARSE 打平。在 Yahoo 上，只用 raw guide 的版本（`JSTU_GUIDE_AUG`／`STU_GUIDE_AUG`）反而比 FULL 好。所以這實際上是「蒸餾到 CLIP 空間的原始序列局部編碼器」，而且在 Yahoo 上仍明顯低於數值 diff 與 kNN m=4。
4. **R5（stride 8/4）與 4× 相位取樣增益很小**：weak local +0.009～+0.016，guard 不變。原因是 stride 60 的 stitch 本來就涵蓋 4 種 patch 相位，加密取樣不會縮窄每個 token 的時間支援。
5. **意外但重要的讀出效應**：只讀 patch 尺度（`BASE_P`）相對現行三尺度（`BASE_LMP`）的變化如下：

   | 資料 | 變化 |
   |---|---|
   | DEV | weak local +0.137 |
   | Yahoo VUS-PR | +0.05～+0.07 |
   | NAB VUS-PR | −0.052 |

   這是讀出方式的取捨（E-CAUSE 已見其小幅版本），不屬於本題的新方法。但它決定了任何時間精緻化方法都必須以 `BASE_P` 為對照。

## 1. 做了什麼

| 階段 | 內容 | 規模 |
|---|---|---|
| A：訊號存在性（0 訓練） | 在 #94 DEV 夾具上比較 `BASE_LMP`/`M0`、`BASE_P`、`TINT`、`SHIFT15`（4× 相位）、`R5S8`/`R5S4`（patch-embed stride 8/4，位置編碼雙三次內插）、`TILE`（E-CAUSE U）、`JOINT`、`ZFUSE` | 30 base × 53 條件、329k 張影像 |
| B：R1 decoder | Teacher＝時間對齊的 tile token。比較 FULL／GUIDE／COARSE 三種等參數量的 decoder，各有只用正常序列與加擾動兩個訓練版本；另做 guide 錯位 8 點與打亂兩種測試時控制；每種都有單獨與 JOINT 兩種用法 | teacher 113k encode；6 個 decoder；DEV 2×33k encode |
| C：真實資料 | Yahoo A3 100、A4 100、NAB 45（44 條有事件）；臂含 `TILE`、`JOINT`、4 個 decoder 與 #95 數值基線 | 245 條序列 |
| D：training-free 控制 | 依文獻建議補做的 C1–C3：1D／2D raw-guided JBU、打亂 guide、分數層平滑 | DEV 30 base＋245 條真實序列 |

**共同契約**
- 同一個 OWN 畫布、上游 renderer、凍結的 `ViT-B-16-plus-240`（sha256 `8fb26589…`），以及同一種 OEWK 記憶（k=3，參考 view 與 query view 時間不重疊）。
- 所有 15×C grid 都經過同一個投影：row 方向 bilinear、column 依 token 中心做線性內插、每欄取前 25% 平均、再做 stitch。C=15 時這個投影與上游實作的差小於 1e-6（有測試）。
- 評估器、門檻與統計沿用 #94/#95：tie-aware AP、local/halo/masked AP、TSB-AD VUS-PR、門檻取自其他 base 的 N0/N1、以 base（或序列）為單位做配對 bootstrap。
- 數值基線沿用 #95 封存分數（0 encode，30 base × 53 條件的標籤逐一核對）；真實資料則用同一套程式重算。

## 2. 對 Issue 交付問題的逐項回答

**是否有 CLIP-specific 增量？** 沒有確立。
- 唯一穩定優於 `BASE_P` 的特徵層機制是 `JOINT`，但它的增量來自重新 encode 的 tile。這等同 E-CAUSE 已判定 `NOVELTY_INSUFFICIENT` 的 token 跨度效應，只是在記憶端改成聯合 kNN。`JOINT` 確實優於分數層融合 `ZFUSE`：weak local +0.048、VUS +0.027，但 `ZFUSE` 的弱 recall 高 0.12、強事件覆蓋高 0.071。所以「特徵層優於分數層」只在定位類指標上成立。
- 學習式 decoder 中，coarse token 對 teacher 的可預測性很高（COARSE 驗證 loss 0.10，插值是 0.415）。但在偵測上，raw guide 的貢獻只出現在 DEV 的 SPIKE4（+0.046）與 Yahoo，而且只用 guide 的版本不劣於 FULL，代表收益不依賴 CLIP coarse 特徵。

**哪類事件受益？**
- 受益：≤4 點的點／短異常（Yahoo A3/A4、DEV SPIKE4/BUMP16），以及弱事件與長強事件在同一或相鄰視窗共存時（DEV NEAR：JOINT +0.106）。
- 受損：長事件（NAB >64 點、SHIFT128 guard）。
- 單獨的弱事件（W-only）沒有增益：JOINT 0.902 對 `BASE_P` 0.896。

**guard 代價**
- `TILE`：強事件覆蓋 −0.247。
- `JOINT`：強事件覆蓋 −0.105；NAB VUS −0.055（相對 `BASE_P`）／−0.107（相對 `BASE_LMP`）。
- decoder：halo −0.04、弱 recall −0.07，NAB 約持平。
- 各臂在 N0/N1 上的實測 FAR 都是 0.7–1.6%。BEN_LVL 的 FAR：`JOINT` 2.7%、`BASE_P` 4.0%；數值 kNN m=4 只有 1.3%。

**成本**
- `TILE`/`JOINT` 的 encode 約 5×。decoder 只增加約 8% 的 encode 時間（0.97 ms/視窗）。
- 但 15×60 grid 的 OEWK 成本約是 15×15 的 24 倍。NAB 最長的序列每臂需數十秒；細化後 kNN 才是主要成本。
- 訓練：teacher 113k encode（約 13 分鐘）＋每個 decoder 約 10 分鐘。

**新穎性**
- 只沿時間軸的非等向細化、以原始序列（不是渲染圖）當 guide、query 與 reference 共用同一表徵後做 kNN、不用標籤——這幾個軸在文獻中確實少見。最接近的是 CARL（以原始高光譜當 guide）與 VETime（以線性插值對齊時間）。
- 但實測顯示，可行的版本不是退化成 tile 重新 encode（已知），就是退化成原始序列局部編碼器（guide-only 等價）。依 Issue 的標準，記為**增量不足**，不硬加模組。

## 3. 已測假說與負結果（保留）

| 假說 | 結果 |
|---|---|
| H-A1：R5 stride 縮小就能取得高解析度證據 | 否：+0.009～+0.016 weak local。stride 4 的 point AP 反而 −0.010，強覆蓋 −0.007 |
| H-A2：等算力的相位加密（`SHIFT15`）與 tile 相當 | 否：+0.016 weak local，但 guard 保留最好 |
| H-A3：token 插值（15→60）提供精緻化 | 否：−0.014 |
| H-A4：tile token 單獨使用即可 | 否：長事件與 guard 大幅受損（強覆蓋 −0.247、NAB −0.125） |
| H-A5：全局＋tile 聯合記憶優於分數融合 | 部分成立：定位類指標較好，recall／guard 較差 |
| H-B1：只用正常序列蒸餾的 decoder 能還原 tile 證據 | 否：異常被拉回正常（anomaly erasure） |
| H-B2：加入擾動資料後 decoder 有 CLIP-specific 增量 | 否：增益有限，且主要由 raw guide 帶來，guide-only 版本不劣於 FULL |
| H-B3：guide 必須時間對齊 | 是：相對未擾動的 `JSTU_FULL_AUG`，錯位 8 點使 DEV VUS −0.067，打亂使 halo −0.43。decoder 確實使用 guide |
| H-D1：training-free raw-guided JBU 能精緻化 | 否：DEV weak local −0.10、Yahoo VUS −0.10～−0.17；NAB 的小幅改善與打亂 guide 版本相同 |

## 4. 未測方向（不據此否定 R1/R2/R5）

- **R2 小波／多頻帶 guide**：本輪 guide 只用原始畫布值。由於 guide-only 已經等於數值局部編碼器，多頻帶 guide 預期只會讓它更像數值方法，所以未測。
- **細化 grid 上的多尺度讀出**（L/M 尺度在 15×60 上的等效版本）：NAB 上 `BASE_LMP` 優於所有 P-only 臂，P-only 讀出可能是 JOINT/decoder 在 NAB 退步的部分原因。
- **中層 token（B6）當 decoder 輸入或 teacher**：E-CAUSE、#77 顯示 B6 與跨度可以疊加。
- **選擇性 tile**：只對 coarse 分數高的視窗重新 encode tile，可降低 5× 成本。#79 selective zoom 的 P0 有相關前例。
- **以 teacher-student 殘差當異常訊號**：decoder 在異常處偏離 teacher，這個偏離本身可能可用，但需要 teacher，等於仍是 5× encode。
- **跨資料集的 decoder 訓練**：只用合成資料訓練，沒有用真實無標籤語料，A4 的遷移明顯較差。

## 5. 為什麼沒有開 CONFIRM

Issue 要求「只在候選凍結且值得確認時使用」。沒有任何候選同時滿足以下條件：DEV 上有明確的局部增益、guard 代價可接受、在真實資料的非 Yahoo guard（NAB）不退步、並且勝過最強的固定數值基線或與它互補。

| 候選 | 未達條件之處 |
|---|---|
| `JOINT` | NAB 退步；在 Yahoo 上被數值 diff 與 kNN m=4 超越；機制已知 |
| `JSTU_FULL_AUG` | DEV weak local 的 CI 含 0；halo 與 recall 下降；增量不屬於 CLIP |

所以 #94 CONFIRM 與 `i96:` 確認種子都保持未產生。若 Reviewer 認為 `JOINT`（或「選擇性 tile＋聯合記憶」）值得確認，可以凍結 `stageA_run.py` 的 `JOINT_P` 定義後，再產生新的 `i96:` 種子。

## 6. 重跑

在 kuo 上執行（`~/vlm4ts_phase_r/venv`、VLM4TS `0be0fc5`、權重 `~/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt`），工作目錄為 `code/`：

```sh
source ~/vlm4ts_phase_r/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC=$HOME/vlm4ts_phase_r/VLM4TS/src; W=$HOME/.claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt; R=$HOME/i96_r1
I96_SRC=$SRC I96_WEIGHTS=$W python -m pytest -q test_i96_core.py test_i96_student.py vendor_i94/test_i94_eval.py   # 62 passed, 3 skipped
python stageA_run.py $SRC $W $R/stageA                                        # Stage A
python import_numeric.py ~/i94_resume_547f3e9.vZVC7Q/numeric_core $R/numeric  # #95 numeric (0 encode)
for s in val train augval aug; do python i96_train_data.py $W $R/teacher --split $s; done
python i96_student.py $R/teacher $R/models                                    # FULL/GUIDE/COARSE (normal-only)
for v in FULL GUIDE COARSE; do python i96_student.py $R/teacher $R/models --variants $v --splits train aug --val-splits val augval --tag _AUG --steps 8000; done
python stageB_run.py $W $R/models $R/stageB
python stageB_run.py $W $R/models $R/stageB_aug --variants FULL_AUG GUIDE_AUG COARSE_AUG
python stageC_real.py $SRC $W $R/models $R/stageC --variants FULL FULL_AUG GUIDE_AUG COARSE_AUG
python stageC_numeric.py $R/stageC_num
python stageD_jbu.py $W $R/stageD && python stageD_jbu.py $W $R/stageD_real --real
python eval_scores.py $R/eval_all.csv.gz $R/stageA $R/stageB $R/stageB_aug $R/numeric
python summarize.py $R/eval_all.csv.gz $R/summary_all --refs BASE_LMP BASE_P JOINT_P JSTU_COARSE_AUG_P NUM_knn1_m4
python eval_real.py $R/stageC $R/real_eval --refs BASE_LMP BASE_P JOINT_P NUM_knn1_m4 --extra $R/stageC_num
```

- 原始分數、decoder 權重與 teacher 資料（43 GB float16）都保存在 `kuo:~/i96_r1/`。
- 每個分數檔的 sha256 記錄在 `results/manifests/*_run_summary.json`；decoder 權重的 sha256 記錄在 Stage B/C 的 run summary（`model_sha256`）；teacher 每條序列的影像 sha1 記錄在 `teacher_*_meta.json`。
- 用最終版程式重算 Stage A 與 Stage B_aug 的一個 base（3 個條件、16 個臂），與封存分數的差為 0。Stage D 的 `BASE_P_D` 與 Stage A/C 的 `BASE_P` 也逐值相同。

## 7. 偏差與揭露

- **事後追加的部分**：
  - `_AUG` 擾動訓練是在看到只用正常序列訓練的版本失敗後才加入。
  - Stage D 是在文獻回報後才補做。
  - 兩者都沒有用標籤選擇超參數，核寬與擾動範圍皆預先固定。但「先看 DEV 再加變體」仍屬探索性迭代。
- **程式版本**：
  - Stage A/B 用 `code`（v1）；Stage B_aug 用 v2（新增 tag 參數與自動 OEWK chunk，數值不變）。
  - Stage C 在 206 條序列後修正了 NAB 清單過濾（排除非序列的 csv），記錄在 run summary 的 `code_history`。
  - 最終版程式重放已封存分數，差為 0（§6）。
- **評估範圍**：
  - DEV 只有 3 個合成族與已曝光的種子。
  - Yahoo/NAB 是已曝光資料。
  - NAB 只有 45 條（E-CONFIRM／VLM4TS 現有的部分），長序列沒有截斷。
  - 真實資料的 VUS 用固定 window 16，和 #77/#83 依資料決定 window 的 VUS 不同，不可直接互比。
- **數值基線**：數值基線是同一序列的 self-join，ViT4TS 是 transductive OEWK，兩者的資料假設相同（離線、整條序列可得）。
- **算力量測**：計時時有其他作業共用 GPU，只能看相對大小。

## 8. Reviewer 目前狀態（追加）

- **P0 二審已驗收，附限定條件。** [P0 勘誤](reviews/R1_REVIEW_ERRATUM_1.md) 補上固定等權融合、直接配對消融、JBU 權重與 REAL 標籤核對。REAL 全序列 point AP/VUS 以 P0 corrected CSV 為主；長度切片應依[原標註事件 ID 的補充重放](reviews/p1/label_followup/LABEL_FOLLOWUP.md)。JBU stable 版修正權重正規化，模型分數和效果尚未重算。
- **P1 有限機制 pilot。** 見[凍結規格](reviews/p1/PROTOCOL.md)、[結果](reviews/p1/RESULTS.md)與[重放／cache](reviews/p1/REPLAY.md)。DEV 和 REAL 既有結果都屬探索性，CONFIRM 仍封存。
- **成本勘誤。** 相同 window 下，`TILE` 自身是 **4× image encode**，`JOINT` 是全局 1＋tile 4，即 **5×**；歷史 Stage A 在同批還計算其他臂。這些是 image encode 次數，總時間另受 renderer、解碼、matching 和 readout 影響。
- 原 `MANIFEST.sha256` 對應歷史提交 `94d6475` 的 README 與封存結果；目前的追加內容與覆核程式、結果見 [P0/P1 SHA-256 清單](reviews/REVIEW_MANIFEST.sha256)。

## 9. Reviewer 勘誤 2（追加）

- [R1 勘誤 2](reviews/R1_REVIEW_ERRATUM_2.md)：P1 的四處解讀修正，以及 0-encode 補充對照（融合 2×2、相同誤報率比較、壓縮 κ）。
- §表 H-A5「全局＋tile 聯合記憶優於分數融合」依 P1 與勘誤 2 改判為**不成立**：增益可由兩支 OEWK 分數在 readout 前的等權融合（P1 的 V）重現。
- 停止 shared-token 候選的判定不變，CONFIRM 仍封存。
- 本次追加使 `reviews/REVIEW_MANIFEST.sha256` 中 `README.md` 與 `reviews/p1/RESULTS.md` 的雜湊失效；該清單對應 `652cd67`。現行雜湊見 `reviews/REVIEW_MANIFEST_E2.sha256`。
