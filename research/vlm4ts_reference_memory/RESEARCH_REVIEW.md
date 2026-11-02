# ViT4TS reference-memory 審題

日期：2026-10-26。範圍：[Issue #31](https://github.com/kuo1234/time-series-research-discovery/issues/31)。
`DESIGN_REVIEW_ONLY / METHOD_NOVELTY_UNVERIFIED / SCIENTIFIC_EXECUTION_NOT_AUTHORIZED`。

## 判定

**`MEMORY_NOVELTY_TOO_LOW_STOP`；本輪 NO_GO。** 純向量上確有「逐維 median 形成不在 support 的方向」的反例，但候選 K=2 保留法與普通 K=2 medoid／coreset 完全等效；它們比 K=1 median 使用兩倍向量預算，K=1 medoid 並未修復正常排序。沒有找到足以支持新方法貢獻的單一保留算子；把兩個 prototype 移植到 ViT4TS 不足以升級為方法研究 GO。這不是模型品質的負實驗結果，也不證明所有 reference compression 都無效。

只新增本文件；不讀取資料、模型權重、私人 cache、#20/H5 pilot labels 或門檻，不執行 forward、fit、GPU、VLM、Pilot 或 Confirm。#20/#21、#13/#16、#22、#26 的算法、分支與既有 STOP 均不納入本研究。

## 固定來源與 paper parity

以 [upstream `0be0fc57112debc488b646202884547465d4a0fa`](https://github.com/ZLHe0/VLM4TS/tree/0be0fc57112debc488b646202884547465d4a0fa) 為本題唯一 source identity；不套用過去其他 commit 的 ViT-B/16 OpenAI checkpoint 或 224/56 審計結果。

| 固定 source 路徑／行號 | 可核實行為 |
|---|---|
| [model_utils.py L94–112](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L94-L112) | memory `[L,N,D]`；每個 patch 座標、每維跨 L 窗口作 `torch.median(dim=0)`，再 L2 normalize。不是整個銀行只剩一個向量，而是每個 scale 的 N 個座標各一個向量；query 對所有 reference 座標取 `0.5 * min(1-cos)`，預設非 row-wise |
| [model_utils.py L138–193](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L138-L193)、[inference L28–47](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L28-L47) | 全部 test windows 建庫，無 normal-label 過濾；`window_id` 未用於排除 self。query 自己貢獻 median，非 leave-one-window-out；每次 `few_shot` 重新計算同一 median，cache 屬工程等價改進 |
| [clip_vision.py L60–93](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py#L60-L93) | 宣告 `ViT-B-16-plus-240 / laion400m_e31`，240px、patch16；只確認 identifier，checkpoint bytes/hash `NOT_VERIFIED`（本輪未存取） |
| [preprocess.py L194–206](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L194-L206)、[L264–305](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/preprocess.py#L264-L305)、[draw_image.py L110–153](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/preprocessing/draw_image.py#L110-L153) | default w240、ratio4，即 stride60，240×240 renderer；呼叫 y_scale=None，故每窗口 auto y limits，非 paper 宣稱的共用全局 y limits |
| [inference L68–77](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/vision_inference_subproc.py#L68-L77)、[model_utils.py L266–340](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py#L266-L340) | 三尺度 pooled maps 各經 harmonic expansion 後作算術平均；column score 是 top ceil(H×.25) rows 的平均，再 overlap/stitch。不是 paper 的跨尺度 harmonic fusion 與 q=.25 row quantile |
| [evaluation_utils.py L47–71](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L47-L71)、[L291–317](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation_utils.py#L291-L317)、[evaluation.py L162–182](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/evaluation/evaluation.py#L162-L182) | EWMA span=max(1,int(.01T))，全分數 mean+norm.ppf(1-alpha)×std；逐 alpha 輸出 F1，無自動 max。一次 prediction 跨多個 GT 時 TP 可累加多個；paper 定義則每個 prediction 最多算一次 |

SHA-256（公開 raw bytes；六檔由 root 再次下載核對，與來源研究者的 commit-tree blob 核對一致；不存入 repo）：

```text
src/models/model_utils.py             1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3
src/models/vision_inference_subproc.py 47c27a6602b4a7fcf2c09dcdd1e2536d75d606b2fd65073d4be0b36247fe3c1a
src/models/clip_vision.py             4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f
src/preprocessing/preprocess.py       ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3
src/preprocessing/draw_image.py       7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432
src/evaluation/evaluation_utils.py    1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae
```

[PyTorch median 官方說明](https://docs.pytorch.org/docs/stable/generated/torch.median.html)：偶數長度取較低中位數，因此本文件反例沒有用 NumPy 的偶數平均規則。

**`REFERENCE_PARITY_BLOCKED`（source/config 契約尚未成立，非已執行重現失敗）。** [AAAI 正式頁與九頁 PDF](https://ojs.aaai.org/index.php/AAAI/article/view/39319)只含 Tables 1–3；本題 Table 5 位於 [arXiv v2 Appendix B](https://arxiv.org/html/2506.06836v2#A2.T5)，不能稱 AAAI 正式 Table 5。同版附錄 timing 明載 224/56，與 pinned source 的 240/60 不同，不能直接把表格當作此 commit/config 的可重現結果。
此外，[paper 方法公式](https://arxiv.org/html/2506.06836v2#Sx3)為 `median_{j != i} [min_r (1-cos(query_i[p], ref_j[r]))]`；附錄文字卻可讀作對所有其他窗口取 global minimum。兩者不等價，且固定 commit 未提供這個跨窗口 all-pairs 路徑；其 NxN matching 是 query 對 **合成 median reference 的 patch 座標**，不是所有窗口的 all-pairs。不得自行實作其中一種再宣稱作者 parity；scorer／renderer／event metric 的上述差異也須先釐清。

Table 5 的九格是固定 alpha 的 F1，非九個 F1-max（以下按 NAB／NASA／YAHOO，各 alpha=.1/.01/.001）：

| row | NAB | NASA | YAHOO |
|---|---|---|---|
| default | .384 / .513 / .450 | .454 / .610 / .613 | .623 / .598 / .492 |
| all-pairs | .467 / .573 / .558 | .468 / .645 / .652 | .664 / .599 / .474 |
| 相減 | +.083 / +.060 / +.108 | +.014 / +.035 / +.039 | +.041 / +.001 / −.018 |

依已四捨五入格子重算：8/9 提升，九格平均差 **+.040333**；不是獨立樣本顯著性，也非本研究收益。若各組取三個顯示格子的 max，差為 +.060、+.039、+.041，平均 +.046667；不能與九格平均混稱。source 只核到 median-reference；作者 all-pairs 需配置／reduction 澄清才有公平比較性。

## 最近先例與機制碰撞

針對最接近機制的 primary-source 查核，截至 2026-10-26；不是完整的 2026 文獻窮舉。以下的「碰撞」指方法組成已有先例，並非宣稱全部工作與固定 ViT4TS 完全相同。

| 先例 | reference／壓縮與 matching 機制 | 與本題的具體差異及碰撞 |
|---|---|---|
| [SPADE (2020 preprint)](https://arxiv.org/abs/2005.02357) | pretrained ResNet；先取相近 normal images，再作 dense feature-pyramid correspondence | 已有 frozen normal-reference patch matching；非明確壓縮銀行，不是另一個同名半監督 SPADE |
| [PaDiM (ICPR 2020 proceedings, 2021)](https://link.springer.com/chapter/10.1007/978-3-030-68799-1_35) | normal embeddings 在每個空間位置估 Gaussian，以 Mahalanobis score | 是統計分布壓縮，不是 exemplar kNN；單一 Gaussian 也不保證保留多 mode |
| [PatchCore (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html) | frozen locally aggregated normal patches；greedy minimax coreset；L2 nearest neighbor | 壓縮 patch support 加最近距離已存在；移植小型 coreset 非新機制。L2 與 cosine、CNN 與 ViT 的差別須明列 |
| [WinCLIP+ (CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html) | frozen CLIP；few-normal patch/window memories；minimum cosine reference association | 多尺度 frozen vision＋normal memory＋cosine 已直接碰撞；text-guided 分支不是本題新算子 |
| [MuSc (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/096b1019463f34eb241e87cfce8dfe16-Abstract-Conference.html) | unlabeled test images 的 mutual patch scoring、多尺度局部 aggregation；MuSc+ 有 normal references | 主方法為 transductive comparison，不是 clean-normal 壓縮；不能把 support 資訊量改變包裝成 prototype 增益 |
| [VideoPatchCore (ACCV 2024)](https://openaccess.thecvf.com/content/ACCV2024/papers/Ahn_VideoPatchCore_An_Effective_Method_to_Memorize_Normality_for_Video_Anomaly_ACCV_2024_paper.pdf) | pretrained CLIP-ResNet；appearance/motion/semantic 三 normal banks 與 greedy coreset | 時間結構的 frozen memory compression 已有先例；影片三庫不等於單變量 plot 的每座標 prototype，但重排庫也不足以新穎 |
| [PaAno (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5991785875cf5eee9c29e2ed7d26d1c0-Abstract-Conference.html) | 訓練 temporal-patch 1D CNN；K-means 後取最近實際代表向量，cosine top-k scoring | time-series representative compression＋cosine kNN 已存在；與本題關鍵差異是其 encoder 要訓練，不能說只換 frozen encoder 就有新算子 |
| [ViCO 作者 code](https://github.com/Cedarrr1/ViCO/blob/main/build_visual_memory_bank.py)、[CIKM 2026 program](https://cikm2026.diag.uniroma1.it/program/) | rendered TS 多視圖、frozen MAE global features、K-means centroids；prototype conditioning 的 reconstruction | 已接近 rendered-TS frozen visual prototypes；不是 patch NN scorer。此列以作者 code／會議 program 為據，未取得完整 proceedings paper，細節與出版版本 parity 未確認 |
| [SubtleDC (CVPR 2026 Workshop)](https://openaccess.thecvf.com/content/CVPR2026W/SVC/html/Shinde_SubtleDC_Drift-Guided_Coreset_Selection_for_Robust_Few-Shot_Industrial_Anomaly_Detection_CVPRW_2026_paper.html) | 以 quantization 下 patch-feature drift 指導 few-shot coreset support 預算 | 「依 feature drift 分配銀行大小」也需排除此近例；其量化／工業影像情境不同，不是本題已證新法 |

**單一候選的否證：** 每位置保留兩個實際 normal medoids，仍用原 cosine cross-patch matcher。這可避免虛構 median，但就是已知 representative selection，且 K=2 比 K=1 有更多 bytes／query work；下方反例上與 ordinary farthest-first／2-medoids 完全相同。故拒絕把它命名成「多模態記憶」；本輪沒有推薦的新算子。
保留原 detector score 的壓縮誤差界可以是另個研究問題，但沒有提出超越既有 coreset 的具體保留規則／證明，不能當作通過 novelty gate 的候選。

## 可重跑的最小代數否證

這裡每張圖只含一個非零 patch，固定一個 scale、兩個 feature 維度；其餘 patch 若複製同向量也不改最近距離。這是 reference 層的反例，不模擬 CLIP、renderer、scale fusion 或時序 scorer。
令正常 `A=(1,.2)`、`B=(.2,1)`，正常 support `R=[A,A,B,B]`；反例查詢 `C=(1,1)` 依構造定義為異常，並非資料標籤。距離 `d(x,y)=1-cos(x,y)`；prototype-bank 分數 `min_m d(q,m)`。
採逐維 lower median（不是兩個中位數平均），得到 `m=(.2,.2)`，不在 R，但方向與 C 相同。表中是未乘權重的 cosine dissimilarity；固定 source 的 `few_shot` 會乘 **0.5**，所以單 scale native 數值是本表一半，排序不變。

| 記憶表示 | 向量預算 | score(A) | score(B) | score(C) | 含義 |
|---|---:|---:|---:|---:|---|
| 逐維 lower median | 1 | .167949706 | .167949706 | 0 | 正常比 C 更異常，無可用排序 gap |
| 真實 cosine medoid A（tie 固定首個） | 1 | 0 | .615384615 | .167949706 | 有真實 support，仍犧牲 B；K=1 random 期望正常分數各 .307692308 |
| 跨 mode 各一個／exact 2-medoids／farthest-first coreset | 2 | 0 | 0 | .167949706 | 三者在此例等效，沒有新算子收益 |
| uniform random K=2、不放回，枚舉六組的期望 | 2 | .102564103 | .102564103 | .167949706 | 1/3 抽到同 mode；單次仍可能犧牲另一 mode |
| 完整 normal support 的 pooled cosine 1-NN | 4 | 0 | 0 | .167949706 | 是壓縮診斷參照，不能冒充作者 all-pairs |

`d(A,B)=8/13`，`d(A,C)=d(B,C)=1-3/sqrt(13)`。K=2 保留法的嚴格排序 gap 為 .167949706，K=1 medoid 的 worst-normal gap 為負。
不能由 K=2 對 K=1 的優勢推論同預算優勢；random 的期望也不能替代逐次最壞情況。
若 R 改成 `[A,A,A,B,B]`，median 就是 A，沒有虛構方向但仍漏掉少數 mode；若正常只有 A，K=1 已足夠。
若把 C 自己加入 pooled reference，C 的距離立即變成零；因此不能混用 clean-normal compression 與 test contamination 的結論，也不能把此現象歸因於 median。

下列 Python 標準庫區塊可直接執行；本輪已在 CPU 執行，assertions 通過，未匯入研究程式或載入模型／資料。

```python
from itertools import combinations
from math import sqrt

A, B, C = (1., .2), (.2, 1.), (1., 1.)
R = [A, A, B, B]

def d(x, y):
    return max(0., 1 - sum(a*b for a, b in zip(x, y)) /
               sqrt(sum(a*a for a in x) * sum(b*b for b in y)))

def score(q, bank):
    return min(d(q, m) for m in bank)

m = tuple(sorted(x[j] for x in R)[(len(R)-1)//2] for j in range(2))
medoid = min(range(len(R)), key=lambda i: sum(d(R[i], x) for x in R))
subsets = list(combinations(range(len(R)), 2))
expected = [sum(score(q, [R[i] for i in s]) for s in subsets)/6
            for q in (A, B, C)]
assert m not in R and R[medoid] == A
assert abs(d(A, B) - 8/13) < 1e-12
assert abs(d(A, C) - (1 - 3/sqrt(13))) < 1e-12
assert score(C, [m]) < score(A, [m])
assert score(C, [A, B]) > max(score(A, [A, B]), score(B, [A, B]))
assert all(abs(x-y) < 1e-9 for x, y in
           zip(expected, [.102564103, .102564103, .167949706]))
for name, bank in [('median', [m]), ('medoid', [R[medoid]]),
                   ('two_modes', [A, B])]:
    print(name, [round(score(q, bank), 9) for q in (A, B, C)])
print('random_k2_expected', [round(x, 9) for x in expected])
print('assertions passed')
```

**否證的限度：** 不知道真實 frozen features 是否呈這種幾何，也不知道正常 mode 是否在同一 patch 座標可辨認。plot scaling、全序列 detrending、位置與空白 patch 皆可能是混雜因素。單一反例只證明 median 並無普遍保真保證；它既不證明污染造成既有 benchmark 失敗，也不是 TSAD AP、event recall 或成本證據。

## 公平基線與成本帳

若未來另獲授權，所有 arm 固定 upstream、權重、w240/stride60、240px renderer、scale／patch-to-time／aggregation 與 split；先解決下述來源契約差異，不自行更換設定。
分開兩個實驗區塊：T = 同序列 transductive support；N = fit-normal-only support。每一區塊內所有方法用相同窗口／features／可見資訊。T 與 N 的差異不能算作 prototype 貢獻；去除 self/overlap 也必須成為共同、另列的協定修改。

| control | 公平條件與建庫成本（符號上界） |
|---|---|
| 作者 median、等價 cached median | 相同逐維 reduction／normalization；cache 必須逐值一致。一次 reduction 可省掉逐 query 重算，但只能算工程 control |
| 作者 all-pairs | 依作者確認的跨窗口 reduction，排除 query window；不是 pooled global min，也不是「每個正常 patch 都是 prototype」的替名 |
| random／真實 medoid／coreset | 固定總 bytes 和每 query dot-product 預算；K=1 與 K=2 各自比較。random 報所有預先固定 seeds；exact medoid 需 O(n²D)，farthest-first 約 O(nKD)，不可省略建庫成本 |
| simple cosine kNN | 固定 reference support、距離與 feature size；若匹配成本不同，另畫成本曲線而非稱公平勝出 |

令 scale k 有 P_k 個 patch、維度 D_k，n 個 reference windows，Q 個 query windows，每座標保留 K 個向量。
FP32 median bank 為 `4 sum(P_k D_k)` bytes，多原型為 `4K sum(P_k D_k)`，完整 bank 為 `4n sum(P_k D_k)`；另算向量 IDs、索引、投影矩陣與 temporary buffers。
這是**只保存已壓縮表示**的理論大小。原碼持有全 n-window memory，且逐 query 重算 median，所以不能拿小 median map 大小宣稱原實作 peak memory 已下降；原碼成本另含 Q 次 reduction。cached median 若能丟棄原 bank，屬須驗證的工程 control，不是方法收益。
cross-patch median matching 約 `O(Q sum(P_k² D_k))`，K-bank 約 K 倍，all-pairs 約 `O(Q n sum(P_k² D_k))`，另需跨窗口 reduction。這些只是運算量估算，非 wall-time 或 VRAM 實測。
若僅作單 scale `P=196,D=768,n=1000,K=2` 的例子，bank 為 602,112／1,204,224／602,112,000 bytes；不是對固定 upstream 所有 scales 的實際總量宣稱。

每 arm 需分別記錄 window encodes（同 support 不減少）、建庫 wall、matching wall、總 wall、持久 bank bytes、peak RSS/VRAM，cold/warm cache 分開，包含 encoder 與建庫的攤銷。現階段全部 wall／peak 指標 `NOT_MEASURED`，不宣稱 speedup。

## 真實序列與評估可識別性

只查公開 metadata，未讀取或下載任何 CSV。候選鎖定 **MetroPT-3 的 Motor_current 單一通道**；其他狀態信號只可作事先凍結的評估 mode metadata，不得輸入 detector 或用 test labels 選庫。
[UCI 官方紀錄](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset)標示 CC BY 4.0、第一個月可訓練，並給出四個維修事件區間；Motor_current 描述有停機／空載／負載／啟動狀態。
這支持「有多正常工況的候選路徑」，不證明 frozen patch 的 multimodality。
來源同時記載 1 Hz 與 0.1 Hz；CSV timestamp 未查，採樣率 `UNKNOWN`。官方還有事件表日期／編號疑點，不能把沒有維修報告的時間直接當作全正常。
與 [2022 MetroPT 論文](https://www.nature.com/articles/s41597-022-01877-3)的 2022 年版本不可混稱同一 release；本題候選只指 UCI 2020 年 MetroPT-3。

| gate | 本輪狀態／需另外查證 |
|---|---|
| fit-normal prefix | 有「首月 training」建議；完整無異常證明 `UNKNOWN`，尚無獨立正常 calibration 段 |
| mode metadata | 物理狀態描述可用；時間對齊與離散狀態可靠度 `UNKNOWN`，不得從測試分數回推 modes |
| event GT | 維修級區間，不是每時間點完整異常／正常標註；可評 report-event overlap，不能直接宣稱精確 FPR/AP |
| fresh confirm | 曝露史未查證 `UNKNOWN`；四個同設備事件不是四個獨立設備；不指定已見 #20 序列、YahooA3 或 NAB Art |

若資料 gate 以後通過，主要報 **threshold-free point AP**（僅在完整 GT 有效區間）、正常 calibration 凍結的相同 alarm budget 下 event recall／normal FPR、各 mode 的 false alarms；另列未知標註覆蓋率。
alarm budget 需事前凍結為每正常運轉小時告警數，所有 arms 用同一有效正常 calibration 時段，不在 test 上選閾值。event 定義、overlap、告警合併規則與時間容忍度亦須預先凍結。
統計單位為設備／獨立 run 或保留時間 block；不得把 stride60 重疊窗口當獨立樣本。單設備四事件只適合描述性結果，不能給穩健跨設備結論；沒有足夠獨立樣本與 mode GT 就保留資料 STOP。
歷史 paper F1-max 的 test-label alpha oracle 只作歷史 parity，不能作新方法的主要部署指標。

## 單一建議與停止條件

**停止新算法實作與科學執行。** 可見缺陷被既有 support-preserving medoid／coreset 解釋，沒有提出能與這些基線區別的機制；不以新名字包裝多原型，也不加 adaptive window、LoRA、threshold update 或 VLM gate。
此外，`REFERENCE_PARITY_BLOCKED` 與資料可識別性缺口是獨立阻擋項，不等同證明新方法失敗；本輪擇一總判定仍為 novelty STOP。

向 owner 推薦的唯一最低成本下階段是：**先取得作者 all-pairs 的原始實作／設定澄清，完成 source-only parity 契約封存，再決定是否重開題目。** 需要另一筆明確授權才能聯絡作者或進入下一階段；本輪不寄信、不另建 runner。此建議本身也不授權資料讀取、weights、模型呼叫或 pilot。
若作者無法釐清 reduction／self-reference／geometry，就維持 `REFERENCE_PARITY_BLOCKED`；若只有 cache 加速、同預算 medoid／coreset 等效、正常 mode GT／獨立樣本不足，或須同改 renderer/window/threshold 才能有效，一律 NO_GO。只有清楚、可否證且未撞先例的新單一機制才值得另審，不能用本文件跳過新授權。

## 本輪驗證

公開 source／paper／metadata 與先例人工核對；只執行上列 Python 純向量區塊與報表算術。提交前檢查單檔 diff、UTF-8、`git diff --check`；獨立 reviewer 查核數學、來源差異、novelty 與授權邊界。無 benchmark 或模型品質／延遲測試；Draft PR 不表示核准後續科學執行。
