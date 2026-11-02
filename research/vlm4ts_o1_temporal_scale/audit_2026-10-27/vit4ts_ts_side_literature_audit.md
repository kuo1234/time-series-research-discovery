# ViT4TS / VLM4TS 時序側文獻與新穎性稽核（Desk Audit，2026-10-27）

> 範圍：純桌面稽核。沒有 GPU、沒有載入 CLIP/ViT 權重、沒有影像前向、沒有重跑 pilot、沒有讀取或下載 Yahoo S5 原始序列／標籤、沒有修改 repo、沒有在 GitHub 發表任何內容。只做：讀論文全文／官方程式碼、唯讀 GitHub API、以及對 repo 已提交的**衍生結果 CSV**做小型 CPU 彙總（TSB-AD 的 `uni_mergedTable_VUS-PR.csv`）。審計錨點：`kuo1234/time-series-research-discovery@bf848e8`（只讀 `O1_TECHNICAL_REVIEW_2026-10-26.md` 與先前 artifacts）；上游 `ZLHe0/VLM4TS@0be0fc5`。
> 標記：`[本次讀]` 本 session 親自讀全文／方法／程式碼；`[承接]` 取自先前 session 已驗證的 artifact（`o1_prior_art_window_scale.md`、`vlm4ts_landscape_notes.md`），本次未重讀；`UNVERIFIED_METHOD / UNVERIFIED_CODE` 表示沒讀到方法段／程式碼。

## 0. 結論先行（十點）

1. **ViT4TS 的 Stage-1 機制，在最準確的意義上是「對單一共識視窗的 1-NN 補丁比對」，不是 Matrix Profile 式的「對所有視窗的最近鄰」。** 程式碼（`src/models/model_utils.py` L62–135；`vision_inference_subproc.py` L44–71）：記憶 = 同一序列所有視窗（含 query 自己）逐位置 **coordinate-wise median**（L101）→ L2 正規化 → query 補丁對這 N 個「中位數補丁」取 min cosine dissimilarity（L111）。記憶裡是**合成向量，不是實際出現過的補丁**。論文 Table 5 的 all-pairs 版（對每個其他視窗 j 取 min_r，再對 j 取 median）才與 MP 有序統計量上的對應（§B.2）；該版**程式碼未釋出**，且只比 median-ref 高約 0.040 F1。
2. **沒有任何基準報告 ViT4TS/VLM4TS 對 Matrix Profile 在 Yahoo A3 或 NAB 的逐資料集比較**（本次檢索範圍內）。VLM4TS 論文 11 個資料集的基線表完全沒有 MP/kNN/PCA（全文 grep `Matrix`、`discord` 皆 0 次）；但它使用的 Orion 框架**本來就有** `matrixprofile` 驗證管線，含 `matrixprofile_yahooa3.json`、`..._yahooa4.json`、`..._realadexchange.json`。最近的代理證據是 VisAnomReasoner（含 MP 與 VLM4TS，但只報聚合）與 VETime（含 ViT4TS/VLM4TS 於 TSB-AD YAHOO/NAB，但無 MP 列）。
3. **資料 regime 決定該對誰比。** 以 TSB-AD 官方衍生表（350 條 eval 單變量；分組依 CSV 的 `point_anomaly`/`seq_anomaly` 旗標）計：純點異常序列（n=28，其中 24 條為 YAHOO）上 TimesFM 0.822、Chronos 0.819、MatrixProfile 0.441、Sub-KNN 0.263、Sub-PCA 0.074；純序列異常（n=301，NAB 23 條全屬此類）上 Sub-PCA 0.434、POLY 0.387、Sub-KNN 0.334、MatrixProfile 0.319，TimesFM 僅 0.215。→ A3（點異常）的對手是**凍結預測器殘差**，NAB（長事件）的對手是**子空間／discord**。
4. VETime（NeurIPS 2026，訓練式）Table 2 在 TSB-AD YAHOO 報 ViT4TS VUS-PR = 31.63、VLM4TS = 33.09，而同表 Table 1 的零樣本 TimesFM = 86.78、Chronos = 83.54。兩者序列集不完全相同（VETime YAHOO 259 條；TSB-AD eval 為 30 條，但 TimesFM/Chronos 在兩邊 0.81/0.80 vs 0.87/0.84 相近），**僅作量級指標（provisional）**：ViT4TS 在 Yahoo 點異常上落後凍結 TSFM 約 0.5 VUS-PR，落在 Sub-KNN（0.310）量級。
5. **Wu & Keogh（TKDE 2021）對 Yahoo 的具體主張**：A1–A4 一行式可解比例 65.7%／97.0%／98.0%／77.0%（Table 1），共 316/367 = 86.1%；另有標註錯誤（A1-Real32/46/47/67、A1Real13≈A1Real15 重複）、密度不現實、run-to-failure 偏差（§2.2–2.5），並建議放棄 Yahoo/Numenta/NASA/OMNI（§4.1）。A3 的 98% 由 `diff(TS) > b` 類一行式解出——這與 A3 事件 99.6% 為單點、w28 大幅勝 w240 的觀察一致：A3 本質是一階差分尖峰偵測。
6. **訓練免費的時間尺度（窗長）選擇在 TS-視覺側仍是空的，但 TS-距離側（MERLIN/MADRID/GDFlex）已飽和**；而 ACF 類選擇器找的是週期，不是事件尺度（TSB-AD `find_length`、VETime fold period、SPIRAL 皆如此）。與你方 D0 結果一致。
7. **渲染幾何穩健性的證據全部來自「有微調」的設定**（ViTST Table 4：線寬／線型／marker 變動 AUROC 約 ±1；VETime Table 14 line plot vs GAF/RP/RGB-fold 差數點）。**凍結編碼器＋零樣本 TSAD 的幾何敏感度，除你方 GX（n=3 pilot）外我沒找到任何前人研究**；KALEIDO（凍結 MAE，預測）把 fold geometry 視為「可控制、可混合的軸」，間接支持這是個真問題。
8. **評估層**：Kim et al.（AAAI 2022）、Wu & Keogh、TSB-AD（NeurIPS 2024 D&B）、Huet et al.（KDD 2022）各自指出 point-adjust／event-F1／affiliation 的缺陷；VLM4TS 的「pooled unweighted contextual F1，α∈{0.1,0.01,0.001} 取 max」我未見針對此協議的專門審視；你方已驗證 α 不受限時 F1 對任何偵測器退化為 1。
9. **TSB-AD-U 上最強「簡單」基線是 MMPAD（kNN k=5 + exclusion zone + moving average 的 Matrix Profile）**：平均 VUS-PR 0.4399，高於 Sub-PCA 0.4234（arXiv 2604.02445 Table 2）；其論文明言 1-NN 會被重複異常擊敗（twin-freak），這正是 ViT4TS 選 median 的動機。MMPAD 的優勢集中在點／短／單一異常子集（+0.2382 vs Sub-PCA，點異常）。
10. 兩篇被點名的文獻**與 TSAD 無關**：ViSTA（2609.31448）是 MIMIC-IV 臨床預測的 VLM adapter；TSRouter（2607.08940，COLM 2026）是時序推理的 modality/model 路由。另外，記憶中的「2502.01477」是立場論文 *Achieving Time Series Reasoning Requires Rethinking…*，**不是** VisualTimeAnomaly（後者是 arXiv 2502.17812，WWW '26）。

## A. 已驗證參考表

欄位：ID｜工作（場域/年）｜連結｜閱讀深度｜程式碼路徑。所有 arXiv 版本取自 `arxiv.org/pdf/<id>`（最新版）。

| ID | 工作（場域/年） | 連結 | 閱讀深度 | 程式碼 |
|---|---|---|---|---|
| R01 | VLM4TS/ViT4TS（AAAI 2026；CrossRef 10.1609/aaai.v40i26.39319） | [2506.06836](https://arxiv.org/abs/2506.06836) | [本次讀] 全文含附錄（Tables 3/5/12、w28 段、方法式） | `ZLHe0/VLM4TS@0be0fc5` `src/models/vision_inference_subproc.py`、`model_utils.py` [本次讀]；HEAD `8ab8c16` [承接]；無 LICENSE 檔 |
| R02 | VETime（NeurIPS 2026，v2 頁首） | [2602.16681](https://arxiv.org/abs/2602.16681) | [本次讀] §3.1、§4、App. B.1–B.2、D.2、Tables 1/2/4/13/14 | `yyyangcoder/VETime@7b81a7e`：`dataset/pre_image.py`、`config/run_baselines.sh` [本次讀]；**repo 無 ViT4TS/VLM4TS 基線程式碼**（grep 0 命中）→ 其 ViT4TS 數字 UNVERIFIED_CODE |
| R03 | VisAnomReasoner（arXiv preprint，2026-05） | [2605.30344](https://arxiv.org/abs/2605.30344) | [本次讀] 評估協定、Tables 2–3、App. A–C、限制 | 僅見專案頁；UNVERIFIED_CODE |
| R04 | MLLM4TS（arXiv preprint；TMLR 狀態 UNVERIFIED） | [2510.07513](https://arxiv.org/abs/2510.07513) | [本次讀] 摘要＋Tables 1/3 數字重核；全文 [承接] | 未找到 |
| R05 | ViSTA（arXiv 2026-09） | [2609.31448](https://arxiv.org/abs/2609.31448) | [本次讀] 摘要＋相關工作＋grep：**臨床預測，非 TSAD** | — |
| R06 | TSRouter（COLM 2026 頁首） | [2607.08940](https://arxiv.org/abs/2607.08940) | [本次讀] 摘要＋grep：**推理路由，非 TSAD** | `tianyi-lab/TSRouter@3d5a56e` 存在，未讀 |
| R07 | VisualTimeAnomaly / TSAD-Agents（WWW '26） | [2502.17812](https://arxiv.org/abs/2502.17812) | [本次讀] 摘要＋Key Takeaways | 未查 |
| R08 | TAMA（arXiv v1，"Under review"） | [2411.02465](https://arxiv.org/abs/2411.02465) | [本次讀] §3.2 方法＋Table 1/7 描述 | 未查 |
| R09 | ITF-TAD（arXiv 2024） | [2408.14756](https://arxiv.org/abs/2408.14756) | [本次讀] 摘要＋grep；數字取自 R01 Table 12 | 未查 |
| R10 | ViTs（arXiv，The Web Conf. 為 [承接]） | [2510.04710](https://arxiv.org/abs/2510.04710) | [承接] 摘要／引言；本次僅核對結論段 | 未查 |
| R11 | PRISM／SPIRAL／AnomSeer／DAST／Ericsson 2608.07427 | 2608.03926／10.1007/s10994-026-07134-7／2602.08868／2606.06261／2608.07427 | [承接]（摘要為主） | 未查 |
| R12 | KALEIDO（NeurIPS 2026 FMTS workshop，預測） | [2610.04786](https://arxiv.org/abs/2610.04786) | [本次讀] 摘要＋引言 | 未查 |
| R13 | VEIL：chart 編碼偏誤（2026-07，分類） | [2607.05641](https://arxiv.org/abs/2607.05641) | [本次讀] 摘要＋引言（5 頁短文） | — |
| R14 | VisionTS（ICML 2025） | [2408.17253](https://arxiv.org/abs/2408.17253) | [本次讀] §3 方法、alignment/ablation 段 | 未查 |
| R15 | ViTST（NeurIPS 2023） | [2303.12799](https://arxiv.org/abs/2303.12799) | [本次讀] Tables 3–4、附錄繪圖程式 | github `Leezekun/ViTST`（arXiv 註記）未讀 |
| R16 | TimesNet（ICLR 2023） | [2210.02186](https://arxiv.org/abs/2210.02186) | [本次讀] Fig. 1／方法（FFT 週期→2D 摺疊） | — |
| R17 | GAF/MTF，Wang & Oates（IJCAI 2015，arXiv 註記） | [1506.00327](https://arxiv.org/abs/1506.00327) | [本次讀] 摘要 | — |
| R18 | Wu & Keogh（IEEE TKDE；CrossRef 10.1109/TKDE.2021.3112126） | [2009.13807](https://arxiv.org/abs/2009.13807) | [本次讀] §2.2–2.6、§4.1–4.5、Table 1 | — |
| R19 | Kim et al.（AAAI 2022；CrossRef 10.1609/aaai.v36i7.20680） | [2109.05257](https://arxiv.org/abs/2109.05257) | [本次讀] 摘要／§1／Fig. 1 | — |
| R20 | Huet et al. affiliation（KDD 2022；CrossRef 10.1145/3534678.3539339） | [2206.13167](https://arxiv.org/abs/2206.13167) | [本次讀] 摘要 | — |
| R21 | VUS（VLDB 2022；CrossRef 10.14778/3551793.3551830） | — | **UNVERIFIED_METHOD**（vldb.org 被沙盒擋；僅讀 R22 對其的描述） | — |
| R22 | TSB-AD「Elephant」（NeurIPS 2024 D&B） | [proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) | [本次讀] §3 動機、§5.2.3–5.2.4、Fig. 7/8、B.2 窗長設定 | `TheDatumOrg/TSB-AD@303dffb`：`TSB_AD/models/MatrixProfile.py`、`HP_list.py`、`model_wrapper.py`、`benchmark_exp/benchmark_eval_results/uni_mergedTable_VUS-PR.csv` [本次讀] |
| R23 | TSB-UAD（VLDB 2022；CrossRef 10.14778/3529337.3529354） | — | **UNVERIFIED_METHOD**（未讀其逐資料集表） | — |
| R24 | MMPAD（arXiv 技術報告，TSB-AD 提交） | [2604.02445](https://arxiv.org/abs/2604.02445) | [本次讀] §2–§3 全部（Tables 1–3） | `TSB_AD/models/MMPAD.py`、`mmpad/` 存在於 TSB-AD；`mcyeh/mmpad_tsb@9260709`（Apache-2.0）；本次未讀實作 |
| R25 | DAMP（KDD 2022；CrossRef 10.1145/3534678.3539271） | [長版 PDF](https://www.cs.ucr.edu/~eamonn/DAMP_long_version.pdf) | [本次讀] 定義、twin-freak、left MP、Yahoo/NAB 論述 | 官方碼未查 |
| R26 | MERLIN（ICDM 2020；CrossRef 10.1109/ICDM50108.2020.00147）／MERLIN++（DMKD 2023）／MADRID（ICDM 2023，10.1109/ICDM58522.2023.00148）／GDFlex（KDD 2025，10.1145/3711896.3736977） | — | [承接]：MERLIN 長版已讀；**MADRID、GDFlex 僅摘要（UNVERIFIED_METHOD）** | UNVERIFIED_CODE |
| R27 | OrionBench（arXiv 2023；Orion 框架） | [2310.17748](https://arxiv.org/abs/2310.17748) | [本次讀] §3 模型清單、Table 3 | `sintel-dev/Orion@10b76ac` `orion/pipelines/verified/matrixprofile/*.json` [本次讀] |
| R28 | Time-RCD / TimeRCD（arXiv 2509.21190；v4 為撤稿占位，v5 帶 ICML 2026 頁首，abs 頁 Comments 仍寫 withdrawn → 場域 UNVERIFIED） | [2509.21190](https://arxiv.org/abs/2509.21190) | [本次讀] 摘要＋基線 grep | TSB-AD 內 `Time_RCD.py`（wrapper）、`TimeRCD_MAFT*.so`（編譯二進位，無原始碼） |
| R29 | Anlu（arXiv 2026-10，reference 條件式 ICL） | [2610.06180](https://arxiv.org/abs/2610.06180) | [本次讀] 摘要 | 未查 |
| R30 | LLM-Generated Feature Pools（arXiv 2026-09，transductive MAD） | [2609.21801](https://arxiv.org/abs/2609.21801) | [本次讀] 摘要＋引言 | 未查 |
| R31 | MEMTO（NeurIPS 2023）／CrossAD（NeurIPS 2025） | [2312.02530](https://arxiv.org/abs/2312.02530)／[2510.12489](https://arxiv.org/abs/2510.12489) | [本次讀] 摘要＋記憶／query library 方法段 | `decisionintelligence/CrossAD`（分支 `dev_tsb-ad`）存在，未讀 |
| R32 | MuSc（ICLR 2024）／AnomalyDINO（WACV 2025） | [2401.16753](https://arxiv.org/abs/2401.16753)／[2405.14529](https://arxiv.org/abs/2405.14529) | 影像 AD 側，僅作對照；摘要已下載未精讀 | `xrli-U/MuSc@b76b93d`（MIT）存在 |
| R33 | Comparative TSFM adaptation（2601.00446）／ChronosAD（INDIN 2026，2606.01300） | arXiv | [本次讀] 摘要（前者**未**與 MP/Sub-PCA 比較，grep 0 命中） | — |

## B. 機制層級比較（對 ViT4TS）

### B.1 逐項對照

| 方法 | 渲染 | 編碼器 | 記憶／參考 | 匹配／距離 | 聚合 | 門檻／評估 |
|---|---|---|---|---|---|---|
| **ViT4TS 0be0fc5** [本次讀碼] | 全域去趨勢＋min-max，固定 y∈[0,1]，240pt→240×240，1 px/pt，stride 60（論文文字寫 224/56） | 凍結 OpenCLIP ViT-B-16-plus-240；WinCLIP 式 Large/Mid/Patch | **同序列全部視窗（含 query）逐位置 coordinate-wise median**（L101），合成向量 | 補丁對 N 個中位補丁取 min cosine（L111，`row_wise=False`），0.5×dissim | L/M 調和聚合；(L+M+P)/3；`nan_to_num`；雙線性放大；逐欄 top-25% 列均值；4 重疊拼接 | EWMA span 1%T；μ+zσ；Orion unweighted contextual F1，α 取 max |
| ViT4TS all-pairs（R01 Table 5） | 同上 | 同上 | 保留每個視窗 j 的完整補丁 | min_r 對每個 j，再 **median_j≠i**；不排除時間重疊視窗 | 同上 | 同上；程式碼未釋出 |
| VETime（R02，訓練式） | {原序列, DLinear 趨勢, 殘差}→RGB，ACF 週期摺疊成 2D，縮放 224² | MAE-Base（CLIP-Base 在 YAHOO 86.12 vs MAE 88.61）＋1D 編碼器，合成 0.5B 點預訓練 | 無 | 學得分類／重建頭＋門控融合 | PTA 反摺疊回時間軸 | Aff-F1/F1_T/F1/VUS-PR |
| VisAnomReasoner（R03） | 單序列繪圖 | Qwen2.5-VL 3B/7B SFT | 無 | 生成式區間輸出 | — | 區間 P/R/F1、Overlap |
| MLLM4TS（R04） | 多通道水平堆疊彩色折線 | 凍結 CLIP-ViT-L/14＋GPT-2（僅 LN／位置嵌入可調）早期融合 | 無（每資料集訓練重建） | 重建 MSE | 時間感知 patch 對齊 | TSB-AD-M VUS-PR 0.349 vs OFA 0.296 |
| TAMA（R08） | 重疊滑窗折線圖 | GPT-4o 類 LMM | few-shot 正常參考圖（ICL） | 提示詞判斷＋放大自我反思 | 後處理 | point-adjusted F1、AUC-PR |
| ITF-TAD（R09） | CWT scalogram→PCA 壓成單一表徵 | WRN-50-2（PatchCore 式） | **訓練段** coreset | 最近 coreset 距離 | — | 於 R01 Table 12 被重跑 |
| **Matrix Profile / stumpy**（R22 `MatrixProfile.py`） | 無（原始值） | 無 | 同序列所有子序列 | z-norm Euclid 的 1-NN，`stumpy.stump`（預設 exclusion zone） | 子序列分數置中補齊 | VUS-PR |
| DAMP（R25） | 無 | 無 | 僅**過去**子序列（left MP） | z-norm Euclid 1-NN，不含 trivial match | 線上／離線皆可 | UCR archive |
| MMPAD（R24） | 無 | 無 | 同序列，exclusion-zone-aware **k-th NN**（單變量 k=5） | z-norm Euclid | moving average（長度 m） | VUS-PR，TSB-AD |
| TimesFM／Chronos 殘差（R22） | 無 | 凍結預測 FM | 歷史視窗當 context | 預測誤差 | — | VUS-PR |

### B.2 「其他視窗的記憶＋min 距離＋median over windows」與 MP 最近鄰定義的精確關係

記 query 視窗 i 的補丁 p 對視窗 j 的補丁最近距離 `D_ij[p] = min_r (1 − cos(L_i[p], L_j[r]))`。

- **MP**（DAMP §3 Def. 5–8：non-self match、discord、matrix profile、left MP）：`S_i = min_{j∉excl(i)} d_zN(T_i, T_j)`，j 掃**所有起點**（stride 1），距離在 z-正規化原始子序列上，並有 exclusion zone 防 trivial match。這等價於「所有候選的 rank-1 順序統計量」。
- **ViT4TS 主實驗（median-ref）**：`S̃_i[p] = min_r(1 − cos(L_i[p], V[r]))`，`V[r] = median_j L_j[r]`。把 J 個視窗**先壓成一個共識視窗**，再做一次 1-NN。與 MP 的差異：(a) 記憶是**中位數合成向量**而非真實鄰居（PatchCore coreset 或 MP 的實際鄰居都是實例）；(b) query 自己在中位數裡，未排除；(c) 只有 N≈225 個補丁位置可匹配，**位移不變性**靠 `min_r`（跨空間位置）而非「窮舉所有起點」；(d) 距離在 CLIP 補丁特徵上、有全域注意力，補丁特徵依賴整個 240 點視窗，**不是局部 m 點形狀**；(e) 不做逐子序列 z-normalization，水平與振幅直接進影像（固定 y 軸）。
- **ViT4TS all-pairs（Table 5）**：`S_i[p] = median_{j≠i} D_ij[p]`。MP 取 j 上的 **min**（rank 1），MMPAD 取 **k-th NN**（單變量 k=5；Keogh 的 MP 教學亦提出 K-th NN 推廣），ViT4TS all-pairs 取 **rank ≈ J/2**。若某形狀在其他 m 個視窗各出現一次：min 只在 m=0 時標異常；k-NN 在 m<k 時；median 在 m<J/2 時。這就是「twin-freak（重複異常互為最近鄰）」的三種解法：DAMP 只標首次出現並用 left profile；MMPAD 用 k-th NN；ViT4TS 用「多數支持」。**代價**：median 對「罕見但合法的正常形狀」（出現率 <50%）也給高分——與 VLM4TS 論文自述 A3/A4 以外 FP 偏多方向一致，且**論文沒有任何控制實驗**證明 CLIP 補丁特徵優於原始像素或原始值。
- 論文 Table 3 的 YAHOO 欄：位置對齊比對 0.514、僅列內比對 0.565、完整跨補丁 0.671；「去多尺度池化」反而 0.677（>0.671）。也就是 **Yahoo 上有效的是「位置不變的最近鄰搜尋」**，這與 MP 窮舉所有位移是同一個現象；空間池化的 multi-scale 對 Yahoo 無益。
- 另一個與你方 w28/w240 結果相關的 MP 事實：Orion 的 MP 管線在 `matrixprofile.json` 以 **m=100** 為預設（`stumpy.stump#1`），逐資料集檔（yahooa3 等）在我讀到的檔案中只覆寫聚合 interval；TSB-AD 的 MP 以 `find_length_rank(rank=1)`（ACF 週期，fallback 125）設 m。兩者都是**週期尺度，不是事件尺度**。

## B′. 逐方法七問

記號：①解決什麼 ②未解限制 ③你方實驗是否有相關證據 ④他法已處理 ⑤具體小改進 ⑥是否只是常見工程技巧 ⑦能否在公開資料、有限算力下公平驗證。

**K1 ViT4TS（Stage 1）**
① 無訓練、轉導式地在單一序列內找「與多數視窗不像」的補丁，並以 2D 熱圖定位。② 單一窗長（w240↔w28 取捨）；記憶含 query；median 是合成向量；沒有 raw-value／pixel／MP 控制；α 取 max 的協議；Stage 2 在 YAHOO 群反而降低 F1-max（Table 3：ViT4TS 0.671 → VLM4TS 0.651）。③ 有：G1（A3 w28 +0.245 AUPRC，NAB −0.098/−0.163）、D0（ACF 選週期非事件尺度）、S1/S2（score-to-alert 無新方法）、GX（query/reference 渲染不一致使分數平移）。④ MP/DAMP 的 exclusion zone＋k-NN 已解 twin-freak；MERLIN/MADRID/GDFlex 已解多長度；TimeRCD 以「與周遭 context 的相對差異」訓練了同概念。⑤ 最小的「受控」改動：(i) 以 **exclusion-zone＋rank-k** 取代 median（不含 query 與時間重疊視窗）；(ii) query 與 reference 同幾何渲染；(iii) 加入 raw-pixel／raw-value 同管線控制。⑥ (i) 是 MP 文獻標準工程，(ii)(iii) 是控制實驗，**皆不構成新機制**。⑦ 可：A3 序列長 1680，ViT 前向成本已有 ledger；MP/Sub-PCA 等 CPU 基線近乎零成本。

**K2 VETime**
① 以合成資料預訓練的 1D＋2D 零樣本偵測器，解「點／上下文」兩難。② 影像是折疊強度圖不是線圖；YAHOO 上 TS-encoder-only 基底已達 VUS-PR 84.41，完整模型 88.61（Table 4）——視覺貢獻在 YAHOO 僅約 +4；其 ViT4TS 基線以 224/56 設定自行重跑且無程式碼。③ 間接：它的 line-plot vs 折疊結果（Table 14）佐證渲染軸重要，但是在訓練式框架內。④ 時序基礎模型（Time-RCD）本身已涵蓋點異常。⑤ 不適用於訓練免費設定；可借用的只有「ACF 折疊期＝patch 倍數」這個幾何對齊想法。⑥ 折疊是 TimesNet/VisionTS 已知技巧。⑦ 需預訓練，**不能**在有限算力內公平復現；只能引其公開數字當外部參考。

**K3 VisAnomReasoner（及 ViTs／AnomSeer）**
① 以 SFT 把偵測與解釋併入 3B/7B VLM。② 單變量；受繪圖縮放影響（附錄限制自述「過度放大或縮小可能遮蔽異常」）；VisAnomBench 構造含 LLM 生成監督。③ 無直接。④ VLM 驗證層（Stage 2 對應）已高度飽和。⑤ 無（偏離 training-free）。⑥ —。⑦ 不可（需微調）。**唯一可利用的證據**：同表含 MP 與 VLM4TS（見 §D、§C）。

**K4 MLLM4TS**
① 每資料集訓練的多通道視覺＋數值重建。② 增益來自「加任何影像」（+0.053 VUS-PR），layout/編碼器差 0.001–0.006（承接）；SWaT 0.183 vs AE 0.575；與 VLM4TS 無互引。③ 無。④ 非訓練免費；與 ViT4TS 只共享「圖像＋多通道」概念。⑤ 無。⑥ —。⑦ 無碼，不可復現。

**K5 TAMA／VisualTimeAnomaly／TSAD-Agents（提示式 MLLM）**
① MLLM 零／少樣本 TSAD 與解釋。② TAMA 主指標含 point-adjusted F1；VisualTimeAnomaly 結論：MLLM 擅長粗粒度（range/variate）、傳統方法擅長細粒度（point）。③ 與你方 A3（點）vs NAB（長事件）的分歧同向。④ ViT4TS 的「定位＋驗證」已吸收其放大自我反思想法（Stage 2）。⑤ 無。⑥ —。⑦ 需付費 API；不在預算內。

**K6 ITF-TAD／PRISM／SPIRAL（TS2I＋參考庫）**
① 以 scalogram 等影像＋PatchCore 式訓練段記憶。② 記憶來自訓練段（非轉導）；R01 Table 12：Art 0.800 > ViT4TS 0.545，但 A3 0.425 < 0.614。③ 無。④ PatchCore 類 coreset 已是影像 AD 標準。⑤ 把 ViT4TS 的 median 合成記憶換成**實例 coreset**（真實補丁）。⑥ 是常見技巧（PatchCore）。⑦ 可，成本與 ViT4TS 同階。

**K7 渲染族（VisionTS、ViTST、TimesNet、GAF/RP/MTF、KALEIDO、VEIL）**
① 決定 2D 影像的幾何與值域映射。② 穩健性證據多為微調下取得：ViTST Table 4 線型／線寬／marker 差在 AUROC ±1 內；VisionTS 的 r=0.4、c=0.4 為調出的超參，雙線性插值最佳、翻轉無差；VEIL 顯示 chart 編碼會「劫持」學到的表示。③ 有：GX（凍結編碼器下 query/reference 渲染不一致導致共同時間 MAD 0.08–0.14）。④ KALEIDO 以多 fold geometry＋驗證集門控處理（預測、凍結 MAE，凍結增益 6.6% MSE）。⑤ 對 ViT4TS：多幾何渲染的平均（label-free 融合），不訓練 gate。⑥ 是 test-time augmentation 類常見技巧。⑦ 可，但須先過 §D 的簡單基線。

**K8 Matrix Profile 族（STOMP/stumpy、DAMP、MERLIN/MADRID、MMPAD）**
① 精確的 1-NN／k-NN discord；DAMP 線上；MERLIN/MADRID 掃全長度。② 單一 m 時對事件尺度敏感；對長／多重／高比例異常弱（MMPAD Table 3：高異常比例 −0.1896、長異常 −0.1528 對 Sub-PCA）；需要 m。③ 無（你方尚未跑 MP）。④ MADRID/MERLIN 已解多長度；DAMP/MMPAD 已解 twin-freak。⑤ 作為對照：m∈{ACF, 28, 100, 多長度}，加 MMPAD 設定。⑥ —。⑦ 完全可，CPU 秒級／序列。

**K9 TSB-AD 簡單基線（Sub-KNN／Sub-PCA／IForest／KShapeAD／POLY／SR／KMeansAD）**
① 無需深度模型的窗口統計偵測。② 單一窗長選擇依 ACF；各子集差異大（點 vs 序列）。③ 無。④ — ⑤ 作為對照。⑥ — ⑦ 可，TSB-AD 提供 HP 與程式。

**K10 凍結 TSFM（Chronos、TimesFM、MOMENT、Time-RCD/DADA）**
① 預測／重建殘差作異常分數。② 序列異常弱（TimesFM 0.215、Chronos 0.183，純序列 n=301）；MOMENT-ZS 在點異常僅 0.181。③ 無。④ — ⑤ 作為對照（TimesFM／Chronos 在 CPU 對 1680 點序列可行）。⑥ — ⑦ 可（小模型）；Time-RCD 為閉源二進位＋場域未確認，不建議。

**K11 記憶／參考族（MEMTO、CrossAD、Anlu、TimeRCD 的 relative context、transductive MAD）**
① MEMTO：學得原型記憶，緩解重建過度泛化（多變量、需訓練）；CrossAD：跨尺度重建＋跨窗 query library（訓練式）；Anlu：reference 條件式 ICL（凍結 TSFM＋adapter：VUS-PR 0.542→0.607，零參考 0.499）；2609.21801：窗口統計＋transductive MAD，TSB-AD-U 0.529。② 皆需訓練（Anlu/CrossAD/MEMTO）或僅統計特徵。③ 無。④ — ⑤ 2609.21801 的「窗口特徵→transductive robust 打分」是最接近 ViT4TS 轉導精神的**非視覺**基線。⑥ — ⑦ 可（CPU）。

**K12 ViSTA、TSRouter**：非 TSAD，不適用七問。

## C. 時序側：已飽和 vs 仍開放

| 子問題 | 判定 | 證據 |
|---|---|---|
| TS→影像表示選擇（GAF/RP/MTF/scalogram/折線/RGB 折疊） | **飽和（訓練式）**；訓練免費凍結編碼器內**開放** | VETime Table 14、PRISM（[承接]，15 種 TS2I）、ITF-TAD、VisionTS；凍結零樣本內只有 R01 自己的消融 |
| 窗長／事件尺度（label-free） | TS-距離側**飽和**（MERLIN/MADRID/GDFlex，[承接]）；視覺側**開放但脆弱** | ACF/FFT 類找週期（TSB-AD `find_length`、VETime、SPIRAL）；你方 G1/NAB：A3 +0.245、NAB 負 |
| 記憶設計：median-ref vs all-pairs vs k-NN＋exclusion | **MP 側飽和，ViT4TS 側小幅開放** | R01 Table 5：all-pairs 比 default 約 +0.040（NAB α=0.01：0.573 vs 0.513；YAHOO α=0.001 反而 0.474 vs 0.492）；MMPAD k=5 最佳 |
| Yahoo 類點異常的最強方法 | **已飽和且被凍結 TSFM 主導** | R22：點異常序列 TimesFM 0.822 / Chronos 0.819；VETime Table 1 YAHOO 86.78/83.54；R18：A3 98% 一行式可解 |
| NAB 類長事件 | 已飽和於統計／子空間 | TSB-AD-U NAB（23 條）：POLY 0.484、Sub-PCA 0.436、Series2Graph 0.436、MP 0.317、Chronos 0.175 |
| VLM 驗證層（Stage 2） | **高度飽和** | VisAnomReasoner、AnomSeer、TSAD-Agents、DAST 等（[承接]） |
| 多變量視覺 | 高度飽和（表示層） | MLLM4TS、PRISM、VETime 附錄、Ericsson |
| 評估協議 | **批判已飽和；未被視覺 TSAD 採納** | Kim（PA）、Wu&Keogh、TSB-AD（Affiliation-F 對 S1–S10 幾乎無區分力）、Huet（對抗策略可在多數資料集取得高 P/R）；VETime 仍用 Affiliation-F1 |
| 線上／因果打分 | **開放**（視覺側）；DAMP 為線上原生 | [承接] 16 篇視覺 TSAD 全文稽核無任何因果協定；ViT4TS 轉導 median 含未來視窗 |
| 凍結編碼器的渲染幾何敏感度（線寬、長寬比、解析度、y 縮放、query/reference 一致性） | **開放，近乎無人研究** | 僅微調設定證據（ViTST、VETime、VisionTS）；VEIL（分類）；KALEIDO（預測，凍結 MAE）；R03 自述縮放會遮蔽異常 |
| 序列內「去污染」參考 | 影像 AD 側擁擠（MuSc、AnomalyDINO、ReMem [承接]） | TS 視覺側未見 |

**一般性結論**：在 Yahoo-A3 點異常上，記憶層／聚合層的優化空間（Table 5 約 0.04 F1）遠小於 ViT4TS 與凍結預測器的差距（VETime 報告 VUS-PR 約 0.3 vs 0.84；指標不同，僅量級參考）。在 NAB 長事件上，差距的對象是 Sub-PCA/POLY 類統計方法，而你方 G1/NAB 已顯示更短窗反而傷害。「優化在錯誤的層」的文獻支持是：**可得的增益多來自改變表示／預訓練（VETime、Time-RCD）或改變分數定義（預測殘差），而不是改記憶或後處理**。這是文獻觀察，不是對你方方法的因果判決。

## D. 審稿人必要求的最強簡單基線（A3／NAB／TSB-AD）

任何對 ViT4TS 的改進，至少需同時報告（同序列、同切分、同評估器）：

1. **凍結預測器殘差**：TimesFM（200M）與 Chronos（小型），窗長可採 VETime App. B.2 所用值（Chronos 100、TimesFM 96），CPU 可跑 1680 點序列。A3 的主對手。
2. **Matrix Profile 三件套**：(a) `stumpy.stump`，m=`find_length` ACF 窗（TSB-AD 設定）；(b) m=28 與 m=100（Orion 預設）；(c) **MMPAD 設定**（k=5、exclusion zone、moving average）。再加 MERLIN／MADRID 式多長度融合（若可取得程式碼；目前 UNVERIFIED_CODE）。
3. **TSB-AD 簡單族**：Sub-PCA、Sub-KNN、KShapeAD、POLY、SR、KMeansAD、Series2Graph、IForest；HP 取 `Optimal_Uni_algo_HP_dict`（`TSB_AD/HP_list.py`）。
4. **一階差分尖峰基線**：`|diff(x)|` 的穩健 z-score／MAD（label-free；Wu&Keogh 的一行式 (3)–(6) 含逐序列調參的 magic number，**不可**拿來當公平基線，只能作 oracle 參考）。
5. **同管線控制（最重要的消融）**：保留 ViT4TS 的窗口、stride、median-ref、top-25%、拼接，**把 CLIP 編碼換成原始像素或原始值向量**。論文與你方都沒有此控制；它直接檢驗「凍結 CLIP 特徵是否優於非學習特徵」。
6. **窗長基線**：固定 w28、固定 w240、ACF 窗（rank1/2/3）、AutoPeriod、SuSS、隨機尺度、所有尺度均勻融合（承接清單）。
7. **評估器**：primary 用 **VUS-PR / 點級 AUPRC（raw 與 EWMA 兩種）**；event F1 只報 Orion unweighted 並**固定 α 集或用獨立校準資料選 α**，附 FP 成本；禁用 point-adjust；Affiliation-F 僅作輔助（TSB-AD：區分力近乎零）。
8. **資料**：A3 以官方 HF 釋出（你方現行來源）。TSB-AD 的 YAHOO 檔是 S5 衍生物，**使用前需確認授權**（本次未開啟其序列檔）。

附：本次由 TSB-AD 衍生表算出的參考值（350 條 eval 的 VUS-PR 平均，`uni_mergedTable_VUS-PR.csv`）：Sub-PCA 0.423、KShapeAD 0.401、POLY 0.390、Series2Graph 0.388、MOMENT(FT) 0.386、MOMENT(ZS) 0.379、KMeansAD 0.366、USAD 0.361、Sub-KNN 0.350、MatrixProfile 0.350、TimesFM 0.300、Chronos 0.272（與 R22 Fig. 7 排名一致）；YAHOO（30）：TimesFM 0.813、Chronos 0.795、SR 0.614、KMeansAD 0.558、KShapeAD 0.549、MP 0.435、Sub-KNN 0.310、Sub-PCA 0.137；NAB（23）：POLY 0.484、Sub-PCA 0.436、Series2Graph 0.436、KShapeAD 0.373、MP 0.317。排行榜提交檔（同 repo）：MMPAD 0.440（YAHOO 0.618／NAB 0.390）；其餘提交（Syntropic、VERITY 等）來源與協議未審，不引用。

## E. 無法驗證的項目

- **VUS（R21）、TSB-UAD（R23）方法／逐資料集表**：`vldb.org` 被沙盒擋，未申請網路存取（非致命）；僅憑 CrossRef 書目與 TSB-AD 對其的敘述。
- **MADRID、GDFlex、MERLIN++ 方法段、MWF 原論文**：承接先前結論，仍無原文（Dropbox／付費牆）。
- **VETime 報告的 ViT4TS／VLM4TS 數字**（YAHOO 31.63／33.09；NAB 25.78／27.89 VUS-PR）：由 VETime 作者自行重跑（224/56、median ref），repo 無基線碼，**無法複現**；與 R01 paper-era 240/60 設定不同。VETime YAHOO 259 條 vs TSB-AD eval 30 條，數字不可直接與 §D 附表並列。
- **TSB-AD YAHOO 中長度 1680 的 10 條序列**（TimesFM 0.864／Chronos 0.826／KShapeAD 0.894／MP 0.474／Sub-KNN 0.259）是否等於 A3/A4：僅由長度推測（A3/A4 皆 1680），TSB-AD 檔名標為 "WebService"，**對應未驗證，n=10，僅供參考**。
- **VisAnomReasoner Table 3 的 TSB-AD-U 子集**（附錄所列資料集統計為 NEK 8、TAO 2、MSL 7、Power 1、Daphnet 1、YAHOO 30、SED 2、TODS 13，是否即 Table 3 所用子集未確認）與其「flags top 5% of points」協定：未與 TSB-AD 官方 eval 對齊；MP 9.91 vs VLM4TS 19.84 vs Chronos 47.23（Standard-F1）僅為該協定下的相對順序。
- **ViT4TS 與 MP 的逐資料集（A3／NAB）對比**：沒有任何已讀來源提供；Orion 的 `matrixprofile` 管線是否有 A3/NAB 官方結果表，未取得（OrionBench Table 3 只給「勝過 ARIMA 的資料集數」：MP 為 7/14）。
- **arXiv 2509.21190（Time-RCD）**場域：v4 撤稿占位、v5 帶 ICML 2026 頁首，最終狀態未確認。
- **VETime 發布碼**：`ts2image_1d` 測試路徑看似每通道 1 列 tile（`h_size=1`），論文所述自適應摺疊是否在別處實作，**未追蹤**；不據此下結論。
- 官方 VLM4TS HEAD `8ab8c16` 與 all-pairs 實作：all-pairs 無公開碼；HEAD 為 [承接]。
- 先前 landscape 的「無人改 A3/A4/A5/A6/A9」仍為 provisional；本次兩次 alphaXiv `discover_papers`（2025-06 後）只回既有已知工作，未新增「修改 ViT4TS 記憶／比對／渲染」的論文。
- 本次 `[承接]` 條目的數字（PRISM 15 種 TS2I、SPIRAL 等）未在本 session 重算。
