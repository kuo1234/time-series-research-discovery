# S4_BLINDX｜視覺時序異常偵測盲測

## 摘要（執行摘要）
- 本盲測提出三條不同於 patch 罕見度／kNN／白化幾何的方向：CLIP 語義判讀、區間反事實影響、可逆事件與持續變點的分割推論。
- Pilot 使用 DEV-A、seed `20261207` 分層抽樣 30 個不同 group（UCR／MULTI／NONUCR 各 10），不含 DEV-B。
- CLIP pilot 覆蓋 8,981 個唯一視窗；首輪 64 次 forward 序列化失敗後重跑，ledger 累計 9,045 次，低於 15,000 配額。可逆邊界 pilot 沒有新增 vision forward。
- 【事實】兩個已執行 pilot 的 VUS-PR paired group-bootstrap CI 均低於四個既有基準；結果符合預登記停止規則。
- 【推論／建議】不把 CLIP prompt 或目前固定雙邊界分數投入主模型全量；H2 區間反事實影響尚未實作測試，不能由這兩個 pilot 判斷其成敗。DEV-A 是探索性篩選，不是獨立確認。

## 1. 問題重述與盲測約束

比較方法維持凍結的 ViT-B-16-plus-240，不改 backbone、不訓練大模型。輸入經全序列 detrend＋min-max，240 點視窗／stride 60 繪為 240×240 灰階折線圖。對照為 `/home/p76141495/core2612/S4_MAIN/lab_remote/code/e20_s*.csv` 中 RAW_k3、RAW_x30、PCW_k3、PCW_x30；主要排序採同一 mini-lab 的 TSB-AD VUS-PR（slidingWindow=100），另列 AUC-PR。統計單位為獨立 group，配對抽樣 10,000 次。

預登記與固定樣本列於 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/PREREGISTRATION.md`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/SAMPLE.csv`。操作性補充記於 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/PREREGISTRATION_AMENDMENT.md`。本地程式只作可重放交付；模型前向與資料評分在 `kuo` 的 `/home/p76141495/core2612/S4_BLINDX/` 執行。

## 2. 三個框架外假說

### H1｜由「相似不相似」改成「語義上像不像異常」：CLIP 文字錨定

**【假說】核心機制。** 每個視窗的整體圖像嵌入對比固定的正常／異常文字描述，分數是異常文字相似度減正常文字相似度。判斷單位是單視窗的跨模態語義分類，不用同序列中其他視窗做記憶庫。若重複事件仍描繪出局部突波、斷裂、異常振盪等視覺語義，它們不會因存在副本而被「正常化」。使用 object-agnostic 的一般描述而非資料集名稱／訊號來源，理論上可減少族群依賴；但純文字 CLIP 對圖表語義可能失準，不能預設有效。

**最接近先例（查證）。**
- Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*, CVPR 2023，使用 CLIP 的正常／異常語言狀態與 compositional prompt ensemble；論文也指出 naïve prompt 不夠好。這裡只移植「跨模態狀態判讀」問題，不宣稱重現 WinCLIP 的多尺度 patch 方法。 [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/html/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.html) · [arXiv:2303.14814](https://arxiv.org/abs/2303.14814)
- Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*, ICLR 2024，學習與物件類別無關的正常／異常文字提示，並以全域及局部目標適配 CLIP。它支持跨域語義錨定的研究動機；其提示是用輔助資料學到的，與本 pilot 的凍結手寫提示不同。 [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/d7b50b8ac2c781a12f26155f48310d8d-Abstract-Conference.html) · [arXiv:2310.18961](https://arxiv.org/abs/2310.18961)
- Chen, Zhang & Zhu, *TS-CLIP: Time Series Understanding by CLIP*, EMNLP 2025，研究時序與文字的語義對齊；它使用專門的時序 encoder／projector，並非把本問題的圖表直接餵進 frozen CLIP，但支持「時序理解可轉成語義對齊問題」的先例。 [ACL Anthology](https://aclanthology.org/2025.emnlp-main.231) · [DOI:10.18653/v1/2025.emnlp-main.231](https://doi.org/10.18653/v1/2025.emnlp-main.231)

**可否證預測。** 固定提示下，各 group 的分數應在重複異常仍有定位訊號；同時，UCR、MULTI、NONUCR 不應只靠某一族群的增益推高整體平均。若 text-logit 只反映圖形風格／振幅尺度，或只改善單一族群，則「語義超越參考記憶」被否證。

**0 新 encode 最小 pilot。** 直接讀既有 layer-12 token，使用凍結 visual projection 映射到 CLIP 文字空間；逐時間欄平均 patch-to-prompt 相似度，異常文字減正常文字後投回點分數。它不需 vision forward，但 patch token projection／平均只是 global CLS 的近似，因此只能先作篩選。此輪正式 pilot 改用真正的 CLIP global image embedding，需每張圖一次 forward。

### H2｜由「該視窗罕不罕見」改成「哪個時間區間造成模型判斷」：反事實遮除影響

**【假說】核心機制。** 對每張圖中的時間欄做局部反事實替換（例如以相鄰欄插值替代原 patch token），觀察異常文字 margin 或全域視覺表徵改變多少；再把造成「異常判斷」的局部影響映回時間點。分數來自模型輸出對局部干預的因果敏感度，而不是被干預 patch 跟記憶庫有多遠。重複異常可逐次被定位，因每次獨立測「拿掉這段是否改變判斷」；跨族群的可能優勢是影響值在各視窗內計算，不依賴哪種序列會產生特定 kNN 距離分布。風險是 CLIP 判斷本身若不懂時間圖，干預影響也沒有異常意義。

**最接近先例（查證）。**
- Fong & Vedaldi, *Interpretable Explanations of Black Boxes by Meaningful Perturbation*, ICCV 2017，藉由可解釋遮除輸入觀察分類輸出變化，提供反事實影響量測的通用先例；原工作是解釋分類器，不是 TSAD。 [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2017/html/Fong_Interpretable_Explanations_of_ICCV_2017_paper.html) · [DOI:10.1109/ICCV.2017.371](https://doi.org/10.1109/ICCV.2017.371)
- Sulem et al., *Diverse Counterfactual Explanations for Anomaly Detection in Time Series*, arXiv:2203.11103，研究如何改動時序輸入使既有偵測器不再判異常，說明反事實可操作於時序異常問題；該工作主要是解釋，不等同於以局部因果影響作新偵測分數。 [arXiv:2203.11103](https://arxiv.org/abs/2203.11103)
- Hou et al., *VisualAD: Language-Free Zero-Shot Anomaly Detection via Vision Transformer*, CVPR 2026，以凍結 ViT 加入 normal/anomaly tokens 並以跨注意力讀取局部視覺證據。它支持 ViT 內部訊息路由可當異常證據，但方法有可學習 token／模組；本方向改問「干預哪些時間 patch 會改變判斷」。 [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VisualAD_Language-Free_Zero-Shot_Anomaly_Detection_via_Vision_Transformer_CVPR_2026_paper.html)

**可否證預測。** 已標註異常涵蓋的時間欄，其反事實影響應高於同窗其他欄；且對多次相同事件，效果不會隨重複次數明顯衰減。若局部替換對整體提示分數的影響與正常區同分布，或只反映折線密度／端點位置，即否證。

**0 新 encode 最小 pilot。** 在既有 layer-12 cache 上，以固定 visual projection 將 15×15 patch token 聚合為近似 global embedding；逐時間欄把 15 個 token 換成左右鄰欄插值，計算干預前後的異常－正常文字 margin 差，對應到該欄時間。沒有新 image forward；若訊號成立，再以少量真實 pixel mask／重繪＋ViT forward 驗證近似誤差。此 pilot 不可把 token 替換結果冒稱為真正重跑 ViT 的因果效果。

### H3｜由「稀有視窗」改成「短暫可逆事件 vs 持續 regime shift」：分割後驗

**【假說】核心機制。** 在序列層級分割背景 regime、短暫 collective anomaly 與持續變點。短暫事件需要兩個邊界：事件區間與前、後背景分布都不同，而前後又回到相近狀態；持續改變則應切成新 regime，而不是把其後所有點都判成異常。方法可以用圖像 patch-column 統計或原訊號分布作 segment emission，semi-Markov/Bayesian duration prior 推出事件區間後驗。重複發生的短暫事件每次都可形成獨立、可逆的 excursion，不必對同序列副本做近鄰比對。族群差異可由每序列局部背景 regime／duration 自適應吸收；但若「重複」代表業務上正常的排程事件，仍須情境先驗才能避免誤報。

**最接近先例（查證）。**
- Chen & Wu, *Bayesian online collective anomaly and change point detection in fine-grained time series*, arXiv:2508.06385（2025），聯合推論 collective anomaly 與 change point；其模型以短暫異常的開始／結束兩次變化，和持續變點區別。 [arXiv:2508.06385](https://arxiv.org/abs/2508.06385)
- Krönert, Hattab & Celisse, *Breakpoint based online anomaly detection*, arXiv:2402.03565（2024），先分割 piecewise-stationary 背景，再對各 regime 中觀測做異常判定。 [arXiv:2402.03565](https://arxiv.org/abs/2402.03565)
- Truong, Oudre & Vayatis, *Selective review of offline change point detection methods*, Signal Processing 167 (2020), 107299，整理以 cost、搜尋法與變點數約束建構分割的標準做法。 [DOI:10.1016/j.sigpro.2019.107299](https://doi.org/10.1016/j.sigpro.2019.107299)
- Fisch, Eckley & Fearnhead, *A linear time method for the detection of collective and point anomalies*（CAPA）, Statistical Analysis and Data Mining 15(4), 494–508 (2022)，以 penalized segment cost 找 collective anomalies 並和 point anomalies 區分；本假說另強調「前後背景回復相似」來區分短暫可逆事件與永久 regime shift。 [DOI:10.1002/sam.11586](https://doi.org/10.1002/sam.11586)

**可否證預測。** 在等長、同幅度的可逆 excursion 與持續均值／方差切換中，事件後驗應偏向前者，且對每次重複 excursion 產生相近檢出；持續 shift 不應在長期新 regime 中一直累積異常分數。若只因變化幅度大就把兩類都打高，或結果需依族群手工選不同 duration／penalty，假說不成立。

**0 新 encode 最小 pilot。** 用 `lab.own(x)` 序列跑固定多尺度左右區間分數：中心區間相對左、右兩側皆改變、且左／右相似時給高分；沒有模型前向、沒有訓練。此輪 Pilot B 是這個可逆雙邊界假說的低成本 screen，不等同完整 BOCD-AR 或 semi-Markov 後驗。

## 3. 預登記 pilot 設計

**【事實】** 預登記先於分數計算寫入 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/PREREGISTRATION.md`。樣本固定於 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/SAMPLE.csv`：seed `20261207`、UCR／MULTI／NONUCR 各 10 條，共 30 個不重複 group。DEV-A；沒有讀 DEV-B 標籤。CLIP pilot 固定 8 條 prompt，每張 240×240 圖一次 global embedding；唯一視窗數為 8,981。Pilot B 固定尺度 L={8,16,32,64}，不用 token，無新 encode。兩者不調參、不依結果改 prompt。

**【事實】** 基準取自同目錄 `e20_s*.csv`，四臂為 RAW_k3、RAW_x30、PCW_k3、PCW_x30。新方法與舊法用一致的逐序列 VUS-PR/AUC-PR。每個比較 bootstrap 以 group 為單位重抽 30 組、10,000 次、seed `20261208`，報 paired VUS 差與 percentile 95% CI，並列 UCR／MULTI／NONUCR 分層差。

## 4. Pilot 結果

### 4.1 計算與重現性

- **【事實】** 執行 device：CPU。實際 vision forwards：9,045／15,000；其中 8,981 個唯一視窗加上第一次失敗後重跑的 64 張。遠端 ledger（agent=`S4_BLINDX`）共 160 筆：156 `ok`、1 首次 `failed`、1 `failed_after_forward_accounted`、2 筆已標為 superseded 的重複修正紀錄；所有紀錄的 `n_forward` 合計 9,045。ledger `gpu_seconds` 欄位合計 5,070.113 秒（本次 device 為 CPU，故此數字僅照錄欄位，不稱為 GPU 時間或端到端 wall time）。
- **【事實】** 遠端套件版本：torch 2.13.0、open_clip_torch 3.2.0、numpy 1.26.4、pandas 2.3.3、scipy 1.16.3、scikit-learn 1.7.2。權重 `vit_b_16_plus_240-laion400m_e31-8fb26589.pt` SHA-256：`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。
- **【事實】** SHA-256：原預登記 `d026da76d7c49066913f6c5ee42c586132299bc3e30af08c2170ec37029d1eaa`；操作補充 `141480d3c62ddb266eb5fdc41be855da7ac8da44f3f5392c7befb2ac630b12ef`；樣本 `c0624865dbb95a25c5c6f4101ff4a644803fde0012608c93591a59df96658d00`；抽樣程式 `8cd49e04a76f63319d69caaf2db5e0483dabe06de3c07c8e2321bf452a8585bd`；pilot 程式 `a1e3ec158f31cb465cb3917ff9f8871261bc2bd65ba57711acfb811c3579a0aa`；逐序列結果 `d6e2a67c0d04534c0e9ac94ae356c83ed66cd54cadc10a4cfe9fa33080b2c07a`；bootstrap `ebece11ffba1d3f5724fb0b5654df4413c615b1d2915ef561d34677bd63a20fc`。
- **【事實】** 詳細逐序列結果 `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/pilot_per_series.csv`；paired bootstrap `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/paired_bootstrap.csv`；逐點 pilot 分數只留遠端 `/home/p76141495/core2612/S4_BLINDX/point_scores/`。

### 4.2 VUS-PR paired bootstrap

| Pilot | 對照 | Pilot 平均 | 對照平均 | paired Δ VUS | 95% group-bootstrap CI | UCR Δ | MULTI Δ | NONUCR Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP_TEXT | RAW_k3 | 0.2545 | 0.6175 | -0.3630 | [-0.4929, -0.2370] | -0.1580 | -0.5633 | -0.3677 |
| CLIP_TEXT | RAW_x30 | 0.2545 | 0.5943 | -0.3398 | [-0.4823, -0.1980] | -0.0432 | -0.6051 | -0.3711 |
| CLIP_TEXT | PCW_k3 | 0.2545 | 0.6989 | -0.4444 | [-0.5742, -0.3097] | -0.3866 | -0.4836 | -0.4632 |
| CLIP_TEXT | PCW_x30 | 0.2545 | 0.7050 | -0.4505 | [-0.5823, -0.3137] | -0.2750 | -0.5799 | -0.4965 |
| REVERSIBLE | RAW_k3 | 0.4401 | 0.6175 | -0.1774 | [-0.2747, -0.0844] | -0.2797 | -0.1139 | -0.1386 |
| REVERSIBLE | RAW_x30 | 0.4401 | 0.5943 | -0.1542 | [-0.2378, -0.0766] | -0.1648 | -0.1557 | -0.1420 |
| REVERSIBLE | PCW_k3 | 0.4401 | 0.6989 | -0.2588 | [-0.3862, -0.1266] | -0.5082 | -0.0342 | -0.2340 |
| REVERSIBLE | PCW_x30 | 0.4401 | 0.7050 | -0.2648 | [-0.3765, -0.1568] | -0.3966 | -0.1305 | -0.2674 |

以上平均以 30 個不同 group 等權計算；bootstrap 為 10,000 次配對 group 重抽、seed `20261208`。獨立重算 per-series 差值與 bootstrap 後，八組 CI 與交付 CSV 一致（浮點差小於 `1e-15`）。

### 4.3 AUC-PR 補充（30 組等權平均，非主要排序指標）

| 方法 | CLIP_TEXT | REVERSIBLE | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 |
|---|---:|---:|---:|---:|---:|---:|
| 平均 AUC-PR | 0.1773 | 0.3260 | 0.5326 | 0.5086 | 0.6040 | 0.5894 |

**【推論】** CLIP_TEXT 對四個基準的平均 paired Δ VUS 均為負，且四個 95% CI 全低於零；UCR、MULTI、NONUCR 各層對四個基準的差值也都為負。符合預登記的 Pilot A 停止條件。REVERSIBLE 對四個基準的平均 paired Δ VUS 及 CI 同樣全部為負；UCR 對四個基準皆低於補充預先固定的 `-0.05` 分層門檻，符合 Pilot B 停止條件。這表示目前兩個具體 pilot 分數不值得全量投入，不等同否定所有語義方法或完整分割後驗。

## 5. 投入建議

**【推論／建議】暫不投入這兩個 pilot 分數的主模型全量整合，也不因本次結果追加相同方法的調參。** CLIP_TEXT 和 REVERSIBLE 都在所有基準比較中落後（group-bootstrap 95% CI 均低於零），且跨層表現未出現可支持繼續全量的正向訊號；因此符合預登記停止邏輯。H1 的固定提示路線與 H3 的固定雙邊界分數先停止。H2 的區間反事實影響只完成假說與 0 新 encode 設計，沒有產生實測結果；若日後仍研究，應另立先驗方案並以獨立確認資料測試，不得把本次 pilot 當作其證據。DEV-A 小樣本的負結果也不證明所有更完整的 CLIP、因果干預或 semi-Markov 方法無效。

## 6. 交付檔案

- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/PREREGISTRATION.md`：先驗固定方法、樣本、指標、CI 與停止規則。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/PREREGISTRATION_AMENDMENT.md`：無指標可見的操作性偏差補充。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/SAMPLE.csv`：隨機分層抽樣名單與視窗數。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/select_sample.py`：依固定 seed 重建不讀標籤的樣本抽取。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/s4_blindx_pilot.py`：遠端可重放的兩個 pilot、ledger 與 group bootstrap。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/lab.py`：從唯讀 mini-lab 複製，ledger agent 名稱改為 S4_BLINDX。
- `/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/pilot_per_series.csv`、`/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDX/paired_bootstrap.csv`：已由遠端帶回，分別保存逐序列指標與 paired group-bootstrap 結果。
