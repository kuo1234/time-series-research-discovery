# R6｜PR #104：S5-P5 執行前獨立審查

> 來源：Owner 以網頁版 GPT 對 P5 草稿 v0（commit `fb54bc3`）所做的逐檔獨立審查，2026-12-09 以檔案轉交主模型（`PR104_R6_P5_independent_review_zh_TW.md`）。原文未改。先前貼入對話、在 §6.4 中斷的版本已由本檔取代；更早的暫行審查見 `S5_REVIEW_R6_provisional.md`。

- 審查版本：[fb54bc3](https://github.com/kuo1234/time-series-research-discovery/tree/fb54bc3/research/core_synthesis_2026_12_02)
- 審查對象：`stage5/PREREG_S5_P5.md` 草稿 v0（尚未執行）
- 判決：**REVISE BEFORE RUN（修正後執行）**
- 所有相對路徑均以 `research/core_synthesis_2026_12_02/` 為根。事實指已核對檔案或重算結果，推論指審查者判斷／修正建議。建議中的界值不是作者已採用的規則。
- 本次僅唯讀 GitHub、靜態程式審查及既有歷史 CSV 重算；未修改 GitHub、未發布 review、未 merge、未執行 P5、未存取新外部標籤。原始大型分數、checkpoint、執行環境未取得，不能宣稱從訊號端重現或逐檔重驗 P4 收據。E22B 重算為點估；其 CI 核對既有報告。P4 主 CI 另以獨立 PRNG 重抽樣交叉檢查，非逐位重現原 RNG。

## 0. 總結

P5 的研究動機成立為工作假說，並非已證明機制。取消 P4 硬路由、回到舊轉換、固定三 seed、明示全部 DEV/INCART/MCM 已曝光、限定新外部確認，均值得保留。不可直接開始 v0：

1. §4 將 RR−old 稱為 H5 直接檢驗，但同時新增特徵、容量、剖面專家，無法識別 gate 或可信度增量。
2. §3 距離定義可算，但 log 零值、有限性、合法參考不足、抽樣上限、RI top-5% 等契約不完整；q1/q3 是距離群集代理，非污染率。
3. §7 MP4 重複 E22 toy 的混淆：1×/5× 同時改異常負荷、全序列前處理、PCW、token context 和指標難度。需增加固定 query 的等量參考介入。
4. §8 只對 PCW_x30 主要確認、且逐資料集只拒絕 CI 上界低於零，不能保證 RR 的外部增量或防止一域重大但不顯著的退步。
5. E1 資料資格和選樣規則需與 P5 模型結果隔離；G2 的 INCART 排序有效集合不是 75 筆/32 病人，MP4 名冊也不是 20 個獨立 UCR 來源組。

最有價值的方向：固定 query、幾何及 reference 數量，比較相似異常副本與等量不相似污染，並追蹤近鄰身分；同架構 RR shuffle 判定正確配對資訊是否有效；新外部確認判定轉移。時間去重的近鄰證據是有希望的低成本免訓練診斷。不要將所有新模型塞入最後一輪。

## 1. P4 背景重算與 R5 回應

### 1.1 【輕】【事實】保留 P4 HARMFUL

按共同有效記錄→病人內平均→病人等權重算 INCART-S（34 筆、15 病人）：

|方法|VUS-PR|
|---|---:|
|EGR-v2|.704435849|
|RAW_x30|.685023646|
|PCW_x30|.628412451|
|RAW_k3|.611899372|
|FUSE|.558671773|
|R4|.520033199|
|FIXED|.453234075|
|PCW_k3|.412211254|

R4−PCW_x30 = −.10837925254325319，原表 −.10837925254325317；原 95% CI [−.2011484266,−.0124773460]。重算 LOPO [−.136979933,−.088190579]，5 病人正、10 負。另使用 Mulberry32（原 seed 202712080402 mod 2^32）獨立 10,000 次 patient bootstrap，95% percentile CI [−.201521174,−.010187414]，同樣 HARMFUL。未聲稱重現 NumPy RNG。

來源：`stage5/agents/S5_P4/external/evaluation_once_2026-12-09/per_record_metrics.csv` (`cohort,patient_id,R4_VUS_PR,PCW_x30_VUS_PR` 及各方法欄)、`incart_s_per_patient.csv`、`contrasts.csv`；`stage5/agents/S5_P4/S5_P4_REPORT.md:85–110`。

### 1.2 【中】【事實】P4 路由失敗可核對；【推論】H5 不能直接由此證明

34 筆中 23 筆選 PCW_k3，11 筆選 EGR-v2；23 筆中 18 筆 EGR-v2 較佳。這 23 筆的**記錄等權** PCW_k3=.389203、EGR-v2=.670260；所有 R4 分數皆與所選 expert 相符。R4−EGR-v2 病人等權 −.184403。PCW_k3 在條件 ECG cohort 弱，不能直接辨識原因；領域捷徑、幾何、標籤、視窗解析度皆可能。EGR-v2−RAW_x30 在 INCART-S 僅 +.019412；MCM 反為 −.026816，應保留強簡單對照。

來源：上述逐記錄 CSV (`r4_choice` 及各方法 VUS 欄)、`r4_choices.csv`；`stage5/STAGE5_LOG.md:50–56`；`stage5/agents/S5_P4/S5_P4_REPORT.md:101–136`。

### 1.3 【輕】【事實】R5 已有重要修正，但不要過度外推

P4 A1 nested−original +.0008 [−.0072,+.0084]（全體），UCR +.0205 [−.0013,+.0556]；本次全體差小並不否定原資訊依賴。舊轉換 EGR−保真 +.0307 [.0166,.0451]、R4 +.0267 [.0119,.0414]；回到舊轉換合理，不能宣稱所有資料皆受益。P5 所引 A1-1(b) 舊轉換應為 (a)，(b) 是種子變異。P4 A1 的共同集合、排序限定、receipt 與 converter 修正均有報告，不將舊 R5 缺失一律套用新版本。另 `STAGE5_LOG.md:21–22` 仍留有過強「只換參考」「介入證據」舊敘述，宜加更正指向 E22B，而不是刪除原時間序紀錄。

來源：`stage5/agents/S5_P4/S5_P4_REPORT.md:14–53,63–99`；`stage5/PREREG_S5_P4.md:42–64`；`stage5/PREREG_S5_P5.md:28,52`；`stage5/R5_RESPONSE.md:36–57,87–124`；`stage5/STAGE5_LOG.md:43–56`。

## 2. H5 證據鏈與操作化

### 2.1 【中】【事實】E22B 修補 whitening 混淆，但未識別副本因果

從 `stage4/agents/S4_MAIN/e22b_out/e22_per_series_12_arm_rows.csv` (`status=ok,stratum=MULTI,split,group,event_len_median` 及 12 臂 `*|VUS_PR`) 先組內平均，再重算 Spearman(event_len_median,x30−k3)：

|Split（組數）|幾何|SELF|PREF|PREF−SELF|
|---|---|---:|---:|---:|
|A (185)|RAW|.211419181|−.208225735|−.419644917|
|A (185)|PCWs|.517031702|−.432838767|−.949870470|
|A (185)|PCWp|.203337976|−.511942376|−.715280352|
|B (136)|RAW|.313232090|−.309028836|−.622260926|
|B (136)|PCWs|.445192046|−.306383176|−.751575223|
|B (136)|PCWp|.260362528|−.382161785|−.642524313|

六格差值與報告四捨五入一致，已提交 CI 均低於 0。E22B 已固定幾何/白化統計來源，方向更強；仍改變 reference 數、時間位置與正常模式覆蓋；短前綴 c 中位 5，x30 只取約 2 個，不能稱純近鄰數或副本身分介入。E22 P1/P3 反向結果與排序 NEGATIVE 保留。

S4_ROBUST MULTI k3 Σ trimming 主效應 −.098 [−.123,−.073]、reference trimming +.116 [.084,.149]；只清參考 +.082，q20 最佳為事後選擇且 UCR −.158。證據支持指定 reference 介入優於指定 Σ trimming，不排除 Σ 污染。S4_WHY MULTI 內事件長度對 PCW x30−k3 rho=.539，但事件數 rho=.057；較強的是長度，不是已證明同形態異常重複。E20 只識別近鄰數×統計量×幾何。

來源：`stage4/agents/S4_MAIN/E22B_REPORT.md:16–55`；`stage4/STAGE4_REPORT.md:158–173,246–256`；`stage4/agents/S4_ROBUST/S4_ROBUST_REPORT.md:94–113`；`stage4/agents/S4_WHY/S4_WHY_REPORT.md:72–82`。

### 2.2 【中】【推論】分成 H5a/b/c

H5a：相似異常 reference 可降低固定 query 的 novelty；H5b：無標籤代理能預測這類失效；H5c：學習這些代理能在未見來源改善異常讀出。三者可獨立成功或失敗。現有證據與 H5a 相容，不足以建立 H5b/c。`PREREG_S5_P5.md:15–24` 宜改稱「與機制相容」，避免 P4 路由負結果等同副本證據。

### 2.3 【輕】【事實】距離剖面可以在現有程式計算

每個 query patch 對 reference window r 的 d_r = .5(1−max_j cos(z_q,z_{r,j}))，L2 normalize 後在每個參考窗 225 patch 取最佳相似。它不是所有 patch 的距離分布。E21-A1 實際沿用 `dist_stats`，已有 masked sort [b,N,m]，可一次計算 7 項，而非每個統計量重新 GPU 距離計算。已有 grid 只存 5 個統計量，不能僅靠舊 grid 恢復完整 profile；如 token cache 齊全無需新 encode，但有距離重算與排序成本。

來源：`stage4/agents/S4_MAIN/lab.py:105–125,151–170`；`stage4/agents/S4_MAIN/e20_equal_count.py:46–79`；`stage4/agents/S4_MAIN/e21a_router.py:131–148`。

### 2.4 【嚴重】【事實】數值與 reference 契約未固定

`PREREG_S5_P5.md:33–49` 的所有參考窗需明確限定 E21 R=400 均勻抽樣。相似度可能因浮點誤差 >1，d 可略負或為零；log 會無限/NaN。舊 `dist_stats` 把 c clamp 至 1，c=0 的 order 可為 inf；`lab.readout` 對 inf 填零不能作 RR 缺失契約。需凍結：RAW/PCW geometry 及 shrinkage、crop、R/round/unique、起點距離 ≥240、float32 計算與 cache 精度、epsilon/clamp（例如 d=max(1e−6,clip(d,0,1)) 只用於 log，原基準距離另保留）、通常 median（偶數平均中兩項）、c=0 無法計分或明確 mask/stitch、c=1/2 structural flag、top-5% 取 ceil、ties stable、有效 patch 範圍、標準化加權與零變異處理。例示 epsilon 需由作者定稿。先測合成數值 fixture 及與既有 k3/x30 parity；正式比較保持既有 baseline 契約，不可無聲變更。

來源：`lab.py:122–125,151–170`；`e20_equal_count.py:60–78`；`e21a_router.py:36,131–148`（皆位於 `stage4/agents/S4_MAIN/`）。

### 2.5 【嚴重】【推論】q1/q3 並非污染率，RI 可能漏掉最嚴重遮蔽

q3 = log(median(d)/d_(min(3,c)))。構造 c=20：近距 .01、遠距 .5。相似參考 0–2 個時 q3=0；3–9 個時 log(50)=3.912；10 個時 log(25.5)=3.239；≥11 個時 q3=0，k3 仍極低。同樣的剖面可能由正常週期形成。c=2、3、4 時 q3 可能負。故 q3 不是污染量、非單調，RI 也不是可靠性保證。RI 只取 s30 最高 5% patch，x30 也被遮蔽時可能漏掉目標；重疊窗與 patch 使局部事件反覆加權。建議稱「reference support/reliability proxy」，在曝光 DEV 上另外核對真實近鄰異常身分、事件長度與負荷，標籤僅診斷不作推論輸入。

來源：`stage5/PREREG_S5_P5.md:37–49`。

### 2.6 【中】【推論】更直接的低成本方向：時間去重與移除敏感度

`overlap_excl` 排除 query 與 reference 重疊，不排除 reference 彼此重疊。同一長事件可提供許多近鄰。排序保留 reference index，greedy 選最小距離，選中後排除與其重疊的窗，取互不重疊的第三近鄰（不足 3 要報 coverage，不能無聲混合不同 k）。對照原 k3、x30 及等量隨機刪除/時間匹配 sham。另一診斷是移除主要支持時間區塊後的 k3 距離增幅，或區塊權重有效支持數 1/sum(p_b²)。它們測冗餘／脆弱性，不證明正常性；長異常跨區塊或反覆異常仍會遮蔽，罕見正常也可能受傷。建議預列為診斷或免訓練次要臂，非事後追加主候選。

來源：`stage4/agents/S4_MAIN/lab.py:167–170`；`stage4/agents/S4_MAIN/e20_equal_count.py:60–78`。

## 3. 模型與消融

### 3.1 【嚴重】【事實】RR−old 不是 H5 的直接檢驗

P2 gate 是 Linear(180,64)→GELU→Linear(64,5)。P5 增加 29 局部+4 全域輸入、1 gate 輸出和 29→64→1 新專家；若隱層不變，新增 2112+65+1985=4162 個參數。新專家可自行學習非線性距離 score，而非單純改其他專家權重。P2 gate 實際輸入是 `encode_features(token)` 的 128 維 hidden，而非 transformer 層輸出的 x；P5「M3 hidden」需明確沿用或另列架構改動。四固定專家 rank logit 與新增 logit 尺度不同，gate weight 不等於貢獻。

來源：`stage5/agents/S5_P2/s5_p2.py:151–222`；`stage5/PREREG_S5_P5.md:51–55`。

### 3.2 【嚴重】【推論】最小匹配對照

|臂|剖面 gate|第六專家|目的|
|---|---|---|---|
|EGR-old|無|無|歷史架構|
|RR-gate-only|有|無|僅調度固定 expert 的效用|
|RR-shuffle|打亂|有|同容量、同分布、錯配局部資訊|
|RR|有|有|完整方法|

RR−shuffle 檢驗正確配對局部資訊增量。建議同序列內用固定 seed 的 window-block permutation（29 維一起搬，保留 15 欄結構、避免破壞維間相關；明定 log c 是否保留與原 query 對應）；訓練與評估均使用固定打亂規則，不僅推論臨時打亂。若 4 個全域特徵保持不變，明確只檢驗局部 RR 而非全部新增資訊；全域效用另需匹配遮蔽或來源內控制。gate-only vs old 仍多參數，可加同維 masked/shuffle gate 匹配。最少做 full RR-shuffle；如主張 gate 機制再做 gate-only。APP 同監督與 seed、固定 RAW/PCW、FUSE2 保留；注意 P4 FUSE 是 EGR-v2+PCW_k3，P5 FUSE2 是 RAW_x30+PCW_x30，不能直接比較名稱。

來源：`stage5/PREREG_S5_P5.md:51–66,126`；`stage5/PREREG_S5_P4.md:58–59`。

### 3.3 【中】【推論】soft gate 不能保證避免誤送

P2 外觀權重 UCR .57/MULTI .74、UCR PCW_k3 僅 .08。序列 context RI/FL/log T 仍可辨識 domain 並集中權重。報各 expert 分數、gate 集中度、加權 logit 貢獻、固定 context/experts 下的 RR 介入、來源內效應。高 entropy 不是成功；固定融合與簡單無參數可靠度規則也值得對照。

來源：`stage5/STAGE5_LOG.md:14–18`；`stage5/PREREG_S5_P5.md:46–55`。

### 3.4 【輕】【事實】舊轉換、loss 與三 seed 可沿用

OldTransformStore y-max→欄內跨窗 rank（average ties，(rank+.5)/n）→logit→每欄 16 點重複。P4 目標 16 點平均標籤，16 點平均 logit soft-BCE，pos_weight 訓練組統計、overlap 平均 sigmoid。P5 使用欄 logit 可一致重現；凍結三 seed 先點分數平均再計 metric，非平均 VUS。固定同 arm 取樣、epoch、初始化規則、checkpoint、失敗與重跑。profile expert 的 logit 無界，報尺度但不要以此臨時調參。

來源：`stage5/agents/S5_P4/s5_p4_a1_dev.py:517–623`；`stage5/agents/S5_P4/s5_p4.py:668–739`；`stage5/agents/S5_P2/s5_p2.py:117–134`；`stage5/PREREG_S5_P4.md:47–49`；`stage5/PREREG_S5_P5.md:30,52`。

## 4. 開發評估與選擇

### 4.1 【輕】【事實】曝光揭露與 G1/G2 選擇順序已有實質進步

P5 全 DEV/INCART/MCM 已曝光，MP 不作閘門、三種 seed、RR 優先後 old 再 STOP 均明訂；保留。單階段不需為已移除 router 再做 nested stacking，但標準化/pos_weight/context fit 僅訓練折，外折不能反覆作超參數調整後再稱獨立估計。P5 比較梯稱同成本不精確：需報實際距離重算、GPU/CPU、memory 與參數成本。

來源：`stage5/PREREG_S5_P5.md:5–13,30,57–97`。

### 4.2 【中】【事實】G2 的有效集合

P4 逐記錄 CSV 重算：INCART 75/32 是準備 roster，VUS 共同有效 56 筆/27 人（19 無正）；MCM 55/9 可計分，49/8 排序有效（6 無正），原始 60/9 另有 5 label-free 排除。全 INCART 有效病人等權：EGR-v2 .647775、RAW_x30 .591212、PCW_x30 .560067、R4 .487029、PCW_k3 .433200。G2 寫清楚有效樣本、共同集合、裁切及 metric，不能把準備人數當統計 n。全 INCART 守衛可能掩蓋原 INCART-S 失敗：建議額外固定 S cohort 的點估傷害守衛（具體 δ 事前決定）；RAW_x30 報告／守衛。G2 是已知失敗回歸測試，不是確認。

來源：`stage5/PREREG_S5_P5.md:73–86`；`stage5/agents/S5_P4/S5_P4_REPORT.md:92–136`；上述 `per_record_metrics.csv` (`label_defined,exclusion_reason,patient_id,domain`)。

### 4.3 【中】【推論】G1 雙守衛不是 .03 非劣性

點估≥−.03、95% CI 下界>−.10 可作開發篩選，但 CI [−.09,+.05] 且點估−.02 仍通過，不能宣稱 .03 非劣性。若正式 NI，預定單側下界>−δ。RR−old 在 D-A 和 INCART 點估≥0 的選擇，可能讓極小增量優先複雜模型；建議固定最小實質 RR 增量（例如 .01 作討論起點，作者在結果前決定），或近零選 old。明訂所有候選、對照不參與選擇、tie、seed 缺失、NaN、錯誤修復和停止。報尾端損失及最差組。MP3 同時被選擇條件使用，不是獨立機制證據。

來源：`stage5/PREREG_S5_P5.md:76–91`；`stage5/R5_RESPONSE.md:32–34`。

## 5. 外部確認

### 5.1 【中】【事實＋推論】INCART/MCM 訓練合理，但名冊須一致

INCART 75 包括 19 無正例，MCM 49 排除 6 個可計分無正例。VUS 不可定義不等於不適合訓練；可採 55 MCM 加全部 75 INCART，或事前說明排除理由。保留 group namespace；名義組等權 391+32+8=431 時 DEV 約90.7%、INCART7.4%、MCM1.9%。`p4_refs` 組內 pool 全視窗，`p4_pos_weight` 組內先序列等權，長度不等時兩者分布不完全相同，固定並報實際權重。重訓是新權重，不是已過 G1/G2 的同一 checkpoint；凍結配方，不用新外部結果重訓。加入 INCART/MCM 的效應只有配對不加入臂才能辨識，不必因此增加選擇候選。

來源：`stage5/PREREG_S5_P5.md:100`；`stage5/agents/S5_P4/S5_P4_REPORT.md:92–99`；`stage5/agents/S5_P4/s5_p4.py:668–689,697–733`。

### 5.2 【嚴重】【推論】E1 資料選擇應先於模型結果或由獨立規則決定

標籤盲不等於選樣獨立：原始訊號、模型分數、gate、領域描述均可導致適應。立即凍結 S5_DATA 資格、候選帳本、排除理由、資料血緣、group/病人/device、標註語義、長度/取樣率/crop、資格不可被候選分數左右、最低樣本精度與選取規則；理想於 P5 開發結果前提交 E1，或獨立 custodian 按事前規則選取。European ST-T 若來源互斥，可測 ECG 跨資料庫轉移；因最終有 INCART/DEV ECG 訓練，非未見領域。若欲主張跨領域，需 ECG 之外新來源，實質不同的異常型態；少數 dataset 只能外推至指定資料集合，不能證明未知領域母體平均。

來源：`stage5/PREREG_S5_P5.md:13,99–110,123`；`stage5/PREREG_S5_P4.md:28,56`。

### 5.3 【嚴重】【事實＋推論】多資料集安全守衛與判決不完整

§8 SUPPORTED 要求宏平均 CI 下界>0、點估≥.03、無任何 dataset CI 上界<0。最後一條只排除顯著傷害，不排除大幅不確定的傷害。反例：A +.40 CI[+.38,+.42]、B −.15 CI[−.31,+.01]，獨立近似常態時宏平均 +.125、近似95% CI[+.044,+.206]，B 上界>0，故可能 SUPPORTED。加入逐 dataset 點估及下界守衛，事前定 δ；如宣稱 NI 採預先指定單側下界。每 dataset 先單位等權再 dataset 等權；各 dataset 各自重抽單位後宏平均，報單域 CI、共同有效集合、失敗與 LOOU。CI 端點等於零如何歸類也需固定；若 pooled 正但 domain guard 失敗，另列如 `POSITIVE_WITH_DOMAIN_GUARD_FAIL`，不可稱 POSITIVE_SMALL 掩蓋原因。聚合結果不當作跨域隨機樣本推論。

來源：`stage5/PREREG_S5_P5.md:101–108`。

### 5.4 【嚴重】【事實＋推論】分開方法成功、RR 增量與機制成功

外部 primary X−PCW_x30 支持的是 pipeline。RR−old 目前次要，故 RR=.67、old=.75、anchor=.60 仍可能 SUPPORTED。分開 `METHOD_SUPPORTED`（anchor + 實質門檻 + 各域 guard）、`RR_INCREMENT_SUPPORTED`（若選 RR，對 matched control 預定增量與 CI）、`MECHANISM_SUPPORTED`（MP4a 預定對比）。若選 old，RR 增量為未確認，不能稱 H5 成功。另報 RAW_x30、FUSE2、APP、FIXED、PCW_k3 等；若要主張優於強簡單基準，需事前指定相應主要／階層檢驗，不能以事後最大值當 confirmatory anchor。多個獨立成功主張需安排多重推論；若整體成功要求所有條件同時通過，交集-聯集邏輯不同。

來源：`stage5/PREREG_S5_P5.md:84–85,101–109`。

### 5.5 【中】【事實＋推論】P4 A1 receipt 值得沿用但需泛化 schema

P4 A1 固定 75×8 INCART、55×8 MCM、converter parity、逐檔 SHA、roster、先 push receipt 再解封；報告記載完成，標籤前失敗及環境修復有紀錄。P5 新 dataset 不能照抄固定名冊。固定 exact dataset×record×method、單位、每 seed checkpoint、ensemble score、hash、長度、finite、coverage、metric 版本及 converter parity；由 custodian 在解封與評估前重驗，缺分 fail-closed。外部 VUS lab sw=100 在不同取樣率資料的實際容忍時間不同；E1 要固定裁切/重採樣或承認同點數而非同物理時間契約，AP 作次要；無正/負共同排除並計數，不能宣稱測到正常記錄誤報。沒有合法校準就只報排序。未實際重驗 P4 大型 score 或 checkpoint。

來源：`stage5/PREREG_S5_P4.md:51–64`；`stage5/agents/S5_P4/S5_P4_REPORT.md:63–99`；`stage5/PREREG_S5_P5.md:109–110`；`stage4/agents/S4_MAIN/lab.py:214–220`。

## 6. MP1–MP4

### 6.1 【中】【事實＋推論】MP1–MP3 無法排除領域捷徑

MP1 group Spearman(RI_PCW,RR−old)>0：來源/長度/負荷混淆；補來源內/stratum 內與共變項描述，預先指定組級估計和 CI。MP2 k3 權重與 RI 負相關：權重不是 logit 貢獻，需固定 query/context/experts 的 RR 介入；正常重複反例。MP3 INCART RR−old>0 同時參與 §6 選擇，屬開發重演，不是獨立機制證據。MP1–4 不作閘門並完整報負結果值得保留。

來源：`stage5/PREREG_S5_P5.md:84–97`。

### 6.2 【嚴重】【事實】MP4 1×/5× 重複舊 toy 混淆

注入次數、異常點數、全序列 detrend/minmax、PCW、ViT context、reference 組成、VUS 難度共同變動。一個事件也可形成 >3 重疊 reference 窗，5 次不等於五份獨立支持。新版 Stage 4 §8.9 已認列同類限制。保留端到端 MP4b，但不可單獨稱機制隔離。

來源：`stage5/PREREG_S5_P5.md:92–97`；`stage4/STAGE4_REPORT.md:255`；`stage4/agents/S4_MAIN/lab.py:44–49,57–75,167–170`。

### 6.3 【中】【事實】MP4 名冊不足 20 組，UCR stratum 不等於 UCR Archive

`e21_list.csv` 重算 DEV-A UCR stratum 75條/18組，字典序前20條僅11組；前三條 `140_MSL_id_1_Sensor_tr_530_1st_630`, `180_SMD_id_3_Facility_tr_5925_1st_17580`, `194_SMD_id_17_Facility_tr_5925_1st_17580`，均不是 UCR Archive，且同一組。prefix summary 核對三者前綴均無異常，不能說已發現污染。名稱屬 UCR Archive 者69條/17組，前20條僅10組。推薦最多17個符合資格的 UCR Archive 組，每組一條前綴；固定長度、純度檢查、生成形狀、振幅、持續時間、注入位置、間距、seed、共同 crop，若不足報實際 n。標籤篩乾淨素材是機制 oracle，不是無標註部署。多形狀/重複不可充當獨立樣本。

來源：`stage5/PREREG_S5_P5.md:93–95`；`stage4/agents/S4_MAIN/e21_list.csv` (`name,group,stratum,split`)；`stage5/agents/S5_DATA/dev_a_prefix_summary_v1.csv` (`series_id,train_prefix_length,prefix_contains_anomaly_label`)。

### 6.4 【嚴重】【推論】MP4a：固定 query 等量 reference 的最小實驗

固定 query token 集合、正常 anchor queries、時間位置、reference slots、geometry/PCW 估計（不隨介入重估）、容量與 readout。A 乾淨 reference；B 1 個相似異常；C 5 個相似異常；D 5 個不相似異常（C/D 同污染數、時間位置與生成難度）；E 正常 query 與正常重複 reference。使用既有素材或新合成 tokens，生成規則事前固定；不同時間 slot 不能全以完全相同 token 人為複製而誇大現象，分別報精確副本與擾動副本。確保 c 足夠且 slot 數跨 k3、x30 臨界值。追蹤最近鄰異常身分及相似形態、原 k3 距離、RR 特徵、預定修復對比。C−D 識別相似性相對等量污染；A−C 包含污染效應。正常重複對照用來檢查誤報。主要統計固定 query 異常對正常 anchors 的順位或預定共同尺度（不同模型 logit 不直接相減），成對按原始來源組彙整；若研究模型機制，主 contrast 為 RR−matched 對 C/D 介入差的差。EGR rank/context 必須明確全管線如何重算；另做 gate-only 反事實，固定 expert logits/context 只換 RR，區分全管線修復與 gate 反應。端到端 1×/5× 作 MP4b，不當純機制證據。

預定結果：kNN 遮蔽且 RR 選擇性修復→支持 H5a 及所測修復；kNN 遮蔽 RR 不修復→機制可能成立但代理/方法未支持；RR 對各污染同樣提升→特定機制不明；正常重複同步受傷→可信度代理特異性不足。即使 G1/G2 STOP，也完成預登記且不接觸新外部標籤的機制探針，不另選主候選。

依據：`stage5/PREREG_S5_P5.md:88–97`；`stage4/STAGE4_REPORT.md:255`；`stage5/R5_RESPONSE.md:170–174`。

## 7. 新穎性及停止規則

### 7.1 【中】【事實＋推論】不能主張抽象概念首創

Discord / Matrix Profile 已討論相似異常互為近鄰的 twin-freak problem；HYDRA（SIGMOD 2026）亦為直接相關的重複異常與異常語義先例；PatchCore 已有 patch memory 和鄰域重加權；SoftPatch 已處理污染 memory；MoE 已有輸入依賴 gating；RAMSAD 已做時間序列 detector 選擇；VisualAD 已有 frozen ViT 的正常/異常學習；InCTRL / InCTRLv2 則更接近 query-reference residual + 可學習外觀訊號。本案不能主張首次發現副本遮蔽、首次 reference-aware anomaly detection、首次 soft gating 或首次 TSAD 選模。較可防守的命題：時間相依且可能污染的測試序列 memory 中，跨窗匹配的距離幾何、近鄰時間冗餘與副本對視覺 token 讀出的具體影響，以及是否能以無目標標籤的代理在相同專家/監督/容量下改善未見來源。HYDRA 的具體差異宜由作者另作原文對照，不宣稱已證明所有細節均不同。

原始文獻連結（前輪及本輪查證的相鄰工作）：
- Disk Aware Discord Discovery: https://www.cs.ucr.edu/~eamonn/DiskawareDiscords.pdf
- PatchCore: https://arxiv.org/abs/2106.08265
- SoftPatch: https://proceedings.neurips.cc/paper_files/paper/2022/hash/637a456d89289769ac1ab29617ef7213-Abstract.html
- Adaptive Mixtures of Local Experts: https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf
- RAMSAD: https://neurips.cc/media/neurips-2026/Slides/151927.pdf
- VisualAD: https://arxiv.org/abs/2603.07952
- InCTRL: https://arxiv.org/abs/2403.06495
- InCTRLv2: https://arxiv.org/abs/2604.04632
- Choose Wisely: https://www.paparrizos.org/papers/SylligardosVLDB23.pdf

專案定位來源：`stage5/PREREG_S5_P5.md:15–66`；`stage4/agents/S4_ROBUST/S4_ROBUST_REPORT.md:25–31`；`stage5/R5_RESPONSE.md:156–162`；前一輪 `stage5/reviews/S5_REVIEW_R5.md:257–283`。

### 7.2 【中】【推論】支持最後一輪，但 owner exception 不應延續原確認流程

G1/G2 STOP 或外部不是 SUPPORTED 時不開 P6 合理；若方法成功但 RR/機制失敗也不自動再添特徵。Owner 若開新研究應另立探索計畫及新資料，不再稱原確認流程。固定探針、重現、報告可繼續。

若 P5 失敗，最有希望的論文主軸：*When Self-Reference Fails: Geometry, Neighbor Statistics, and Transfer Limits in Visual Time-Series Anomaly Detection*。現有 E20/E22B/ROBUST 提供異質效應與統計/幾何分解，P1–P4/P5 展現監督適應與外部限制；MP4a 是最值得補的因果支點。負結果本身不保證論文價值，需直接機制介入、簡單對照、清楚區分已曝光開發和外部。若能以時間去重近鄰建立免訓練診斷，更貼近 ViT4TS 的研究特色；不事後替換 P5 primary。

來源：`stage5/PREREG_S5_P5.md:112–117`；`stage4/STAGE4_REPORT.md:158–173,246–256`；`stage5/STAGE5_LOG.md:43–56`。

## 8. P5 v1 執行清單

### (1) 執行前必須修正

- 【嚴重】【事實＋推論】§3 凍結 R=400、距離/epsilon/median、c=0/1/2、RI top 5% 與 ties、geometry/cache 精度及標準化；parity/unit tests。（2.3–2.5）
- 【嚴重】【事實＋推論】§4 撤回 RR−old 是 H5 直接檢驗；至少 matched RR-shuffle，若聲稱 gate 機制再 gate-only；明定 hidden 和成本。（3.1–3.3）
- 【嚴重】【事實＋推論】§7 增 MP4a 固定 query/幾何/數量，相似污染對等量不相似污染及正常重複；保留 MP4b 端到端，來源組抽樣。（6.2–6.4）
- 【嚴重】【推論】§8 E1 資格及選樣規則先凍結，外部標籤/模型分數隔離，來源血緣、樣本/指標契約。（5.2）
- 【嚴重】【事實＋推論】§8 宏平均 superiority 加逐資料集傷害 guard，明定決策順序與零端點，分開方法與 RR 增量；選 old 不稱 H5 成功。（5.3–5.4）
- 【中】【事實＋推論】§6 G1/G2 固定有效集合、原 S cohort 回歸測試、seed/重跑/選擇；§8 MCM 無正例訓練規則與 group namespace。（4、5.1）
- 【中】【推論】§8 E1 實際 roster×method/metric/收據/標籤 converter 與 fail-closed evaluator，在外部計分凍結和解封前完成；資格/選樣規則應早於 P5 訓練結果。（5.2、5.5）

### (2) 建議修改

- 【中】【推論】雙重守衛不要稱 .03 NI；預定 RR 最小增量或近零優先 old。（4.3）
- 【中】【推論】MP1/2 來源內分析與 gate 反事實，MP3 明列已參與選擇。（6.1）
- 【中】【推論】固定 RAW/PCW k3/x30、簡單融合、時間去重 k3 與 leave-block-out 診斷；不增加候選搜尋。（2.6、3.2–3.3）
- 【中】【推論】報 AP、下尾損失、coverage、實際計算成本、各資料來源權重、gate/logit 貢獻；新穎性補 twin-freak/HYDRA 等。（3.3、5、7）
- 【輕】【事實】A1-1(b) 勘誤為 (a)；Stage5 log 舊 E22 介入敘述加 E22B 更正。（1.3）

### (3) 可留到之後

- 【中】【推論】配對 query/reference token 的直接比較（先與 scalar profile 比較）、多層 ViT 與 PEFT/LoRA，若另立探索計畫再做。
- 【中】【推論】regret-aware routing、更多資料域與 leave-family-out、同 expert pool RAMSAD 比較；不應用來延長 P5 原確認流程。
- 【輕】【推論】大型 score/checkpoint 公開重現；P5 仍按實際收據逐檔驗證。

## 9. 建議作者採用的最小 v1 順序

先凍結特徵與資料資格 → 先做非學習數值/parity 檢查及 MP4a 規格（不得看結果再改主候選）→ EGR-old、RR-shuffle、RR（如主張 gate 機制加 gate-only）依固定三 seed 訓練與 G1/G2 篩選 → 以預定選擇結果在曝光資料重訓 → 新外部 dataset 的 exact score freeze、receipt push、custodian 解封 → 一次性評估，分開 pipeline、RR increment、mechanism 判決。無論是否通過，完成預列診斷並停止此可訓練路線。S5_DATA 可繼續依預定規則偵察，不因未取得外部資料就判 P5 缺失。

**總判決仍是 REVISE BEFORE RUN。** 這不是要求更多無限制的實驗，而是要求最後一輪能分辨機制、代理和方法是否各自有效。
