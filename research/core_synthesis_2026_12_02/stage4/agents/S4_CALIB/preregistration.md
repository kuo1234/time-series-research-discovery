# S4_CALIB 操作點分析：預登記短文

**狀態：** 在任何 pilot／全量操作點數字之前凍結。  
**資料：** 僅 S4_MAIN `e20_list.csv` 的 DEV-A（預期 289 條），不讀 DEV-B；新 encode 配額為 0，只讀既有 layer-12 token cache。  
**目的：** 比較 raw_k3、raw_x30、PCW_k3、PCW_x30 的 label-free train-prefix 校準，在名目 α 下的實際 test point FAR，以及召回差異。

## 資格與切分

1. 以 E20 manifest 指定的裁切規則（`crop=True` 時前 40,000 點）載入 DEV-A 標籤。標籤只用來判定 `_tr_` 前綴是否全為 0、報告 test 指標；不參與任何模型分數、校準值或閾值擬合。只有前綴全正常的序列合格；無 token cache 的序列跳過並記 cache miss，絕不觸發 encode。
2. `train_end` 由序列名稱解析；只評估 `t >= train_end`。校準視窗必須完全落在前綴（`start + 240 <= train_end`）。訓練參考窗最多 400 個，超過時以固定均勻索引抽樣；所有臂均使用同一參考窗集合。
3. 既有 E20 分數算子固定：240 點窗、stride 60；layer-12 token；OEWK 每參考窗跨位置最小 cosine distance、排除起點差小於 240 的重疊窗；k3 為最小可用第 3 階，x30 為最小可用參考數的前 `ceil(0.30*c)` 距離平均；PCW 使用 E20 的 `pw(tokens, .1)`。四臂只改 RAW／PCW 空間與 k3／x30 統計量。為取得合法 train-reference 操作點，計分參考窗限於乾淨 train-prefix；PCW 仍沿用離線全序列 token 的 `pw` 估計，故不宣稱端到端因果。

## 校準法與固定點映射

- **Q-prefix（基線）**：每臂先按 `lab.readout` 將完全 train-contained 的校準窗點分數 stitch（覆蓋點取平均）；在有有限分數且 `t < train_end` 的點上取線性插值 `np.quantile(score, 1−α)`。test 同樣 stitch，嚴格 `score > threshold` 判異常。規則沿用 S4_ONLINE 的 prefix-q 門檻形式。
- **Conformal window p**：每個 train-contained 校準窗的 nonconformity 為其 240 點 readout 向量最高 10% 點分數的平均；該窗對自身的 LOO 計分只用不與它重疊的其他 train-prefix 參考窗。test 窗以同一 train-reference 算 nonconformity；經驗值 `p=(1 + #{calibration score >= query score})/(1+n_nonoverlap)`，校準比較集亦排除與 query 窗重疊的校準窗；只有 `p < α` 的 query 窗判異常。窗口判定映射到點：覆蓋該 test 點的任一 query 窗被判異常，即該點判異常（OR；只在 `t >= train_end` 內評估）。若可用參考窗為零，該 query 不評分；若沒有可用校準分數則該序列方法列為不可用。此近似 block/LOO conformal 的 p 值解析度與時序相依限制都報告，不宣稱有限樣本保證。
- **Robust-z**：同 Q-prefix 的 stitched train point score，以 `median + Φ⁻¹(1−α) × 1.4826 × MAD` 為上尾門檻，嚴格大於門檻判異常；MAD=0 時門檻為 median。
- **POT（唯一額外方法）**：在同一 stitched train point scores 上，以經驗 90% 分位為 GPD 尾部起點、對正 excess 以固定位置 0 擬合 generalized Pareto，外推上尾尾機率 α 的閾值。至少 30 個正 excess 才擬合；不足或擬合失敗記不可用，不改用標籤或 test 分數。

所有方法最後都產生 test 點級二元預測；Conformal 的 window→point 映射按上述 OR 固定，其餘方法直接在 stitched point score 閾值化。`α ∈ {0.01, 0.005}`。所有閾值只由 train-prefix 的分數決定。

## 主要指標、對比與統計

1. **主要指標**：每個序列先計 point FAR；組內多序列先平均，得 group FAR，再計 `|group FAR−α|`。正式比較以所有方法、四臂、兩 α 都有有效結果的共同 group complete-case 集為準；在 UCR／MULTI／NONUCR、四個 ViT 臂及兩個 α 上等權平均，得到各校準法的 macro calibration error。最佳法定義為此主要量最低；同時報每臂、每分層的 signed FAR bias 與絕對誤差，並用四臂誤差範圍（max−min）描述跨臂一致性。另列各法可用覆蓋率與各自可用資料上的結果；若 complete-case 組數不足，明確降級，不用可用性差異製造排名。
2. **召回對比**：事件為 test 範圍內連續正標籤區間；至少一個預測點與其重疊即命中。組內多序列的 event recall 用總命中事件數／總 test 事件數計，跨組等權。分別比較同 α／同校準法下 PCW_k3−raw_k3、PCW_x30−raw_x30，並報兩個對比等權平均。這些是「名目 α 對齊」後的描述性操作點對比，不由標籤調閾值。
3. **輔助指標**：test normal points 的 point FAR；test normal points 上連續預測正點段數／normal test points × 1,000；event recall。正常點定義為 `t >= train_end` 且 label=0；FP episode 在 normal mask 上連續計數。
4. **推論**：以來源 group 為 bootstrap 單位、按 UCR／MULTI／NONUCR 分層重抽，10,000 次 paired bootstrap、固定 seed 202712070401、百分位 95% CI。paired PCW/raw 對比在同一組重抽樣上計算。只在兩臂同組皆有有限結果時作配對。

≤20 條 pilot 僅核對 cache、資料切分、分數／點映射、閾值數值與 CSV schema；不得選方法或改 α、閾值、主要指標。全量只在既有 cache 可用時繼續；cache miss 一律跳過並留名單。

**全量評估前澄清（僅定義彙總口徑）：** pilot 僅作 cache／流程 QC，不作方法選擇。逐序列事件召回依「命中事件／test 事件」定義；為避免多事件序列與單事件序列權重不一，組內事件召回固定為組內總命中事件／總 test 事件數。此口徑只影響彙總，不影響逐序列預測或閾值。

**Bootstrap 前結構處理（2026-12-07；不看分數、不改預測）：** DEV-A manifest 有一個來源 group 同時標為 UCR 與 MULTI。若按分層各自重抽，會把同一來源 cluster 當成兩個獨立單位；故該跨層 group 全部 stratum rows 排除於 group-level inferential summaries，逐序列結果仍保留，並在 exclusion／coverage 表明列。此為避免錯誤重抽樣的結構性處理，不依 FAR、召回或方法結果決定。
