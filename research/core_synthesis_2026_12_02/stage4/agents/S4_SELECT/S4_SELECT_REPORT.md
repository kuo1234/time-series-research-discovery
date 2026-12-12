# S4_SELECT：每序列 label-free 度量選擇 pilot

- 【事實】資料：DEV-A 已曝光 153 序列、93 個 group；選擇器使用 6 種固定型態合成注入。
- 【事實】模型：frozen OpenCLIP ViT-B-16-plus-240 layer 12；Own → 240/60 視窗 → OEWK；四設定為 RAW/PCW × k3/x30。
- 【事實】選擇器：每序列 6 份合成資料的 pseudo-label AUC-PR 平均最大者；平手選 RAW_k3。
- 【事實】本機 MPS 執行；新增 forward 總數 12285；上限 120,000。
- 【事實】評估標籤只在全部 proxy 選擇完成後讀取；資料不是新確認集。
- 【事實】主結果為 group 等權 paired bootstrap，10,000 次；逐序列結果在 `s4_select_per_series.csv`。
- 【推論】此 DEV-A pilot 中 selector 未勝過 group 等權最佳固定設定 PCW_x30（差值 -0.0507，95% CI [-0.0823, -0.0225]）；不支持以此規則取代固定設定。
- 【假說】合成注入的形態覆蓋與自然異常的貼近程度，可能決定 selector 是否可泛化；需新確認資料驗證。

## 結果

下表為 group 等權平均 VUS-PR 與 10,000 次 paired cluster-bootstrap percentile 95% CI。固定設定、選擇器、oracle 均逐序列同資料比較。

| 分層 | 序列 | group | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 | 選擇結果 | Oracle | 選擇器 vs 該層最佳固定（差值，95% CI） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 整體 | 153 | 93 | 0.6369 [0.5811, 0.6897] | 0.6414 [0.5816, 0.6976] | 0.6562 [0.6046, 0.7052] | 0.7156 [0.6685, 0.7589] | 0.6649 [0.6090, 0.7166] | 0.7633 [0.7192, 0.8035] | PCW_x30: -0.0507 [-0.0823, -0.0225] |
| UCR | 76 | 18 | 0.4327 [0.3068, 0.5545] | 0.3154 [0.1976, 0.4379] | 0.6584 [0.5388, 0.7673] | 0.5728 [0.4318, 0.7012] | 0.4949 [0.3383, 0.6457] | 0.6660 [0.5454, 0.7753] | PCW_k3: -0.1635 [-0.2856, -0.0643] |
| 非 UCR | 39 | 39 | 0.6864 [0.5996, 0.7682] | 0.7022 [0.6209, 0.7785] | 0.6924 [0.6063, 0.7731] | 0.7450 [0.6740, 0.8104] | 0.6947 [0.6079, 0.7767] | 0.7846 [0.7165, 0.8459] | PCW_x30: -0.0502 [-0.0963, -0.0106] |
| 多事件 | 38 | 38 | 0.6953 [0.6229, 0.7639] | 0.7477 [0.6763, 0.8116] | 0.6254 [0.5542, 0.6952] | 0.7611 [0.7089, 0.8102] | 0.7250 [0.6624, 0.7843] | 0.7959 [0.7402, 0.8472] | PCW_x30: -0.0361 [-0.0775, +0.0002] |

差值的 group paired bootstrap 另逐一比較四個固定設定，見 `s4_select_statistics.json`。點估計的「最佳固定」在同一 DEV-A 標籤上挑選，僅作描述性比較，不是未偏的確認性檢定。

### 選擇混淆表（列＝selector，欄＝逐序列 oracle）

| Selector \ Oracle | RAW_k3 | RAW_x30 | PCW_k3 | PCW_x30 |
|---|---:|---:|---:|---:|
| RAW_k3 | 4 | 7 | 5 | 10 |
| RAW_x30 | 1 | 6 | 14 | 5 |
| PCW_k3 | 4 | 6 | 23 | 21 |
| PCW_x30 | 4 | 6 | 22 | 15 |

### 分層樣本與組別

- UCR：76 序列、18 group；selector 選擇數：{'RAW_k3': 12, 'RAW_x30': 8, 'PCW_k3': 29, 'PCW_x30': 27}；oracle 設定數：{'RAW_k3': 3, 'RAW_x30': 2, 'PCW_k3': 48, 'PCW_x30': 23}。
- 非 UCR：39 序列、39 group；selector 選擇數：{'RAW_k3': 9, 'RAW_x30': 9, 'PCW_k3': 10, 'PCW_x30': 11}；oracle 設定數：{'RAW_k3': 8, 'RAW_x30': 9, 'PCW_k3': 10, 'PCW_x30': 12}。
- 多事件：38 序列、38 group；selector 選擇數：{'RAW_k3': 5, 'RAW_x30': 9, 'PCW_k3': 15, 'PCW_x30': 9}；oracle 設定數：{'RAW_k3': 2, 'RAW_x30': 14, 'PCW_k3': 6, 'PCW_x30': 16}。

## 方法與可重現性

- 六種依序注入：單點尖峰、水準偏移、60 點雜訊爆發、1.3 倍時間伸縮、振幅 ×0.5、平坦段。位置由每序列固定 seed 隨機抽取，起點至少距首尾各 240 點；週期用 `lab.period_acf`（前 20,000 點、首個 ACF 零交叉後最多搜尋 5,000 lag），估不到時週期型注入採 120 點、水準偏移採 60 點。若周期長於可用內段則裁到 `T−480`。
- 固定幅度：robust 尺度為 Own 序列的 `1.4826×MAD`（退化時依序用 IQR/1.349、標準差）；尖峰幅度 4×尺度，往可用 headroom 較大的一側；水準偏移幅度 3×尺度、往總 headroom 較大的一側；雜訊爆發為標準差 3×尺度的高斯噪聲。時間伸縮先插值到 1.3 倍再置中裁回；縮放以片段中位數為中心乘 0.5；平坦段設為片段中位數。所有值限制在 `[0,1]`。
- 為保持 Own 對所有版本不變，注入發生在原序列 Own 正規化後的 `[0,1]` 域，所有值裁限於原 min/max；只有像素影像不同的視窗才重新 encode，其他 layer-12 token 沿用原 token。這是本 pilot 的實作約定，不應誤稱為對「原始 raw 序列」重做 detrend 後完全等價。
- PCW 每個合成版本都重新以全序列 token 擬合 per-position centering + ZCA（lambda=0.1），再計算 OEWK；k3 為第三小可用參考視窗距離，x30 為最小 30% 距離的平均。參考窗上限 400、重疊排除、點分數 readout 與 `S4_MAIN/lab.py` 相同。
- Proxy 正例只有注入區間，其餘點（包含未知真實異常）均為負例；每份注入 AUC-PR 取六份平均後選設定。
- TSB-AD VUS-PR 使用 `lab.vus_pr`，固定設定與 oracle 均由未注入原序列計算；group 為 `e18_list.csv` 的 `group_id`，bootstrap 在各 strata 中以 group 為 paired resampling unit。
- 論文查證：Goswami et al., *Unsupervised Model Selection for Time-series Anomaly Detection*, ICLR 2023，arXiv:2210.01078v3，§3、§5.3–5.4、Appendix A.5。論文對多份序列副本一次注入 9 類之一；依 ACF 找週期，除尖峰外在週期起點注入，長度於 `[1,max_length]` 均勻抽樣；注入區間作 pseudo-positive、其他點作 pseudo-negative，以 pseudo-label 的 adjusted best F1 衡量各候選模型。作者報告沒有單一 surrogate 能跨資料集穩定最佳，而合成注入這一類整體優於預測誤差與中心性；MIM/robust Borda 與部分標註 selection 大致相當。論文也明示真實異常型態可能與注入不符、既有異常會被當負例。
- 與該論文不同，本 pilot 固定六種注入類型各一份、在序列內部隨機放置（非週期起點）、固定 robust-scale 幅度/週期或 60 點長度，proxy 用 AUC-PR，直接逐序列 argmax，不做跨 proxy 的 rank aggregation。論文 §5.3 的五種注入代理（scale/noise/cutoff/contextual/speedup）是在先前用標籤做的初步比較後選出；因此本 pilot 僅受其 synthetic-injection surrogate 啟發，不是其 label-free 結果的重現。
- 本結果只屬已曝光 DEV-A 的探索；沒有使用、解封或推論新的確認資料。

### E18 parity 與解讀

- RAW_k3：相對 `S4_MAIN/e18_split_all.csv` 的 VUS-PR 絕對差平均 0、中位數 0、最大 0。
- RAW_x30：相對 `S4_MAIN/e18_split_all.csv` 的 VUS-PR 絕對差平均 7.54963e-06、中位數 0、最大 0.000838727。
- PCW_k3：相對 `S4_MAIN/e18_split_all.csv` 的 VUS-PR 絕對差平均 0.000658407、中位數 0、最大 0.0114668。
- PCW_x30：相對 `S4_MAIN/e18_split_all.csv` 的 VUS-PR 絕對差平均 0.000604762、中位數 0、最大 0.0172059。

RAW arms 應與 E18 同設定 parity；PCW 使用任務指定的完整全序列 `e8_pw_design.py::pw`，而 E18 對 token 數超過 100,000 的序列用固定隨機子樣本估計 covariance，因此 PCW 差異不一定為零。

## 事實／推論／假說

- 【事實】逐序列 selector 代理分數、被選臂、各注入位置與長度見 `s4_select_injections.csv`、`s4_select_proxy.csv`；真實標籤評估見 `s4_select_per_series.csv`。
- 【事實】encoder forward 帳本、輸入資料雜湊與程式雜湊見 `s4_select_ledger.jsonl`；統計數值及 10,000 次 bootstrap seed 見 `s4_select_statistics.json`。
- 【推論】依上表 selector 相對各固定臂與 oracle 的差值解讀；此 DEV-A 結果有選模/評估資料重用，不代表泛化能力。
- 【假說】可用真實資料固定的無標籤形態診斷或少量多樣注入類型補足單一注入 proxy，但需另立預註冊確認實驗。

## 輸入、版本與引用

- `e18_list.csv` SHA-256：`9ed83f8f2f35ad21c1961fe455599d83382f5f6e63c3ea3ea6c20fe40e6cbe1b`
- `e18_split_all.csv` SHA-256：`8a1f531f1a6793462aa7cc32c161c1a31f76964c2361b7be6aad13b8159aff51`
- `s4_select.py` SHA-256：`d11cba65ca967459ab5202a58c9108bdae9ed7e3c6246ed3c07e44c98cbd3e9d`
- 實際計分/選擇程式 SHA-256（帳本記錄）：`faf6f8b76395275d25c0bbde9bd11115ffbfd0c467e90e0c7c440475e70b409b`；其後僅補充文獻做法與固定參數說明，沒有更動計分或選擇邏輯。
- CLIP 權重 SHA-256：`8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`
- Python `3.14.6`；torch `2.15.0`；numpy `2.5.5`；scipy `1.18.1`；pandas `3.1.2`；scikit-learn `1.9.1`；open_clip `4.2.2`；裝置 `MPS`。
- Goswami et al. (2023), https://arxiv.org/abs/2210.01078 ; ICLR poster: https://iclr.cc/virtual/2023/poster/11903
