# S3_INNOV：保守多證據融合與短事件研究

**實際模型：openai/gpt-6-luna；執行環境未暴露 variant，故無法確認 `xhigh`。**  
CLIP forward：0；未使用 GPU；只讀既有 DEV6／CONF2 特徵與標籤（標籤只供 harness 評估）。

## 摘要

- 【事實】CONF2 基線重播與共同 harness 參考值相符（最大絕對差 `4.44e-16`）；DEV6 基線亦由相同 harness 重算。
- 【事實】最佳折衷 `LMP_NUM_MED5_W10` 在 DEV6／CONF2 WS 弱 AP 為 `.851/.451`（BASE_LMP `.624/.361`），但 DEV6 false episodes `.251` 對 `.068`，**沒有候選同時保留低 episodes 與長事件覆蓋**。
- 【事實】第二候選 `LMP_MP16_W10` 的 CONF2 episodes `.051`，但弱召回 `.278`（BASE_LMP `.361`）、強覆蓋 `.875`（`.986`）。
- 【推論】主要瓶頸是跨訊號排序及跨 base 的合法 1% 門檻下，局部 NUM 證據能找回短事件、但也帶入 DEV6 的短暫正常尖峰。
- 【事實】未讀取既有研究報告；DEV6 與 CONF2 均為已曝光開發集，結果不是新資料確認。

## 1. 範圍、契約與重現

採用 `stage3/harness/s3_eval.py` 的 `outer_lobo`：held base 的門檻由其他 base 的 N0/N1 經同一方法計分後取 1% FAR；條件內每個分數函式只讀 item 的 label-free 欄位。所有待選方法對一資料集內所有條件走相同計分路徑，沒有按 condition 名稱、事件類別或標籤路由。

重現指令（在本資料樹可讀取的本機環境）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 s3_innov_replay.py
python3 s3_innov_stats.py dev6 --best LMP_NUM_MED5_W10 --ablations LMP_Z_MED5,LMP_NUM_MIX_W10
python3 s3_innov_stats.py conf2 --best LMP_NUM_MED5_W10 --ablations LMP_Z_MED5,LMP_NUM_MIX_W10
python3 s3_innov_stats.py dev6 --best LMP_MP16_W10 --ablations LMP_Z,LMP_NUM_MED5_W10
python3 s3_innov_stats.py conf2 --best LMP_MP16_W10 --ablations LMP_Z,LMP_NUM_MED5_W10
```

`s3_innov_replay.py` 固定方法／參數、重跑所有候選及控制組；`s3_innov_stats.py` 依 harness 固定 seed `202712050000`、10,000 次 base bootstrap 輸出 paired CI 與正／負 base 數。環境 Python 3.14.6、NumPy 2.5.3、pandas 3.1.1、SciPy 1.18.1；沒有使用模型 forward。每資料集的輸入／輸出 SHA-256 與套件版本在 `results/{dev6,conf2}_manifest.json`；完整交付檔案另列於 `results/delivery_manifest.json`。

方法選擇使用已曝光的 DEV6 與 CONF2 做探索，故存在事後選擇風險；沒有把兩者描述成確認資料，也沒有依此調整合法 FAR 門檻。實際執行 variant 未由 runtime 提供，不能聲稱 `xhigh`。

## 2. 瓶頸診斷與方法想法

【事實】CONF2 的 BASE_LMP 弱局部 AP／1% 弱召回為 `.361/.361`，強覆蓋／SHIFT128 inner64 為 `.986/.946`；NUM m=4 為 `.546/.130`、`.543/.012`；ZFUSE_NUM 為 `.544/.472`、`.733/.323`，episodes 從 BASE_LMP 的 `.154` 增至 `.739`。同一資料中，LMP 保長事件但短弱事件門檻召回有限；NUM 排序有弱事件資訊，卻不能直接取代 LMP。

【推論】這符合兩個互補失效：視覺證據對弱事件的局部排名偏弱；NUM 的高頻尖峰在短事件上有辨識力，但經 1% 外層門檻後也造成誤報與長事件分數排序改變。測試的局部 contrast、小幅 view tail 與分數融合均是對此診斷的不同驗證，不把診斷當成已證實因果。

探索過的不同方法：

1. **LMP 局部正高通**：`z(LMP) + 0.5·max(z(LMP)-median33,0)`，以及 9/33 雙尺度變體。CONF2 弱 AP `.373`（基線 `.361`），但召回 `.241`（下降），強覆蓋 `.892`，episodes `.084`。正面是誤報 episodes 降低；負面是弱召回和強覆蓋均下降。可能原因：高通只能放大已存在的局部 LMP 對比，不能補上弱異常本身缺少的視覺證據；局部中位數也去除了部分持續事件內部分數。
2. **NUM／P 直接融合**：`LMP_NUM_POS` 以序列內 robust-z 後 `.75·LMP + .25·NUM`；DEV6 WS 弱 AP/召回 `.892/1.000`，但 episodes `.714`（基線 `.068`）、強覆蓋 `.922`；CONF2 為 `.491/.370`、episodes `.360`、強覆蓋 `.848`。P 融合弱 AP 僅 `.383`（CONF2），無法替代 NUM。正面是短弱召回提升；負面是誤報 episodes／長事件覆蓋退化。原因推論：NUM 的局部高分同時出現在正常段，融合提高了正常尖峰排序。
3. **重疊 view 上分位共識**：各 view 內 robust-z，再對覆蓋同一點的 view 取 q75 並與 LMP 混合。q75/W40 的 WS 弱 AP 為 DEV6 `.765`、CONF2 `.456`，episodes 為 `.096/.109`；相較基線較少誤報，但強覆蓋只 `.876/.808`，CONF2 弱召回 `.241`。正面是 AP 上升及低 episodes；負面是強事件覆蓋、弱召回退步。可能原因是上尾池化偏好少數局部 view，破壞跨 view 持續性的穩定訊號。
4. **距離格垂直 top-fraction 讀出**（CONF2 only）：在 15×15 L/M/P 距離格先取每欄上方 fraction 再沿時間插值。Top-50% 的 BUMP16 AP `.771`（基線 `.683`），但召回同為 `.222`；VAR64 AP `.312`、召回 `0`，FREQ96 AP `.253`、召回 `0`。正面是某些弱事件排序改善；負面是 scope 門檻召回及普遍弱事件無實質改善。改變粗網格垂直聚合不足以增加可用的跨 base 證據。
5. **局部 LMP×NUM 共現項**：以兩路短尺度正殘差的幾何平均作額外證據。CONF2 W50 弱 AP/召回 `.414/.296`、episodes `.129`、強覆蓋 `.871`；相較 NUM 直接融合少誤報，但 AP／召回有限。嚴格共現可能抑制 NUM-only 弱事件；放寬則保留更多噪聲。
6. **正常分位 NUM gate**：gate 由外層訓練 fold 其他 base 的 N0/N1 NUM robust-z 分位數估計。Q99/W10 在 CONF2 episodes `.122`、弱 AP/召回 `.403/.287`、強覆蓋 `.901`；比直接 W10 少 episodes，卻更弱召回。DEV6 episodes `.203` 仍是 BASE_LMP `.068` 的約 3 倍。
7. **短窗中值去噪**：在 W10 後接 3 或 5 點時間中值濾波。選出的 MED5 對未平滑 W10 的 DEV6 WS episodes 改善 `−.039`（base-bootstrap 95% CI `[-.077,-.010]`，正／負 base `0/3`；負 delta 為較少誤報），CONF2 episode 差為 `0`；弱 AP 僅增加 `.001/.008`。有小幅去尖峰作用，但沒有消除 DEV6 episode 取捨。
8. **固定尺度 matrix profile**：在既有 NUM m=4 外計算 m=16、32，再與 LMP 混合；不依 condition 選尺度。W10 的 WS 弱 AP/召回為 DEV6 `.783/.875`、CONF2 `.411/.278`，CONF2 episodes `.051`；Dev6 episodes `.183` 仍高於基線，且 CONF2 弱召回、強覆蓋下降。高權重 W50 AP 達 DEV6/CONF2 `.967/.619`，但強覆蓋 `.866/.748`、SHIFT128 inner64 `.625/.304`；是明確負面取捨，不保留為候選。

## 3. 保留的兩個開發候選

主候選 **LMP_NUM_MED5_W10** 為 `(1−0.10)·robust_z(LMP) + 0.10·robust_z(NUM_m4)` 後接 5 點 centered median。第二候選 **LMP_MP16_W10** 為 `(1−0.10)·robust_z(LMP) + 0.10·robust_z(NUM_m16)`；m=16 為固定多尺度之一。W10 是已曝光兩集上的保守 sweep 點，不宣稱確認集最佳。

| 資料／WS | 弱 AP | 弱召回 | 強覆蓋 | SHIFT128 inner64 | Point FAR | False ep/1k | VUS-PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| DEV6 BASE_LMP | .624 | .625 | 1.000 | 1.000 | .055 | .068 | .574 |
| DEV6 MED5 W10 | .851 | .986 | .952 | .842 | .074 | .251 | .722 |
| CONF2 BASE_LMP | .361 | .361 | .986 | .946 | .048 | .154 | .525 |
| CONF2 MED5 W10 | .451 | .315 | .891 | .626 | .038 | .141 | .559 |

【推論】MED5 W10 是目前弱訊號與長覆蓋較平衡者，但 DEV6 強覆蓋仍少 `.048`、SHIFT128 inner64 少 `.158`，episodes 為 BASE_LMP 約 3.7 倍；CONF2 弱召回仍少 `.046`、強覆蓋少 `.095`。故不把它描述成達成全部目標的成功方法。

另一折衷 **LMP_MP16_W10** 的 DEV6／CONF2 WS 指標為：弱 AP `.783/.411`、弱召回 `.875/.278`、強覆蓋 `.957/.875`、SHIFT128 inner64 `.853/.572`、episodes `.183/.051`。其 CONF2 episodes 低於 BASE_LMP `.154`，但該集弱召回與長覆蓋均下降；僅保留為低 episodes 方向的比較候選。

其相對 BASE_LMP 的弱 AP paired delta：DEV6 `+.159 [.077,.237]`（6/0），CONF2 `+.050 [.023,.078]`（9/0）；但 CONF2 弱召回 `−.083 [−.241,.065]`（1/4）、強覆蓋 `−.112 [−.172,−.056]`（0/7）。其餘強對照、S 與 scope 的 base paired 數字見 `*_paired_LMP_MP16_W10.csv`。

## 4. 配對比較、消融及分組結果

paired delta 定義為「候選 − 對照」；episodes/FAR 為負代表改善。95% CI 以 base 為抽樣單位、10,000 次 bootstrap。以下主候選與 BASE_LMP：

| 資料／指標 | paired delta [95% CI] | 正／負 base |
|---|---:|---:|
| DEV6 WS 弱 AP | `+.227 [.089,.378]` | 6/0 |
| DEV6 WS 弱召回 | `+.361 [.181,.556]` | 5/0 |
| DEV6 WS 強覆蓋 | `−.048 [−.098,−.002]` | 0/3 |
| DEV6 WS false episodes/1k | `+.183 [.106,.260]` | 6/0 |
| CONF2 WS 弱 AP | `+.090 [.031,.156]` | 8/1 |
| CONF2 WS 弱召回 | `−.046 [−.222,.111]` | 2/5 |
| CONF2 WS 強覆蓋 | `−.095 [−.149,−.047]` | 0/7 |
| CONF2 WS false episodes/1k | `−.013 [−.186,.161]` | 3/3 |

主候選對其他強控制（完整所有 metrics、S 與 scope 的 CI/正負 base 數見 paired CSV）：DEV6 WS 弱 AP 相對 BASE_P `+.041 [−.027,.157]`（2/4），NUM m4 `+.036 [−.038,.125]`（3/3），ZFUSE_NUM `−.037 [−.085,.015]`（2/4）；相對 ZFUSE_NUM 強覆蓋 `+.123 [.073,.165]`（6/0），但 episodes `−.849 [−1.379,−.338]`（1/5）。CONF2 WS 弱 AP 相對 BASE_P `−.020 [−.053,.016]`（3/6），NUM m4 `−.095 [−.205,.010]`（2/7），ZFUSE_NUM `−.093 [−.166,−.018]`（2/7）；相對 ZFUSE_NUM 強覆蓋 `+.159 [.109,.201]`（9/0）、episodes `−.598 [−.849,−.367]`（0/9）。因此候選相對 ZFUSE_NUM 的保留性較佳，但未取代 BASE_LMP 的弱召回與長事件覆蓋。

**WS paired 主指標完整對照**（每格為 delta `[95% CI]`，括號是正／負 base 數；episodes 負值代表候選少誤報）：

| 資料 | 對照 | 弱 AP | 弱召回 | 強覆蓋 | False episodes/1k |
|---|---|---:|---:|---:|---:|
| DEV6 | BASE_LMP | `+.227 [.089,.378]` (6/0) | `+.361 [.181,.556]` (5/0) | `−.048 [−.098,−.002]` (0/3) | `+.183 [.106,.260]` (6/0) |
| DEV6 | BASE_P | `+.041 [−.027,.157]` (2/4) | `+.181 [.056,.306]` (4/0) | `−.024 [−.082,.030]` (1/3) | `+.039 [−.145,.193]` (3/2) |
| DEV6 | NUM m4 | `+.036 [−.038,.125]` (3/3) | `−.014 [−.042,.000]` (0/1) | `+.294 [.268,.314]` (6/0) | `−1.022 [−2.045,−.135]` (1/5) |
| DEV6 | ZFUSE_NUM | `−.037 [−.085,.015]` (2/4) | `−.014 [−.042,.000]` (0/1) | `+.123 [.073,.165]` (6/0) | `−.849 [−1.379,−.338]` (1/5) |
| CONF2 | BASE_LMP | `+.090 [.031,.156]` (8/1) | `−.046 [−.222,.111]` (2/5) | `−.095 [−.149,−.047]` (0/7) | `−.013 [−.186,.161]` (3/3) |
| CONF2 | BASE_P | `−.020 [−.053,.016]` (3/6) | `+.074 [−.120,.259]` (5/2) | `+.006 [−.072,.069]` (3/4) | `+.006 [−.141,.180]` (3/3) |
| CONF2 | NUM m4 | `−.095 [−.205,.010]` (2/7) | `+.185 [−.111,.500]` (5/3) | `+.348 [.287,.406]` (9/0) | `−.984 [−2.070,−.141]` (2/6) |
| CONF2 | ZFUSE_NUM | `−.093 [−.166,−.018]` (2/7) | `−.157 [−.250,−.074]` (0/7) | `+.159 [.109,.201]` (9/0) | `−.598 [−.849,−.367]` (0/9) |

**消融（主候選；一次拿掉一個新增元件）**：

- 拿掉 NUM 分支、保留 5 點中值（對 `LMP_Z_MED5`）：DEV6 弱 AP `+.222 [.086,.371]`（6/0）、弱召回 `+.167 [.056,.278]`（4/0），episodes `+.106 [.019,.183]`（4/1）；CONF2 弱 AP `+.086 [.027,.152]`（7/2）、弱召回 `+.083 [.019,.167]`（3/0），強覆蓋 `−.012 [−.018,−.006]`（0/7）。NUM 提升弱事件排序與召回，但增加誤報代價。
- 拿掉 5 點中值、保留 NUM 融合（對 `LMP_NUM_MIX_W10`）：DEV6 弱 AP `+.0015 [.0003,.0027]`（5/0）、episodes `−.039 [−.077,−.010]`（0/3）；CONF2 弱 AP `+.0076 [.0054,.0100]`（9/0）、episodes `0 [0,0]`（0/0）。中值只帶來微小增益，並非主要效果來源。

分組結果：主候選 CONF2 scope BUMP16 AP/召回 `.712/.222`（BASE_LMP `.683/.222`），VAR64 `.258/.111`（`.243/0`），FREQ96 `.235/0`（`.239/0`）。DEV6／CONF2 S-only 強覆蓋為 `.971/.903`，inner64 `.905/.662`，point FAR `.084/.043`，episodes `.444/.257`；BASE_LMP 對應為 `1.000/.987`、`1.000/.946`、`.044/.045`、`.077/.167`。

主候選 N0/N1/BEN 的 FAR／episodes（先列候選，括號為 BASE_LMP）：

| 資料 | N0 | N1 | BEN_LVL | BEN_AMP |
|---|---:|---:|---:|---:|
| DEV6 | `.006/.579` (`.063/.926`) | `.014/.694` (`.000/.000`) | `.035/1.273` (`.080/1.273`) | `.010/.463` (`.075/.926`) |
| CONF2 | `.006/.540` (`.006/.309`) | `.015/.849` (`.017/.694`) | `.018/.926` (`.046/1.543`) | `.003/.309` (`.014/.849`) |

FAR 欄為 `far_point_1pct`，episodes 欄為 `fa_ep_per_1k_1pct`。範圍涵蓋 N0、N1、BEN_LVL、BEN_AMP。summary CSV 另有完整兩候選的所有分組 metrics。

輸出表：

- `results/{dev6,conf2}_paired_LMP_NUM_MED5_W10.csv`：主候選對 BASE_LMP／BASE_P／NUM_knn1_m4／ZFUSE_NUM 及消融，含 delta、95% base-bootstrap CI、正／負 base 數。
- `results/{dev6,conf2}_paired_LMP_MP16_W10.csv`：次候選相同成對對照。
- `results/{dev6,conf2}_per_base_{LMP_NUM_MED5_W10,LMP_MP16_W10}.csv`：兩候選的 base 單位彙整。
- `results/{dev6,conf2}_summary.csv`：包含 N0、N1、BEN_LVL、BEN_AMP 的 FAR／episodes；S-only 強覆蓋、inner64、FAR／episodes；BUMP16、VAR64、FREQ96 弱 AP／召回。

## 5. 結論與外推限制

- 【事實】所有輸入都是已曝光開發資料；不讀取封存確認資料，不生成新確認資料。
- 【推論】沒有候選同時大幅改善短弱事件、維持 BASE_LMP 長事件覆蓋並保留低 episodes；主候選較適合當弱事件排序增益候選，MP16/W10 是較低 episodes 的替代點。
- 【推論】paired 結果顯示 base 數少且多項 CI 跨 0；除清楚列出的差異外，不主張跨 base 普遍顯著。
- 【假說】若在新 seed 上仍觀察到同一互補性，可研究由正常資料學習的局部 evidence gate；這需要另行凍結方法與門檻，不能由本次曝光結果視為有效。
- GPU 秒數 `0`，額外 CLIP encode `0`；未使用遠端中間層 token。未 git commit。
