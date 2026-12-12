# S4_LEARN：DEV-A 無標註自監督 token 投影

> 狀態：DEV-A 訓練與修正後 DEV-B E13 評估均完成；逐序列結果、anchor parity 與 group bootstrap 已產出。

## 摘要

- 【事實】訓練資料契約為 TSB-AD-U DEV-A，僅讀 `Data` 數值欄；不讀取訓練標籤。
- 【事實】DEV-A 與 E13 DEV-B 的 group 清單不重疊：376 對 50 groups。
- 【事實】E13 DEV-B 清單凍結為 113 條、50 groups（UCR 13、nonUCR 37）。
- 【事實】方法是 896→256 無 bias 線性投影，以重疊視窗、空間對齊 patch 的對比式 InfoNCE 訓練。
- 【事實】評估比較 X12、PW12、L1、L2-PW、MP；主要指標 VUS-PR（滑窗 100）。
- 【推論】跨序列自監督與 PW 的每序列 zero-shot 可用資訊不同，不應視為同一資訊契約下的純模型替換。
- 【事實】DEV-A 以 398 條序列訓練 15 epochs，71,869 個 views；訓練耗時 35.18 GPU 秒。
- 【事實】對比損失由 epoch 1 的 2.7416 降至 epoch 15 的 2.3784；這不是偵測效能指標。
- 【事實】凍結 checkpoint SHA-256：`f3ff1eaf2f8679a4facce47c3199c21ea2f4d81c02f5955c9ab53640dc6a38a9`。
- 【事實】第一次 DEV-B 嘗試在第一筆 ZIP member lookup 失敗，發生於任何影像 forward 之前；已修正並重跑。
- 【事實】X12 相對主模型 anchor 的 VUS-PR 最大逐序列差 `9.19e-6`、AUC-PR `7.70e-5`，top-1 113/113 一致。
- 【事實】ALL group-mean VUS-PR：PW12 `0.7094`、L1 `0.4255`、L2-PW `0.6212`；L1、L2-PW 均未超越 PW12。
- 【事實】L2-PW−PW12 VUS 差值：ALL `-0.0883`（95% CI `[-0.1477,-0.0383]`）；UCR `+0.0014`（`[-0.0340,+0.0461]`）；nonUCR `-0.1198`（`[-0.1938,-0.0574]`）。
- 【事實】smoke + DEV-A + DEV-B 共 98,802 image forwards，低於 200,000；投影訓練 35.18 秒，低於 3 GPU 小時。

## 問題與資料契約

問題：只用 DEV-A 真實數值序列產生 label-free 時間對齊正樣本，學得的凍結線性投影能否在 group-held-out DEV-B 超越每序列 PW？

訓練會讀取 TSB-AD-U DEV-A manifest 與 ZIP 內各序列的 `Data` 欄，排除長度不足、長度大於 40,000、非有限或常數序列。標籤欄不參與篩選、token 生成、配對、訓練或選模。原始訊號依 S4_MAIN 慣例做全序列線性 detrend 與 min-max 正規化，再使用 240 點視窗、stride 60、15×15 patch token。

兩個視窗只有在其起點相差 1、2 或 3 個 stride 時才形成正樣本。依視窗位移 60 點對應 3.75 個 patch 欄，將重疊部分作線性插值對齊；相同 patch row 作跨視窗正樣本。訓練前先在每個序列內，對每個 patch 位置分別減去該位置跨視窗平均。跨序列抽樣序列等機率；模型為無 bias 的 896→256 線性層，使用 temperature 0.1 的對稱 in-batch InfoNCE。

### 資訊契約差異

- **S4_LEARN L1/L2-PW**：投影參數由 DEV-A 多序列的無標註數值與 frozen ViT token 學得；套用於 DEV-B 前仍以該序列自己的無標註 tokens 做逐位置置中。L2-PW 再以該序列投影後 tokens 擬合 PW 收縮 ZCA。DEV-B 標籤只在 checkpoint 凍結後的獨立 `evaluate` 命令計分。
- **PW12**：沒有跨序列訓練；每條 DEV-B 序列各自使用該序列的 token 估計位置中心與收縮 ZCA。
- 因此這是「跨序列無標註自監督」對「每序列 zero-shot 適配」的比較，兩者可用資訊不同；不把結果解讀成相同資料契約下的純架構消融。

## 預先固定的執行設定

| 項目 | 設定 |
|---|---|
| seed | `202712060601` |
| 架構 | 896→256，線性、無 bias |
| optimizer | AdamW，lr `1e-3`，weight decay `1e-4` |
| temperature | `0.1` |
| pair pool | 每序列平衡抽樣 393,216 對，fp16 暫存；每 epoch 重新洗牌 |
| epochs / batch | 最多 15 epochs；每 batch 512 對 |
| stopping rule | 達 9,000 訓練 GPU 秒後完成當前 epoch 即停止；本次完成 15 epochs，35.18 GPU 秒 |
| encoder | pinned ViT-B-16-plus-240，layer-12 patch tokens，權重 SHA 驗證 |
| forward 上限 | DEV-A encode + smoke + DEV-B encode 合計 ≤200,000 |
| GPU | 取得 `gpu_slot5.lock`；每程序 memory fraction 0.08 |

## E13 評估與統計

E13 固定 113 條 DEV-B 序列、50 groups；按照 S4_MAIN 相同視窗、reference 上限 400、k=3、重疊排除與點分數 readout。輸出 VUS-PR（sw=100）、AUC-PR、top-1；比較組為 X12、PW12、L1、L2-PW、MP。另對 X12/PW12 與 S4_MAIN E13 anchor 做逐序列 parity 檢查。

統計單位為 group：先在每 group 內對序列取平均，再以 group 為單位做 10,000 次 bootstrap，seed `202712060701`。報告 ALL、UCR、nonUCR 的方法平均與 L1/L2-PW 對 X12/PW12 的配對差值及 95% percentile 區間。

## 結果

已完成 smoke（1 forward、0.371 GPU 秒）、DEV-A token encode（71,869 forwards、1,133.322 GPU 秒）、投影訓練（15 epochs、35.18 GPU 秒）及 DEV-B 評估（26,932 forwards、2,300.537 GPU 秒；encode 776.349、scoring 1,524.188 秒）。第一次評估在讀取首個 DEV-B ZIP member 前，因 E13 名稱缺少 `.csv` 後綴而失敗，未執行影像 forward；修正成員解析後成功重跑。失敗紀錄見 `eval_attempt1.log` 與 Stage 4 ledger。

逐序列結果及完整 group 統計另存 `e13_learn_per_series.csv`、`e13_group_means.csv`。下表是本次重算的 group 等權平均。

| 分層（groups） | 方法 | VUS-PR | AUC-PR | top-1 |
|---|---|---:|---:|---:|
| ALL（50） | X12 | 0.6541 | 0.4836 | 0.8467 |
| ALL（50） | PW12 | 0.7094 | 0.5245 | 0.9252 |
| ALL（50） | L1 | 0.4255 | 0.2506 | 0.7531 |
| ALL（50） | L2-PW | 0.6212 | 0.4582 | 0.8852 |
| ALL（50） | MP | 0.4011 | 0.2400 | 0.5683 |
| UCR（13） | X12 | 0.4532 | 0.4852 | 0.6411 |
| UCR（13） | PW12 | 0.6385 | 0.6651 | 0.7893 |
| UCR（13） | L1 | 0.3281 | 0.3001 | 0.4349 |
| UCR（13） | L2-PW | 0.6399 | 0.6702 | 0.7893 |
| UCR（13） | MP | 0.4311 | 0.4041 | 0.6474 |
| nonUCR（37） | X12 | 0.7247 | 0.4830 | 0.9189 |
| nonUCR（37） | PW12 | 0.7344 | 0.4751 | 0.9730 |
| nonUCR（37） | L1 | 0.4597 | 0.2332 | 0.8649 |
| nonUCR（37） | L2-PW | 0.6146 | 0.3837 | 0.9189 |
| nonUCR（37） | MP | 0.3906 | 0.1824 | 0.5405 |

### 主要指標 group-bootstrap 差值（VUS-PR）

以下為相同 group 配對差值，95% percentile CI；完整 3 指標與 ALL 分層另見 `e13_group_bootstrap.csv`。

| 分層 | 對照 | L1−基線（95% CI） | L2-PW−基線（95% CI） |
|---|---|---:|---:|
| UCR | X12 | -0.1251 `[-0.2955,+0.0159]` | +0.1867 `[+0.1132,+0.2613]` |
| UCR | PW12 | -0.3103 `[-0.4555,-0.1838]` | +0.0014 `[-0.0340,+0.0461]` |
| nonUCR | X12 | -0.2650 `[-0.3694,-0.1596]` | -0.1101 `[-0.1998,-0.0190]` |
| nonUCR | PW12 | -0.2747 `[-0.3763,-0.1793]` | -0.1198 `[-0.1938,-0.0574]` |

### Baseline parity（逐序列，n=113）

與主模型 `S4_MAIN/e13_devb.csv` 相比，X12 的 top-1 113/113 完全一致；VUS-PR 有 109/113 在 `1e-6` 內，平均／最大絕對差 `1.66e-7`／`9.19e-6`；AUC-PR 有 90/113 在 `1e-6` 內，平均／最大差 `2.15e-6`／`7.70e-5`。因此 X12 高度重現，但非逐位完全相等。PW12 top-1 亦 113/113 一致；VUS-PR 最大差 `5.27e-4`、AUC-PR 最大差 `3.13e-4`，高於 X12 的差異，但 group 均值與 anchor 相符至四位小數。

## 可重現性與交付物

- 訓練程式 SHA-256：`655600b60101e7c9a603c7300f9fbbb2795785e39b1db5986f3f450435d1338b`；修正後評估程式 SHA-256：`a376b141ceacabfefbd96c5dd48ff3c2a790b087e9192c5ec18cf41d84ed3cbc`
- Encoder source `0be0fc5`；ViT-B-16-plus-240 權重 SHA-256 `8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba`。
- group bootstrap 與 parity 分析：[`analyze.py`](analyze.py)，SHA-256 `82442a31e476803deea09c829ed3b14d013214911d5dc358d5aa2b08bce31bda`
- 凍結 E13 清單：[`e13_list.csv`](e13_list.csv)，SHA-256 `a9aab5647583f70f2e2e7c851b07aaaa2ff6a11332ce2ce924f2bdd05c839cfb`
- VUS-PR helper：[`tsbad_basic_metrics_v1_5.py`](tsbad_basic_metrics_v1_5.py)，SHA-256 `1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707`
- 遠端 checkpoint 本體與逐點分數留在 `~/core2612/S4_LEARN/`；本機只取回摘要、CSV、ledger 與雜湊。
- DEV-A 資料 SHA-256 `45a0ffaa390891e90f794161e0eee7a803b6885305d205d3a4c95bb40dd6a658`；token manifest SHA-256 `3d38001840e4fab5f385762b9d30b9364abbdc8557ce9b8efeba624952c24cc6`。
- pair pool SHA-256 `a8820483c96760e51625db145a0dec7807d808e32cbedee1b8dc0300d29cabef`；checkpoint 本體留在遠端。
- 遠端套件版本：torch 2.13.0、open_clip_torch 3.2.0、numpy 1.26.4、scipy 1.16.3、pandas 2.3.3、scikit-learn 1.7.2、matplotlib 3.10.7、Pillow 12.0.0。
- DEV-B CSV SHA-256 `4c510b5494507c0caf4b1eb14f97fa389d7e36f414236515ab4c94bf4da1f2f0`；joined per-series CSV SHA-256 `c6190a6737c34191e58c6a9998267d9e09da2558055ce50a697f918a0e8611a3`。
- Group means SHA-256 `19a524246327322e4ea5d38e4d03b6bebc76dd4eba7320acf2b5283c1f46af49`；bootstrap CSV SHA-256 `1cf095e7f6e24bffd3eceb0d4416ee678b7c5d8807b25d5edb38ed420596871a`。
- Anchor parity JSON SHA-256 `40dc8a11f5fb78c98a52f736888567a17ebbf651305caefb50ac0d364b577889`；遠端 score-manifest SHA-256 `ebbeb6867549ac61d99ebb8f598ff005cb7c0dff331d2d844daaacef499b53b8`（逐點 scores 留在遠端）。
- DEV-B 輸入 hash `f0556481921006c3a100d24c9bd3f83b39d6a9b81a1d228a6bcee8998a607a82`；ledger 輸出 hash `0a28056d3480c9fe5a30e3abf374ef5be2d017449c29fc90681e73653979cfed`。
- 成功評估 26,932 forwards；含 DEV-A encode 71,869 與 smoke 1 forward，共 98,802。成功任務 GPU 計時合計 3,469.41 秒（含 encode、訓練、DEV-B encode/scoring）。

## 結論

- 【事實】本次 E13 的 L1 與 L2-PW ALL VUS-PR 都低於 PW12；L1 整體退步。L2-PW 在 UCR 與 PW12 相當，但在 nonUCR 明顯落後。
- 【推論】結果不支持「本次跨序列自監督投影能整體超越每序列 PW」。L2-PW 對 PW12 的 ALL VUS 差為負且 95% CI 不含零；UCR 差接近零，nonUCR 差明顯為負。
- 【推論】資訊契約不同：若 L1/L2-PW 勝出，也僅支持 DEV-A label-free 跨序列學習於此 E13 設定有效，不代表相同資訊量下架構勝過 PW。
- 【假說】投影 InfoNCE 學得的對齊不等同異常導向表示；L2 的逐序列 whitening 恢復部分 UCR 排序能力，但跨來源 nonUCR 泛化不足，需另做獨立驗證。
