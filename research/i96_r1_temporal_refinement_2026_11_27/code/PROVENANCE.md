# 程式來源與平價紀錄

## 自 #95 分支沿用（唯讀證據，未修改）

來源：`origin/research/i94-weak-anomaly-rescue-2026-11-27` @ `7affc7d8f179b61f20b0818812f8fb4d30b0a83f`，路徑 `research/i94_weak_anomaly_rescue_2026_11_27/phase1/eval_fixture/`。逐字複製到 `vendor_i94/`，未做任何修正。

| 檔案 | sha256 | 用途 |
|---|---|---|
| `i94_eval.py` | `62690409166f13cf8001a5cc0c5126bffd46c65dca23357d9837f6d6f311f11d` | tie-aware AP、local/halo/masked AP、VUS-PR、recall@FAR、FAR、base bootstrap |
| `i94_fixture.py` | `32634634817d82765d116e4f81166e45af7ba2ae529dddb886f2a25ab0484300` | DEV 夾具（DEV 種子 202612010001–10；CONFIRM 202612020001–10 **未觸碰**） |
| `i94_pipeline.py` | `ac1d3472c357f0cb6c59ed53e91f2f8d293aae316b3c3b6d1305569ad8c1128c` | OWN normaliser、上游 renderer、BASE_LMP / M0 臂（FIXED membership） |
| `tsbad_basic_metrics_v1_5.py` | `1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707` | TSB-AD 1.5 VUS（鎖版） |
| `test_i94_eval.py` | `d551a141b19611442f077a192634d396693de0586a9241c90171bcd3a2f63fce` | 原評估器測試 |
| `p2x_numeric.py`（來自 `phase2_wip/cross_layer_diag/`） | `f647c77e775793c16fc346993c48f739162219f87c02e343224b6351daaa9f9a` | 真實資料數值基線（Stage C） |

#95 Reviewer 勘誤針對的是 RS_SOFT 結果解讀，不涉及上述 helper；本輪沒有使用 `i94_rctr.py`、`tp_norms.py`、`gpu_scoring.py`。

## 平價

- `BASE_LMP`／`M0_LMP`（本輪 CUDA encode + vendored CPU 打分）對 #95 封存 `kuo:~/i94_resume_547f3e9.vZVC7Q/vit_dev_baselines/scores/AR2_202612010001.npz` 的 `OWN:OEWK`／`OWN:M0`：28 個共同條件，最大絕對差 2.04e-7／5.08e-7。
- `test_i96_core.py`（kuo，11 項）：通用 15×C 投影在 C=15 時等於上游 `F.interpolate`+`stitch_anomaly_maps`（<1e-6）；`oewk` 等於獨立 numpy；窗不重疊集合 ≡ 原 `|i−j|>3`；tile 欄位與時間對齊；stride-15 stitch one-hot；自寫 forward（stride 16）等於 `encode_image()[1]`（<1e-4）；R5 stride 8/4 的 token 形狀 15×29／15×57。
- #95 數值基線分數（0 encode）由 `import_numeric.py` 轉鍵；全部 30 base × 53 條件的標籤與本輪夾具重建逐一相同。

## 程式版本與重放

| 版本 | 用於 | 與最終版的差異 |
|---|---|---|
| v1（kuo `~/i96_r1/code`） | Stage A、Stage B（只用正常序列訓練的 decoder） | `oewk` 固定 chunk=4；`stitch` 預設長度 1440；`i96_student.train` 沒有 split/tag 參數 |
| v2（`code_v2`） | `_AUG` teacher／訓練、Stage B_aug | 加入 aug split、tag、自動 chunk |
| v3/v4（`code_v3`/`code_v4`） | Stage C、Stage C 數值基線 | `stitch` 長度跟隨 starts（真實序列）；NAB 清單過濾（206 條之後，`code_history` 有記錄） |
| v5（`code_v5`＝本目錄） | Stage D，以及所有評估與彙整 | 新增 `stageD_jbu.py` 與測試 |

上述改動都不影響分數數值。用最終版重算 Stage A（10 個臂）與 Stage B_aug（6 個臂），在 `SEAS_202612010002` 的 3 個條件上和封存分數的最大差為 0；Stage D 重算的 `BASE_P_D` 與 Stage A/C 的 `BASE_P` 也逐值相同。測試：`test_i96_core.py`、`test_i96_student.py` 加上 vendored `test_i94_eval.py`，共 62 passed、3 skipped（需要 R3 封存的測試）。
