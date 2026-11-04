# E-LAYER 預註冊旁附勘誤（2026-11-04）

`E_LAYER_PREREG.md`（封存 7646e95）不直接編輯。以下勘誤只更正文字與解讀範圍，不改 scorer、規則、數字或判定。

1. **E-a（§1 第 17 行）：**「stitching (step 60 px, 0.25 row quantile)」應為「stitching（step 60 px，每欄最高 ⌈0.25·240⌉ = 60 個 row 的平均）」。封存 scorer（`run/elayer_score.py` 與 `runB/elayer_b_score.py` 的 `m0` → `ms.fuse` → `stitch_anomaly_maps(..., 4, 0.25)`；`ponly` 直接呼叫 `stitch_anomaly_maps`）實際使用的就是上游讀出；A0 對已存 FIXED 的逐序列 parity gate（≤ 1e−6）佐證這一點。
2. **E-b（arm 定義）：** A0 是 open_clip 3.2.0 最後一個 block 經 `ln_post` 的未投影 patch token；B6／B9 是 `resblocks[5]`／`[8]` forward hook 的殘差流（`o[:, 1:, :]`，`run/elayer_score.py` L27–28），**沒有經過 `ln_post`**。所以 B6／B9 − A0 同時改變深度與讀出正規化。`STAGE_B_HARM` 是既定 arm 的實測差異，**不變**；「較淺層較局部」只能作為與正規化混淆的描述。
3. 來源與完整清單：`research/vlm4ts_o1_temporal_scale/ERRATA_2026-11-04_Ea_Eb.md`。
