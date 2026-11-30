# I100 R6-B｜偏離紀錄（append-only）

## D1（2026-11-30，C 段結果產出後、加入前）事後 τ(c) 示意臂

B 段主判定為 `NOT_IDENTIFIED`（BASE_LMP、c1：LOBO MAE 比 0.844 > 0.70；留出 SPIKE4_a5 時 2.51），依 PROTOCOL §5 不跑正式 τ(c) 臂。為說明「即使硬擬合會怎樣」，另加**事後** `PH_c1`、`PH_c3`、`PH_kappa`（與 §5 第 4 項同一分箱縮減規則；κ 是 oracle，不可部署），並在留出 base×強事件類型的切分下重評 FAR。這些臂不參與任何判定，只作示意。

## D2（2026-11-30，加入前）依文獻報告補入的控制

文獻子代理（`LITERATURE_R6B.md`）把下列列為必做對照；並已核對 VLM4TS@`0be0fc5` `src/evaluation/evaluation_utils.py` 的門檻實作（全域 μ+z·σ 或 median+z·MAD，z=Φ⁻¹(1−α)，MAD 未乘 1.4826；另有 T/3 視窗、步長 T/10 的 sliding 局部門檻）。補入：

- `VLM_MS`：μ+z·σ（上游預設，不平滑，分數不變）。
- `VLM_MED`：median+z·MAD（上游 `method="median"`）。
- `TMS`：μ+k·σ，k 在訓練 N0/N1 上使合併 FAR=α（與 TMAD 同一校準規則）。
- `TSELF`：序列自身全部分數的 q(1−α)（SPOT/robust-quantile 類自身尾端的最簡版；名目上任何序列都被標出約 α 的點）。
- `TCRC`：序列為單位的經驗風險控制，τ 取使訓練 N0/N1 逐序列 FAR 平均 ≤ α 的最小值。有限樣本 CRC（損失上界 1）需 (n·R̂+1)/(n+1) ≤ α，n=58 時 1/59 ≈ 1.7% > 1%，無法認證 α=1%，故只報經驗版。
- `VLM_SLIDE`（描述性、**超出每序列單一 τ 的契約**）：上游 sliding 局部 μ+z·σ。評估時以 s−τ(t) 與 τ=0 交給同一 evaluator，告警規則（嚴格 >、±8 命中、coverage、episodes）完全相同；只用於檢驗局部門檻對 halo 的作用，不作為本輪候選。

## D3（2026-11-30）真實資料範圍

REAL 只做 A 段的 label-aware 配對診斷：門檻為同序列 BASE 的非事件 q99（#95 phase 1 的做法，不可部署）。注入序列的 c1 由 meta 精確還原為 κ_own·R_full0/(κ_q·R_q0)，不需重建原始序列。`art_increase_spike_density`（NAB_Art，BASE c1=1.000，近常數退化）單獨標記並自摘要排除；保留在逐列檔中。自然序列 366 條沒有合法正常校準集，本輪不做門檻轉移。

## D4（2026-11-30）實作修正與重放

- 近常數保護：PROTOCOL §4 的保護原本只比較分母與 ptp，對完全常數的序列（detrend 後只剩 ~1e-16 的浮點雜訊）會回傳 1.0。單元測試抓到後，改為 ptp ≤ 1e-9·max(1, max|x|) 時三個代理皆為 NaN。修正後重算 SA/DV 全部代理，最大差 7.1e-15，結果不受影響。
- 互動分析中 ORACLE 門檻從 CSV 讀回，浮點精度損失使門檻略低於第 99 百分位點，每條序列多算一個告警點（例：0.972% → 1.042%）。正式結果全部來自 `code/r6b_analysis.py` 從原始分數直接重放；其餘方法的互動與重放結果逐值一致（≤ 4e-15），ORACLE 的 recall／coverage 也一致。
