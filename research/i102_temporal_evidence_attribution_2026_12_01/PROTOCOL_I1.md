# I102｜I1 介入契約：固定 renderer 的事件移除（renderer-held counterfactual）

授權：Owner 在 PR #103 回覆「approve」。本檔在任何 I1 encode 與標籤彙總之前提交。Phase 1／2 的檔案不修改。

## 介入

對 P1 的每個事件條件 c（6 base × 18 = 108 條：S → c⁻ = N0，WS → c⁻ = W|weak），以 **c 的** `Own.fit(x_c)`（detrend 線、min、max）`apply` 到 x_c⁻，得到 c̃。c̃ 與 c 的 renderer 完全相同，只差強事件本身（事件區間的值，以及它與相鄰點連線的像素）。

- 只編 global（`[21,15,15,896]`），沿用 P1 契約：`pl.draw`、240×240、`core.Encoder`、layer 12、float32、batch 64、CUDA GB10、同一權重（sha256 `8fb26589…`）。
- 上限 **2,289 張**：108 × 21 = 2,268 張，外加 1 條 21 張的 encode parity smoke。
- parity：
  - 用 `Own()` 渲染全部 108 條 c，影像雜湊須等於 P1 `global_render_sha256`（0 encode）。
  - smoke：重編 `AR2_202612010001` 的 `S|SHIFT128_a3|SAME`（c 本身），與 P1 cache 比對，max|Δ| ≤ 1e-4、cos ≥ 0.9999。
  - 任一不合格就停止，不做解讀。
- 不訓練、不 render tile、不碰 CONFIRM；中斷時不重編已完成的條件。

## 估計量（臂：LMP_OEWK、LMP_M0、BASE_P）

令 s(q, r) 為 query tokens q、reference tokens r 的 stitched 分數，區域與單位同 PROTOCOL §2。原 halo 分解為：

s(c,c) − s(c⁻,c⁻) = **REND** [s(c̃,c̃) − s(c⁻,c⁻)] + **Q** [s(c,c̃) − s(c̃,c̃)] + **R** [s(c̃,c) − s(c̃,c̃)] + **I**

- REND：事件不在場時，只換 renderer 的效果（壓縮／detrend）。
- Q：query 側。在 halo 點等於視窗內 context；在事件點包含事件自身的證據。
- R：reference 污染，指 reference view 含有事件。
- I：交互作用。

另報：
- **B2'**：renderer 固定下的同時間點 E/NE DiD（以 c̃ 取代 c⁻）。
- **弱事件**：WS 在弱事件點的峰值與局部對比，分別在 (c,c)、(c,c̃)、(c̃,c) 下計算。

## 判讀規則（預先聲明）

- **reference 污染已識別**：R 在 H1∪H2∪H3 > 0 且 ≥ 5/6 base；若 |R| < 0.25·|Q| 稱「次要」。
- **query context 主導**：Q ≥ 50% 的 (Q+R+I)，且 ≥ 5/6 base。
- **renderer**：REND 在 FAR 與 halo 的符號與大小照實報告；預期為負（壓縮）。
- **一致性**：I1 的 B2' 應重現 Phase 1 B2 的符號（H1–H3 > 0）；不一致就記錄，不調整。
