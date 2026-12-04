# S2B Follow-up 1 預註冊

**狀態：** 本檔與 SHA-256 在執行任何 follow-up 候選／機制指標前凍結。DEV 僅作探索；0 新 encode、0 forward；不存取 CONFIRM。

## 機制診斷：ORACLE_GOLD 2×2（純診斷、label-aware）

對 S/WS 的 gold strong span±8 mask、現有 I1 reference-c c̃ LMP、TILE／NUM 分支各跑四臂：

- **保留事件／尺度凍結**：patch mask 外 LMP 為 c̃、mask 內保留原 LMP；對 patched LMP 使用原始 LMP 全序列 median/scaled-MAD，frozen 不重估。
- **保留事件／尺度重算**：相同 patched LMP，改用 patched LMP 自身 median/scaled-MAD。這是標準 `ORACLE_GOLD` 對應臂。
- **不保留事件／尺度凍結**：全序列 LMP 均換成 c̃，仍用原始 LMP median/scaled-MAD。
- **不保留事件／尺度重算**：全序列均換成 c̃，使用 patched LMP 自身 median/scaled-MAD。

兩因子主效應以四格配對 base means 的 Shapley 平均差計算，並另報交互作用。local 分支固定使用自身 full-series robust-z；fusion 固定等權 ZFUSE。此分析量化 gold mask 保留效應與 LMP 尺度效應，不是部署候選。MAD 比值為 `scaled_MAD(original LMP) / scaled_MAD(gold-patched LMP)`。

## 凍結的三個 label-free 新融合規則

全部透過同一 `candidate(cond_inputs)` 介面對 144 條件執行；候選輸入限 LMP/view scores、TILE／NUM 分數、raw 序列、global view 座標與 other-five-base N0/N1 閾值。不得傳入條件 ID/type、labels、c̃ 或 c̃ 可用性。三規則各配 `DET_TRIM`／`CP_SEGMENT` masks 與 TILE／NUM，合計 12 個 score arms。

1. **SEGPRESERVE**：先依同 mask 對遮罩外可及點做 VIEW_EXCLUDE LMP，算標準 ZFUSE；只在 mask 內令 `final=max(fused, rz(original LMP))`，遮罩外維持 fused。
2. **SCALE_SAFE_VIEWEX**：同一 VIEW_EXCLUDE LMP；其 LMP robust-z center/scaled-MAD 只以 `~(mask ∪ context_reachable)` 的原始 LMP points 計算，套用於整條 view-excluded LMP。local 分支維持 full-series robust-z，最後固定等權 ZFUSE。safe set 少於 240 點或 scaled-MAD≤1e−12 時，fallback 到普通 full-series robust-z。
3. **OR_VIEWEX**：以 VIEW_EXCLUDE LMP 和 local score 各自 full-series robust-z，逐點 `max(rz(view-excluded LMP), rz(local))`；作為局部證據 OR 對照，不訓練權重。

理由：上一輪 view exclusion NUM 是最強 score-only anchor，但 NUM 融合損失 S-only inner64；SEGPRESERVE 直接檢驗事件 evidence 保留，SCALE_SAFE_VIEWEX 檢驗 halo 導致 LMP MAD 上升，OR_VIEWEX 檢驗不稀釋局部峰值的上界式 score control。三者全是零 forward 方法。

## 對照、門檻與分析

- 合法方法：`ZFUSE`、`ZFUSE_NUM`、`VIEW_EXCLUDE_DET_TRIM_NUM`、`VIEW_EXCLUDE_CP_SEGMENT_NUM`、所有新候選。
- Oracle（不可部署）：`ORACLE_CT_OLDCONTRACT`、`ORACLE_GOLD`，兩者另輸出 NUM fusion branch；所有 oracle 只作參照。
- Gate／評估閾值均按 held-out base，以 other-five DEV bases N0/N1 校準：detector 0.1%，每個完整方法各自 LOBO 1%。統計沿用 10,000 base-bootstrap、seed `202612021003`、每 base 條件等權、95% percentile CI、正／負 base 數。
- **Matched-FP label-aware 診斷另列**：held-base target 是 ZFUSE_NUM 在該 base WS 所有 event±8 外 points 的實測 FAR（使用其合法 LOBO 閾值）；各方法再用同一 held-base WS event-exterior labelled points 調 threshold 至此 target。報 weak recall、strong coverage、SHIFT inner64；嚴禁與合法 LOBO 結果混稱。
- 另報 2×2 oracle 各 arm 的 WS/S 指標、mask recall／budget、BEN_LVL／BEN_AMP／N0／N1 FAR 與 false-alarm episodes。SAME／NEAR／FAR 分層照常輸出。

**預註冊 SHA-256：** 見同目錄 `PREREG_FOLLOWUP1.sha256`。
