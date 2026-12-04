# Stage 2 新資料確認（CONF2）預先登記

狀態：**定稿**（2026-12-04，pilot 判讀後、生成任何 CONF2 資料前）。pilot 結果：Block M 路徑成立；Block D 兩個修補臂皆 `NOT_DEMONSTRATED`，故不加入修補臂（`D_INTERP` 在次要指標上的 episodes／VUS 訊號只作探索性報告，見 `pilot_results/`）。

## 1. 資料

- 生成器：`agents/S2H_confirm/s2_fixture_v2.py`，三個 i94 沒有的過程族（`ARMA21_T`、`DUALDRIFT`、`SMOOTH_SV`），事件位置隨機化，振幅依各 base 的 R_b 定標（未依偵測結果調整）。
- Seed：CONF2 `202701010001`–`202701010009`，共 **9 個 base**（三族各 3 個）；與 DEV／SMOKE／CONFIRM／H1–H3／GENSMOKE 均不重疊。預定 9×567＝5,103 forward；ledger 確認額度設為 pilot 後全部餘額 5,739（餘量供重試）。
- 每 base 27 條件：核心 24（N0、N1、BEN_LVL、BEN_AMP、W×2、S×6、WS×12，與 DEV144 同型）＋scope 3（`W|BUMP16_a0.5`、`W|VAR64_a0.06`、`W|FREQ96_a0.1`）。21 個 global view／條件，每 base 567 forward；不編 tile（故不報 `ZFUSE`／`TILE_P`）。
- 環境：遠端 `~/vlm4ts_phase_r/venv`（numpy 1.26.4、torch 2.13.0+cu130、open_clip 3.2.0、matplotlib 3.10.7），由 runtime gate 強制。

## 2. 方法

- 候選：`STITCHED_PRESERVE_DET_TRIM_NUM`（主）、`PRESERVE_VIEWEX_DET_TRIM_NUM`（＝ pilot `D_VIEWEX` 融合族）、`SCALE_SAFE_VIEWEX_DET_TRIM_NUM`（描述）。
- 對照：`BASE_LMP`（原 ViT4TS anchor）、`BASE_P`、`NUM_knn1_m4`、`ZFUSE_NUM`。
- 校準：v2 outer-LOBO——每個 held base 的 DET_TRIM gate（0.1%）與各方法 1% 門檻只用其餘 N−1 個 base 的 N0/N1 完整輸出。
- 統計：base 為單位，base 內條件等權，paired base bootstrap 10,000（seed `202701010000`），95% CI，正／負 base 數。

## 3. 假說與判定（事前寫定）

- **H1（主，重現）**：主候選 vs `ZFUSE_NUM`，沿用 followup2 的 22 項判準與容差（`agents/S2B_routing/followup2/PREREG_REPLICATION24.md` §5）。全部通過＝「新生成機制上重現」；任一失敗＝「未重現」，列出失敗項。
- **H2（次，context 歸屬）**：`PRESERVE_VIEWEX_DET_TRIM_NUM` vs 主候選：WS weak local AP 差 CI 下界 > 0，且 WS point FAR 差 CI 上界 ≤ +.01、episodes/1k 差 CI 上界 ≤ +.25、S-only 強覆蓋差 CI 下界 ≥ −.05。全部成立＝「排除含事件 view 對弱事件定位有增量」。
- **H3（次，相對原 ViT4TS）**：主候選 vs `BASE_LMP`：WS weak local AP、WS VUS 差 CI 下界 > 0，WS point FAR 差 CI 上界 < 0。強覆蓋、inner64、episodes 的代價照實報告，不設門檻。
- **Scope（只描述）**：BUMP16、VAR64、FREQ96 的 W 條件，報主候選相對 `BASE_LMP` 與 `ZFUSE_NUM` 的 weak AP、weak recall、FAR、episodes；不下確認性結論。
- 多重比較：H1 是主要確認；H2、H3 為次要，結論措辭標明「次要」。

## 4. 執行

- 生成、render、encode、評分、判定都用 `agents/S2H_confirm/run_confirm.py`；encode 經 canonical ledger 逐批預留，確認額度由主模型在 pilot 結束後以 allocation 設定。
- 任何純工程錯誤可最小修正後續跑，記入 `CONFIRM_DEVIATIONS.md`；不得改候選、判準或 base 清單。
