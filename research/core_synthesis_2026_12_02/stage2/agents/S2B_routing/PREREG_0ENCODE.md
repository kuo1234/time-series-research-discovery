# S2B 0-encode 候選預註冊

**狀態：** 在本代理計算任何新候選分數指標前凍結；只使用已曝光 DEV 分數快取及 deterministic numeric scorer。不得讀取 CONFIRM。
**摘要：** 全部候選接受相同介面與 144 條件 pipeline，不將條件名、條件類型、標籤、c̃ 存在性傳入候選。候選只可用當前 stitched/view score、同一 base 的原始序列、視窗位置及由其他五個 DEV base N0/N1 校準出的閾值。輸出遮罩、觸發診斷與重新 forward view 清單；本工作不執行任何 forward。

## 冻結候選（5 個規則家族；每個家族固定報 TILE_P、NUM_knn1_m4 兩分支）

所有分數融合均使用 `rz(x)=(x−median(x))/max(1.4826*MAD, std(x) 若 MAD≤1e−12)`，並以固定等權 `ZFUSE(x,y)=0.5*(rz(x)+rz(y))`。原始點分數及 local branch 僅來自既有快取／本地 deterministic numeric scorer。

1. **GATE_DET_TRIM**：LMP 超過 held-base 以其餘五 base N0/N1 pooled 99.9 百分位的連續段內，僅保留 TILE 或 NUM 同樣以 99.9 百分位閾值命中的首末區間（m=0；沿用 H3 DET_TRIM）。遮罩內保留 LMP；遮罩外、與遮罩共享至少一個 240 點視窗的點，以 local 分數取代 LMP；其他點維持 LMP。再與同一 local branch 做 ZFUSE。
2. **DECAY_DET_TRIM**：遮罩同 1。遮罩外可及點將 LMP 分支改為 `min(rz(LMP),rz(local))`；遮罩內及不可及點保留 LMP；最後仍與 local 分數做等權 ZFUSE。無可用遮罩／可及點時不衰減。
3. **VIEW_EXCLUDE_DET_TRIM**：遮罩同 1。遮罩外可及點只 stitch 不與（遮罩 ±16 點）相交的 LMP views；無可用 view 時以 local score 代替。遮罩內保留原 LMP，其他點保留原 LMP；再與 local 做等權 ZFUSE。
4. **GATE_CP_SEGMENT**：同一 LMP 99.9% 閘段內，尋找序列一階差分絕對值超過其他五 base N0/N1 pooled 99.9% 閾值的點；每段遮罩取最早至最晚變點間的閉區間，外擴 8 點；只有單一變點時以該點 ±32 點成段。無閘段內變點即不遮罩。後續分數替代沿用候選 1。
5. **GATE_HYSTERESIS**：同一 LMP 99.9% 閘段內，先用 local 99.9% 閾值作高證據 seed；若有 seed，取 local score 高於其他五 base N0/N1 pooled 97.5% 閾值的首末區間（限制於該 LMP 閘段）作遮罩。後續分數替代沿用候選 1。

候選規則不讀取 c̃；不論是否有 c̃，遮罩及 score routing 完全相同。閾值均為每個 held-out base 的 other-five-base N0/N1 校準，strict `>`。每個規則分別產生 TILE、NUM 兩個分數臂，故候選方法輸出共 10 臂；以「遮罩／routing 規則家族」計數為 5（≤8）。

## 固定比較臂與診斷

- 可部署 0-encode 對照：`BASE_LMP`、`BASE_P`、`TILE_P`、`JOINT_P`、`NUM_knn1_m4`、`ZFUSE`、`ZFUSE_NUM`。
- Oracle 參照（不可部署）：`ORACLE_CT_OLDCONTRACT` 僅於 H3 原契約允許的 S/WS（c̃ 有值）以 DET_TRIM mask 保留 LMP，遮罩外換 c̃ LMP，再與 TILE ZFUSE；其他條件沿用 H3 原分支，明確標示契約洩漏。`ORACLE_GOLD` 用真實 strong span ±8 作遮罩、遮罩外以 c̃ LMP 替換，再與 TILE ZFUSE；僅供 headroom 參照。
- 遮罩視窗預算：global 21 個 240 點視窗、stride 60；遮罩先按「±16 點 patch-footprint 擴張」再計視窗交集。gold mask 使用 strong span ±8；sham mask 使用同長度遮罩，固定 seed `202612031203`，隨機平移至不含 LMP 99.9% gate 點的位置（診斷用途，不參與評分）。
- 測試／主要統計：六 DEV base、144 條件；候選不接收 type/labels/c̃ 欄位；LOBO 評分門檻使用候選完整 pipeline 的 other-five-base N0/N1 score points pooled 1%，gate 另以正常資料 0.1%。每 base 內條件等權；paired base bootstrap 10,000 次、seed `202612021003`，回報 95% percentile CI 和正／負 base 數；WS/S SAME、NEAR、FAR 分層。

**預註冊 SHA-256：** 見同目錄 `PREREG_0ENCODE.sha256`（此檔不納入自身雜湊）。
