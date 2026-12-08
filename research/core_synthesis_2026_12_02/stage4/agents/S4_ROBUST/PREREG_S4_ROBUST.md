# S4_ROBUST 預登記（短版）

登記時間：2026-12-07；執行前凍結。資料只用 DEV-A 的 `e20_list.csv`（最多 289 條：MULTI/UCR/NONUCR），不讀 DEV-B 標籤。僅讀既有 layer-12 token cache，cache miss 即跳過並記錄；不做 encode。

## 問題與主要判準

比較 H_R（異常窗污染 per-position mean/Σ）與 H_K（重複異常在 k3 被參考副本解釋）。沿用 OEWK-P、時間重疊排除、均勻參考 R≤400、i96 P-only readout 及 mini-lab VUS-PR（sw=100；非官方 harness 數值契約）。

- **主要對比**：MULTI 層 `T-PCW_k3(q=10) − PCW_k3`，以 group 等權的 paired VUS-PR 差及 10,000 次 group bootstrap 95% CI 報告。
- **次要安全性判準**：UCR 層同一差值；若 95% CI 下界 > −0.02，視為未見超過 0.02 的實質惡化；若 CI 上界 < 0，另標記為統計上顯著變差。此判準不改主要結論。
- 對照必須同時列 `raw_k3`、`raw_x30`、`PCW_k3`、`PCW_x30`；所有結果分層 MULTI/UCR/NONUCR。

## 無標籤排序及變體

每序列用全序列窗口 layer-12 **raw** token，按 E20 規則最多均勻取 400 個參考窗、排除時間重疊。每窗的 raw-x30 排序分數定為 225 個 patch 位置上「各位置最小 ⌈0.30c⌉ 個可用參考窗距離之平均」再跨位置平均；`c` 是該查詢窗可用參考窗數。最高分優先，並列以窗索引小者優先。q∈{5,10,20} 排除 `ceil(q*n/100)` 個最高分窗，且至少保留 2 窗（不足則記為無法估計，不改用標籤）。

- **T-PCW(q)**：依上述 raw-x30 排序移除 q% 窗，只以保留窗估計每位置均值及 pooled covariance；λ=.1 ZCA；轉換並評分全部查詢窗。參考集不因該步而去污。
- **IR-PCW(q)**：初始化為全窗 PCW；依前一輪 PCW-x30 窗分數重排、去除 q%、重估統計量並重算分數，重複兩次；主要列第二次擬合所得模型，第一輪作診斷。
- **SP-REF(q)**：Σ 仍用全窗 PCW 統計量；只把 raw-x30 最高 q% 窗從參考候選池移出，查詢窗仍全部保留。
- **2×2 因子消融（q=10）**：PCW 全Σ/全參考、T-PCW Σ/全參考、PCW 全Σ/SP-REF、T-PCW Σ/SP-REF。每格都報 k3 與 x30，以分離統計污染與參考污染。

## 統計、完整性與限制

逐序列報 VUS-PR、AUC-PR；以 `group` 先在組內平均，再等權抽樣組做 10,000 次 paired bootstrap（固定 seed `202712070401`），分層報告差值及 CI。原始 baseline 若與已存 E20 結果有差異，先報 parity 差異，不覆蓋既有資料。保存逐窗 patch-grid 距離分數、逐序列 CSV、bootstrap 對比 CSV、cache miss 與版本/hash；token/逐窗陣列只存遠端 `~/core2612/S4_ROBUST/`。

本次是已曝光 DEV-A 的方法診斷，不是獨立確認。E20 的「等近鄰數」分解作 H_K 對照；不得把 H_R 排除與 H_K 排除視為互斥因果，因兩者可能同時成立。若計算資源未釋出，只先做不超過 20 條、按 strata 及窗口數 label-free 選取的 pilot，結果僅供可行性及程式 parity，不作定論。

## 執行期授權增補（2026-12-07；不追溯改寫原始預登記）

原始規則為 cache miss 跳過、零 encode。全清單 shard 啟動後，owner 明確授權只為遠端 cache 缺少的 `e20_local_only_series.csv` 白名單補建既有 layer-12 token：該表共 41 條，其中 2 條已在遠端 cache，實際補建上限 18,000 forwards；不得 encode 清單外序列。啟動前由 shard miss 清單核對出 39 條、17,120 個窗口。新 token 寫入共用 `~/core2612/S4_MAIN/lab_remote/cache`，每個 `lab.tokens()` 呼叫使用 ledger `agent=S4_ROBUST`、`purpose=E20 local-only series remote cache fill`。此為明確授權的執行期例外，不改變排序、評分、主要對比、bootstrap 或其他方法設定；目前兩個 shard 首輪作業完成或到時限釋放既有 GPU slot 後才執行補 cache，再以單一 GPU runner 接續完整清單。
