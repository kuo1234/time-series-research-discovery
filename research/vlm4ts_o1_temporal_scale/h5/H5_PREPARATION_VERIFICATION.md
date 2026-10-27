# H5 R1–R4 preparation verification

2026-10-26。**PREPARATION_ONLY / PRIVATE_RUN_NOT_AUTHORIZED / LIVE_RUNNER_NOT_IMPLEMENTED**。本次未登入kuo、未開私有cache/labels、未計算真實方法品質、未encoder forward、未掃新資料，沒有合成異常標籤。

Root獨立執行本地既有temporary venv：

```text
/tmp/o1-h4-verify-venv/bin/python -m pytest -q \
  research/vlm4ts_o1_temporal_scale/h5/test_h5_cpu_contracts.py \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_cpu_harness.py \
  research/vlm4ts_o1_temporal_scale/h4/test_h4_barriers.py
57 passed, 16 subtests passed in 0.22s
```

其中H5有24 tests／7 subtests，既存H4有33 tests／9 subtests。沒有執行其他研究的quality tests。H5 tests使用固定數值maps、window indices與component support；`null`/NaN只是NOT_OBSERVED，不是event labels。環境沿用local Python3.14.6／NumPy2.5.3，沒有Torch；未安裝新依賴，不代表kuo device/dtype/live source整合。

| 規格 | 實際驗證 | 不可升級的界線 |
|---|---|---|
| R1 | 直接呼叫未變P0 local_stitch_align、constant-one maps，在同一K10集合的固定含邊界格點（排序僅變優先順序）上，8/10為224/280；.8先天可通過，明列nonprotective | 不是讀五條真實coarse重新選窗；不證明任何事件覆蓋 |
| R2 | 固定8＋2 unique-view ledger；new/new、new/verify、verify/new、verify/verify；G3m獨立paid-anchor callback與series/round SHA priority；unmatched→NOT_COMPARABLE無替代；duplicate、off-origin/非整數peak、q-chain、越預算／unsupported payload拒絕；0verify不歸功reliability | 沒有實作完整G_verify objective、完整renderer-mask eligibility、cache-access broker、主方法／G3/G4/G5 runner、global NO_ACTION gate或labels barrier；callback契約測試不是私有I/O封鎖證明 |
| R3 | 4×1三branch不同row峰值：map-first top1=4、錯誤1D平均=12；4→8非identity bilinear固定代數map為[4,4,4,4,4,3,1,0]，檢查融合前後2D map及最終1D；diagnostic branch向量不冒充official f | callback mock不是Torch bilinear/source scoring parity；branch matching、harmonic aggregation、device/dtype、完整P0時間mask整合未跑。helpers為float64 algebra，live必須保留原dtype |
| R4 | q-only stable不獨立admit；anchor stable與pair gate不同；只採anchor∩q、pair min、空交集/peak距離或rank失敗拒；先選closest/earliest q再檢查交集，不fallback；重疊pointwise max具order invariance；宣告peak須為實際earliest argmax，missing不填normal | helpers接收已建構J：strict f>τ的component construction、coarse union/TP/FP、完整threshold ledger與alert evaluator未實作／未跑；角色仍須由未來sealed runner的action ledger供給 |

公開來源核對：透過GitHub讀取上游model_utils.py@0be0fc5，SHA-256 `1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3`，Git blob `1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8`；核對每column top-ceil(.25H)的非線性聚合。未複製上游程式碼到repo、未修改P0/FC/H4。

獨立read-only複審在seal前指出並已修正：SHA prefix與文件不一致、paid peak可越出原anchor、post-bilinear只查shape未查數值、q partner先濾交集造成隱藏fallback，以及fixture peak宣告不是argmax、coverage fixture未明列同一K10/S10集合。新增相應回歸測試後，reviewer獨立觀察H5 24／7 GREEN，無剩餘material code finding。這是開發期契約修正，沒有發生私有run或用結果救方法。

[H5_CPU_SEAL.json](H5_CPU_SEAL.json)綁定本次scope；seal本身由Git commit固定。測試沒有驗證live authorization、remote HEAD、O_EXCL claim、OS watchdog或真正Torch/cache/evaluator。後續必須先完成並封存可review的完整runner、通過negative barriers，再由owner明確授權單次五cache CPU kill-test；現在無grant/claim/run。H4兩次claim、全部歷史結果原樣保留，PR21 Draft，Issue20 open。
