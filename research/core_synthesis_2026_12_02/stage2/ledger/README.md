# Stage 2 計算 ledger

## Canonical Stage-2 ledger（V1′ 起）

所有新 Stage-2 forward runner 必須使用 `canonical_ledger.py` 的遠端
`~/core2612/S2_LEDGER/canonical_ledger.jsonl`。遠端 `canonical.lock` 是唯一
cap-check＋reservation lock；本機 `canonical_stage2.jsonl` 只作同 `batch_id`
的 append-only mirror。舊的 per-agent coordinator 不得用於新批次。

- 硬上限：全階段 9,520 forwards；探索（含 smoke、M、D、重試）7,000；
  phase cap：smoke 60、M 2,450、D_main 1,400、D_sham 1,400。
- `confirm` 預設 cap 2,520；探索不得借用此保底額度。
- Pilot 結束後若有未用探索額度，可由主模型在 canonical lock 下追加且僅追加
  一筆 `event/type="allocation"`，欄位含 `phase="confirm"`、新的**累積**
  `cap`、`approved_by="root"`、凍結 prereg 的 `prereg_sha256`、及
  `pilot_closed=true`。cap 不得大於 allocation 當下 `9,520 − 全部已用／預留`，
  也不得低於 2,520；必須在任何 confirmation reservation 前登記。無 allocation
  時 cap 固定為 2,520。此 allocation 與 forward reservation 在同一遠端 lock
 保護下驗證並 fsync；allocation 後探索 phase 關閉，不接受新探索 reservation。
- 保留未結案 job 的 GPU-device-hour reservation；結果／中止不得回收已計
  forwards，實際 GPU 時數只按 reservation 內的實際值結案。
- 歷史 182 forwards 以一筆來源 SHA 綁定的 exploration `history_import` 計入；
  新 events 的本機鏡像與遠端以 event/batch ID 核對，不一致即 fail closed。

唯讀查詢（列全階段、exploration、phase used/reserved/cap，及若 pilot 此刻結束
時最多可給 confirm 的總 cap）：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 research/core_synthesis_2026_12_02/stage2/ledger/ledger_status.py
```

只有主模型在 pilot 確實結束後才可使用一次性 allocation 命令；此命令不會
自動由 runner 呼叫：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 research/core_synthesis_2026_12_02/stage2/ledger/allocate_confirmation.py \
  --cap <new-total-confirm-cap> --approved-by root \
  --prereg-sha256 <frozen-prereg-sha256> --pilot-closed
```

## Legacy Round 1 ledger（歷史唯讀）

以下格式僅說明既有 per-agent ledger，不能作為新 Stage-2 runner 的 cap
coordinator。新批次一律使用上面的 canonical ledger。

- Round 1 每代理保存 `<代號>.jsonl`，遠端鏡像位於
  `~/core2612/S2_<代號>/ledger.jsonl`。
- 歷史 ledger 可能含單列紀錄，或各自鎖目錄的兩階段
  `reserved`／`ok`／`failed` rows；各代理鎖不能保護跨代理總 cap。
- **保守計數**：每一次 ViT forward（含同一影像在不同 attention 介入下的
  fork、smoke、parity 重編、失敗重試）計 1 次 encode。
- Round 1 彙總仍見 `TOTALS.md`；Stage-2 即時額度以 canonical status 命令為準。

| 代理 | 配額（forward） | 用途 |
|---|---:|---|
| S2C_forkenc | 200 | parity smoke、fork encoder 測試、throughput |
| （其他） | 0 | 預設無配額 |
