#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/agents/S4_BLINDV"
LEDGER="/Users/kuo/Desktop/code/tsrd-core/research/core_synthesis_2026_12_02/stage4/ledger/stage4_ledger.jsonl"
REMOTE="kuo"
REMOTE_ROOT="~/core2612/S4_BLINDV"

# Wait for the remote finalizer's completion/failure marker, then copy only
# S4_BLINDV artifacts into the intended Stage 4 worktree.
ssh -o BatchMode=yes -o ConnectTimeout=30 "$REMOTE" \
  'tail -n +1 -F ~/core2612/S4_BLINDV/out/results/finalize.log | grep -m1 "FINALIZATION_" >/dev/null'

mkdir -p "$ROOT/out"
scp -r -o BatchMode=yes -o ConnectTimeout=30 \
  "$REMOTE:$REMOTE_ROOT/out/vit4ts" "$ROOT/out/"
scp -r -o BatchMode=yes -o ConnectTimeout=30 \
  "$REMOTE:$REMOTE_ROOT/out/baselines" "$ROOT/out/"
scp -r -o BatchMode=yes -o ConnectTimeout=30 \
  "$REMOTE:$REMOTE_ROOT/out/results" "$ROOT/out/"
scp -o BatchMode=yes -o ConnectTimeout=30 \
  "$REMOTE:$REMOTE_ROOT/out/ledger_pending.jsonl" "$ROOT/out/ledger_pending.jsonl"

python3 "$ROOT/sync_ledger.py" --pending "$ROOT/out/ledger_pending.jsonl" \
  --ledger "$LEDGER"
echo "S4_BLINDV artifacts and ledger synchronized to $ROOT"
