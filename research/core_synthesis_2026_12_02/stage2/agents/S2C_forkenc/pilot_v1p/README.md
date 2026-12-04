# V1′ formal CPU runner / gate bundle

This DRAFT bundle is deliberately separate from both the legacy
`gpu_pilot.py` entry point and the canonical ledger. It does not import a model,
query CUDA, reserve forwards, or dispatch an encoder.

From the repository root, use this same formal command in normal and optimized
Python:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py \
  --mode cpu-preflight --stub-gpu

PYTHONDONTWRITEBYTECODE=1 python3 -O research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py \
  --mode cpu-preflight --stub-gpu
```

Both invocations validate the explicit bundle under
`stage2/agents/S2C_forkenc/manifests/`, read-only reconcile the local mirror
against `stage2/ledger/canonical_stage2.jsonl` and the remote
`~/core2612/S2_LEDGER/canonical_ledger.jsonl`, and return
`dispatch_authorized=false`. Any future encode requires a separately frozen and
approved bundle; no encode mode is implemented here.

The explicit gate is in `gate.py`; safety conditions use `GateError`, never
`assert`. The optimized negative test is:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -O research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py \
  --mode cpu-preflight --stub-gpu --self-test-fail-closed
```

It must exit nonzero with the intentional fail-closed error.
