# S8_VLM G0 ledger and G1 packet contract

All executable checks here use synthetic arrays and generated PNGs only. Nothing
loads DEV/EDB data, calls a model, or contacts a service.

```bash
python3 -m pytest stage8/agents/S8_VLM/test_*.py -q
python3 stage8/agents/S8_VLM/packet_contract.py
```

- `g0_ledger.py` performs the 1% fixed-window selection without accepting labels,
  then joins labels and annotations afterward for event/error diagnosis.
- `packet_contract.py` builds the B2/V0/V1 OpenAI-compatible request payload,
  rejects label/oracle fields, enforces a keep/reject-only response, and computes
  the 216-call ceiling.
- `resource_guard.py` is a fail-closed RAM/GPU preflight for a future service
  startup. It only reads `/proc/meminfo` and `nvidia-smi`; it never kills or
  changes another process.
- `G0_IMPLEMENTATION_REPORT.md` records the synthetic-only implementation
  boundary and current result.
- `VLLM_SERVICE_PLAN.md` is a plan, not an installation or launch instruction
  executed in this work.

The code is infrastructure for a future DEV audit, not evidence that a G0
analysis on real data has been run. See `../../PREREG_VLM_DRAFT.md` for the
conditional G1 design.
