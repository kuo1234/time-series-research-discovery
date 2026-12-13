# S8_VLM G0 ledger and G1 packet contract

Unit tests use synthetic arrays and generated PNGs only. The separately gated
`build_packet_manifest.py` operational entrypoint reads P5 identity/length
metadata, stable HEADROOM `H0_x30` score members, and selected raw `Data` columns
on lab2 to freeze a label-free packet manifest. It must not be used to read
labels, metrics, or other HEADROOM arms.

```bash
python3 -m pytest stage8/agents/S8_VLM/test_*.py -q
python3 stage8/agents/S8_VLM/packet_contract.py
```

- `g0_ledger.py` performs the 1% fixed-window selection without accepting labels,
  then joins labels and annotations afterward for event/error diagnosis.
- `packet_contract.py` builds the B2/V0/V1 OpenAI-compatible request payload,
  rejects label/oracle fields, enforces a keep/reject-only response, bounds
  numeric-evidence bytes, and computes the 216-call ceiling.
- `build_packet_manifest.py` implements fixed-seed, group-disjoint D/C sampling,
  checks the full H0 score-file set for stability before reading only selected
  `H0_x30` arrays, estimates request tokens, and freezes packet/image hashes.
- `render_packet.py` is the deterministic chart renderer; it accepts signals and
  candidate intervals only, never labels.
- `resource_guard.py` is a fail-closed RAM/GPU preflight for a future service
  startup. It only reads `/proc/meminfo` and `nvidia-smi`; it never kills or
  changes another process.
- `G0_IMPLEMENTATION_REPORT.md` records the synthetic-only implementation
  boundary and current result; update it only after the separately authorized
  full-pool G0 run.
- `VLLM_SERVICE_PLAN.md` is a plan, not an installation or launch instruction
  executed in this work.

The code is infrastructure for a future DEV audit, not evidence that a G0
analysis on real data has been run. See `../../PREREG_VLM_DRAFT.md` for the
conditional G1 design.
