# G1′ freeze proposal

**Status:** `PROPOSAL_PENDING_OWNER_FREEZE_AND_RUNTIME_SMOKE`  
**Prepared:** 2026-12-11  
**Scope:** G1′ prompt/schema and resource proposal only. No G1′ model request was
sent. This is not a freeze receipt or a result about model quality.

## 1. Frozen inputs and boundaries

- Parent: G0′ commit `aed50eb19d3ec185d662656d52b15cc5b1e07764`.
- Manifest: `PACKET_MANIFEST_S8_VLM_v2.json`, SHA-256
  `1dcb6650344f2a027629f75638899b4e2e54373620c10e8c3b8e5b070aebad94`.
- The profile covered all 64 packets and all **832** union candidates
  (maximum 34 candidates/packet; maximum fixed output `k=7`). It read only each
  selected series' `Data` column and the frozen manifest. It did not read labels,
  event types, metrics, or oracle metadata.
- B0 is the packet's frozen T1 candidate IDs. B1′ remains a deterministic
  numeric reranking and requires no VLM request. B2, V0, and V1 each receive one
  request per nonempty packet; the frozen `(64 + 8) × 3` cap remains **216**.
- Keep every candidate in the union and every packet. Do not split packets,
  truncate candidates, or silently reduce the number of local crops.

## 2. Processor-only token profile

`G1P_PROCESSOR_PROFILE.json` is the machine-readable per-packet receipt. Its
SHA-256 is
`dea0020e86cfd3d4c979e614489285e126fb51fd3de520d699a46bc6cebe5351`.
The profile driver SHA-256 is
`bced719808fae7ea6629fdffed23712cec3f8dc96b72996705f0d6cd9518f674`;
the exact-k prompt/contract SHA-256 is
`df22d85c337745cc82d5d6480228bd49e11860c119366c7a5fdd92540e984fcc`.

The profile ran on lab2 with the pinned
`Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a` processor,
Transformers 5.5.0, and CPU-only tokenization
(`CUDA_VISIBLE_DEVICES=""`; `torch.cuda.is_initialized() == false`). The
processor class was `Qwen3VLProcessor` with `Qwen2VLImageProcessor`. The Hub
cache snapshot path resolved to the requested commit. Model weights were not
loaded or downloaded; this is not a vLLM or inference smoke.

For each arm the count is the processor's input `input_ids` length plus the
frozen 192-token output reserve. Images are the actual renderer outputs.
Re-rendering reproduced every stored image hash at the manifest's original
resolution: **64/64 global charts and 832/832 local crops**. The profile
receipt records each packet's counts and image grids.

| Arm / V1 local resolution | Min | Median | P95 | Max | Packets over 32,768 |
|---|---:|---:|---:|---:|---:|
| B2 (text + numeric evidence) | 420 | 1,720 | 3,666 | 3,932 | 0/64 |
| V0 (global chart) | 853 | 1,171 | 1,655 | 1,717 | 0/64 |
| V1, 512×256 | 1,079 | 4,199 | 8,665 | 9,211 | 0/64 |
| V1, 384×192 | 1,023 | 3,415 | 6,873 | 7,307 | 0/64 |
| V1, 256×128 | 1,023 | 3,415 | 6,873 | 7,307 | 0/64 |

**Resolution recommendation:** retain the fixed 1024×512 global chart and use
512×256 for every V1 local chart. It is the highest of the three proposed
resolutions and all 64 complete V1 requests, including the 192-token reserve,
fit under `max-model-len=32768`. At this resolution the largest packet has 34
local charts plus one global chart. The lower-resolution trials are not needed
to fit context. The measured maximum has 23,557 tokens of headroom.

These are exact counts for the pinned Transformers processor and the prompt
messages below. The JSON-schema `response_format` is constrained-decoding
request metadata, not text inserted into the chat messages; the later vLLM
smoke must confirm the served endpoint handles it as expected.

## 3. Proposed exact-k request contract

The implementation draft is `g1prime_contract.py`; focused contract tests are
in `test_g1prime_contract.py`. The existing `packet_contract.py` is a
KEEP/REJECT contract and is not reused as the G1′ output parser. The new draft
reuses its candidate whitelist, forbidden-field checks, numeric evidence byte
bound, and PNG validation; it additionally rejects error-type metadata and
requires a fixed `k`-ID selection.

**System prompt (fixed):**

> Select exactly k distinct candidate IDs from the supplied candidate set for
> this complete time-series packet. Use only the supplied intervals, numeric
> measurements, and charts. The listed baseline IDs are the current B0 alerts;
> if evidence is insufficient, return those baseline IDs. Do not create or edit
> candidate intervals. Return only a JSON object with the form
> `{"selected_candidate_ids":["..."]}`, containing exactly k IDs.

The user message contains only `k`, the baseline candidate IDs, and whitelisted
candidate rows (`candidate_id`, `start`, `end`). B2 and V1 also receive the
fixed numeric summary for each candidate: reference count, median, MAD, IQR,
maximum absolute robust-z, missing fraction, and evidence ID. V0 gets no numeric
summary. V0 and V1 get the global chart; V1 additionally gets exactly one local
chart for every candidate in the union. No sequence/group identity, labels,
event boundaries, error categories, scores, or selection rationale is sent.

Use the packet-specific JSON schema in `response_format`:

```json
{
  "type": "json_schema",
  "json_schema": {
    "name": "g1prime_exact_k_selection",
    "schema": {
      "type": "object",
      "properties": {
        "selected_candidate_ids": {
          "type": "array",
          "items": {"type": "string", "enum": ["C1", "C2", "C3"]},
          "minItems": 2,
          "maxItems": 2
        }
      },
      "required": ["selected_candidate_ids"],
      "additionalProperties": false
    }
  }
}
```

The schema values above are illustrative: replace the enum with that packet's
complete candidate union and both cardinalities with its frozen `k`.

The parser independently requires exactly `k` distinct, known IDs and no
additional JSON keys. Invalid JSON, duplicate/unknown IDs, or wrong
cardinality falls back for the **entire packet** to its ordered B0 IDs. The
HTTP caller must route timeout/API exceptions through
`fallback_b0(..., reason=...)` for the same packet-level fallback. Do not retry.
Empty packets remain empty and are not called. Preserve temperature 0, top-p 1,
seed 20261211, and `max_tokens=192`.

The proposed code tests pass: `18 passed` across
`test_g1prime_contract.py` and the existing `test_packet_contract.py`.

## 4. 32,768-token cache and A6000 memory estimate

Pinned model config: BF16, 32 decoder layers, 8 full-attention layers, 4 KV
heads, head dimension 256; the other 24 layers are Gated DeltaNet. With one
active sequence and BF16 attention cache:

```text
full-attention KV
= 8 layers × K/V × 4 KV heads × 256 × 32,768 tokens × 2 bytes
= 1,073,741,824 bytes = 1,024 MiB

linear-attention state (one sequence)
= 24 × [
    (3 conv positions × (2×16×128 + 32×128) × 2-byte BF16)
  + (32 value heads × 128 × 128 × 4-byte FP32)
  ]
= 51,511,296 bytes = 49.125 MiB
```

The FP32 recurrent-state dtype follows the pinned config's
`mamba_ssm_dtype=float32`; the convolution cache follows BF16 model dtype. The
estimated persistent attention + recurrent state is **1,125,253,120 bytes
(1,073.125 MiB)** for one sequence at 32,768 tokens. This excludes model
weights, allocator/driver overhead, vision activations, prefill workspaces,
CUDA graphs, and any backend-specific padding; it is a lower-bound cache
calculation, not a measured vLLM allocation.

On the sampled lab RTX A6000 (46,068 MiB):

- `--gpu-memory-utilization 0.30` allows about **13,820 MiB (13.50 GiB)**,
  less than the checkpoint's **18,412 MiB (17.98 GiB)** of BF16 weights alone.
  It cannot serve this model on that A6000.
- Weights plus the estimated 32,768-token state imply a theoretical floor of
  about **0.423**, before runtime memory. With an explicit 2-GiB engineering
  reserve, the estimate is **0.468**. Propose **0.50 as the smallest initial
  A6000 smoke setting** (23,034 MiB target; about 3.47 GiB remains after the
  weight and cache estimates). The true runtime minimum remains unverified;
  do not lower it without a successful, resource-gated smoke.
- Candidate A6000 smoke settings after the gates below:

```text
--max-model-len 32768
--max-num-seqs 1
--max-num-batched-tokens 8192
--gpu-memory-utilization 0.50
```

The preregistration's `0.30 ≈ 36 GB` statement refers to the separate unified
memory target, not this 46,068-MiB A6000. This A6000 estimate must not be
transferred to kuo; kuo was not accessed.

## 5. Runtime smoke: blocked, not attempted

The required synthetic-image vLLM smoke was **not run**:

1. The Stage 7 Phase 1 report says the long shard stopped before completion and
   no full-pool encode was run (`stage7/agents/S7_P1/S7_P1_REPORT.md`, lines
   154–163). The existing service plan forbids installing/downloading/starting
   vLLM before that completion receipt.
2. The lab and lab2 A6000s were busy with other users' workloads during the
   inventory. On lab2, sampled use changed from 6,032 MiB / 89% utilization
   around the first profile to 7,663 MiB / 100% in the later check. This changing
   load is not attributable to the profile: it ran with CUDA hidden and verified
   no CUDA initialization. The final check found no profile/vLLM process, no
   listener on port 8000, and no model weight files in the profile cache.

No vLLM package or model checkpoint was installed/downloaded, no service/port
was started, and no operation was made on kuo. The only remote environment
created was a separate processor-profile venv/cache for CPU tokenization; it
does not replace the eventual pinned vLLM runtime environment.

Before any G1′ call, require all of the following: Stage 7 Phase 1 completion
receipt; owner approval of this prompt/schema, 512×256 common local resolution,
32,768 context, and A6000 memory setting; a safe GPU window plus passing
resource guard; pinned vLLM 0.35.0 environment lock and `pip freeze`; and one
synthetic-image JSON request to the correct packet-specific schema. Run only
that one request under the authorized user-level service, stop it immediately,
and verify the listener is closed and GPU allocation returned. Any failure is
a stop condition; it does not authorize a G1′ request or model/revision change.
