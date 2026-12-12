# Stage 8 local VLM service plan (kuo)

**Status:** proposed only. Do not install, download weights, or start the service
until Stage 7 Phase 1 full-pool encoding is complete. This is a Stage 8-only
exception to the otherwise-off vLLM policy.

## Candidate runtime

- Model: `Qwen/Qwen3.5-9B`, Hugging Face revision
  `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (pin the commit, never `main`).
  The Hub API identifies a 9.65B-parameter BF16 checkpoint and about 19.3 GB
  stored weights. The checkpoint is Apache-2.0.
- Server: vLLM `0.35.0`, isolated Python 3.12 environment at
  `~/vlm4ts_stage8/venv`; do not touch `~/vlm4ts_phase_r/venv`. Save the exact
  resolved dependency lock and `pip freeze` receipt with the server artifacts.
- vLLM `v0.35.0` release notes list CUDA 13.2 ARM64 wheels. The Qwen3.5 recipe
  documents the family, but its published example is a much larger checkpoint;
  **the 9B + kuo architecture/runtime combination is not yet smoke-verified**.
  Verify the installed CUDA driver, wheel tag, model architecture support, and
  image request before any G1 call. Any dependency or model change requires a
  new version receipt and new smoke.
- First run BF16, one GPU, one request at a time. Do not quantize or add model
  variants in G1. Pin the served model alias to the same immutable checkpoint.

References checked for this plan:

- [Qwen3.5-9B Hub API](https://huggingface.co/api/models/Qwen/Qwen3.5-9B)
- [vLLM 0.35.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
- [vLLM Qwen3.5/Qwen3.6 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html)
- [vLLM serve arguments](https://docs.vllm.ai/en/v0.35.0/cli/serve/)
- [vLLM security notes](https://docs.vllm.ai/en/v0.35.0/usage/security/)

## Startup gates and resource caps

Run `python3 resource_guard.py --gpu-fractions 0.80` immediately before
starting vLLM and again after model load when exactly one GPU is visible. If
`nvidia-smi` reports multiple GPUs, pass one planned fraction per reported
device (for example `0.80,0` when only the first device is assigned). The guard
fails closed unless:

- `/proc/meminfo` reports at least **6 GiB MemAvailable**;
- current allocated GPU-memory ratios plus planned ratios sum to at most **0.95**;
- `nvidia-smi` sees every GPU and its total/used memory.

Existing GPU memory is counted even if its process is idle. Do not kill,
restart, or alter another process to pass the guard. The default planned fraction
is 0.80 for one visible GPU; if current allocation makes the combined ratio
exceed 0.95, wait or obtain an explicit lower-memory configuration approval.

Proposed initial vLLM limits, subject to a successful post-Stage-7 resource
probe:

```text
--tensor-parallel-size 1
--gpu-memory-utilization 0.80
--max-model-len 8192
--max-num-seqs 1
--max-num-batched-tokens 8192
--default-chat-template-kwargs '{"enable_thinking":false}'
```

Use a systemd cgroup with a hard host-memory ceiling of 64 GiB and a soft
`MemoryHigh` of 56 GiB **only if** the recorded kuo total RAM is at least 96
GiB; otherwise re-plan the cap rather than silently reducing the OS reserve.
Keep at least 16 GiB outside the service cgroup where hardware permits. Record
cgroup peak RSS, GPU allocated memory, startup time, and request latency. The
6 GiB free-RAM floor is a launch gate, not permission to consume all remaining
RAM.

## Network and API security

- Use kuo's internal address `192.168.65.11`; never bind `0.0.0.0`, a public
  address, or a wildcard interface. Proposed port: TCP 8000.
- Candidate source addresses observed by route inspection are lab
  `172.22.173.30/32` and lab2 `140.116.82.35/32`. Verify the source as seen by
  kuo before adding firewall rules; if NAT changes either address, stop and
  obtain the exact owner-approved source instead of broadening the allowlist.
- Enforce a host firewall allowlist for TCP 8000 to those two `/32`s and deny
  all other sources. Test the denied path from a non-allowlisted host if
  available. Keep SSH's existing policy unchanged.
- Require a high-entropy API key stored outside the repository in a root-owned
  mode-0600 service secret. Pass it to vLLM's `--api-key` at startup; never put
  it in prompts, logs, shell history, or checked-in configuration. Rotate it
  after the pilot. Limit the service account and local shell access: depending
  on the launch wrapper, the key may be visible to privileged local process
  inspection. vLLM documents that `--api-key` protects its versioned API routes,
  not every auxiliary endpoint, so the firewall is mandatory.
- Prefer TLS on the vLLM listener with a kuo-internal certificate trusted by
  lab/lab2. Do not send the bearer key over an unencrypted routed network. If
  TLS cannot be provisioned, stop; do not fall back to a public or broadly
  reachable HTTP listener.
- Disable request-body/output logging and the interactive docs endpoints;
  do not enable `--allowed-local-media-path`. Expose no media filesystem path
  to clients.

## Start, health, synthetic smoke, and stop sequence

Only after the Stage 7 Phase 1 full-pool encode completion receipt:

1. Record `hostname`, OS/kernel, `uname -m`, CUDA driver/runtime, GPU model,
   total/available RAM, GPU memory use, running processes, and current listening
   sockets. Do not modify or stop anything during this inventory.
2. Confirm `aarch64`, the exact vLLM wheel, CUDA driver compatibility, 9B model
   revision, and enough disk for checkpoint plus cache. Create the isolated
   venv and install only the pinned serving environment. Keep logs and caches
   under the Stage 8 service account.
3. Run the resource guard. If it blocks, do not launch.
4. Start the service under systemd with `Restart=no`, cgroup limits, the fixed
   internal bind, TLS, API key, and allowlist. Do not configure unattended
   restarts that might compete with later Stage 7 work.
5. Check `GET /health`, authenticated `GET /v1/models`, then send one
   synthetic 64×32 PNG plus a fixed keep/reject prompt using the same request
   schema as `packet_contract.py`. Verify a parseable JSON response, no label
   fields, one request only, and no fallback. Save the request/response hash,
   model/revision, server logs with secrets removed, latency, memory, and
   resource-guard receipts. This is a compatibility smoke, not a model-quality
   result.
6. From lab and lab2, test TLS certificate verification, `/health`,
   authenticated `/v1/models`, and one synthetic image request; verify the
   observed source IP and request ID. Also test missing/wrong API keys (401)
   and a non-allowlisted source (blocked). Never use DEV/EDB data in this
   connectivity smoke.
7. Stop the service explicitly after smoke or a G1 batch; verify port 8000 is
   closed and GPU memory returned. Do not kill another process if shutdown
   fails—escalate and preserve logs.

## Current readiness

The current read-only checks found kuo reachable at `192.168.65.11:22` from
lab/lab2 while TCP 8000 was closed. Neither lab nor lab2 currently has vLLM,
Transformers, or the pinned Qwen3.5-9B snapshot cached. At the time of the
resource check, lab2 had about 8.7 GiB of GPU memory allocated; lab had no
`nvidia-smi`. No package was installed, no checkpoint was downloaded, and no
server was started. Consequently, model-level and end-to-end connection smoke
remain pending.
