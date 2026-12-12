# G1′ execution report — aborted before first model request

**Status: `ABORTED_BEFORE_FIRST_MODEL_REQUEST`.** This is a technical abort, not a G1′ result and not an `INCONCLUSIVE` statistical finding. No arm produced model output; no effect, confidence interval, or `R_del′` estimate is available.

## Completed before abort

- G0′ gate was `G0_PRIME_GATE_PASSES`. The current preregistration was S8-A4; it was not modified.
- The frozen manifest SHA-256 was `1dcb6650…bad94`. Lab2 verified all 64 global-chart hashes and 832 local-crop hashes. The Qwen4 CPU-only processor profile matched model revision `4d35041f…d029c`, selected 512×256 local crops, and reserved a maximum of 9,222 context tokens.
- Lab2 prepared the frozen 64-packet/8-repeat worklist and its 216 request hashes (`request_plan.json`, SHA-256 `9c0849ae…ef6bf0a`). This was a plan only; no planned request was submitted.
- Kuo loaded the pinned vLLM image/model, reached local HTTPS `/health` in 246.23 seconds, and passed the post-load resource gate: 41.47 GiB MemAvailable and estimated combined GPU ratio 0.604743 (limit 0.95).

## Abort and cleanup

The service supervisor then failed in its live-monitor loop with `NameError: name 'docker_memory' is not defined`: the loop referenced a helper that had been replaced by `container_stats`. The owned container was stopped and removed automatically. Kuo confirmed port 8000 closed and memory reclaimed (MemAvailable returned to 116.361 GiB versus 115.829 GiB before launch).

Lab2 rejected the failed service receipt before making any network preflight request. Therefore this attempt sent **0** lab2 synthetic-image inference requests and **0** G1′ requests; no chat-completion request/response hash rows or call log exist. The prior synthetic smoke recorded in S8-A4 is separate from this attempt. Generated API-key and TLS private-key files were removed after shutdown; neither secret value nor hash was recorded.

## Protocol and interpretation

The service briefly bound `192.168.65.11:8000`. As S8-A4 specifies, no host firewall was configured; this is a disclosed exposure limitation. The Kuo supervisor used local `/health` polling only. The lab2 client did not reach `/health`, `/v1/models`, wrong-key validation, synthetic-image inference, or the G1′ worklist.

Per the execution instruction to stop after a failed stage and not retry, the service was **not** restarted. Statistical analysis and all G1′ success/stop criteria remain unassessed. See `G1P_REPORT.json` and the referenced Kuo/lab2 receipts for hashes and run details.

## Authorized second attempt

The first attempt sent zero model requests. The owner authorized a fresh attempt. The monitor now records the existing `container_stats` memory sample, with a regression test for live telemetry. The four scripts passed pyflakes and py_compile. Lab2's isolated loopback HTTPS dry-run exercised 216 frozen requests, the synthetic smoke, B0 fallback and report generation with zero model inference. Fresh API-key and TLS files are created only after the S7 and resource gates pass.

Run `g1prime_a4_20261212_r2`; request plan `9c0849aedb4ac212377e392e3090459032e6a2400eae23ea99947bf02ef6bf0a`; ALIGN status on kuo: `~/vlm4ts_stage8/g1prime_a4_20261212_r2/g1prime_waiter_status.json`.

The waiter was moved to kuo before service launch and before any lab2 requests. The Mac waiter was stopped before the kuo waiter was released. The kuo waiter can complete and write the report pair to `~/vlm4ts_stage8/g1prime_a4_20261212_r2/coordinator/` without the Mac connection.
