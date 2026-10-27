# H4 CPU protocol implementation plan

2026-10-25; base `ce6e9b6`; design [H4_PROPOSAL.md](H4_PROPOSAL.md), binding review [6398225174](https://github.com/kuo1234/time-series-research-discovery/issues/20#issuecomment-6398225174).

Goal: prepare a reviewable protocol, guarded CPU harness and algebraic no-label fixtures in one independent commit before any real-data pilot.

Architecture: pure geometry/aggregation/metric helpers separated from guarded private-data I/O. Root owns protocol, seal metadata, integration and final verification. A bounded worker owns the harness and its initial tests; independent review verifies contract and safety. Existing historical harnesses remain byte-identical.

Global constraints: no remote/private-data execution, no true scoring/labels, no new datasets, no encoder/GPU/training/synthetic anomalies; only algebraic mock/parity fixtures may execute. A/B metrics never paired across differing M12/fusion. B coverage/selection primary; identity quality descriptive. All proposed future real runs require protocol review, explicit owner authorization and a separately pushed protocol commit.

- [x] Write meaningful RED tests for coverage/mask/tie/affine/threshold, deny-by-default, one-run markers and parity; implement minimal core to GREEN.
- [x] Implement private run path with fixed five-series allowlist, sealed sources/cache hashes, zero-forward CPU adapter, all-series no-label preflight, all-series score parity before any labels; fixed budgets and no retries.
- [x] Write CPU protocol with complete outputs, ddof/ties/EWMA, P0–P3, signed interpretations, partial errors, authorization/seal contract and review-only status.
- [x] Verify algebraic fixture parity against unchanged P0 stitch source, collect actual command output; report unavailable private integration honestly.
- [x] Independent review; repair material findings, rerun affected checks; inspect final staged diff and hashes.

Final publication criterion: commit/push protocol+harness+fixtures once, verify remote head and Draft PR state. Publication is verified after the commit with Git/tool receipts, not pre-recorded here as a completed future event. Do not execute the real pilot or create an authorization grant.

Review ledger: independent SPEC COMPLIANCE PASS / CODE QUALITY PASS for preparation only. Fixed before sealing: P1 official Orion pin typo; P1 missing COARSE evaluator context; P2 partial support-loss counting. No material finding remains; private integrations are explicitly unverified, not parked method results.

Review focus: lost event coverage cannot vanish from full-length metrics; interpolation must reject a missing endpoint; OWNER reference affine cannot be relabeled calibration independent; B memory pool shortage cannot silently substitute references; hash/authorization failure cannot touch labels or consume a successful run; partial post-start errors retain consumed markers and evidence.
