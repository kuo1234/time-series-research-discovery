# Compact GX P2 readiness amendment — BLOCKED_PROVENANCE

2026-10-27 · [Owner review/task](https://github.com/kuo1234/time-series-research-discovery/issues/35#issuecomment-6432172644) · parent `c8b95716a6597354d77db455a499ff6ef68f204b`.

**STOP: provenance cannot be completed under this task's no-private-input boundary.** No real private raw series, labels, cache tokens/embeddings or checkpoint bytes were read. No GPU/model forward/scorer, grant or claim occurred. This is a concrete readiness amendment with tests and fixed work identities, not approval for a probe. The actual model runner and runtime-source admission remain pending.

## One estimand decision, no grid expansion

Retain the198-image proposal unchanged. Primary estimands are geometry/reference/position sensitivity. FULL-only reversal and the context control remain secondary; shape×geometry interaction is explicitly NOT_ASSESSED. Do not claim a unique real-signal%/geometry% allocation. No new broad design phase or added cells. The original conditional interpretation, common-support metrics and low-N limitations remain in GX_EXPERIMENT_PROTOCOL.

GX_P2_MATRIX fixes concrete starts and every image/query/reference-bank identity using historical1680/4032 length metadata only. Counts: G/M144 images+108 pairs; position6+12; reversal6+6; context42+18; total198 images/144 pairs. Twelve reference banks each own12 references; same source indices in the3×3 geometry/reference crossing. Position comparisons retain fixed centered-PAD or FULL references, so absolute-position/reference mismatch is a measured negative control, not silently “matched position.” The2×2 context subset reuses already planned PAD/PAD pairs.144 logical parity pairs require up to288 native source/adapter path calls; there is no hidden free scorer pass or new encode reuse.

A3 TS2/4 queries:196,616,1036,1456. NAB art_daily_flatmiddle:490,1498,2506,3514. Reference starts and240-point context intervals are explicit in matrix; references cannot contain query28-point source content. No labels/scores selected indices. Actual input lengths/hashes are unverified: changed source length/hash must fail and return for new review, not silently regenerate the matrix.

## Implemented readiness mechanisms

- Metadata-only schema binds original source SHA, exact matrix hash, renderer/environment fingerprint, full-series normalization fingerprint, checkpoint identity/receipt, transform fingerprint, per-series source/legal-basis receipt, normalized-series digest and window-index digest. It rejects unexpected schema/payload fields and nested raw/GT/embedding/score keys. Subject data/weights are never opened; metadata assertions are not authenticated evidence of their contents. Even a consistent mock is METADATA_CONSISTENT_ONLY with execution-authorized=false.
- Optional public-source check reads only the five size/hash-pinned source paths and rejects missing, changed or symlink files. No upstream code is imported. Renderer parity extracts the verified external draw function AST with an isolated NumPy conversion stub.
- Paid-work mock pays each fixed ID before callback, allows no duplicate retries, requires the query and all12 reference images completed before a scoring pair, shares one900s deadline, preserves FAILED/late events and stops both image/scoring ownership after a failure. This is in-memory CPU test logic, not a deployed GPU watchdog or permanent claim. Future runtime still requires the outer900s/10s watchdog and an independent approved claim.
- Native parity mocks execute unchanged pinned P0 score_windows/window_vectors AST with NumPy tensor/bilinear doubles; independent adapter algebra compares raw branch support/dtype, fused-post-sanitization2D map, bilinear map and top25% vector BEFORE the common GX projection. Native differences outside the GX ROI still fail. Unexpected NaN/Inf, support/dtype mismatch or entirely unobserved time overlap fail. Only aggregate parity counts/digests are returned; no model/native tensor payload is exported. These are no-forward mocks, not a PyTorch or private-cache parity result.
- Exclusive readiness reports preserve rejected inputs/failures without echoing payloads; existing output files are not overwritten. No auth/execute CLI, no grant and no claim creation exists.

## Actual blocked result

The committed pending metadata leaves real data, normalized data, legal/source receipts, observed lengths, checkpoint audit and transform fingerprints absent. Running the metadata gate against only the verified public source checkout produced exit4, BLOCKED_PROVENANCE,27 explicit blockers; full record is evidence/P2_READINESS_BLOCKED.json. It verifies no underlying private bytes. An independently authorized no-GT provenance acquisition and runtime-source review would be needed before any owner model grant; this task does not infer that permission. No model grant is requested while readiness remains blocked.

## Source-copy resolution and seal chronology

Pinned upstream README states MIT, but a full license notice was not established; absence of common license filenames is not a no-permission conclusion. Choose the review's alternative: remove five verbatim .py.txt copies from current tree and retain attribution, hashes and pinned permalinks, with optional verified external public checkout. See sources/ATTRIBUTION.md. Earlier c8b9571 and GX_P0_P1_SEAL bytes remain historical; their removed/changed fixture pins do not validate this amended tree. GX_P2_READINESS_SEAL separately binds the actual amended sources/matrix/pending receipts/blocked report; it is NOT an executable model/data seal. No H4/H5 file/seal/claim/result changes.

## Verification

Final CPU verification: with `GX_UPSTREAM_CHECKOUT=/tmp/gx-public-checkout-0be0fc5`,76 passed in1.26s; without it68 passed,8 skipped in1.02s. Compileall passed. Eight source-parity cases are counted only with verified external public files. New tests cover198/144 ownership slots, failure/late STOP, shared deadline, report preservation, metadata/payload rejection, missing provenance and native-before-GX parity. Gate exit4/27 blockers is the actual readiness result.

All original g1/g2/h4/h5 Git trees and three H5 seals'11/21/44 pins remain unchanged. Original GX P0/P1 seal bytes match c8b9571 but are historical-only after the licensing amendment; removed source-copy pins do not validate this tree. New readiness seal binds current metadata-only implementation and blocked artifacts, not real data or an authorized trial. No subagent review was performed for this amendment; verification is local tests plus root self-review. The preceding independent P0/P1 review remains historical and is not relabeled as a review of this code.
