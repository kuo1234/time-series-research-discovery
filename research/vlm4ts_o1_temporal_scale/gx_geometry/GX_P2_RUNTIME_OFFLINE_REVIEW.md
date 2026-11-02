# GX P2 runtime adapter: offline delivery

Task: [Issue35 runtime adapter review](https://github.com/kuo1234/time-series-research-discovery/issues/35#issuecomment-6433168721). Parent: `68c1873ea80129d21fb734aeb379f2bbc42c8567`.

**SYNTHETIC_CODE_PATH_PASS / REAL_RUNTIME_NOT_ASSESSED / RIGHTS_PENDING_3 / NO_P2_GPU_AUTHORIZATION.** Draft PR36 and Issue35 stay open. H5 `H5_NO_INCREMENT` remains terminal. This delivery adds code and synthetic evidence only; previous GX/H4/H5 code, receipts and seals remain byte-for-byte unchanged.

## Executable implementation

`runtime_adapter.runner offline --out NEW_DIRECTORY` runs the unchanged canonical matrix: **198 image attempts, 144 logical query/M12 pairs, 288 separately paid SOURCE/ADAPTER native calls**. It renders all geometries, positions, FULL reversal and context through the real Matplotlib/PIL code. It uses deterministic generated normalized series, four-dimensional synthetic token descriptors and an explicitly fake positive distance function. No synthetic score is presented as a ViT result.

`backend.NativeScorer` executes the unchanged original P0 `score_windows` / `window_vectors` AST, then an independent adapter body. Both use the backend's scoring primitives. Before any GX mask, it compares raw branch NaN support, float32 patch / float64 harmonic dtypes, fused float64 15×15 map, post-nan_to_num/bilinear 240×240 map, and original column top25% vector. Epsilon remains **1e-6**. The pinned source harmonic uses `.double()` and `idx+1`; neither is repaired. Unexpected few-shot NaN/Inf, raw-support mismatch, dtype drift or parity failure stops the run. Native parity covers the whole map, including pixels outside the eventual GX ROI.

The same unchanged pixel→source-time projector follows native parity, excluding structural invalid support and padding. Each record retains its support count and mask digest; missing times are never zero-filled. **PAD_RIGHT has only 4 of 28 source times supported in these fixtures.** That is a coverage limitation, not evidence of a model effect. Contrast-level common-support statistics, bootstrap, CKA and anomaly quality are not implemented/executed by this skeleton; per-pair projected scalar summaries are available only in separately admitted real execution.

TRUE_CONTEXT was previously absent. The new renderer draws 240 real-context points, then copies PAD's central 28-column stripe exactly. Four signal fixtures and hostile ambient rc tests verify all ROI pixels and central source-time coordinates. The other 212 columns contain real surrounding context. This is explicitly **COMPOSITE240**, with cut seams; it is not pixel parity with an ordinary upstream w240 image, and cannot isolate an unqualified natural-context effect.

## Real backend and runtime boundary

The deferred `RealBackend` is implemented: hash-pinned public `CLIP_AD` and model utility AST, source constructor's exact model/tag/vision config, actual ToTensor, six-output encode interface, M12 caches and native scorer integration. Its scoped open_clip factory downloader hook supplies only the independently admitted fixed checkpoint; HF fallback and socket connection are denied during construction. Public source remains external, with hashes/permalinks rather than redistributed copies.

The original source constructor was exercised **with mocked Torch/open_clip dependencies only**, checking the exact model config, scoped local-file hook, rejection of another model and restoration of the downloader. This is executable constructor wiring evidence, not a checkpoint load or true forward.

The local environment has no Torch/torchvision: the actual CPU ToTensor test is explicitly **SKIPPED**. NumPy CHW float32 RGB/255 format tests passed, including dtype/resize/CLIP-normalization rejection. Actual source harmonic Torch arithmetic, model load, GPU forwards and native parity on real features remain **REAL_RUNTIME_NOT_ASSESSED**. No optional dependency is silently treated as admitted.

`runtime_profile.json` freezes the historical Linux/aarch64 target separately from the local Python3.14/Matplotlib3.11 synthetic environment. Future execution must render every arm fresh on one target profile, verify exact package/build and open_clip factory hashes, and pass checkpoint-free source FULL RGB/actual ToTensor admission before constructing weights. No old local PNG/token cache is reused. A mismatch refuses execution; this offline PASS does not reconcile pixels across machines.

Source identities: [VLM4TS utilities](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/model_utils.py), [CLIP_AD](https://github.com/ZLHe0/VLM4TS/blob/0be0fc57112debc488b646202884547465d4a0fa/src/models/clip_vision.py), [open_clip factory3.2.0](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/factory.py). Their SHA256 checks are in the backend/profile. Original P0 and H5 pure support helpers are imported through their existing frozen hashes, without changing them.

## Rights and future execution guards

`rights_record.json` retains all three **RIGHTS_PENDING** subjects, traceable terms excerpts, restrictions and null owner attestations/forward authority. The [pinned Yahoo terms](https://huggingface.co/datasets/YahooResearch/ydata-labeled-time-series-anomalies-v1_0/blob/02e73028fe7a5fe9253585115bcbace6acbc2db5/LICENSE.md) permit noncommercial research subject to authority, attribution, access, privacy, third-party and distribution conditions; prior file-access consent does not establish owner compliance. [NAB](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/LICENSE.txt) and [Orion](https://github.com/sintel-dev/Orion/blob/10b76ac4830af1750c67c85e002a0f36f4395807/LICENSE) MIT notices concern software/documentation; the Orion mirrored data rights chain and owner eligibility remain unknown. No historical `lawful_basis` or metadata-gate semantics were changed.

The real `execute` entry point currently refuses on rights **before opening a grant, private subject, output or claim**. A future distinct owner grant must bind immutable pushed SHA, source seal, rights/profile/provenance receipt digests, matrix and exact caps. Rights forward IDs must match that grant. The former NO-GT audit authorization cannot pass this gate.

Future guards include an exclusive permanent one-shot claim, exact signal-only header/hash/normalized-byte and checkpoint identity checks, paid-before-callback durable ledger, per-image render/mapping receipts, shared900s deadline and required outer GNU timeout TERM900/KILL10. Failures preserve stopped ledger/partial records; output-setup failure remains in the consumed claim. No retries or replacement downloads. `run_guarded.sh` was syntax checked only, never launched. Unit tests use temporary claims and UNIT_TEST_ONLY grant dictionaries; no live grant/claim was created or consumed.

## Verification and limits

- **111 passed, 1 skipped** across GX, including unchanged renderer/source tests using a hash-verified external public checkout. The skip is actual CPU Torch/torchvision format. See `runtime_adapter/evidence/VERIFICATION.json`.
- Standalone offline CLI completed **198/144/288**, 144 parity pairs, max absolute native/projection difference **0**, 198 render receipts, **0 real model forwards**. Full synthetic receipts: `SYNTHETIC_RESULT.json` and `SYNTHETIC_LEDGER.json` in the same evidence directory. They are not scientific effect measurements.
- Failure tests cover durable paid attempts, deadline STOP, unexpected nonfinite/dtype/support errors, out-of-ROI native mismatch, M12 mismatch, grant/profile/watchdog binding, claim collision, missing-rights refusal and partial/setup failure preservation.
- This turn used no SSH, private data/cache/GT/checkpoint access, real model construction, GPU, ViT forward or live grant/claim. Public source/terms inspection was metadata/code only.

**Offline coding task delivered; real runtime remains unassessed.** A separately reviewed owner rights decision and exact bounded pilot authorization are still required before any real P2 execution. No unique shape×geometry percentage decomposition or anomaly-detection improvement is claimed.
