# Owner-approved NO-GT provenance audit result

2026-10-27. Parent acfe471. Owner separately authorized「授權同意」for the exact four-subject no-GT scope; proposal SHA256 `c88fe8aa9c0f28a017671335e895c9b9ef91854e203e108e14a6d3cc2c383e9b`. This was **not** a GPU/model grant. No runtime grant/claim was created.

**Technical result: FOUR_SUBJECT_TECHNICAL_PROVENANCE_VERIFIED (3signal files +1fixed checkpoint). Overall P2 remains non-executable:3lawful_basis metadata fields unresolved, real model runner/runtime admission not built.** Stop at this result. No quality, feature drift, geometry effect, shape attribution or novelty was assessed.

## Exact evidence

| Signal-only subject | Bytes | Actual points | Current CSV SHA prefix | Normalized SHA prefix | Existing receipt |
|---|---:|---:|---|---|---|
| A3Benchmark-TS2 | 50296 | 1680 | `b79cf733c2be` | `46c0e94beb27` | MATCH |
| A3Benchmark-TS4 | 50334 | 1680 | `4c279662831c` | `15a8312050f4` | MATCH |
| art_daily_flatmiddle | 102023 | 4032 | `64de2753179f` | `7f9a77c47993` | MATCH |

Full hashes and recipe/source/runtime fingerprints are in [approved receipt](evidence/APPROVED_NO_GT_PROVENANCE_AUDIT.json). All three files had exact `timestamp,value` headers before body hashing; each current hash matches private data_manifest.outputs. Timestamps were finite/increasing, lengths exactly match frozen matrix1680/1680/4032. No reorder, interpolation, repair, window-width/seed/M12 change or substitution. Existing input/source pointers were selected from the historical receipt; mixed-label original Yahoo files and GT events were never opened. Source acquisition identity is inherited from that existing receipt, not re-downloaded/replayed from original labeled source.

Normalized values were computed in the historical CPU environment using only the hash-pinned preprocess_time_series function AST: whole-series linear detrend then exact minmax, zero-range fallback as source. Only contiguous little-endian float64 bytes were hashed; dtype/shape and source/runtime recorded, no arrays/timestamps/values exported. NumPy1.26.4/SciPy1.16.3 matched the frozen recipe. No source module with chdir/model/GT side effects was imported.

Fixed checkpoint: current SHA256 `f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840`,833543412bytes, matches the approved receipt and public pinned LFS identity. Exactly one existing path was selected from preflight.checkpoint.detail and verified against the fixed snapshot; no downloader/directory scan. Read1MiB byte chunks for SHA only; no safetensors/Torch deserialization.

## Transform scope and remaining runtime qualification

Static applied-path identity SHA256 `6416f84b86de01bae2d8e71d6e69695bcc4e9c2753bae388f21fa86777013ac7` binds actual hash-matched preprocessing/draw/dataset/CLIP source files, installed ToTensor/to_tensor AST/file hashes and installed package metadata. Returned factory transforms are discarded in the pinned source; public CLIP mean/std config was not used as a substitute. **This is static source/installed-metadata identity, not an executed Torch conversion or native model parity test.** Torch was not imported and CUDA was not queried.

[Runtime metadata supplement](evidence/RUNTIME_METADATA_SUPPLEMENT.json) independently records Python3.12.3/aarch64,Matplotlib3.10.7,Pillow12.0.0,Torch distribution2.13.0,Torchvision0.28.0,OpenCLIP3.2.0,timm1.0.22. Distribution metadata does not query CUDA runtime/local tags. The historical runtime differs from the local GX CPU lock (e.g.Matplotlib3.11.2/NumPy2.5.4). This audit does **not** admit that runtime against the GX renderer lock or claim identical rendered RGB there; actual renderer/model adapter admission remains future reviewed work.

## Gate result and rights provenance

Current audited metadata fills genuine data/normalized hashes, observed lengths, actual audit receipt digest and static transform identity. The unchanged metadata-only gate now reports BLOCKED_PROVENANCE with exactly3checks: lawful_basis for TS2,TS4,NAB. Public source terms, existing acquisition receipt and owner's limited file-access authorization are recorded, but are not silently converted into full dataset-use/legal attestations. Do not auto-fill a missing rights field to obtain a PASS. Prior27/16-blocker artifacts remain unchanged.

The frozen metadata checker always reports underlying_private_bytes_verified=false because it itself performs no subject I/O. That flag describes the evaluator's limitation; it does not erase the independently executed subject hash audit. The new approved audit receipt supplies the technical4/4 evidence separately. Neither record authorizes a GPU probe. Any later model work still needs the real adapter, genuine PyTorch/native parity, per-native-call ledger≤288, outer900s+10s watchdog, exact source/runtime/data execution seal and a distinct owner-approved one-time grant/claim.

## Verification and stop

Eight local synthetic guard tests passed before executing the audit (header-before-body, hash/size/length/order/nonfinite rejection, missing receipts, byte-only checkpoint). One approved remote audit completed in 1.247464s (UTC03:21:48.360443→03:21:49.607907; Taipei11:21:48→11:21:49), with a300s outer safety timeout, CUDA_VISIBLE_DEVICES empty and CPU threads4. This is the provenance process bound, not the P2 watchdog implementation. A later metadata-only supplement reread no subjects. There was no mismatch/retry, model construction/forward, image encode, GPU, score/cache/embedding/GT access, new download or grant/claim.

Executed code SHA256 `f7ca1473d0d40229e4ddad50206f50ea0237af5a92b3a5af6be60aac8b8592a2`; receipt SHA256 `125042c3cfcd2d036dc0f045b6a2b229ff62c04aadc98b2126814247619db42a`. Local code/receipt hashes match the remote transfer record; only6816bytes of approved metadata receipt were transferred, no subject data. Post-integration CPU suite with external public sources: **84passed in1.23s** (8newguards +76existingtests). No subagent review is claimed. Historical trees and all preceding seals/reports are preserved unchanged.

**STOP:** technical provenance scope complete; rights metadata and the real model execution runtime are pending. PR36 stays Draft, Issue35 open; H5 remains H5_NO_INCREMENT with original evidence intact.
