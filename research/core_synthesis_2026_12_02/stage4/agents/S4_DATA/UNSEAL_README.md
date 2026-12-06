# Label unseal tools — prepared, not executed

These scripts are staged for the main model to run **only after it explicitly
authorizes unsealing**. Neither script has been run against real sealed data.
The INCART protocol remains identified by SHA-256; no protocol freeze or
unsealing decision is implied here.

## Commands

From the repository root, after authorization:

```sh
python3 research/core_synthesis_2026_12_02/stage4/agents/S4_DATA/unseal_incart_labels.py
python3 research/core_synthesis_2026_12_02/stage4/agents/S4_DATA/unseal_mcm_labels.py
```

The scripts refuse to overwrite an existing output directory, validate pinned
input hashes and schemas, and write into a temporary directory before
publishing the result. Standard output contains only an output file count and
the SHA-256 bundle digest. Errors suppress record IDs and label details.

## INCART

Input root: `~/core2612/S4_DATA/confirm_incart_v1/`

The script reads the sealed `.npy` point masks, `usable_record_ids.txt`, and
`exclusions.json`; it does not read original `.atr` annotations. Eligibility
comes from the frozen conversion outputs: a positive in `[0,15420)` (the first
60 seconds at 257 Hz) or a fail-closed conversion excludes the record. It
checks the binary mask length (77,100), zero-positive training prefix, numeric
NPZ identity/length, and the patient/record mapping before writing.

Output: `~/core2612/S4_DATA/confirm_incart_v1/unsealed/`

- `eligible_records.csv`: `record_id`, `patient_id`, `eligible`,
  `exclusion_reason`.
- `labels/<record_id>.npz` for each eligible record, containing `label`
  (77,100 `uint8` points), `record_id`, and `patient_id`. The ID, patient,
  length, and pinned numeric-NPZ hash establish alignment to the released
  numeric NPZ.
- `input_sha256.json`: hashes of the manifests and eligibility inputs, plus
  aggregate digests for the numeric NPZ and sealed label arrays.

Frozen input SHA-256 values:

| Input | SHA-256 |
|---|---|
| Protocol `confirm_incart_protocol_v1.md` | `9eef3d17773f2c130cbd66f26dc5552a29ffc67c2ef1c65ed234e6e0cc130997` |
| `metadata/numeric_manifest.json` | `67c3acb7ce58df7497793db9d69f80b773e57f6e116431bc32e537389c79b4fa` |
| `metadata/numeric_series.jsonl` | `140366a457d8caca35751bf4392c325206067182b29e22cd6c81b24f6f134507` |
| `sealed/label_manifest.json` | `42690845ae39c549e84124a85d1018b8f6675558c599dba6dc9575becc178425` |

The numeric NPZ SHA-256 values are recorded in `numeric_series.jsonl`; each is
checked before use. Every sealed label-array hash is checked against the
pinned sealed label manifest. The exact hashes for
`usable_record_ids.txt`, `exclusions.json`, and the per-file sealed arrays are
not available in this workstation because the target `~/core2612` input tree
is not mounted here; no sealed data was opened to obtain them. The script
records their actual hashes in `input_sha256.json` when authorized execution
occurs.

## MCM

Input root: `~/core2612/S4_DATA/confirm_v1/`

The script verifies the pinned archive, verified label-free manifests, every
source-member hash, every released value-file hash, and matching point counts.
It structurally separates CSV fields but interprets only the third `Label`
field; the timestamp and value fields are not parsed. Labels must be binary.
Source row order is preserved and checked against the corresponding
value-only TSV row count.

Output: `~/core2612/S4_DATA/confirm_v1/unsealed_mcm/`

- `labels/<opaque-series-key>.npz`: `label` (`uint8`), `series_id`, and
  `domain`, one file per MCM series.
- `mcm_domain_map.csv`: series/domain/group crosswalk, source and value paths,
  label NPZ path, and point count.
- `input_sha256.json`: archive, source-member, value-file, and verified
  manifest hashes.

Frozen input SHA-256 values:

| Input | SHA-256 |
|---|---|
| Pinned MCM archive | `f5667d2c45f806929e8a179edb07d48e43d24794244f4c95e527f4fd42c31489` |
| `audit/confirm_series_label_free_v1_verified.csv` | `f7b5a825553554dc4db8c40605f0efa48042aa76aab5ce944cc96887ab16a07d` |
| `audit/confirm_data_manifest_v1_verified.json` | `0539c7cd32c868c065a788ce07832bef7f3b8dc0c3a236e984d1be5c7a21497f` |

The verified series manifest pins all 60 source-member and released
value-file hashes; the program validates and records those per-file hashes at
execution.

## Program hashes and validation

| File | SHA-256 |
|---|---|
| `unseal_incart_labels.py` | `f51de62f771aff639f760372da9373b0351ec10ba670d318a879d931ef31940a` |
| `unseal_mcm_labels.py` | `573a257bfe61ee74a41a320c526414d0ed1f61481964c109f8296b7398b07232` |
| `test_unseal_mcm_labels.py` (synthetic-only test) | `306674d91ec0234e389b2dcc2f1cd7d733ddc487827603049327bdb0e699194d` |

The MCM alignment test creates a temporary synthetic ZIP and synthetic
value-only TSV, then checks the emitted label order and domain mapping. It can
be rerun from `agents/S4_DATA/` with
`python3 -m unittest -v test_unseal_mcm_labels.py`. It passed (`1` test); no
real archive or real labels were opened. Syntax checks for both unseal programs
also passed. No real unseal command has been run.
