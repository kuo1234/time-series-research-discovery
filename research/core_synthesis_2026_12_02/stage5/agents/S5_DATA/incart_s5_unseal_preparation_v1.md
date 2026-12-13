# INCART-S5 controlled-unseal preparation

Updated: 2026-12-09
Status: **Roster, receipt, and targeted hash audits PASS; converter parity
PASS on all 25 Stage 4-exposed records; authorized S+P unseal PASS (50 files).**

## Remote audit

Accessed `kuo` with `ssh -o BatchMode=yes`. The source cohort CSV SHA-256
matched the preregistered value
`28f7dc593a425fdf1299466d9c3fb48835273277953af1397b308b85034f3ff6`.
Derived `stage5/incart_s5_unseal_roster_v1.csv` with only `record_id,cohort`,
34 INCART-S and 16 INCART-P rows. Its SHA-256 is
`393744bb11cecf786f18210ac3c79f20ab41feda30fafae2077648a03132223d`.
The cohort audit also verified 34 S records / 15 patients, 16 P records, and
that S patient IDs do not occur in P or INCART-E_or_S4noPos.

Using that exact roster, the remote custodian audit verified all 50 expected
annotation files exist and match `sealed/annotation_hashes.sha256`. Manifest
SHA-256: `13fb982d314cbba023870125e8aa2fe6ecbd498ce71a1931d79658ad370f58bb`.
A supplementary inventory audit also verified all 75/75 annotation files.
Both audits only parsed the hash manifest and calculated file hashes; no
INCART-S/P annotation contents were parsed or read. Results are stored remotely
and locally as `incart_s5_roster_annotation_audit_v1.json` and
`incart_annotation_hash_audit_v1.json`.

## Stage 4 dry-run

The new annotation→mask converter was run on all 25 Stage 4-exposed records
identified by the frozen cohort CSV, including `I03`. For each, its first
40,000 mask points matched the corresponding `unsealed/labels/*.npz` segment
pointwise: **25/25 PASS**. Only those 25 already-exposed `.atr` files and their
released labels were read; no S/P `.atr` content was accessed.

## Prepared custodian script

`unseal_incart_s5_after_score_freeze.py` provides fail-closed roster, audit,
receipt, parity, and unseal operations:

- `derive-roster` derives the exact two-column roster from the full frozen
  cohort CSV and rejects any source SHA, count, patient-overlap, or roster
  mismatch. Roster is fixed to S+P; subsets are rejected.
- `audit` revalidates that roster and hashes exactly its 50 sealed `.atr` files
  against `sealed/annotation_hashes.sha256`, without parsing annotations.
- `audit-manifest` hashes every `.atr` named in the manifest and requires the
  manifest and annotation directory to contain the same 75-record inventory.
- `verify-receipt` parses the fixed `S5_P4_FREEZE_RECEIPT_V1` schema. It
  requires all 75×8 INCART and 55×8 MCM record-method rows, rehashes all score
  files and artifacts, and verifies lengths, finiteness, patient/domain
  identity, the cohort SHA, and the derived roster SHA. The MCM scored universe
  comes from the frozen 55-row `prepared` subset of the 60-row P4 manifest.
- `dry-run --record-id Ixx` runs the annotation converter on one Stage 4-
  exposed record; `validate-exposed-conversions` checks all 25 against their
  released Stage 4 label prefixes. Synthetic tests cover interval boundaries,
  tail clipping, known non-AAMI symbols, and unknown-symbol failure.
- `unseal` itself repeats cohort and receipt validation before reading labels,
  hashes only the fixed S+P set, and releases exactly all 50 S+P records. The
  score receipt is revalidated again before output publication. It requires
  receipt SHA, roster SHA, GitHub commit ID, and explicit confirmation; output
  is a new `unsealed_s5/` with a ledger containing UTC time, receipt/commit/
  roster hashes, and each output label file SHA. Saved NPZs are reopened only
  to validate key set, identity, dtype, and length; no label statistics are
  computed. The confirmation explicitly attests that the receipt was committed
  and pushed to GitHub; the remote data workspace is not a Git checkout, so
  this operational prerequisite is not independently queried by the script.

## Authorized unseal

The frozen receipt at `~/core2612/S5_P4/A1/freeze_receipt.json` was verified
against GitHub commit `c378ec3` on `research/stage4-2026-12-06`; commit-file,
local, and remote receipt SHA-256 all equal
`787111a6757b121d515dba2a12bef8b4cdf8c07b963b8f3d18a08ce796885215`.
Before release, `verify-receipt` passed all 1,040 rows (INCART 75×8, MCM
55×8), including score-file hashes, lengths, finiteness, patient/domain,
artifact, cohort, and roster checks.

The first authorized unseal attempt was recorded at
`2026-12-08T17:04:37.872Z` and failed with `KeyError` because the two-column
roster has no `patient_id`. It produced zero label files and published no
output directory. The minimal fix sources patient IDs by `record_id` from the
frozen cohort CSV and cross-checks them against `numeric_npz`; the roster and
its SHA were not changed. Regression coverage explicitly reproduces the
two-column lookup failure and verifies the cohort-map lookup.

After the fix, the full 16-test suite passed locally and remotely and the full
receipt verification passed again. The one authorized retry completed at
`2026-12-08T17:11:27+00:00`, releasing exactly S+P (50 records, 34 S / 16 P),
each with a 40,000-point label array. Only output schema, identity, dtype,
length, and SHA-256 were checked; no label statistics or method metrics were
computed.

Remote release ledger:
`~/core2612/S4_DATA/confirm_incart_v1/unsealed_s5/ledger.jsonl`
SHA-256: `1ce734a978ce1311a45f4a174b708db91301351d978d003bb31b1c4f9c5b569f`

The ledger contains the unseal UTC, receipt SHA, GitHub commit, roster SHA, and
the SHA-256 of each of the 50 output NPZ files. A copy is
`incart_s5_unseal_ledger_v1.jsonl`. The append-only attempt log records both
the first failure and successful release:
`~/core2612/S5_DATA/incart_s5_unseal_attempts_v1.jsonl`
SHA-256: `0f2dbb166e81772ddbab5703b602e44b3b0490ecc5f30b1a6f1b18e47ea7a387`
(`incart_s5_unseal_attempts_v1.jsonl` locally).

Receipt score rows use fields `dataset,record_id,method,path,sha256,length,
finite` plus `patient_id,cohort` for INCART or `domain` for MCM; NPZ rows also
specify `array_key`. Top-level fields are `schema_version,cohort_sha256,
roster_sha256,score_files,artifact_sha256`. Each artifact entry has `path` and
`sha256`; all required code/model/metric/cohort/roster/MCM artifacts are
mandatory.

The full 16-test synthetic suite passed locally and remotely. Its fake receipt
has 1,040 record-method rows: the correct receipt passes; a changed score file,
deleted row, empty receipt/score file, missing field, roster SHA mismatch, and
unexpected receipt field, INCART patient mismatch, and arbitrary roster subset
all fail. The regression test replays the two-column roster `KeyError` and checks
the frozen cohort map resolves patient IDs.

The script was deployed at
`~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py`; its remote SHA-256
matches the local delivered script. The generated roster was also deployed to
`~/core2612/S5_DATA/incart_s5_unseal_roster_v1.csv`.

Script SHA-256 before the patient-map fix:
`e3c6095bba5e2bfe6c4d6374618262ee3d183bf70edef0b2a1f71629774363ec`
After the fix, local and remote script SHA-256:
`e6fa63f5057db696065a256e22585d37039b3184a28b371998960d9fadcae3b7`

Reproduce the completed remote checks:

```sh
ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py audit \
  --root ~/core2612/S4_DATA/confirm_incart_v1'

ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py validate-exposed-conversions \
  --root ~/core2612/S4_DATA/confirm_incart_v1'
```

No commit or push was made as part of this operation. Released label files
remain on the remote data host; only the ledger and attempt log were copied
locally. No method metrics or label-content statistics were calculated.
