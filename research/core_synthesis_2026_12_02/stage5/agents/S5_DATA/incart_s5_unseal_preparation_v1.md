# INCART-S5 controlled-unseal preparation

Date: 2026-12-08  
Status: **Roster and targeted hash audit PASS (34 S + 16 P); converter parity
PASS on all 25 Stage 4-exposed records. No S/P labels were unsealed.**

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
  receipt SHA, roster SHA, and explicit confirmation; output is a new
  `unsealed_s5/` with a ledger. The confirmation explicitly attests that the
  receipt was committed and pushed to GitHub; the remote data workspace is not
  a Git checkout, so this operational prerequisite is not independently
  queried by the script.

Receipt score rows use fields `dataset,record_id,method,path,sha256,length,
finite` plus `patient_id,cohort` for INCART or `domain` for MCM; NPZ rows also
specify `array_key`. Top-level fields are `schema_version,cohort_sha256,
roster_sha256,score_files,artifact_sha256`. Each artifact entry has `path` and
`sha256`; all required code/model/metric/cohort/roster/MCM artifacts are
mandatory.

The full 15-test synthetic suite passed locally and remotely. Its fake receipt
has 1,040 record-method rows: the correct receipt passes; a changed score file,
deleted row, empty receipt/score file, missing field, roster SHA mismatch, and
unexpected receipt field, INCART patient mismatch, and arbitrary roster subset
all fail. No real score-freeze receipt was available, so receipt validation
used synthetic score files only; `unseal` was not run.

The script was deployed at
`~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py`; its remote SHA-256
matches the local delivered script. The generated roster was also deployed to
`~/core2612/S5_DATA/incart_s5_unseal_roster_v1.csv`.

Reproduce the completed remote checks:

```sh
ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py audit \
  --root ~/core2612/S4_DATA/confirm_incart_v1'

ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py validate-exposed-conversions \
  --root ~/core2612/S4_DATA/confirm_incart_v1'
```

Do not run `unseal` until the model owner announces score freeze and supplies
the frozen receipt SHA-256. No INCART-S/INCART-P unseal was run. Stage 4 files
were not changed; no commit or push was made.
