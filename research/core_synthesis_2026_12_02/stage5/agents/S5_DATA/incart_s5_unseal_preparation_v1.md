# INCART-S5 controlled-unseal preparation

Date: 2026-12-08  
Status: **Remote all-file hash audit PASS (75/75); one-record Stage 4 dry-run
PASS. No INCART-S/INCART-P labels were unsealed.**

## Remote audit

Accessed `kuo` with `ssh -o BatchMode=yes`. The remote data root is
`~/core2612/S4_DATA/confirm_incart_v1/`. The deployed script found 75 entries
in `sealed/annotation_hashes.sha256` and 75 matching `sealed/annotations/*.atr`
files (`I01`–`I75`); all 75 file hashes matched. The hash-manifest SHA-256 is
`13fb982d314cbba023870125e8aa2fe6ecbd498ce71a1931d79658ad370f58bb`.

The script only parsed the hash manifest and calculated `.atr` file hashes; it
did not parse annotation contents. The audit result is stored remotely at
`~/core2612/S5_DATA/incart_annotation_hash_audit_v1.json` and copied beside
this report as `incart_annotation_hash_audit_v1.json`.

No frozen S/P record-ID roster was found in the remote workspace or the local
S5_DATA delivery. Therefore the complete 75-file INCART annotation inventory
was audited instead of independently checking the 34/16 cohort partition.
Thus any preregistered target among `I01`–`I75` has a verified file hash, but
the exact target IDs and their 34/16 cohort membership/counts were not
independently attested without the authoritative roster.

## Stage 4 dry-run

Ran the deployed script on the already-unsealed `I03.npz` label. The first
40,000 points were serialized using the S5 NPZ schema and compared pointwise
with the corresponding Stage 4 label prefix: **PASS**. This operation read only
the one permitted file under `unsealed/labels/`; it did not access sealed
annotations or write S5 labels.

## Prepared custodian script

`unseal_incart_s5_after_score_freeze.py` provides four fail-closed operations:

- `audit` accepts a frozen CSV roster (`record_id,cohort`), requires exactly
  34 `INCART-S` and 16 `INCART-P` entries, and only hashes the listed sealed
  `.atr` files against `sealed/annotation_hashes.sha256`. It does not parse
  annotation or label contents.
- `audit-manifest` hashes every `.atr` named in the manifest and requires the
  manifest and annotation directory to contain the same 75-record inventory.
- `dry-run --record-id Ixx` reads one already-unsealed Stage 4
  `unsealed/labels/Ixx.npz`, makes the first-40,000-point S5 crop in memory,
  serializes it with the S5 NPZ schema, and checks every point against that
  Stage 4 label. It does not access sealed annotations.
- `unseal` refuses to run without an existing score-freeze manifest, its
  matching supplied SHA-256, the matching frozen record-list SHA-256, and the
  explicit `--confirm-score-freeze` flag. It also verifies the frozen Stage 4
  protocol and annotation hashes before conversion. If authorized later, it
  writes only to a new `unsealed_s5/`, with the release time and relevant
  hashes in `unsealed_s5/ledger.jsonl`.

The script was deployed at
`~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py`; its remote SHA-256
matches the local delivered script. Static parsing, local/remote CLI checks,
the checked-in Stage 4 protocol SHA check, and a synthetic-only crop/NPZ check
also passed.

Reproduce the completed remote checks:

```sh
ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py audit-manifest \
  --root ~/core2612/S4_DATA/confirm_incart_v1'

ssh -o BatchMode=yes kuo \
  'python3 -B ~/core2612/S5_DATA/unseal_incart_s5_after_score_freeze.py dry-run \
  --root ~/core2612/S4_DATA/confirm_incart_v1 --record-id I03'
```

Do not run the `unseal` subcommand until the model owner announces score freeze
and supplies both the authoritative record-list SHA-256 and score-manifest
SHA-256. No INCART-S/INCART-P unseal was run. Stage 4 files were not changed;
no commit or push was made.
