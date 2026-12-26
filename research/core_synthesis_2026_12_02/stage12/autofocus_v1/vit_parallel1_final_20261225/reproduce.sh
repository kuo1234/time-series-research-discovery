#!/usr/bin/env bash
# Public, offline aggregate reproduction. Use only from a trusted checkout.
set -euo pipefail
: "${ZIP:?Set ZIP to the downloaded vit_parallel1_results.zip; put its .sha256 beside it}"
exec "${PYTHON:-python3}" -I "$(dirname "$0")/review/verify.py" "$ZIP"
