#!/bin/bash
# Only after human review. No upload, no overwrite, no external output paths.
set -euo pipefail
umask 077
: "${VWORK:?}" "${NF_DRIVER:?}" "${PY:?}"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
[[ "$VWORK" = /* && "$VWORK" != / && "$(realpath "$VWORK")" == "$VWORK" ]]
[[ "$(realpath "$0")" == "$VWORK/code/vpack.sh" ]]
[[ -z ${PYTHONOPTIMIZE:-} || ${PYTHONOPTIMIZE} == 0 ]]
NAME=vlm_parallel_v1
PUB=$VWORK/release
OUT=$VWORK/out
CHECK=$VWORK/code/vcheck_bundle.py
NF=$NF_DRIVER/nf_export.py
export NF_PRIVATE_WORDS="$(id -un),$(hostname -s),${HOME##*/},${VWORK##*/}${NF_EXTRA_WORDS:+,$NF_EXTRA_WORDS}"
args=()
if [[ ${1:-} == --tasks ]]; then args=(--tasks "${2:?}"); shift 2; fi
if (( $# )); then args+=(--seal "$@"); fi
[[ ! -L "$OUT" && ! -L "$PUB" && ! -L "$VWORK/code" ]]
for path in "$OUT/$NAME.zip" "$OUT/$NAME.zip.sha256" "$OUT/$NAME.zip.tmp"; do
    [[ ! -e "$path" && ! -L "$path" ]]
done
"$PY" -B "$CHECK" "$PUB" --pack-check "${args[@]}"
mkdir -p "$OUT"
"$PY" -B "$NF" scan "$PUB"
"$PY" -B "$NF" pack "$NAME" "$PUB" "$OUT"
(cd "$OUT" && sha256sum -c "$NAME.zip.sha256" && unzip -tq "$NAME.zip")
"$PY" -B "$NF" verify "$OUT/$NAME.zip"
"$PY" -B "$CHECK" "$PUB" --archive "$OUT/$NAME.zip"
