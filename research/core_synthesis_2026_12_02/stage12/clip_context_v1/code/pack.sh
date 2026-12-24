#!/bin/bash
# Pack the reviewed public tree (RETURN.md §3). Run after export and manual review, never with python -O.
#   set -a; . "$WORK/env.sh"; set +a; "$WORK/code/pack.sh" [PRED_STAGE_DIR ...]
# Run-time private words (account, host, home and work directory names) are computed here and never written
# into any file; add more with NF_EXTRA_WORDS=a,b,c.
set -euo pipefail
: "${WORK:?set experiment directory}" "${NF_DRIVER:?set pinned driver directory}"
PY="${PY:-python3}"
PUB="$WORK/public"
OUT="$WORK/out"
NAME=clip_context_v1
export NF_PRIVATE_WORDS="$(id -un),$(hostname -s),${HOME##*/},${WORK##*/}${NF_EXTRA_WORDS:+,$NF_EXTRA_WORDS}"
SEALS=()
if [ $# -gt 0 ]; then SEALS=(--seal "$@"); fi
"$PY" -B "$WORK/code/check_bundle.py" "$PUB" "${SEALS[@]}"
mkdir -p "$OUT"
test -s "$PUB/README.md"
test -s "$PUB/decision.json"
test -s "$PUB/checks.json"
test -z "$(find "$PUB" -type l -print -quit)"
test ! -e "$OUT/$NAME.zip"
test ! -e "$OUT/$NAME.zip.sha256"
"$PY" -B "$NF_DRIVER/nf_export.py" scan "$PUB"
"$PY" -B "$NF_DRIVER/nf_export.py" pack "$NAME" "$PUB" "$OUT"
(cd "$OUT" && sha256sum -c "$NAME.zip.sha256" && unzip -tq "$NAME.zip")
"$PY" -B "$NF_DRIVER/nf_export.py" verify "$OUT/$NAME.zip"
"$PY" -B - "$OUT/$NAME.zip" <<'PYEOF'
import sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
assert len(names) == len(set(names)), "duplicate member paths"
assert not any(n.startswith("/") or ".." in n.split("/") for n in names), "absolute or parent path"
print("ZIP_MEMBERS_OK", len(names))
PYEOF
