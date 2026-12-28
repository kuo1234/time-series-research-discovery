#!/bin/bash
set -euo pipefail
umask 077
export CHECK_DIR=$PWD/private
test ! -e "$PUB.zip"
test -z "$(find "$PUB" -type l -print -quit)"
"$PY" -B package_replay.py "$1"
"$PY" -B private/scan.py
(
  cd "$PUB"
  sums() {
    find . -type f ! -name SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS > /dev/null
  }
  test ! -e verify.log
  sums
  "$OFFLINE" -IB verify_public.py > "$CHECK_DIR/verify.log"
  cp "$CHECK_DIR/verify.log" .
  sums
  "$OFFLINE" -IB verify_public.py
)
zip -X -D -qr "$PUB.zip" "$PUB"
sha256sum "$PUB.zip" > "$PUB.zip.sha256"
"$PY" -B private/scan.py "$PUB.zip"
"$OFFLINE" -IB check_archive.py "$PUB.zip"
