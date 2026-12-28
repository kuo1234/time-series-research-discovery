#!/bin/bash
set -euo pipefail
umask 077
case "$1" in
  CPU) name=$BRIDGE; scan=private/cpu_scan.py ;;
  H) name=$HIST; scan=private/h_scan.py ;;
  *) exit 1 ;;
esac
test ! -e "$name.zip"
test -z "$(find "$name" -type l -print -quit)"
export CHECK_DIR=$PWD/private
log=$CHECK_DIR/$name.log
"$PY" -B package_results.py "$1" "$2"
"$PY" -B "$scan"
(
  cd "$name"
  sums() {
    find . -type f ! -name SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS > /dev/null
  }
  test ! -e verify.log
  sums
  "$OFFLINE" -IB verify_public.py > "$log"
  cp "$log" verify.log
  sums
  "$OFFLINE" -IB verify_public.py
)
zip -X -qr "$name.zip" "$name"
sha256sum "$name.zip" > "$name.zip.sha256"
"$PY" -B "$scan" "$name.zip"
"$OFFLINE" -IB check_archive.py "$name.zip"
