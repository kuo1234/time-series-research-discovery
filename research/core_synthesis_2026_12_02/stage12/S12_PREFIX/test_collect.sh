#!/usr/bin/env bash
set -eu

here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/prefix-collect-test.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/missing"
cp "$here/collect.sh" "$tmp/missing/"

cat >"$tmp/bin/ssh" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$SSH_LOG"
SH
cat >"$tmp/bin/scp" <<'SH'
#!/usr/bin/env bash
src="${2#*:}"
cp "$REMOTE_FIXTURE/${src##*/}" "${3%/}/"
SH
cat >"$tmp/bin/python3" <<'SH'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$PYTHON_LOG"
SH
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" SSH_LOG="$tmp/ssh.log" PYTHON_LOG="$tmp/python.log"

set +e
(cd "$tmp/missing" && bash collect.sh) >"$tmp/missing.log" 2>&1
missing_status=$?
set -e
test "$missing_status" -eq 2
test ! -e "$SSH_LOG"
grep -q 'calibration.json and calibration.sha256 are required' "$tmp/missing.log"

mkdir -p "$tmp/complete" "$tmp/remote"
cp "$here/collect.sh" "$tmp/complete/"
printf '{"fixture":"calibration"}\n' >"$tmp/complete/calibration.json"
for f in arms.json controls.json check.json priors.json priors_pref.json; do
  printf '{"fixture":"%s"}\n' "$f" >"$tmp/remote/$f"
done
(
  cd "$tmp/complete"
  shasum -a 256 calibration.json >calibration.sha256
  cd "$tmp/remote"
  shasum -a 256 arms.json controls.json check.json priors.json priors_pref.json >outputs.sha256
)
export REMOTE_FIXTURE="$tmp/remote"
(cd "$tmp/complete" && bash collect.sh)

! grep -q 'compare' "$SSH_LOG"
grep -q 'report.py' "$PYTHON_LOG"
grep -q 'reproduce_tables.py --check' "$PYTHON_LOG"
echo "collect.sh read-only and missing-calibration checks passed"
