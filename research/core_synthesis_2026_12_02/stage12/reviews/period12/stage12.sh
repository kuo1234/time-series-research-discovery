#!/usr/bin/env bash
# Extract only pinned Git blobs. Run from anywhere inside the repository.
set -euo pipefail
umask 077
pin=${1:?usage: bash stage12.sh COMMIT NEW_DIRECTORY}
out=${2:?provide a NEW directory}
[[ $pin =~ ^[0-9a-f]{40}$ ]]
D=research/core_synthesis_2026_12_02/stage12
mkdir -m 700 "$out"
printf '%s\n' "$pin" > "$out/PIN"
for f in PLAN.md design12.py reader12.py contract12.py lab12.py summary12.py test12.py job12.sh; do
    git show "$pin:$D/reviews/period12/$f" > "$out/$f"
done
for f in design11.py gpu11.py reader11.py; do
    git show "$pin:$D/reviews/period11/$f" > "$out/$f"
done
for f in alternatives.py independent.py; do
    git show "$pin:$D/reviews/review11/$f" > "$out/$f"
done
for f in run.sh encode.py score.py validate7.py; do
    git show "$pin:$D/S12_X/P1B_P2A/$f" > "$out/$f"
done
git show "$pin:$D/S12_R/PERIOD8/run8.py" > "$out/run8.py"
git show "$pin:$D/reviews/review9/harmonic.py" > "$out/harmonic.py"
git show "$pin:$D/reviews/period10/lab.py" > "$out/frozen10.py"
(
    cd "$out"
    if command -v sha256sum >/dev/null; then
        check=(sha256sum)
    else
        check=(shasum -a 256)
    fi
    "${check[@]}" PIN PLAN.md ./*.py ./*.sh > SOURCES.sha256
    "${check[@]}" -c SOURCES.sha256
)
