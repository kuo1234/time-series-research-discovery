#!/usr/bin/env bash
# Run from any worktree of the repo. Extract exact tracked blobs into a new directory.
set -euo pipefail
umask 077
pin=${1:?usage: bash stage11.sh COMMIT NEW_DIRECTORY}
out=${2:?provide a NEW directory}
[[ $pin =~ ^[a-f0-9]{40}$ ]]
D=research/core_synthesis_2026_12_02/stage12
mkdir -m 700 "$out"
printf '%s\n' "$pin" > "$out/PIN"
for f in PLAN.md design11.py reader11.py gpu11.py summary11.py test11.py job11.sh; do
    git show "$pin:$D/reviews/period11/$f" > "$out/$f"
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
