#!/usr/bin/env bash
# Run from a checkout with both pinned git objects. No checkout changes.
set -euo pipefail
umask 077
pin=$(git rev-parse --verify "$1^{commit}")
s7=6dd01a6eb2e307d9a23e4ad6d2c418cf4d1d168b
base=research/core_synthesis_2026_12_02
v=$base/stage12/reviews/visual_encoding
dest=$2
git cat-file -e "$s7:$base/stage7/agents/S7_P1/s7_p1.py"
git cat-file -e "$pin:$v/v2/lab.py"
mkdir "$dest"
for f in stage.sh job.sh design.py operators.py lab.py check_v2.py bundle.py; do
    git show "$pin:$v/v2/$f" > "$dest/$f"
done
for f in PLAN.md RUN_V2.md check_v1.py; do
    git show "$pin:$v/$f" > "$dest/$f"
done
git show "$pin:$base/stage12/S12_R/R01/index.csv" > "$dest/index.csv"
git show "$pin:$base/stage12/S12_X/A/xlib.py" > "$dest/xlib.py"
for f in s4_vit4ts.py s4_nuisance.py; do
    git show "$s7:$base/stage4/harness/$f" > "$dest/$f"
done
git show "$s7:$base/stage7/agents/S7_P1/s7_p1.py" > "$dest/s7_p1.py"
printf '%s\n%s\n' "$pin" "$s7" > "$dest/PIN"
(cd "$dest" && sha256sum PIN *.py *.sh *.md index.csv > SOURCES.sha256)
echo "Staged $pin in $dest"
