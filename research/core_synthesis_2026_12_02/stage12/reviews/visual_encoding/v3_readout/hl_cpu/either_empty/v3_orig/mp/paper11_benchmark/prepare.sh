#!/usr/bin/env bash
# Run from a clone with PR #123 available. No checkouts or training data changes.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$(git rev-parse --show-toplevel)"
root=research/core_synthesis_2026_12_02/stage12/reviews/visual_encoding
mp="$root/v3_readout/hl_cpu/either_empty/v3_orig/mp"
work=$(mktemp -d "$HOME/paper11-benchmark.XXXXXXXX")
printf 'New PAPER11 workspace: %s\n' "$work"
stage_source() {
    local name=$1 ref=$2 commit=$3
    shift 3
    if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
        git fetch --no-tags origin "$ref"
    fi
    git cat-file -e "$commit^{commit}"
    mkdir "$work/$name"
    git archive "$commit" "$@" | tar -xf - -C "$work/$name"
    printf '%s %s\n' "$name" "$commit" >> "$work/versions"
}
stage_source v2 refs/heads/exec/s12-tri-v2 f2f886257e555685bc51ccd8c4da20952566a168 "$root"
stage_source nf refs/heads/exec/s12-nf-v1 edfcc62793975e5aac13017b3f2fb9ee16e8c808 "$mp/neural_fusion"
stage_source tri refs/heads/exec/s12-tri-v1 4841f6ead653b90b6573fee5dd7906f076c95838 "$root" \
    research/core_synthesis_2026_12_02/stage4/harness
mkdir "$work/runner"
cp "$here"/{run.py,existing_counts.csv,datasets.csv} "$work/runner/"
if [[ -n "${FROZEN_TRAIN:-}" ]]; then
    test -f "$FROZEN_TRAIN/model_registry.csv"
    ln -s "$(realpath "$FROZEN_TRAIN")" "$work/train"
fi
printf 'export P11_WORK=%q\n' "$work"
