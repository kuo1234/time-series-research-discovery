#!/bin/bash
# Refresh the PR #123 review snapshot (stage12/ only) from the research branch.
# Usage: sync_review.sh "<commit message>"
set -eu
cd /Users/kuo/Desktop/code/tsrd-core
S=research/core_synthesis_2026_12_02/stage12
W="${TMPDIR:-/tmp}/review-wt-$$"
git fetch -q origin review/stage12-temporal-structure research/core-synthesis-2026-12-02
git worktree remove --force "$W" 2>/dev/null || true
rm -rf "$W"
git worktree add -q --detach "$W" origin/review/stage12-temporal-structure
cd "$W"
# keep files that exist only on the review branch (e.g. reviewer-added files) unless research has them
git checkout -q origin/research/core-synthesis-2026-12-02 -- "$S"
git add -A "$S"
if git diff --cached --quiet; then echo "nothing to sync"; else
  git commit -q -m "$1"
  git push -q origin HEAD:review/stage12-temporal-structure
  git log --oneline -1; git diff --stat HEAD~1 HEAD | tail -1
fi
cd /Users/kuo/Desktop/code/tsrd-core && git worktree remove --force "$W"
