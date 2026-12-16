#!/usr/bin/env bash
# Local: fetch the lab outputs (after run.sh and run_f2pref.sh), verify hashes, rebuild tables.
set -eu
cd "$(dirname "$0")"
remote=explore_2612/S12_PREFIX
files="arms.json controls.json check.json priors.json priors_pref.json"
ssh -q lab "cd ~/$remote && grep -q '^exit=0 ' exit.status && grep -q '^exit=0 ' exit_f2pref.status &&
  sha256sum -c outputs.sha256"
mkdir -p incoming
for f in $files outputs.sha256; do scp -q "lab:$remote/$f" incoming/; done
(cd incoming && shasum -a 256 -c outputs.sha256)
for f in $files outputs.sha256; do mv "incoming/$f" .; done
ssh -q lab 'cd ~/explore_2612/S12_PREFIX && source env.sh && CUDA_VISIBLE_DEVICES= "$py" - compare' <metrics.py >incoming/calibration.json
mv incoming/calibration.json .
rmdir incoming
python3 -B report.py
python3 reproduce_tables.py --check >/dev/null
