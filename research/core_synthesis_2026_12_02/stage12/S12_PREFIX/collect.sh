#!/usr/bin/env bash
# Local: fetch the lab outputs, verify hashes, rebuild tables (CPU).
set -eu
cd "$(dirname "$0")"
remote=explore_2612/S12_PREFIX
ssh -q lab "cd ~/$remote && grep -q '^exit=0 ' exit.status && sha256sum -c outputs.sha256"
mkdir -p incoming
scp -q "lab:$remote/arms.json" "lab:$remote/check.json" "lab:$remote/priors.json" \
    "lab:$remote/outputs.sha256" incoming/
(cd incoming && shasum -a 256 -c outputs.sha256)
mv incoming/{arms.json,check.json,priors.json,outputs.sha256} .
rmdir incoming
python3 report.py
python3 reproduce_tables.py --check >/dev/null
