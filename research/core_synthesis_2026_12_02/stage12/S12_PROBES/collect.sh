#!/bin/bash
set -eu
cd "$(dirname "$0")"
remote=explore_2612/S12_PROBES
ssh -q lab "cd $remote && sha256sum -c outputs.sha256"
for name in P{1,2,3,4}.csv P{1,23,4}.json REPORT.md outputs.sha256; do
    scp -q "lab:$remote/$name" .
done
shasum -a 256 -c outputs.sha256
