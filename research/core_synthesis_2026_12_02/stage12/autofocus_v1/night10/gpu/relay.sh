#!/usr/bin/env bash
# WSL. Send only the complete, verified maps and seal to an empty private inbox.
set -euo pipefail
umask 077
host=$1
pin=$2
flock -w 14400 worker.lock true
test -s seal.json
bash launch.sh ../night08/win.sh verify "$pin"
tar -cf transfer.tar maps/*.npz seal.json
hash=$(sha256sum transfer.tar | cut -d' ' -f1)
opts=(-o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30)
scp.exe -q "${opts[@]}" transfer.tar "$host:night10_gpu/transfer.part"
ssh.exe "${opts[@]}" "$host" "cd night10_gpu && echo '$hash  transfer.part' | sha256sum -c - && chmod 400 transfer.part && ln transfer.part transfer.tar"
echo DELIVERED "$hash"
